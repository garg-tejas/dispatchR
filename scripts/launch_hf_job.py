#!/usr/bin/env python3
"""Launch DispatchR GRPO training (train_trl_grpo.py) on Hugging Face Jobs.

Usage:
    export HF_TOKEN=hf_...

    # L40S (best availability, 48GB, fast)
    python scripts/launch_hf_job.py --flavor l40sx1 --max-steps 500 --hub-model-id username/dispatchr-grpo

    # A100 Large (fastest, 80GB, often queued)
    python scripts/launch_hf_job.py --flavor a100-large --max-steps 500 --hub-model-id username/dispatchr-grpo

    # L4 (24GB), with a 4-bit model through Unsloth
    python scripts/launch_hf_job.py --flavor l4x1 --use-unsloth --max-steps 200 \\
        --hub-model-id username/dispatchr-grpo

HF_TOKEN, and WANDB_API_KEY if it is set, are sent as job secrets. Add --dry-run
to see the job without starting it.
"""

import argparse
import os
import subprocess
import sys


# ── GPU flavors and their VRAM ─────────────────────────────────────────────
FLAVORS = {
    "l4x1":       {"vram_gb": 24,  "price": "$0.80/hr"},
    "a10g-large": {"vram_gb": 24,  "price": "$1.50/hr"},
    "l40sx1":       {"vram_gb": 48,  "price": "$1.80/hr"},
    "a100-large": {"vram_gb": 80,  "price": "$2.50/hr"},
}

DEFAULT_MODEL = "Qwen/Qwen3-4B"
DEFAULT_UNSLOTH_MODEL = "unsloth/Qwen3-4B-Thinking-2507-bnb-4bit"

DEPS = [
    "torch>=2.3",
    "transformers>=5.2",
    "accelerate>=0.34",
    "datasets>=2.20",
    "peft>=0.15",
    "numpy",
    "networkx",
    "matplotlib",
    "jmespath",
    "huggingface-hub",
    "openenv-core[core]",
    "wandb",
]


def build_train_cmd(args) -> str:
    """Shell command for train_trl_grpo.py."""
    train_args = [
        f"--model {args.model}",
        f"--max-steps {args.max_steps}",
        f"--batch-size {args.batch_size}",
        f"--n-seeds {args.n_seeds}",
        f"--max-completion-length {args.max_completion_length}",
        f"--grad-accum {args.grad_accum}",
        f"--num-generations {args.num_generations}",
        f"--cache-workers {args.cache_workers}",
        f"--steps-per-seed {args.steps_per_seed}",
        "--output-dir /data/outputs",
        "--trajectory-file /data/outputs/trajectory.jsonl",
        "--push-to-hub",
        f"--hub-model-id {args.hub_model_id}",
    ]
    if args.use_unsloth:
        train_args.append("--use-unsloth --load-in-4bit")
    if not args.no_curriculum:
        train_args.append("--curriculum")
        train_args.append(f"--curriculum-threshold {args.curriculum_threshold}")
    train_args.append(f"--wandb-project '{args.wandb_project}'")
    if args.wandb_project:
        if args.wandb_entity:
            train_args.append(f"--wandb-entity {args.wandb_entity}")
        if args.wandb_run_name:
            train_args.append(f"--wandb-run-name {args.wandb_run_name}")
    if args.tensorboard:
        train_args.append("--tensorboard")

    return "python train_trl_grpo.py " + " ".join(train_args)


def build_job_cmd(args) -> str:
    """Clone, train, optionally run inference before and after, then upload the artifacts."""
    parts = [
        f"git clone {args.github_repo} /workspace",
        "cd /workspace",
    ]
    inference = "python inference.py " + ("--use-unsloth --load-in-4bit " if args.use_unsloth else "")

    if args.before_after:
        before_cmd = (
            f"{inference}--model-path {args.model} "
            f"--max-new-tokens {args.max_completion_length} "
            "--episodes 3 --difficulty learning "
            "--output /data/outputs/before_inference.json "
            "--trajectory-file /data/outputs/before_trajectory.jsonl"
        )
        parts.append(f"echo '=== Before Inference ===' && {before_cmd}")

    parts.append(f"echo '=== Training ===' && {build_train_cmd(args)}")

    if args.before_after:
        after_cmd = (
            f"{inference}--model-path /data/outputs/final "
            f"--max-new-tokens {args.max_completion_length} "
            "--episodes 3 --difficulty learning "
            "--output /data/outputs/after_inference.json "
            "--trajectory-file /data/outputs/after_trajectory.jsonl"
        )
        parts.append(f"echo '=== After Inference ===' && {after_cmd}")

    # Upload all artifacts to a companion dataset repo
    dataset_repo = f"{args.hub_model_id}-runs"
    upload_script = (
        "python -c \""
        "from huggingface_hub import HfApi; import os; "
        "api = HfApi(); "
        f"repo = '{dataset_repo}'; "
        "api.create_repo(repo_id=repo, repo_type='dataset', exist_ok=True); "
        "files = ["
        "  '/data/outputs/metrics.json',"
        "  '/data/outputs/metrics.csv',"
        "  '/data/outputs/metrics.jsonl',"
        "  '/data/outputs/trajectory.jsonl',"
        "  '/data/outputs/before_inference.json',"
        "  '/data/outputs/after_inference.json',"
        "]; "
        "[api.upload_file("
        "    path_or_fileobj=f, path_in_repo=os.path.basename(f),"
        "    repo_id=repo, repo_type='dataset'"
        "  ) or print(f'Uploaded {f}')"
        "  for f in files if os.path.exists(f)"
        "]\""
    )
    parts.append(f"echo '=== Uploading artifacts ===' && {upload_script}")

    return " && ".join(parts)


def main():
    parser = argparse.ArgumentParser(
        description="Launch DispatchR GRPO training on HF Jobs"
    )

    # ── Job config ────────────────────────────────────────────────────
    parser.add_argument(
        "--flavor",
        default="l40sx1",
        choices=list(FLAVORS.keys()),
        help="GPU flavor. l40sx1 (48GB, $1.80/hr) is best availability and sufficient for Qwen3-4B.",
    )
    parser.add_argument("--timeout", default="8h")
    parser.add_argument("--dry-run", action="store_true")

    # ── Training config ───────────────────────────────────────────────
    parser.add_argument("--max-steps",   type=int,   default=500, help="Optimizer steps.")
    parser.add_argument("--batch-size",  type=int,   default=8)
    parser.add_argument("--grad-accum",  type=int,   default=2,
                        help="Gradient accumulation steps.")
    parser.add_argument("--n-seeds",     type=int,   default=1000,
                        help="Dataset manifest size.")
    parser.add_argument("--max-completion-length", type=int, default=256)
    parser.add_argument(
        "--num-generations",
        type=int,
        default=8,
        help="GRPO group size. 8 is optimal for L40S 48GB with 512-token completions.",
    )
    parser.add_argument(
        "--cache-workers",
        type=int,
        default=8,
        help="Parallel workers for trajectory cache. Match vCPU count (8 on L40S).",
    )
    parser.add_argument(
        "--steps-per-seed",
        type=int,
        default=7,
        help="Random steps sampled per episode into dataset. 7 x 1000 seeds = 7000 rows.",
    )
    parser.add_argument(
        "--model",
        help=f"Model to train (default: {DEFAULT_MODEL}, or {DEFAULT_UNSLOTH_MODEL} with --use-unsloth).",
    )
    parser.add_argument(
        "--use-unsloth", action="store_true",
        help="Train a 4-bit model through Unsloth, without vLLM. For 24GB GPUs.",
    )
    parser.add_argument("--no-curriculum",  action="store_true",
                        help="Train at one fixed difficulty.")
    parser.add_argument("--curriculum-threshold", type=float, default=0.65)
    parser.add_argument("--before-after",   action="store_true",
                        help="Run inference before and after training for comparison.")

    # ── Experiment tracking ───────────────────────────────────────────
    parser.add_argument(
        "--wandb-project",
        type=str,
        default="dispatchr-grpo",
        help="Weights & Biases project name. Set to '' to disable.",
    )
    parser.add_argument(
        "--wandb-entity",
        type=str,
        default=None,
        help="Weights & Biases entity (username or team).",
    )
    parser.add_argument(
        "--wandb-run-name",
        type=str,
        default=None,
        help="Custom wandb run name.",
    )
    parser.add_argument(
        "--tensorboard",
        action="store_true",
        help="Enable TensorBoard logging.",
    )

    # ── Hub config ────────────────────────────────────────────────────
    parser.add_argument(
        "--hub-model-id",
        required=True,
        help="HF Hub repo to push checkpoints to. Use a new one per run: concurrent runs overwrite each other.",
    )
    parser.add_argument(
        "--github-repo",
        default="https://github.com/garg-tejas/dispatchR.git",
    )
    args = parser.parse_args()

    args.model = args.model or (DEFAULT_UNSLOTH_MODEL if args.use_unsloth else DEFAULT_MODEL)

    job_cmd = build_job_cmd(args)
    if not args.dry_run and not os.environ.get("HF_TOKEN"):
        sys.exit("ERROR: HF_TOKEN not set.\n  export HF_TOKEN=hf_your_token")
    flavor_info = FLAVORS[args.flavor]

    # ── Assemble hf CLI command ───────────────────────────────────────
    cmd = [
        "hf", "jobs", "uv", "run",
        "--flavor", args.flavor,
        "--timeout", args.timeout,
    ]
    for dep in DEPS + (["trl>=1.0", "unsloth"] if args.use_unsloth else ["trl[vllm]>=1.0"]):
        cmd += ["--with", dep]
    # Named without a value: the hf CLI reads it from this environment and hides it in the job
    cmd += ["--secrets", "HF_TOKEN"]
    if args.wandb_project and os.environ.get("WANDB_API_KEY"):
        cmd += ["--secrets", "WANDB_API_KEY"]
    cmd += [
        "--label", "project=dispatchr",
        "--label", f"model={args.model.split('/')[-1]}",
        "--", "bash", "-c", job_cmd,
    ]

    # ── Print summary ─────────────────────────────────────────────────
    print("=" * 60)
    print("DispatchR HF Job Launcher")
    print("=" * 60)
    print(f"  Flavor:       {args.flavor}  ({flavor_info['vram_gb']}GB VRAM, {flavor_info['price']})")
    print(f"  Curriculum:   {'yes' if not args.no_curriculum else 'no'}")
    print(f"  Model:        {args.model}{'  (Unsloth, 4-bit)' if args.use_unsloth else ''}")
    print(f"  Max steps:    {args.max_steps}")
    print(f"  Batch size:   {args.batch_size}")
    print(f"  Grad accum:   {args.grad_accum}  (eff. batch = {args.batch_size * args.grad_accum})")
    print(f"  Seeds:        {args.n_seeds}")
    print(f"  Max tokens:   {args.max_completion_length}")
    print(f"  Timeout:      {args.timeout}")
    print(f"  Hub ID:       {args.hub_model_id}")
    print(f"  Runs dataset: https://huggingface.co/datasets/{args.hub_model_id}-runs")
    print(f"  Before/After: {'yes' if args.before_after else 'no'}")
    print()

    if args.dry_run:
        print("[DRY RUN] hf CLI command:")
        print(" \\\n  ".join(cmd))
        print("\n[DRY RUN] Job pipeline:")
        for i, part in enumerate(job_cmd.split(" && "), 1):
            print(f"  {i}. {part[:120]}{'...' if len(part) > 120 else ''}")
        return

    print(f"Running: {' '.join(cmd[:8])} ...")
    result = subprocess.run(cmd)
    sys.exit(result.returncode)


if __name__ == "__main__":
    main()
