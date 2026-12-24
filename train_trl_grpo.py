#!/usr/bin/env python3
"""TRL-native GRPO training for DispatchR — with trajectory cache.

Uses TRL's GRPOTrainer with vLLM colocation, but trains on *random steps*
from pre-computed greedy trajectories instead of only step 0.

Architecture:
  1. Build (or load) a trajectory cache: run greedy episodes, save actions.
  2. Sample random steps from cache as dataset rows.
  3. TRL generates one action for the sampled observation.
  4. Reward fn replays cached actions up to step t, injects model action,
     then continues with greedy reference policy to episode end.
  5. Episode reward is returned — variance comes from model vs greedy.

Each prompt is therefore a one-step decision scored by a full-episode return
under a greedy continuation: one step of policy improvement over greedy, not
end-to-end multi-step RL. The share of zero-variance groups, which give no
gradient, is logged with every batch.

Usage (HF Jobs, L40S):
    python train_trl_grpo.py \\
        --model Qwen/Qwen3-4B \\
        --max-steps 500 \\
        --batch-size 8 \\
        --output-dir /data/outputs \\
        --push-to-hub \\
        --hub-model-id username/dispatchr-grpo

Usage (local, debug):
    python train_trl_grpo.py \\
        --model Qwen/Qwen3-4B \\
        --max-steps 50 \\
        --batch-size 4 \\
        --no-vllm \\
        --output-dir ./outputs/debug
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from datasets import Dataset
from huggingface_hub import create_repo
from transformers import AutoTokenizer
from trl import GRPOConfig, GRPOTrainer

# ── project imports ────────────────────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).parent))
from server.constants import CURRICULUM_PHASES, MAX_STEPS
from server.curriculum import CurriculumController
from server.grpo_env_wrapper import DispatchRGRPOEnv
from server.prompt_utils import SYSTEM_PROMPT, build_chat_prompt, format_observation
from server.greedy_policy import greedy_action
from server.training_tracker import ConsoleReporter, TrainingPlotter, TrainingTracker
from server.trajectory_cache import (
    ensure_cache_exists,
    get_cache_path,
    replay_steps,
    iter_trajectory_cache,
)

# ══════════════════════════════════════════════════════════════════════════════
# 1.  DATASET BUILDER
# ══════════════════════════════════════════════════════════════════════════════


def build_seed_dataset(
    n_seeds: int,
    difficulty: str,
    tokenizer=None,
    cache_dir: str = "./trajectory_cache",
    cache_workers: int = 8,
    steps_per_seed: int = 5,
    base_seed: int = 0,
) -> Dataset:
    """Build a dataset of random-step observations from greedy trajectories.

    1. Ensure trajectory cache exists (builds it in parallel if missing).
    2. Sample ``steps_per_seed`` steps from each, half of them real decisions.
    3. Replay each episode to the sampled step, capture observation.
    4. Format observation as chat prompt.

    Each row represents a single decision point in a specific episode:
      - "prompt": the observation at step ``step_idx``
      - "seed": episode seed (for reproducible replay)
      - "step_idx": which step this row corresponds to
      - "difficulty": curriculum phase

    Args:
        n_seeds:         Number of episode seeds in cache.
        difficulty:      Curriculum phase.
        tokenizer:       HF tokenizer for chat template formatting.
        cache_dir:       Where to store/load trajectory cache.
        cache_workers:   Parallel workers for cache building.
        steps_per_seed:  How many random steps to sample per episode.
        base_seed:       Seed offset.

    Returns:
        HuggingFace Dataset with columns: seed, difficulty, step_idx, prompt.
    """
    rng = np.random.default_rng(base_seed)
    cache_path = ensure_cache_exists(
        cache_dir=cache_dir,
        n_seeds=n_seeds,
        difficulty=difficulty,
        base_seed=base_seed,
        num_workers=cache_workers,
    )

    rows = []
    for episode in iter_trajectory_cache(cache_path):
        seed = episode["seed"]
        diff = episode["difficulty"]
        cached_steps = episode["steps"]
        n_steps = len(cached_steps)

        if n_steps <= 1:
            continue

        upper = n_steps - 1
        if upper < 1:
            continue

        # Most steps have nothing to decide. Take up to half the samples from steps
        # where greedy acted (a call was waiting and a unit was idle).
        steps = np.arange(1, upper + 1)
        acted = np.array([cached_steps[t]["action"]["action_type"] != "hold" for t in steps])
        k = min(steps_per_seed, len(steps))
        decisions = rng.permutation(steps[acted])[: (k + 1) // 2]
        rest = rng.permutation(np.setdiff1d(steps, decisions))[: k - len(decisions)]
        sampled_indices = {int(t) for t in (*decisions, *rest)}

        # Replay episode once, capturing observations at sampled steps
        env = DispatchRGRPOEnv(seed=seed, difficulty=diff)
        env.reset(seed=seed, difficulty=diff)

        for step_idx in range(n_steps):
            obs = env._obs
            if obs is None or obs.get("done"):
                break

            if step_idx in sampled_indices:
                obs_text = format_observation(obs)
                if tokenizer is not None:
                    prompt = build_chat_prompt(tokenizer, SYSTEM_PROMPT, obs_text)
                else:
                    prompt = obs_text
                rows.append(
                    {
                        "seed": seed,
                        "difficulty": diff,
                        "step_idx": int(step_idx),
                        "prompt": prompt,
                    }
                )

            # Advance env using cached action
            if step_idx < len(cached_steps):
                action = cached_steps[step_idx]["action"]
                env.step(json.dumps(action))

    return Dataset.from_list(rows)


# ══════════════════════════════════════════════════════════════════════════════
# 2.  REWARD FUNCTION
# ══════════════════════════════════════════════════════════════════════════════


def make_reward_fn(
    tokenizer,
    cache_dir: str,
    n_seeds: int,
    max_steps: int = MAX_STEPS,
    max_new_tokens: int = 512,
    trajectory_path: str | None = None,
):
    """Factory that returns the reward function GRPOTrainer expects.

    For each dataset row (which represents a random step in an episode):
      1. Reset env with the row's seed.
      2. Replay cached greedy actions for steps 0 .. step_idx-1.
      3. Apply the model's completion (TRL-generated) at step_idx.
      4. Continue steps step_idx+1 .. end with greedy reference policy.
      5. Return episode reward.

    The reward variance comes from: model action vs greedy action at step_idx,
    propagated through the rest of the episode.

    Args:
        tokenizer:        The model tokenizer.
        cache_dir:        Directory holding the trajectory caches.
        n_seeds:          Seeds per cache (part of the cache file name).
        max_steps:        Episode length (default MAX_STEPS = 80).
        max_new_tokens:   Token budget per action (default 512).
        trajectory_path:  Optional JSONL path to log full episode traces.
    """
    # One cache per difficulty, loaded the first time it is needed
    caches: dict[str, dict[int, list[dict]]] = {}

    def cached_episode(difficulty: str, seed: int) -> list[dict]:
        if difficulty not in caches:
            path = get_cache_path(cache_dir, difficulty, n_seeds)
            caches[difficulty] = {int(e["seed"]): e["steps"] for e in iter_trajectory_cache(path)}
        return caches[difficulty].get(seed, [])

    # Trajectory writer
    traj_file = None
    if trajectory_path:
        os.makedirs(os.path.dirname(trajectory_path) or ".", exist_ok=True)
        traj_file = open(trajectory_path, "a", encoding="utf-8")

    def reward_fn(
        prompts: list[str],
        completions: list[str],
        model=None,
        **kwargs,
    ) -> list[float]:
        seeds = kwargs.get("seed", [42] * len(prompts))
        difficulty = kwargs.get("difficulty", ["learning"] * len(prompts))
        step_indices = kwargs.get("step_idx", [0] * len(prompts))

        rewards = []

        for i, (prompt, completion) in enumerate(zip(prompts, completions)):
            seed = int(seeds[i]) if not isinstance(seeds[i], int) else seeds[i]
            diff = difficulty[i] if isinstance(difficulty, list) else difficulty
            step_idx = int(step_indices[i]) if isinstance(step_indices, list) else int(step_indices)

            cached_steps = cached_episode(diff, seed)

            env = DispatchRGRPOEnv(seed=seed, difficulty=diff)
            env.reset(seed=seed, difficulty=diff)

            # Episode header
            print(
                f"\n📋 Episode {i+1}/{len(prompts)} | seed={seed} | "
                f"diff={diff} | step_idx={step_idx}"
            )

            # ── Replay cached greedy actions up to step_idx ───────────
            replay_steps(env, cached_steps, up_to_step=step_idx)

            # If episode already ended during replay (cached episode was shorter),
            # skip injecting model action
            if env._obs and env._obs.get("done"):
                episode_reward = env.reward if env.reward is not None else 0.0
                rewards.append(float(episode_reward))
            reward_fn.difficulty = diff
            if env.metrics is not None:
                reward_fn.recent_metrics.append(env.metrics)
                print(f"  ⚠️ Episode ended early at step {step_idx}, skipping model action")
                continue

            # ── Inject model's action at step_idx ─────────────────────
            parsed = env._parse_action(completion)
            env.step(completion)
            print(f"  [Step {step_idx}] MODEL: {env._format_step_log(parsed, completion)}")

            # ── Hold penalty: punish holding when dispatch was possible ─
            hold_penalty = 0.0
            if parsed.get("action_type") == "hold":
                obs_after = env._obs or {}
                active = obs_after.get("active_calls", [])
                units = obs_after.get("unit_statuses", [])
                has_pending = any(c.get("assigned_unit") is None for c in active)
                has_idle = any(u.get("last_known_status") == "idle" for u in units)
                if has_pending and has_idle:
                    hold_penalty = -0.15

            # ── Continue to episode end with greedy reference ─────────
            for cont_step in range(step_idx + 1, max_steps):
                if env._obs and env._obs.get("done"):
                    break
                action = greedy_action(env._obs)
                env.step(json.dumps(action))
                # Only print first and last few continuation steps
                if cont_step <= step_idx + 3 or cont_step >= max_steps - 3:
                    print(f"  [Step {cont_step}] GREEDY: {env._format_step_log(action)}")
                elif cont_step == step_idx + 4:
                    print(f"  ... ({max_steps - step_idx - 8} greedy steps omitted) ...")

            episode_reward = (env.reward if env.reward is not None else 0.0) + hold_penalty
            rewards.append(float(episode_reward))

            print(
                f"  ✅ DONE | reward={episode_reward:.3f} | "
                f"parse_fails={env.parse_failures}"
            )

            # Write trajectory
            if traj_file:
                traj_file.write(
                    json.dumps(
                        {
                            "seed": seed,
                            "difficulty": diff,
                            "step_idx": step_idx,
                            "reward": episode_reward,
                            "model_action": completion,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                traj_file.flush()

        # TRL passes the completions of one prompt consecutively
        for (seed, step), group in itertools.groupby(
            zip(zip(seeds, step_indices), rewards), key=lambda pair: pair[0]
        ):
            reward_fn.recent.append([r for _, r in group])
        return rewards

    reward_fn.difficulty = None  # difficulty of the latest rollout
    reward_fn.recent_metrics = []  # env.get_ground_truth() of each rollout
    reward_fn.recent = []  # reward groups since the last log call
    return reward_fn


# ══════════════════════════════════════════════════════════════════════════════
# 3.  CURRICULUM
# ══════════════════════════════════════════════════════════════════════════════


class CurriculumDataset:
    """Feeds the trainer prompts from whichever phase the curriculum is in.

    GRPOTrainer builds its dataloader once, so replacing ``train_dataset`` during
    training has no effect. Here the trainer holds a dataset of row numbers, and
    a transform looks each one up in the current phase when a batch is fetched.
    """

    def __init__(self, controller: CurriculumController, build):
        self.controller = controller
        self._build = build  # difficulty -> Dataset
        self._phases: dict[str, Dataset] = {}
        first = self._current()
        self.dataset = Dataset.from_dict({"row": list(range(len(first)))})
        self.dataset.set_transform(self._lookup)

    def _current(self) -> Dataset:
        phase = self.controller.phase
        if phase not in self._phases:
            self._phases[phase] = self._build(phase)
        return self._phases[phase]

    def _lookup(self, batch: dict) -> dict:
        rows = self._current()
        return rows[[i % len(rows) for i in batch["row"]]]

    def record(self, mean_reward: float) -> bool:
        """Record one batch. Returns True if the difficulty changed."""
        before = self.controller.phase
        self.controller.record_reward(mean_reward)
        return self.controller.update_phase() != before


# ══════════════════════════════════════════════════════════════════════════════
# 4.  MAIN
# ══════════════════════════════════════════════════════════════════════════════


def main():
    parser = argparse.ArgumentParser(
        description="DispatchR GRPO training with TRL GRPOTrainer (A100-optimised)"
    )
    parser.add_argument(
        "--model",
        default="Qwen/Qwen3-4B",
        help=(
            "HF model ID. Use plain BF16 models with vLLM (e.g. Qwen/Qwen3-4B). "
            "BNB-quantized (bnb-4bit) models are NOT compatible with vLLM. "
            "On A100 80GB you have enough VRAM for 4B in BF16."
        ),
    )
    parser.add_argument(
        "--max-steps", "--episodes", dest="max_steps", type=int, default=500,
        help="Optimizer steps to train for. (--episodes is the old name.)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
        help="Episodes per gradient step (num_generations in TRL).",
    )
    parser.add_argument(
        "--grad-accum",
        type=int,
        default=2,
        help="Gradient accumulation steps. Effective batch = batch_size × grad_accum.",
    )
    parser.add_argument(
        "--difficulty", type=str, default="learning", choices=list(CURRICULUM_PHASES),
        help="Fixed difficulty. Ignored with --curriculum, which starts at warmup.",
    )
    parser.add_argument(
        "--curriculum",
        action="store_true",
        help="Raise the difficulty when mean batch reward stays above the threshold, lower it below 0.3.",
    )
    parser.add_argument(
        "--curriculum-threshold", type=float, default=0.65,
        help="Mean reward needed to move up. Greedy finishes each rollout, so rewards start high: "
             "compare with the greedy baseline in results/ before choosing a value.",
    )
    parser.add_argument(
        "--curriculum-window", type=int, default=10,
        help="Batches averaged for the decision. At least half a window is spent in each phase.",
    )
    parser.add_argument(
        "--n-seeds",
        type=int,
        default=1000,
        help="Number of episode seeds in the dataset manifest.",
    )
    parser.add_argument(
        "--output-dir", type=str, default="./outputs/trl_grpo"
    )
    parser.add_argument("--save-steps", type=int, default=50)
    parser.add_argument(
        "--max-completion-length",
        type=int,
        default=256,
        help="Max tokens per action.",
    )
    parser.add_argument("--learning-rate", type=float, default=5e-6)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--no-vllm",
        action="store_true",
        help="Disable vLLM (use HF generate instead). Slower but works anywhere.",
    )
    parser.add_argument(
        "--trajectory-file",
        type=str,
        default=None,
        help="JSONL file to log full episode traces.",
    )
    parser.add_argument("--push-to-hub", action="store_true")
    parser.add_argument("--hub-model-id", type=str, default=None)
    parser.add_argument("--hub-private", action="store_true")
    parser.add_argument(
        "--log-every",
        type=int,
        default=1,
        help="Print metrics every N training steps.",
    )
    parser.add_argument(
        "--save-every",
        type=int,
        default=25,
        help="Save model checkpoint every N training steps.",
    )
    parser.add_argument(
        "--cache-dir",
        type=str,
        default="/data/trajectory_cache",
        help="Directory to store/load trajectory cache. Use /data on HF Jobs for persistence.",
    )
    parser.add_argument(
        "--cache-workers",
        type=int,
        default=8,
        help="Parallel workers for building trajectory cache. Match vCPU count (8 on L40S).",
    )
    parser.add_argument(
        "--steps-per-seed",
        type=int,
        default=7,
        help="How many random steps to sample per episode into the dataset. 7 x 1000 seeds = 7000 rows.",
    )
    parser.add_argument(
        "--num-generations",
        type=int,
        default=8,
        help="GRPO group size (num completions per prompt). 8 is optimal for L40S 48GB with 512 tokens.",
    )
    # ── Experiment tracking ───────────────────────────────────────────
    parser.add_argument(
        "--wandb-project",
        type=str,
        default="dispatchr-grpo",
        help="Weights & Biases project name. Set to '' to disable wandb.",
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
        help="Custom wandb run name. Default: auto-generated from config.",
    )
    parser.add_argument(
        "--tensorboard",
        action="store_true",
        help="Enable TensorBoard logging (always saved to output_dir/runs).",
    )
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # ── Experiment tracking ───────────────────────────────────────────
    report_to = []
    if args.tensorboard:
        report_to.append("tensorboard")
    if args.wandb_project:
        try:
            import wandb
            run_name = args.wandb_run_name or (
                f"dispatchr-{args.difficulty}-"
                f"bs{args.batch_size}-ng{args.num_generations}-"
                f"lr{args.learning_rate}"
            )
            wandb.init(
                project=args.wandb_project,
                entity=args.wandb_entity,
                name=run_name,
                config=vars(args),
            )
            report_to.append("wandb")
            print(f"📊 W&B: https://wandb.ai/{args.wandb_entity or '~'}/{args.wandb_project}/runs/{wandb.run.id}")
        except ImportError:
            print("[WARN] wandb not installed. Install: pip install wandb")
        except Exception as e:
            print(f"[WARN] wandb init failed: {e}")

    # ── GPU check + dynamic vLLM memory split ────────────────────────
    vllm_mem_util = 0.4  # default for A100 80GB
    vram_gb = None
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"GPU: {gpu_name} ({vram_gb:.0f} GB)")
        if vram_gb < 70:
            # L40S (48GB) — vLLM needs ~6GB KV cache for 40K context window;
            # model weights ~8GB, so vLLM needs at least 14GB total.
            vllm_mem_util = 0.35
            print(f"  Detected mid-range GPU — vLLM memory util = {vllm_mem_util}")
        if vram_gb < 30 and not args.no_vllm:
            print(
                "WARN: <30GB VRAM detected. vLLM colocate may OOM. "
                "Consider --no-vllm or a larger GPU."
            )
    else:
        print("No CUDA GPU found — training on CPU (very slow).")

    # Warn if token budget is too aggressive for the GPU
    if vram_gb is not None and vram_gb < 70 and args.max_completion_length > 512:
        print(
            f"WARN: max_completion_length={args.max_completion_length} on {vram_gb:.0f}GB GPU "
            f"may OOM. Consider --max-completion-length 512 or --batch-size 4."
        )

    # ── Tokenizer ─────────────────────────────────────────────────────
    print(f"\nLoading tokenizer: {args.model}")
    tokenizer = AutoTokenizer.from_pretrained(
        args.model, trust_remote_code=True
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # ── Dataset ───────────────────────────────────────────────────────
    def build(difficulty: str) -> Dataset:
        t0 = time.time()
        rows = build_seed_dataset(
            n_seeds=args.n_seeds,
            difficulty=difficulty,
            tokenizer=tokenizer,
            cache_dir=args.cache_dir,
            cache_workers=args.cache_workers,
            steps_per_seed=args.steps_per_seed,
        )
        print(f"Dataset ready for {difficulty}: {len(rows)} rows in {time.time() - t0:.1f}s")
        return rows

    curriculum = None
    if args.curriculum:
        curriculum = CurriculumDataset(
            CurriculumController(
                escalate_threshold=args.curriculum_threshold,
                history_window=args.curriculum_window,
            ),
            build,
        )
        dataset = curriculum.dataset
    else:
        dataset = build(args.difficulty)
    print(f"Sample row keys: {list(dataset[0].keys())}")
    print(
        f"Sample prompt (first 200 chars):\n  "
        f"{dataset[0]['prompt'][:200]}...\n"
    )

    # ── Reward function ───────────────────────────────────────────────
    reward_fn = make_reward_fn(
        tokenizer=tokenizer,
        cache_dir=args.cache_dir,
        n_seeds=args.n_seeds,
        max_steps=MAX_STEPS,
        max_new_tokens=args.max_completion_length,
        trajectory_path=args.trajectory_file,
    )

    # ── Architecture note ─────────────────────────────────────────────
    # DispatchR has 80 steps with a NEW observation each step (calls appear,
    # units move, traffic changes). TRL's GRPOTrainer generates one completion
    # per dataset row and trains only on that completion's tokens.
    #
    # Our fix: each dataset row is a RANDOM STEP from a greedy trajectory.
    #   1. Build cache: run greedy episodes, save action sequences.
    #   2. Sample random steps: replay episode to step t, capture observation.
    #   3. TRL generates action for that observation (fast, batched via vLLM).
    #   4. reward_fn replays cached steps 0..t-1, injects model action at t,
    #      continues t+1..end with greedy reference. Returns episode reward.
    #
    # The model learns to map ANY observation to a good action, not just
    # the empty-city step-0 state. Reward variance comes from model vs greedy.

    # ── GRPOConfig ────────────────────────────────────────────────────
    requested_num_generations = args.num_generations
    effective_num_generations = max(4, requested_num_generations)
    if effective_num_generations != requested_num_generations:
        print(
            "WARN: GRPO signal quality is poor with too few generations. "
            f"Overriding --num-generations {requested_num_generations} -> {effective_num_generations}."
        )

    grpo_config = GRPOConfig(
        # ── model / output ─────────────────────────────────────────
        output_dir=args.output_dir,
        run_name=f"dispatchr-{'curriculum' if args.curriculum else args.difficulty}",
        # ── generation ─────────────────────────────────────────────
        max_completion_length=args.max_completion_length,
        num_generations=effective_num_generations,  # keep multiple completions per prompt for stable GRPO variance
        generation_batch_size=effective_num_generations,  # one GRPO group per vLLM pass by default
        use_vllm=not args.no_vllm,
        vllm_mode="colocate",  # vLLM shares GPU with trainer (no extra server)
        vllm_gpu_memory_utilization=vllm_mem_util,  # dynamic: 0.35 on 48GB, 0.40 on 80GB
        temperature=0.7,
        top_p=0.9,
        # ── training ───────────────────────────────────────────────
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size,  # honor CLI batch size (unique prompts per step)
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.learning_rate,
        bf16=torch.cuda.is_available(),
        use_cpu=not torch.cuda.is_available(),
        fp16=False,
        optim="adamw_torch",
        weight_decay=0.01,
        max_grad_norm=1.0,
        warmup_steps=max(1, args.max_steps // 20),
        lr_scheduler_type="cosine",
        gradient_checkpointing=True,  # required to fit colocated vLLM + training on 1 GPU
        gradient_checkpointing_kwargs={"use_reentrant": False},
        # ── logging / saving ───────────────────────────────────────
        logging_steps=1,
        save_steps=args.save_steps,
        save_total_limit=3,
        report_to=report_to if report_to else "none",
        # ── GRPO-specific ──────────────────────────────────────────
        epsilon=0.2,  # PPO clip range
        beta=0.01,  # KL penalty weight
        # ── misc ───────────────────────────────────────────────────
        seed=args.seed,
        dataloader_num_workers=0,  # env objects aren't picklable
        remove_unused_columns=False,  # keep seed + difficulty columns
        push_to_hub=args.push_to_hub,
        hub_model_id=args.hub_model_id,
        hub_private_repo=args.hub_private,
    )

    # ── LoRA config ───────────────────────────────────────────────────
    peft_config = None
    if args.lora_r > 0:
        try:
            from peft import LoraConfig, TaskType

            peft_config = LoraConfig(
                task_type=TaskType.CAUSAL_LM,
                r=args.lora_r,
                lora_alpha=args.lora_alpha,
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
                lora_dropout=0.05,
                bias="none",
            )
            print(f"LoRA: r={args.lora_r}, alpha={args.lora_alpha}")
        except ImportError:
            print("WARN: peft not installed — training full model weights.")

    # ── Trainer ───────────────────────────────────────────────────────
    print(f"\nInitialising GRPOTrainer...")
    print(f"  use_vllm:    {not args.no_vllm}")
    print(f"  num_generations: {effective_num_generations}")
    print(f"  batch_size:      {args.batch_size}")
    print(f"  grad_accum:  {args.grad_accum}")
    print(f"  max_steps:   {args.max_steps}")
    print()

    trainer = GRPOTrainer(
        model=args.model,
        reward_funcs=reward_fn,
        args=grpo_config,
        train_dataset=dataset,
        processing_class=tokenizer,
        peft_config=peft_config,
    )

    # ── Auto-create HF Hub repo if needed ─────────────────────────────
    if args.hub_model_id:
        try:
            create_repo(args.hub_model_id, repo_type="model", exist_ok=True)
            print(f"📦 HF Hub repo ready: https://huggingface.co/{args.hub_model_id}")
        except Exception as e:
            print(f"[WARN] Could not create HF repo: {e}")

    # ── Metrics logging ──────────────────
    _batch_counter = 0
    tracker = TrainingTracker(output_dir=args.output_dir)
    _last_log = time.time()

    # Monkey-patch the log method to intercept metrics
    _orig_log = trainer.log

    def _log_with_metrics(logs, *_pos_args, **kw):
        _orig_log(logs, *_pos_args, **kw)
        nonlocal _batch_counter, _last_log
        _batch_counter += 1

        # TRL adds its reward metrics inside trainer.log, so they are not in
        # `logs` here. Take the reward from the reward function itself.
        recent, reward_fn.recent[:] = reward_fn.recent[:], []
        env_metrics, reward_fn.recent_metrics[:] = reward_fn.recent_metrics[:], []
        if not recent:  # e.g. the final summary, with no new rollouts
            return
        mean_reward = float(np.mean([r for group in recent for r in group]))
        zero_variance = float(np.mean([np.ptp(group) < 1e-9 for group in recent]))
        loss = logs.get("loss")

        # The dataloader fetches one batch ahead, so ask the rollouts, not the controller
        phase = reward_fn.difficulty
        now = time.time()
        record = tracker.log_batch(
            batch_idx=_batch_counter - 1,
            rewards=[r for group in recent for r in group],
            loss=loss,
            epsilon=0.0,
            difficulty=phase,
            batch_time=now - _last_log,
            env_metrics_list=env_metrics,
        )
        _last_log = now

        # Print metrics
        if _batch_counter % args.log_every == 0:
            ConsoleReporter.print_batch_report(record, tracker.get_summary(), args.max_steps)
            print(f"  Signal    zero-variance groups={zero_variance:.0%}")

        # Save metrics to JSONL
        metric_row = {
            "batch": _batch_counter,
            "difficulty": phase,
            "reward": mean_reward,
            "zero_variance_groups": zero_variance,
            "loss": float(loss) if loss is not None else None,
        }

        metrics_path = os.path.join(args.output_dir, "metrics.jsonl")
        with open(metrics_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(metric_row) + "\n")

        if curriculum and phase == curriculum.controller.phase and curriculum.record(mean_reward):
            print(f"\n🎓 CURRICULUM: {phase} -> {curriculum.controller.phase}")

        # Periodic model checkpoint save + HF Hub push
        if _batch_counter % args.save_every == 0:
            ckpt_path = os.path.join(
                args.output_dir, f"checkpoint-{_batch_counter}"
            )
            trainer.save_model(ckpt_path)
            tokenizer.save_pretrained(ckpt_path)
            print(f"💾 Saved checkpoint to {ckpt_path}")

            if args.hub_model_id:
                try:
                    trainer.push_to_hub(
                        commit_message=f"Checkpoint {_batch_counter}"
                    )
                    print(f"🚀 Pushed checkpoint-{_batch_counter} to HF Hub")
                except Exception as e:
                    print(f"[WARN] HF push failed: {e}")

    trainer.log = _log_with_metrics

    # ── Train ─────────────────────────────────────────────────────────
    print("=" * 60)
    print("DispatchR TRL GRPO Trainer")
    print("  Features: random-step-dataset | trajectory-cache | greedy-reference")
    print("=" * 60)
    trainer.train()

    plotter = TrainingPlotter(tracker)
    for path in (plotter.generate(), plotter.generate_simple_plot()):
        if path:
            print(f"Saved plot to {path}")

    # ── Final save ────────────────────────────────────────────────────
    final_path = os.path.join(args.output_dir, "final")
    trainer.save_model(final_path)
    tokenizer.save_pretrained(final_path)
    print(f"\nSaved final model to {final_path}")

    if args.hub_model_id:
        try:
            trainer.push_to_hub(
                commit_message="Final checkpoint — training complete"
            )
            print(
                f"🚀 Pushed final model to https://huggingface.co/{args.hub_model_id}"
            )
        except Exception as e:
            print(f"[WARN] Final HF push failed: {e}")


if __name__ == "__main__":
    main()
