"""The training reward function, its progress report, and the HF Jobs launcher. No GPU, no model."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_reward_fn_reports_the_models_action_not_the_greedy_rollout(tmp_path):
    pytest.importorskip("trl")
    from server.trajectory_cache import ensure_cache_exists
    from train_trl_grpo import make_reward_fn

    ensure_cache_exists(str(tmp_path), 1, "learning", num_workers=1)
    reward_fn = make_reward_fn(str(tmp_path), n_seeds=1)
    rewards = reward_fn(["hold()", "no idea"], seed=[0, 0], difficulty=["learning"] * 2, step_idx=[5, 5])

    hold, garbage = reward_fn.recent_metrics
    assert (hold["hold_rate"], hold["invalid_action_rate"]) == (1.0, 0.0)
    assert (garbage["hold_rate"], garbage["invalid_action_rate"]) == (0.0, 1.0)
    assert hold["avg_response_time"] > 0  # measured at the end of the shift
    assert reward_fn.recent == [rewards]


def test_metrics_json_can_be_plotted(tmp_path):
    pytest.importorskip("matplotlib")
    from server.training_tracker import TrainingTracker

    tracker = TrainingTracker(str(tmp_path))
    metrics = {"valid_action_rate": 1.0, "invalid_action_rate": 0.0, "hold_rate": 0.0, "dispatch_rate": 1.0,
               "avg_response_time": 3.0, "fatality_count": 1, "calls_missed": 0}
    for batch, (loss, difficulty) in enumerate([(-0.1, "warmup"), (0.1, "learning")]):
        tracker.log_batch(batch, [0.2, 0.4], loss, 0.0, difficulty, 1.0, [metrics] * 2)
    tracker.save_json(config={"model": "org/name"})

    path = str(tmp_path / "metrics.json")
    for extra in ([], ["--quick"], ["--compare", path]):
        subprocess.run([sys.executable, "scripts/plot_training.py", "--metrics", path, *extra], cwd=ROOT, check=True)
    assert {p.name for p in tmp_path.glob("*.png")} == {
        "training_progress.png", "training_curves.png", "comparison.png"
    }


@pytest.mark.parametrize("extra,expected", [
    ([], ["--with trl[vllm]>=1.0", "--model Qwen/Qwen3-4B "]),
    (["--use-unsloth"], ["--with unsloth", "--use-unsloth --load-in-4bit"]),
])
def test_launcher_sends_keys_as_secrets(extra, expected):
    env = {**os.environ, "HF_TOKEN": "hf_dummy_value", "WANDB_API_KEY": "wandb_dummy_value"}
    out = subprocess.run(
        [sys.executable, "scripts/launch_hf_job.py", "--dry-run", "--hub-model-id", "you/model", *extra],
        cwd=ROOT, env=env, check=True, capture_output=True, text=True,
    ).stdout.replace(" \\\n ", "")
    assert "dummy_value" not in out
    assert "--secrets HF_TOKEN --secrets WANDB_API_KEY" in out
    for text in expected:
        assert text in out
