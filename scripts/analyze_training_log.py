"""Recompute what the published GRPO run learned, from its public log.

    python scripts/analyze_training_log.py

Downloads trajectory.jsonl for the published adapter (pinned revision), replays
every logged action in the environment version the run was trained on, and checks
that each replayed reward equals the logged one. Writes
results/training_log_analysis.json.

The run predates the simulator fixes on this branch, so these numbers describe
the old environment only.
"""

import io
import json
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
REPO = "ggtejas/dispatchr-grpo"
REVISION = "1599196d6dee1fb76b865424e092ee5b1ff8f507"
ENV_COMMIT = "3a5be73"  # last commit before the simulator fixes
PARTS = 10


def _download(name: str):
    url = f"https://huggingface.co/{REPO}/resolve/{REVISION}/{name}"
    print(f"Downloading {url}")
    with urllib.request.urlopen(url) as response:
        return [json.loads(line) for line in response.read().decode().splitlines()]


def _init(env_root: str) -> None:
    sys.path.insert(0, env_root)


def _classify(action, obs) -> str:
    """Name the action, splitting dispatches by whether they could help anyone."""
    kind = action.get("action_type")
    if kind != "dispatch":
        return str(kind)
    call = next((c for c in obs["active_calls"] if c["call_id"] == action.get("call_id")), None)
    unit = next((u for u in obs["unit_statuses"] if u["unit_id"] == action.get("unit_id")), None)
    if call is None or unit is None or unit["last_known_status"] != "idle":
        return "dispatch_invalid"
    return "dispatch_waiting_call" if call["assigned_unit"] is None else "dispatch_already_assigned_call"


def _replay(row):
    """Greedy up to the logged step, then one action, then greedy to the end."""
    from server.greedy_policy import greedy_action
    from server.grpo_env_wrapper import DispatchRGRPOEnv

    def rollout(choose):
        env = DispatchRGRPOEnv(seed=row["seed"], difficulty=row["difficulty"])
        env.reset(seed=row["seed"], difficulty=row["difficulty"])
        for _ in range(row["step_idx"]):
            env.step(greedy_action(env._obs))
        before = env._obs
        action = choose(env, before)
        env.step(action)
        after, penalty = env._obs, 0.0
        waiting = any(c["assigned_unit"] is None for c in after["active_calls"])
        idle = any(u["last_known_status"] == "idle" for u in after["unit_statuses"])
        if action.get("action_type") == "hold" and waiting and idle:
            penalty = -0.15  # the training script's own hold penalty
        while not env._obs["done"]:
            env.step(greedy_action(env._obs))
        return env.reward + penalty, action, before

    reward, action, before = rollout(lambda env, obs: env._parse_action(row["model_action"]))
    greedy_reward, _, _ = rollout(lambda env, obs: greedy_action(obs))
    can_act = any(c["assigned_unit"] is None for c in before["active_calls"]) and any(
        u["last_known_status"] == "idle" for u in before["unit_statuses"]
    )
    priority = {"cardiac": 3, "trauma": 2, "fire": 1}
    waiting_priorities = {
        priority.get(c["reported_type"], 0) for c in before["active_calls"] if c["assigned_unit"] is None
    }
    return reward, greedy_reward, _classify(action, before), can_act, len(waiting_priorities) > 1


def main() -> None:
    rows = _download("trajectory.jsonl")
    losses = np.array([row["loss"] for row in _download("metrics.jsonl")])

    with tempfile.TemporaryDirectory() as tmp:
        archive = subprocess.run(
            ["git", "archive", ENV_COMMIT, "server"], cwd=ROOT, capture_output=True, check=True
        ).stdout
        tarfile.open(fileobj=io.BytesIO(archive)).extractall(tmp)
        print(f"Replaying {len(rows)} actions")
        with ProcessPoolExecutor(initializer=_init, initargs=(tmp,)) as pool:
            replayed = list(pool.map(_replay, rows, chunksize=100))

    logged = np.array([r["reward"] for r in rows])
    reward = np.array([r[0] for r in replayed])
    greedy = np.array([r[1] for r in replayed])
    kind = np.array([r[2] for r in replayed])
    can_act = np.array([r[3] for r in replayed])

    groups = []
    for i, r in enumerate(rows):
        key = (r["seed"], r["step_idx"])
        if groups and groups[-1][0] == key:
            groups[-1][1].append(logged[i])
        else:
            groups.append((key, [logged[i]]))

    mixed = np.array([r[4] for r in replayed])
    parts = []
    loss_parts = np.array_split(losses, PARTS)
    for part, ix in enumerate(np.array_split(np.arange(len(rows)), PARTS)):
        loss = loss_parts[part]
        gain = logged[ix] - greedy[ix]
        parts.append({
            "actions": len(ix),
            "invalid_dispatch_rate": round(float((kind[ix] == "dispatch_invalid").mean()), 4),
            "already_assigned_dispatch_rate": round(float((kind[ix] == "dispatch_already_assigned_call").mean()), 4),
            "mean_reward": round(float(logged[ix].mean()), 4),
            "mean_reward_sem": round(float(logged[ix].std(ddof=1) / np.sqrt(len(ix))), 4),
            "hold_rate_when_it_could_dispatch": round(float((kind[ix][can_act[ix]] == "hold").mean()), 4),
            "stage_rate": round(float((kind[ix] == "stage").mean()), 4),
            "verify_rate": round(float((kind[ix] == "verify").mean()), 4),
            "mean_loss": round(float(loss.mean()), 4),
            "mean_loss_sem": round(float(loss.std(ddof=1) / np.sqrt(len(loss))), 4),
            "gain_over_greedy_action": round(float(gain.mean()), 4),
        })

    report = {
        "source": {"repo": REPO, "revision": REVISION, "environment_commit": ENV_COMMIT},
        "actions": len(rows),
        "replayed_reward_matches_log": round(float(np.mean(np.abs(reward - logged) < 1e-6)), 4),
        "difficulties": dict(Counter(r["difficulty"] for r in rows)),
        "reward_groups": len(groups),
        "zero_variance_group_rate": round(float(np.mean([np.ptp(g) < 1e-9 for _, g in groups])), 4),
        "decision_state_rate": round(float(can_act.mean()), 4),
        "states_with_waiting_calls_of_different_priority": int(mixed.sum()),
        "run_split_into_tenths": parts,
    }
    output = ROOT / "results" / "training_log_analysis.json"
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    print(f"\nSaved {output}")


if __name__ == "__main__":
    main()
