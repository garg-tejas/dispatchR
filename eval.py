"""Benchmark scripted policies on the dispatch environment.

    python eval.py                       # 300 seeds x 4 difficulties, all policies
    python eval.py --commit 3a5be73      # same policies on the code at an older commit

Every policy plays the same seeds. Results are means with 95% confidence
intervals (normal approximation) and are written to ``results/``.
"""

import argparse
import io
import json
import subprocess
import sys
import tarfile
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Callable, Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parent
DIFFICULTIES = ["warmup", "learning", "advanced", "expert"]
Obs = Dict[str, Any]
Action = Dict[str, Any]


def _waiting(obs: Obs) -> List[Dict[str, Any]]:
    return [c for c in obs["active_calls"] if c["assigned_unit"] is None]


def hold(obs: Obs, rng) -> Action:
    return {"action_type": "hold"}


def random_dispatch(obs: Obs, rng) -> Action:
    """Send a random idle unit to a random waiting call."""
    idle = [u for u in obs["unit_statuses"] if u["last_known_status"] == "idle"]
    calls = _waiting(obs)
    if not idle or not calls:
        return {"action_type": "hold"}
    return {
        "action_type": "dispatch",
        "unit_id": idle[rng.integers(len(idle))]["unit_id"],
        "call_id": calls[rng.integers(len(calls))]["call_id"],
    }


def greedy(obs: Obs, rng) -> Action:
    """Closest idle unit to the highest-priority waiting call."""
    from server.greedy_policy import greedy_action

    return greedy_action(obs)


# ── Reward exploits: none of these help a patient ────────────────────────────


def verify_spam(obs: Obs, rng) -> Action:
    """Verify the oldest call forever and never send anyone."""
    calls = obs["active_calls"]
    return {"action_type": "verify", "call_id": calls[0]["call_id"]} if calls else hold(obs, rng)


def unknown_action(obs: Obs, rng) -> Action:
    """Emit an action the environment does not know."""
    return {"action_type": "noop"}


def greedy_plus_verify_spam(obs: Obs, rng) -> Action:
    """Greedy, but pad idle time by re-verifying a call that is being handled."""
    action = greedy(obs, rng)
    return verify_spam(obs, rng) if action["action_type"] == "hold" else action


POLICIES: Dict[str, Callable[[Obs, Any], Action]] = {
    "hold": hold,
    "random": random_dispatch,
    "greedy": greedy,
    "verify_spam": verify_spam,
    "unknown_action": unknown_action,
    "greedy_plus_verify_spam": greedy_plus_verify_spam,
}


def run_episode(policy: str, difficulty: str, seed: int) -> Dict[str, float]:
    from server.dispatcher_environment import DispatcherEnvironment

    env = DispatcherEnvironment(seed=seed)
    rng = np.random.default_rng(seed)
    obs = env.reset(difficulty=difficulty)
    while not obs["done"]:
        obs = env.step(POLICIES[policy](obs, rng))
    truth = env.get_ground_truth()
    real = [c for c in truth["calls"] if not c["is_ghost"] and not c["is_false_alarm"]]
    return {
        "reward": obs["reward"],
        "fatalities": sum(c["fatality"] for c in real),
        "real_calls": len(real),
        "response_minutes": truth["avg_response_time"],
        "coverage": truth.get("coverage_score", float("nan")),
        "invalid_rate": truth["invalid_action_rate"],
    }


def _job(args) -> Dict[str, float]:
    return run_episode(*args)


def _use_env(root: str) -> None:
    sys.path.insert(0, root)


def summarise(rows: List[Dict[str, float]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key in rows[0]:
        x = np.array([r[key] for r in rows], dtype=float)
        half = 1.96 * x.std(ddof=1) / np.sqrt(len(x))
        out[key] = {"mean": round(float(x.mean()), 4), "ci95": round(float(half), 4)}
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", type=int, default=300)
    parser.add_argument("--first-seed", type=int, default=100_000, help="Training uses seeds from 0 up; keep these apart.")
    parser.add_argument("--commit", help="Evaluate the server/ package from this git commit instead of the working tree.")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    with tempfile.TemporaryDirectory() as tmp:
        env_root = str(ROOT)
        if args.commit:
            archive = subprocess.run(
                ["git", "archive", args.commit, "server"], cwd=ROOT, capture_output=True, check=True
            ).stdout
            tarfile.open(fileobj=io.BytesIO(archive)).extractall(tmp)
            env_root = tmp

        seeds = range(args.first_seed, args.first_seed + args.seeds)
        results: Dict[str, Any] = {}
        with ProcessPoolExecutor(initializer=_use_env, initargs=(env_root,)) as pool:
            for difficulty in DIFFICULTIES:
                print(f"\n{difficulty}\n{'policy':26}{'reward':>16}{'deaths/episode':>18}{'real calls':>12}{'minutes':>9}")
                results[difficulty] = {}
                for name in POLICIES:
                    rows = list(pool.map(_job, [(name, difficulty, s) for s in seeds], chunksize=20))
                    s = results[difficulty][name] = summarise(rows)
                    print(
                        f"{name:26}{s['reward']['mean']:9.3f} ± {s['reward']['ci95']:.3f}"
                        f"{s['fatalities']['mean']:11.2f} ± {s['fatalities']['ci95']:.2f}"
                        f"{s['real_calls']['mean']:12.2f}{s['response_minutes']['mean']:9.2f}"
                    )

    output = args.output or ROOT / "results" / (f"baselines_{args.commit}.json" if args.commit else "baselines.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    config = {"environment": args.commit or "working tree", "seeds": args.seeds, "first_seed": args.first_seed}
    output.write_text(json.dumps({"config": config, "results": results}, indent=2) + "\n")
    print(f"\nSaved {output}")


if __name__ == "__main__":
    main()
