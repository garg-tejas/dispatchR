"""Why did random dispatch beat greedy before the fixes?

    python scripts/ablate_arrival_bug.py

Runs both policies on the pre-fix environment, then again with one change: a unit
sent to a call at its own location arrives. Writes results/arrival_bug_ablation.json.
"""

import io
import json
import subprocess
import sys
import tarfile
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from eval import _job, summarise  # noqa: E402

ENV_COMMIT = "3a5be73"
SEEDS = range(100_000, 100_300)


def _init(env_root: str, patched: bool) -> None:
    sys.path.insert(0, env_root)
    if not patched:
        return
    from server.unit_model import Unit

    original = Unit.tick

    def tick(self, *args, **kwargs):
        if (
            self.status == "en_route"
            and self.current_call is not None
            and not self.path_remaining
            and self.location == self.target_node
        ):
            self.status = "on_scene"
            self.time_on_scene = 0
            return []
        return original(self, *args, **kwargs)

    Unit.tick = tick


def main() -> None:
    results = {}
    with tempfile.TemporaryDirectory() as tmp:
        archive = subprocess.run(
            ["git", "archive", ENV_COMMIT, "server"], cwd=ROOT, capture_output=True, check=True
        ).stdout
        tarfile.open(fileobj=io.BytesIO(archive)).extractall(tmp)
        for label, patched in (("original", False), ("arrival_fixed", True)):
            with ProcessPoolExecutor(initializer=_init, initargs=(tmp, patched)) as pool:
                results[label] = {}
                for policy in ("random", "greedy"):
                    rows = list(pool.map(_job, [(policy, "learning", s) for s in SEEDS], chunksize=20))
                    summary = summarise(rows)
                    results[label][policy] = {k: summary[k] for k in ("reward", "fatalities")}
                    print(label, policy, results[label][policy])

    output = ROOT / "results" / "arrival_bug_ablation.json"
    config = {"environment": ENV_COMMIT, "difficulty": "learning", "seeds": len(SEEDS), "first_seed": SEEDS[0]}
    output.write_text(json.dumps({"config": config, "results": results}, indent=2) + "\n")
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
