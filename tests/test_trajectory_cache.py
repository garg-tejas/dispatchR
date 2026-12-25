"""The greedy trajectory cache used to build training prompts."""

import pytest

from server import trajectory_cache as tc


def test_interrupted_build_is_not_reused(tmp_path, monkeypatch):
    real = tc._run_single_episode

    def dies_on_second_episode(task):
        if task[0] == 1:
            raise KeyboardInterrupt
        return real(task)

    monkeypatch.setattr(tc, "_run_single_episode", dies_on_second_episode)
    with pytest.raises(KeyboardInterrupt):
        tc.ensure_cache_exists(str(tmp_path), 3, "warmup", num_workers=1)
    monkeypatch.undo()

    path = tc.ensure_cache_exists(str(tmp_path), 3, "warmup", num_workers=1)
    assert [e["seed"] for e in tc.iter_trajectory_cache(path)] == [0, 1, 2]
