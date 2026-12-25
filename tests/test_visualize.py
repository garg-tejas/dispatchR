"""Rendering an episode, without writing a video file."""

import json

import pytest

pytest.importorskip("matplotlib")

import visualize_env as viz
from server.greedy_policy import greedy_action
from tests.helpers import HOLD, add_call, dispatch, quiet_env


def _renderer(units_per_step):
    return viz.EpisodeRenderer([{"units": units} for units in units_per_step], "unused.gif", frames_per_step=2)


def _snapshot(env):
    return [
        {"unit_id": u.unit_id, "location": u.location, "status": u.status, "path_remaining": list(u.path_remaining)}
        for u in env.units
    ]


def test_unit_crosses_a_road_smoothly_over_several_minutes():
    env = quiet_env()
    env.step(dispatch(0, add_call(env, location=1)))  # a 2-minute road from node 0
    log = [_snapshot(env)]
    for _ in range(3):
        env.step(HOLD)
        log.append(_snapshot(env))
    positions = _renderer(log).unit_positions
    xs = [x for step in range(4) for x, _ in positions[0, step]]
    start, end = viz.NODE_POSITIONS[0][0], viz.NODE_POSITIONS[1][0]
    assert xs[0] == start and xs[-1] == end
    assert all(0 <= b - a <= (end - start) / 2 for a, b in zip(xs, xs[1:]))


def test_mutual_aid_unit_can_appear_mid_episode():
    env = quiet_env()
    env.step({"action_type": "request_mutual_aid"})
    log = [_snapshot(env)]
    for _ in range(8):
        env.step(HOLD)
        log.append(_snapshot(env))
    positions = _renderer(log).unit_positions
    assert (6, 0) not in positions and (6, 8) in positions


def test_a_trajectory_file_can_be_rendered(tmp_path):
    env = quiet_env()
    add_call(env, location=19)
    obs = env.step(HOLD)
    path = tmp_path / "t.jsonl"
    with path.open("w") as f:
        for step in range(12):
            f.write(json.dumps({"episode": 1, "step": step, "reward": 0.5, "obs": obs}) + "\n")
            obs = env.step(greedy_action(obs))
    assert viz.list_jsonl_episodes(str(path)) == [1]
    renderer = viz.EpisodeRenderer(viz.jsonl_to_episode(str(path), 1), "unused.gif", frames_per_step=2)
    renderer._draw_frame(9)
