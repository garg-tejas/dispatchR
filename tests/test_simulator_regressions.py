"""One test per simulator bug found in the post-hackathon audit."""

import os
import subprocess
import sys

import numpy as np
import pytest

from server.dispatcher_environment import DispatcherEnvironment
from server.greedy_policy import greedy_action
from server.prompt_utils import format_observation
from tests.helpers import HOLD, add_call, dispatch, hold, play, quiet_env


def test_unit_reaches_call_at_its_own_node():
    env = quiet_env()
    call = add_call(env, location=0)  # unit 0 starts at node 0
    env.step(dispatch(0, call))
    assert env.units[0].status == "on_scene"
    hold(env, 10)
    assert call["resolved"] and not call["fatality"]


def test_staging_at_own_node_does_not_freeze_the_unit():
    env = quiet_env()
    env.step({"action_type": "stage", "unit_id": 0, "location_node": 0})
    assert env.units[0].is_available()


@pytest.mark.parametrize("unit_id,node", [(0, 1), (0, 19), (1, 10), (2, 14)])
def test_arrival_takes_the_road_travel_time(unit_id, node):
    env = quiet_env()
    call = add_call(env, location=node)
    minutes = env.city_graph.travel_time(env.units[unit_id].location, node)
    env.step(dispatch(unit_id, call))
    hold(env, 30)
    assert call["time_arrived"] - call["time_received"] == minutes


def test_collapsed_bridge_is_slow_to_cross():
    env = quiet_env()
    env.city_graph.update_edge_weight(5, 10, 21.0)
    unit = env.units[1]
    unit.dispatch(1, 10, [5, 10])
    hold(env, 20)
    assert unit.status == "en_route"
    hold(env, 1)
    assert unit.status == "on_scene"


def test_time_on_scene_does_not_kill_the_patient():
    env = quiet_env()
    call = add_call(env, location=1, deadline=2.5)  # 2 minutes from unit 0, then 3 on scene
    env.step(dispatch(0, call))
    hold(env, 10)
    assert call["resolved"] and not call["fatality"]
    assert call["time_elapsed"] == 2


def test_ground_truth_reports_real_response_time():
    env = quiet_env()
    env.step(dispatch(0, add_call(env, location=1)))
    hold(env, 10)
    truth = env.get_ground_truth()
    assert truth["avg_response_time"] == 2
    assert truth["calls"][0]["assigned_unit"] == 0


def test_bridge_collapse_does_not_leak_into_next_episode():
    env = quiet_env()
    before = env.city_graph.travel_time(5, 10)
    env.event_scheduler.apply_event(
        "bridge_collapse", env.units, env.traffic_model, env.hospital_model, env.call_generator, env.city_graph
    )
    assert env.city_graph.travel_time(5, 10) > before
    env.reset("warmup")
    assert env.city_graph.travel_time(5, 10) == before


@pytest.mark.parametrize("difficulty", ["warmup", "expert"])
def test_same_seed_gives_same_calls_whatever_the_agent_does(difficulty):
    def verify_first(obs):
        fresh = [c for c in obs["active_calls"] if c["verification"] is None]
        return {"action_type": "verify", "call_id": fresh[0]["call_id"]} if fresh else HOLD

    def calls(policy, seed):
        env, _ = play(policy, seed, difficulty)
        keys = ("call_id", "time_received", "location", "call_type", "effective_deadline", "caller_tone")
        return sorted(tuple(c[k] for k in keys) for c in env.get_ground_truth()["calls"])

    for seed in range(5):
        assert calls(lambda obs: HOLD, seed) == calls(greedy_action, seed) == calls(verify_first, seed)


def test_seed_is_stable_across_python_processes():
    code = (
        "from server.dispatcher_environment import DispatcherEnvironment as D;"
        "e = D(seed=5); e.reset('expert');"
        "print([e.step({'action_type': 'hold'})['active_calls'] for _ in range(40)][-1])"
    )
    runs = {
        subprocess.run(
            [sys.executable, "-c", code], env={**os.environ, "PYTHONHASHSEED": h, "PYTHONPATH": "."},
            capture_output=True, text=True, check=True,
        ).stdout
        for h in ("1", "2", "3")
    }
    assert len(runs) == 1


def test_breakdown_returns_the_call_to_the_queue():
    env = quiet_env()
    call = add_call(env, location=19)
    env.step(dispatch(0, call))
    env.event_scheduler.apply_event(
        "unit_breakdown", [env.units[0]], env.traffic_model, env.hospital_model, env.call_generator, env.city_graph
    )
    assert call["assigned_unit"] is None
    assert greedy_action(env.step(HOLD))["action_type"] == "dispatch"


def test_reroute_returns_the_old_call_to_the_queue():
    env = quiet_env()
    first, second = add_call(env, location=19), add_call(env, location=1)
    env.step(dispatch(0, first))
    env.step({"action_type": "reroute", "unit_id": 0, "call_id": second["call_id"]})
    assert first["assigned_unit"] is None
    assert second["assigned_unit"] == 0


def test_two_mutual_aid_requests_get_distinct_units():
    env = quiet_env()
    env.step({"action_type": "request_mutual_aid"})
    env.step({"action_type": "request_mutual_aid"})
    hold(env, 10)
    ids = [u.unit_id for u in env.units]
    assert len(ids) == len(set(ids)) == 8


# ── Partial observability ────────────────────────────────────────────────────


def test_radio_delay_is_on_by_default_and_lasts_two_to_three_steps():
    ages = []
    for seed in range(20):
        env = DispatcherEnvironment(seed=seed)
        obs = env.reset("learning")
        while not obs["done"]:
            obs = env.step(HOLD)
            ages += [obs["step_number"] - u["last_update_step"] for u in obs["unit_statuses"]]
    assert max(ages) >= 2
    assert 0.1 < np.mean(np.array(ages) > 0) < 0.4


def test_silent_unit_does_not_leak_through_events():
    env = quiet_env()
    env.radio_buffer.delay_prob = 1.0
    obs = env.step(dispatch(0, add_call(env, location=0)))
    assert env.units[0].status == "on_scene"
    assert not any("arrived" in e for e in obs["recent_events"])
    assert obs["unit_statuses"][0]["last_known_status"] == "idle"


def test_caller_tone_carries_information_about_severity():
    severity = {"calm": [], "agitated": [], "screaming": []}
    for seed in range(200):
        env = DispatcherEnvironment(seed=seed)
        env.reset("expert")
        for step in range(12):
            call = env.call_generator.generate_call(step, [0])
            if not call["is_false_alarm"] and not call["is_ghost"]:
                severity[call["caller_tone"]].append(call["severity_modifier"])
    # Lower modifier = tighter deadline
    assert np.mean(severity["screaming"]) < np.mean(severity["calm"]) - 0.05


def test_verify_separates_real_calls_from_false_alarms_and_ghosts():
    def high_rate(**flags):
        env = quiet_env()
        calls = [add_call(env, location=0, **flags) for _ in range(500)]
        return np.mean([env.call_generator.verify_call(c["call_id"]) == "high" for c in calls])

    assert high_rate() > high_rate(is_false_alarm=True) + 0.2
    assert high_rate() > high_rate(is_ghost=True) + 0.2


def test_prompt_shows_verify_result_events_and_unit_zero():
    env = quiet_env()
    call = add_call(env, location=19)
    obs = env.step({"action_type": "verify", "call_id": call["call_id"]})
    text = format_observation(obs)
    assert "Verified Call" in text and "[verified:" in text
    text = format_observation(env.step(dispatch(0, call)))
    assert "(Unit 0)" in text
    # The result is still visible on later steps
    assert "[verified:" in text


def test_unknown_difficulty_is_rejected():
    with pytest.raises(ValueError):
        DispatcherEnvironment(seed=0).reset("nightmare")


def test_bridge_collapse_reroutes_units_already_on_the_way():
    env = quiet_env()
    unit = env.units[1]
    unit.location = 4
    call = add_call(env, location=10)
    env.step(dispatch(1, call))
    assert unit.path_remaining == [5, 10]  # already driving 4 -> 5, then over the bridge
    env.event_scheduler.apply_event(
        "bridge_collapse", env.units, env.traffic_model, env.hospital_model, env.call_generator, env.city_graph
    )
    assert unit.path_remaining[0] == 5  # finishes the road it is on
    assert unit.path_remaining == [5] + env.city_graph.path(5, 10)[1:]
    assert unit.path_remaining != [5, 10]
    hold(env, 40)
    assert call["resolved"]


def test_response_score_is_reported_after_the_episode():
    env, _ = play(greedy_action, 3, "learning")
    truth = env.get_ground_truth()
    assert truth["response_score"] == env.last_result["response_score"]


# ── Bugs found in the code audit ─────────────────────────────────────────────


@pytest.mark.parametrize("bad", [[0], {"id": 0}, "0", 99, None])
@pytest.mark.parametrize("kind", ["divert", "dispatch", "reroute", "stage", "verify", "log"])
def test_any_json_value_in_an_action_is_invalid_not_a_crash(kind, bad):
    env = quiet_env()
    env.step({"action_type": kind, "unit_id": bad, "call_id": bad, "location_node": bad, "hospital_id": bad, "note": [1]})
    assert env._invalid_action_count == 1


def test_unit_silent_from_the_first_step_is_shown_as_stale():
    env = DispatcherEnvironment(seed=0)
    env.reset("warmup")
    env.radio_buffer.delay_prob = 1.0
    obs = env.step(HOLD)
    assert [u["last_update_step"] for u in obs["unit_statuses"]] == [0] * 6


def test_seed_does_not_depend_on_earlier_episodes():
    def calls(env):
        env.reseed(7)
        obs = env.reset("expert")
        while not obs["done"]:
            obs = env.step(HOLD)
        return env.get_ground_truth()["calls"]

    env = DispatcherEnvironment(seed=0)
    fresh = calls(env)  # every patient dies, so the designer learns a bias
    assert env.adversarial_designer.get_bias()
    assert calls(env) == fresh


def test_dispatch_log_appears_in_the_prompt_only_once_used():
    env = quiet_env()
    assert "Dispatch Log" not in format_observation(env.step(HOLD))
    text = format_observation(env.step({"action_type": "log", "note": "Unit 3 DOWN"}))
    assert "## Dispatch Log\n- 1. Unit 3 DOWN\n" in text
