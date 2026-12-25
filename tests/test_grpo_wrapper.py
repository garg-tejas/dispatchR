"""Parsing of raw model output into actions."""

import pytest

from server.grpo_env_wrapper import DispatchRGRPOEnv


@pytest.mark.parametrize("text,expected", [
    ('{"action_type":"hold"}', {"action_type": "hold"}),
    ('Unit 2 is closest.\n{"action_type": "dispatch", "unit_id": 2, "call_id": 1}',
     {"action_type": "dispatch", "unit_id": 2, "call_id": 1}),
    ("reasoning...\nstage(unit_id=0, location_node=5)",
     {"action_type": "stage", "unit_id": 0, "location_node": 5}),
    ("Divert( unit_id = 1 , hospital_id = 0 )", {"action_type": "divert", "unit_id": 1, "hospital_id": 0}),
    ('LOG(note="Unit 3 DOWN")', {"action_type": "log", "note": "Unit 3 DOWN"}),
])
def test_parses_actions(text, expected):
    env = DispatchRGRPOEnv(seed=0)
    assert env._parse_action(text) == expected
    assert env.parse_failures == 0


@pytest.mark.parametrize("text", ["", "I am not sure what to do", '{"action_type": '])
def test_garbage_is_scored_as_an_invalid_action(text):
    env = DispatchRGRPOEnv(seed=0)
    env.reset()
    env.step(text)
    assert env.parse_failures == 1
    assert env.env._invalid_action_count == 1
