"""Tests for the curriculum and the adversarial designer inside the environment."""

from server.dispatcher_environment import DispatcherEnvironment


def test_environment_follows_its_curriculum():
    env = DispatcherEnvironment(seed=42)
    env.curriculum.phase = "advanced"
    env.reset("curriculum")
    assert env.difficulty == "advanced"


def test_adversarial_tracks_weaknesses():
    env = DispatcherEnvironment(seed=42)
    env.reset("warmup")
    # Record fake failures
    env.adversarial_designer.record_episode(
        calls=[{"call_type": "cardiac", "zone": "hills", "fatality": True}],
    )
    env.adversarial_designer.record_episode(
        calls=[{"call_type": "cardiac", "zone": "hills", "fatality": True}],
    )
    bias = env.adversarial_designer.get_bias()
    assert "hills" in bias or "cardiac" in bias
