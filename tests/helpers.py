"""Shared builders for simulator tests."""

from server.dispatcher_environment import DispatcherEnvironment

HOLD = {"action_type": "hold"}


def quiet_env(seed=0, difficulty="warmup"):
    """An environment with no scheduled calls, no radio delay and reliable units."""
    env = DispatcherEnvironment(seed=seed)
    env.reset(difficulty)
    env.set_full_visibility(True)
    env._next_call_step = float("inf")
    for unit in env.units:
        unit.reliability = 1.0
    return env


def add_call(env, location, deadline=100.0, **overrides):
    """Inject a real call with a known location and deadline; returns the call dict."""
    call = env.call_generator.generate_call(env.step_count, [location])
    call.update(location=location, call_type="cardiac", reported_type="cardiac")
    call.update(effective_deadline=deadline, is_false_alarm=False, is_ghost=False)
    call.update(overrides)
    return call


def dispatch(unit_id, call):
    return {"action_type": "dispatch", "unit_id": unit_id, "call_id": call["call_id"]}


def hold(env, steps):
    for _ in range(steps):
        obs = env.step(HOLD)
    return obs


def play(policy, seed, difficulty):
    env = DispatcherEnvironment(seed=seed)
    obs = env.reset(difficulty)
    while not obs["done"]:
        obs = env.step(policy(obs))
    return env, obs["reward"]
