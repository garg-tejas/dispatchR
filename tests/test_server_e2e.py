"""Drive the real OpenEnv server over HTTP and WebSocket."""

import json

import pytest
from fastapi.testclient import TestClient

from server.app import app
from server.constants import MAX_STEPS


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def _send(ws, kind, data=None):
    message = {"type": kind}
    if kind != "state":  # the protocol rejects a payload on "state"
        message["data"] = data or {}
    ws.send_text(json.dumps(message))
    reply = json.loads(ws.receive_text())
    assert reply["type"] != "error", reply
    return reply["data"]


def test_http_reset_and_step(client):
    r = client.post("/reset", json={"seed": 1, "difficulty": "expert"})
    assert r.status_code == 200, r.text
    assert len(r.json()["observation"]["unit_statuses"]) == 6

    r = client.post("/step", json={"action": {"action_type": "hold"}})
    assert r.status_code == 200, r.text
    assert r.json()["observation"]["step_number"] == 1


def test_websocket_full_episode(client):
    """Play a whole episode, dispatching whenever a call is waiting."""
    dispatched = False
    with client.websocket_connect("/ws") as ws:
        data = _send(ws, "reset", {"seed": 3, "difficulty": "warmup"})
        for step in range(1, MAX_STEPS + 1):
            obs = data["observation"]
            waiting = [c for c in obs["active_calls"] if c["assigned_unit"] is None]
            idle = [u for u in obs["unit_statuses"] if u["last_known_status"] == "idle"]
            action = {"action_type": "hold"}
            if waiting and idle:
                action = {
                    "action_type": "dispatch",
                    "unit_id": idle[0]["unit_id"],
                    "call_id": waiting[0]["call_id"],
                }
            data = _send(ws, "step", action)
            dispatched |= any("Dispatched" in e for e in data["observation"]["recent_events"])
            assert data["observation"]["step_number"] == step
        assert data["done"] is True
        assert isinstance(data["reward"], float)
        assert _send(ws, "state")["step_count"] == MAX_STEPS
    assert dispatched


def test_seeded_reset_is_reproducible(client):
    def play():
        with client.websocket_connect("/ws") as ws:
            out = [_send(ws, "reset", {"seed": 11, "difficulty": "expert"})]
            out += [_send(ws, "step", {"action_type": "hold"}) for _ in range(30)]
        return out

    assert play() == play()


def test_web_interface_reset_and_step(monkeypatch):
    """The Space sets ENABLE_WEB_INTERFACE; its buttons use /web/reset and /web/step."""
    pytest.importorskip("gradio")
    from openenv.core import create_app

    from models import DispatchAction, DispatchObservation
    from server.openenv_adapter import OpenEnvDispatcher

    monkeypatch.setenv("ENABLE_WEB_INTERFACE", "true")
    web = create_app(OpenEnvDispatcher, DispatchAction, DispatchObservation, env_name="dispatchr")
    with TestClient(web) as c:
        assert c.post("/web/reset", json={}).status_code == 200
        r = c.post("/web/step", json={"action": {"action_type": "hold"}})
        assert r.status_code == 200, r.text
