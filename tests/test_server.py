"""Server tests for call alerts, name claims, rooms and ICE servers.

The translation model is replaced by a stub so these run without torch or weights:
  .venv/bin/python -m pytest -q tests
"""
import importlib, sys, types
from pathlib import Path

import pytest

APP = Path(__file__).resolve().parent.parent / "app"


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("STATE_DIR", str(tmp_path))
    stub = types.ModuleType("sign2speech")
    stub.DEV = "cpu"
    stub.Translator = object
    monkeypatch.setitem(sys.modules, "sign2speech", stub)
    monkeypatch.syspath_prepend(str(APP))
    for mod in ("state", "server"):
        sys.modules.pop(mod, None)
    server = importlib.import_module("server")
    from fastapi.testclient import TestClient
    return TestClient(server.app), server


TOKEN_A = "a" * 32
TOKEN_B = "b" * 32
SUB = {"endpoint": "https://push.example/x", "keys": {"p256dh": "k", "auth": "a"}}


def test_push_subscription_survives_restart(client, tmp_path):
    c, _ = client
    r = c.post("/api/push/subscribe", json={"username": "Jo", "token": TOKEN_A, "subscription": SUB})
    assert r.status_code == 200
    sys.modules.pop("state", None)
    state = importlib.import_module("state")
    assert state.JsonStore("push").get("jo") == SUB  # read fresh from disk, as after scale-to-zero


def test_push_subscribe_refuses_other_device_for_claimed_name(client):
    c, _ = client
    assert c.post("/api/push/subscribe", json={"username": "jo", "token": TOKEN_A, "subscription": SUB}).status_code == 200
    r = c.post("/api/push/subscribe", json={"username": "JO", "token": TOKEN_B, "subscription": SUB})
    assert r.status_code == 403


def test_lobby_refuses_name_held_by_another_device(client):
    c, _ = client
    with c.websocket_connect(f"/ws/lobby/conrad?token={TOKEN_A}") as ws:
        assert ws.receive_json()["type"] == "online"
    with c.websocket_connect(f"/ws/lobby/Conrad?token={TOKEN_B}") as ws:
        msg = ws.receive_json()
        assert msg == {**msg, "type": "error", "code": "name_taken"}


def test_lobby_refuses_missing_token(client):
    c, _ = client
    with c.websocket_connect("/ws/lobby/someone") as ws:
        assert ws.receive_json()["code"] == "name_taken"


def test_ring_reaches_online_user(client):
    c, _ = client
    with c.websocket_connect(f"/ws/lobby/jo?token={TOKEN_A}") as jo:
        jo.receive_json()
        with c.websocket_connect(f"/ws/lobby/conrad?token={TOKEN_B}") as conrad:
            conrad.receive_json()
            jo.receive_json()  # online list update
            jo.send_json({"type": "ring", "to": "conrad", "room": "r1"})
            msg = conrad.receive_json()
            assert (msg["type"], msg["from"], msg["room"]) == ("ring", "jo", "r1")


def test_ring_to_offline_user_reports_offline(client):
    c, _ = client
    with c.websocket_connect(f"/ws/lobby/jo?token={TOKEN_A}") as jo:
        jo.receive_json()
        jo.send_json({"type": "ring", "to": "nobody", "room": "r1"})
        assert jo.receive_json() == {"type": "offline", "to": "nobody"}


def test_push_ring_requires_verified_caller(client):
    c, _ = client
    r = c.post("/api/push/ring", json={"to": "conrad", "from": "jo", "token": TOKEN_B, "room": "r"})
    assert r.status_code == 200  # unclaimed name: first device claims it
    r = c.post("/api/push/ring", json={"to": "conrad", "from": "jo", "token": TOKEN_A, "room": "r"})
    assert r.status_code == 403


def test_room_refuses_extra_peers(client):
    c, server = client
    socks = [c.websocket_connect("/ws/call/room1") for _ in range(server.MAX_ROOM_PEERS)]
    entered = [s.__enter__() for s in socks]
    try:
        with c.websocket_connect("/ws/call/room1") as extra:
            msgs = [extra.receive_json()]
            assert msgs[0]["type"] == "room_full"
    finally:
        for s in socks:
            s.__exit__(None, None, None)
    assert entered


def test_ice_without_turn_returns_stun(client, monkeypatch):
    c, _ = client
    for k in ("TURN_URLS", "CF_TURN_KEY_ID", "CF_TURN_API_TOKEN"):
        monkeypatch.delenv(k, raising=False)
    j = c.get("/api/ice").json()
    assert j["turn"] is False and j["iceServers"][0]["urls"]


def test_ice_with_turn_env(client, monkeypatch):
    c, _ = client
    monkeypatch.setenv("TURN_URLS", "turn:relay.example:3478")
    monkeypatch.setenv("TURN_USERNAME", "u")
    monkeypatch.setenv("TURN_CREDENTIAL", "p")
    j = c.get("/api/ice").json()
    assert j["turn"] is True
    assert {"urls": ["turn:relay.example:3478"], "username": "u", "credential": "p"} in j["iceServers"]
