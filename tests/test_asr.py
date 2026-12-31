"""Tests for SmartASL's local TinyASR integration (app/asr.py + /api/asr/status + /ws/asr)."""
from __future__ import annotations

import importlib
import shutil
import subprocess
import sys
import tempfile
import types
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

    return TestClient(server.app)


def _synth_pcm(text: str) -> bytes:
    """Synthesize 16 kHz mono float32 PCM using macOS `say` + `ffmpeg`."""
    if not shutil.which("say") or not shutil.which("ffmpeg"):
        pytest.skip("say or ffmpeg not available for speech synthesis test")
    with tempfile.TemporaryDirectory() as td:
        aiff = Path(td) / "in.aiff"
        pcm = Path(td) / "out.pcm"
        subprocess.run(["say", "-o", str(aiff), text], check=True)
        subprocess.run(
            ["ffmpeg", "-y", "-i", str(aiff), "-ar", "16000", "-ac", "1", "-f", "f32le", str(pcm)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return pcm.read_bytes()


def test_asr_status_endpoint(client):
    r = client.get("/api/asr/status")
    assert r.status_code == 200
    body = r.json()
    assert body["available"] is True
    assert body["engine"] == "tinyasr"
    assert body["lang"] == "en"
    assert "en" in body["languages"]
    assert len(body["languages"]) >= 1


def test_asr_language_selection(client):
    import asr

    engine = asr.get_engine()
    assert engine is not None
    langs = engine.languages()
    assert "en" in langs
    assert engine.resolve_lang("EN-NZ") == "en"
    assert engine.resolve_lang("nonexistent-xx") == "en"
    if "es" in langs:
        assert engine.resolve_lang("es") == "es"
        with client.websocket_connect("/ws/asr?lang=es") as ws:
            ready = ws.receive_json()
            assert ready["type"] == "ready"
            assert ready["lang"] == "es"
            ws.send_json({"type": "finish"})
            types = []
            while True:
                m = ws.receive_json()
                types.append(m["type"])
                if m["type"] == "done":
                    break
            assert "done" in types


def test_tinyasr_batch_and_ws_streaming(client):
    import asr

    assert asr.is_available()
    pcm = _synth_pcm("Hello, how are you today?")

    engine = asr.get_engine()
    assert engine is not None
    batch_text = engine.transcribe_pcm(pcm, lang="en")
    assert "hello" in batch_text.lower()
    assert "today" in batch_text.lower()

    commits = []
    with client.websocket_connect("/ws/asr?lang=en") as ws:
        ready = ws.receive_json()
        assert ready["type"] == "ready"
        assert ready["engine"] == "tinyasr"
        ws.send_bytes(pcm)
        ws.send_json({"type": "finish"})
        while True:
            msg = ws.receive_json()
            if msg.get("type") == "done":
                break
            if msg.get("type") == "transcript" and msg.get("commit"):
                commits.append(msg["commit"])
    streamed = " ".join(commits).lower()
    assert "hello" in streamed
    assert "today" in streamed
