"""Tests for the call features: English-to-sign lookup, confidence marker, and the call page
pieces (safety notice, check-before-send, transcript). Model replaced by a stub.
  .venv-test/bin/python -m pytest -q tests
"""
import importlib, sys, types
from pathlib import Path

import pytest

APP = Path(__file__).resolve().parent.parent / "app"
sys.path.insert(0, str(APP))
import signs  # noqa: E402

ENTRIES = [
    {"nzsl_id": 233, "english": ["(be) born", "(give) birth"], "english_secondary": ["have a baby"], "video": "v233.mp4"},
    {"nzsl_id": 1015, "english": ["thank you"], "english_secondary": [], "video": "v1015.mp4"},
    {"nzsl_id": 2321, "english": ["you"], "english_secondary": [], "video": "v2321.mp4"},
    {"nzsl_id": 9000, "english": ["thanks"], "english_secondary": ["thank you"], "video": "v9000.mp4"},
    {"nzsl_id": 50, "english": ["the"], "english_secondary": [], "video": "v50.mp4"},
]


def test_gloss_keys_strip_brackets():
    assert signs.gloss_keys("(be) born") == ["be born", "born"]
    assert signs.gloss_keys("thank you") == ["thank you"]


def test_match_prefers_longest_phrase_and_primary_gloss():
    lookup = signs.build_lookup(ENTRIES)
    got = signs.match_signs("Thank you! The baby was born.", lookup)
    assert [(m["word"], m["nzsl_id"]) for m in got] == [("thank you", 1015), ("born", 233)]
    assert got[0]["video"] == "v1015.mp4"


def test_match_skips_unknown_and_filler_words_and_limits():
    lookup = signs.build_lookup(ENTRIES)
    assert signs.match_signs("the zebra", lookup) == []
    assert len(signs.match_signs("you " * 50, lookup, limit=5)) == 5


def test_real_index_covers_common_words():
    lookup = signs.get_lookup()
    assert len(lookup) > 4000
    words = [m["word"] for m in signs.match_signs("Hello, thank you, see you tomorrow", lookup)]
    assert words[:3] == ["hello", "thank you", "see"] and "tomorrow" in words


class StubTranslator:
    def __init__(self, dev, ckpt):
        self.last_confidence = None

    def translate_frames(self, frames, fps=15.0):
        self.last_confidence = 0.95
        return "hello there", {"total": 0.1}


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("STATE_DIR", str(tmp_path))
    stub = types.ModuleType("sign2speech")
    stub.DEV = "cpu"
    stub.Translator = StubTranslator
    monkeypatch.setitem(sys.modules, "sign2speech", stub)
    for mod in ("state", "server"):
        sys.modules.pop(mod, None)
    server = importlib.import_module("server")
    from fastapi.testclient import TestClient
    return TestClient(server.app), server


def test_signs_endpoint(client):
    c, _ = client
    r = c.get("/api/signs", params={"text": "Thank you, see you tomorrow"})
    assert r.status_code == 200
    got = r.json()["signs"]
    assert got[0]["word"] == "thank you" and got[0]["video"].startswith("https://")


def test_confidence_levels(client):
    _, server = client
    assert server.confidence_level(None) is None
    assert server.confidence_level(server.CONF_HIGH) == "high"
    assert server.confidence_level(server.CONF_MEDIUM) == "medium"
    assert server.confidence_level(server.CONF_MEDIUM - 0.01) == "low"
    # 2026-12-28: ASL clip (out of domain for the NZSL model) gave a wrong sentence at 0.922.
    assert server.confidence_level(0.922) == "medium"


def test_translate_frames_returns_confidence(client):
    import cv2, numpy as np
    c, _ = client
    ok, jpg = cv2.imencode(".jpg", np.zeros((48, 64, 3), np.uint8))
    files = [("frames", (f"f{i}.jpg", jpg.tobytes(), "image/jpeg")) for i in range(6)]
    r = c.post("/api/translate_frames", files=files, data={"checkpoint": "nzsl"})
    assert r.status_code == 200, r.text
    j = r.json()
    assert j["text"] == "hello there" and j["confidence"] == 0.95 and j["confidence_level"] == "high"


def test_call_page_has_safety_notice_and_controls():
    html = (APP / "call.html").read_text()
    for needed in ("Not for emergencies", "police.govt.nz/111-txt", "0800 16 16 16", "nzrelay.co.nz",
                   'id="confirm-text"', "sendConfirmed()", "downloadTranscript()", "caption_final",
                   "/api/signs?text=", 'id="sign-vid"', "confidence_level"):
        assert needed in html, needed
