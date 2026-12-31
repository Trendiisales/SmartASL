"""Local on-device speech recognition via TinyASR (Apache-2.0, Rust C-API).

Provides both live streaming sessions (for WebSocket mic captions) and batch
file transcription. Never raises on missing library/weights: callers can check
`is_available()` and fall back gracefully.
"""
from __future__ import annotations

import ctypes
import json
import logging
import os
import platform
import threading
from pathlib import Path
from typing import Any, Optional

log = logging.getLogger("smartasl.asr")

_DEFAULT_ROOT = Path("/Users/jo/work-staging/tinyasr")


def _default_lib_path() -> Path:
    ext = "dylib" if platform.system() == "Darwin" else "so"
    return _DEFAULT_ROOT / "target" / "release" / f"libtinyasr.{ext}"


def _resolve_paths() -> tuple[Path, Path, Path]:
    lib_path = Path(os.environ.get("TINYASR_LIB") or _default_lib_path())
    model_path = Path(
        os.environ.get("TINYASR_MODEL")
        or (_DEFAULT_ROOT / "models-unpacked" / "en-es-it-pt.tzf")
    )
    vad_path = Path(
        os.environ.get("TINYASR_VAD")
        or (_DEFAULT_ROOT / "models-unpacked" / "silero_vad.onnx")
    )
    return lib_path, model_path, vad_path


def _join_words(words: list[dict[str, Any]]) -> str:
    out: list[str] = []
    for w in words:
        t = str(w.get("text", "")).strip()
        if not t:
            continue
        if w.get("join") and out:
            out[-1] += t
        else:
            out.append(t)
    return " ".join(out)


def _parse_session_events(raw_json: Optional[bytes]) -> dict[str, Any]:
    """Parse TinyASR session JSON events into a simple commit/partial/eou dict."""
    if not raw_json:
        return {"commit": "", "partial": None, "eou": False}
    events = json.loads(raw_json.decode("utf-8"))
    commits: list[str] = []
    partial: Optional[str] = None
    eou = False
    for ev in events:
        etype = ev.get("type")
        if etype in ("commit", "replace"):
            txt = _join_words(ev.get("words") or [])
            if txt:
                commits.append(txt)
        elif etype == "partial":
            parts = []
            open_txt = _join_words(ev.get("open") or [])
            tail_txt = _join_words(ev.get("tail") or [])
            if open_txt:
                parts.append(open_txt)
            if tail_txt:
                parts.append(tail_txt)
            partial = " ".join(parts)
        elif etype == "eou":
            if float(ev.get("p", 0.0)) > 0.5:
                eou = True
    return {"commit": " ".join(commits).strip(), "partial": partial, "eou": eou}


class TinyASREngine:
    """Thread-safe holder for a loaded TinyASR model + Silero VAD."""

    def __init__(self, lib_path: Path, model_path: Path, vad_path: Path, threads: int = 4):
        self.lib_path = lib_path
        self.model_path = model_path
        self.vad_path = vad_path
        self._lib = ctypes.CDLL(str(lib_path))
        self._configure_ctypes()

        err = ctypes.create_string_buffer(512)
        self._models = self._lib.tinyasr_load_file(
            str(model_path).encode("utf-8"),
            str(vad_path).encode("utf-8"),
            err,
            len(err),
        )
        if not self._models:
            raise RuntimeError(f"tinyasr_load_file failed: {err.value.decode('utf-8', 'replace')}")
        if threads > 1:
            self._lib.tinyasr_set_threads(self._models, int(threads))

    def _configure_ctypes(self) -> None:
        lib = self._lib
        lib.tinyasr_version.restype = ctypes.c_uint32
        lib.tinyasr_load_file.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_size_t]
        lib.tinyasr_load_file.restype = ctypes.c_void_p
        lib.tinyasr_set_threads.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        lib.tinyasr_free.argtypes = [ctypes.c_void_p]
        lib.tinyasr_lang_count.argtypes = [ctypes.c_void_p]
        lib.tinyasr_lang_count.restype = ctypes.c_uint32
        lib.tinyasr_lang.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        lib.tinyasr_lang.restype = ctypes.c_char_p

        lib.tinyasr_session_new.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.tinyasr_session_new.restype = ctypes.c_void_p
        lib.tinyasr_session_push.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_size_t]
        lib.tinyasr_session_push.restype = ctypes.c_char_p
        lib.tinyasr_session_finish.argtypes = [ctypes.c_void_p]
        lib.tinyasr_session_finish.restype = ctypes.c_char_p
        lib.tinyasr_session_free.argtypes = [ctypes.c_void_p]

        lib.tinyasr_file_new.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_uint32,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.tinyasr_file_new.restype = ctypes.c_void_p
        lib.tinyasr_file_push.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_size_t]
        lib.tinyasr_file_finish.argtypes = [ctypes.c_void_p]
        lib.tinyasr_file_next.argtypes = [ctypes.c_void_p]
        lib.tinyasr_file_next.restype = ctypes.c_char_p
        lib.tinyasr_file_free.argtypes = [ctypes.c_void_p]

    def languages(self) -> list[str]:
        count = int(self._lib.tinyasr_lang_count(self._models))
        langs: list[str] = []
        for i in range(count):
            raw = self._lib.tinyasr_lang(self._models, i)
            if raw:
                langs.append(raw.decode("utf-8"))
        return langs

    def resolve_lang(self, lang: Optional[str]) -> str:
        langs = self.languages()
        if not langs:
            return (lang or "en").strip() or "en"
        if lang:
            want = lang.strip().lower()
            for code in langs:
                if code.lower() == want:
                    return code
            # Match base language prefix (e.g. "en-NZ" -> "en")
            base = want.split("-")[0]
            for code in langs:
                if code.lower() == base:
                    return code
        return "en" if "en" in langs else langs[0]

    def new_session(self, lang: str = "en", beam: int = 0, low_cpu: int = 0) -> "TinyASRSession":
        return TinyASRSession(self, lang=self.resolve_lang(lang), beam=beam, low_cpu=low_cpu)

    def transcribe_pcm(self, pcm_f32le: bytes, lang: str = "en", beam: int = 0) -> str:
        n = len(pcm_f32le) // 4
        if n <= 0:
            return ""
        buf = (ctypes.c_float * n).from_buffer_copy(pcm_f32le[: n * 4])
        err = ctypes.create_string_buffer(512)
        resolved = self.resolve_lang(lang)
        f = self._lib.tinyasr_file_new(self._models, resolved.encode("utf-8"), int(beam), err, len(err))
        if not f:
            raise RuntimeError(f"tinyasr_file_new failed: {err.value.decode('utf-8', 'replace')}")
        try:
            self._lib.tinyasr_file_push(f, buf, n)
            self._lib.tinyasr_file_finish(f)
            words: list[dict[str, Any]] = []
            while True:
                res = self._lib.tinyasr_file_next(f)
                if not res:
                    break
                words.extend(json.loads(res.decode("utf-8")))
            return _join_words(words)
        finally:
            self._lib.tinyasr_file_free(f)


class TinyASRSession:
    """Single-threaded streaming ASR session (16 kHz mono float32 PCM)."""

    def __init__(self, engine: TinyASREngine, lang: str = "en", beam: int = 0, low_cpu: int = 0):
        self._engine = engine
        self._lib = engine._lib
        self._lock = threading.Lock()
        err = ctypes.create_string_buffer(512)
        self._sess = self._lib.tinyasr_session_new(
            engine._models,
            lang.encode("utf-8"),
            None,
            int(beam),
            int(low_cpu),
            err,
            len(err),
        )
        if not self._sess:
            raise RuntimeError(f"tinyasr_session_new failed: {err.value.decode('utf-8', 'replace')}")

    def push(self, pcm_f32le: bytes) -> dict[str, Any]:
        n = len(pcm_f32le) // 4
        if n <= 0:
            return {"commit": "", "partial": None, "eou": False}
        buf = (ctypes.c_float * n).from_buffer_copy(pcm_f32le[: n * 4])
        with self._lock:
            if not self._sess:
                return {"commit": "", "partial": None, "eou": False}
            res = self._lib.tinyasr_session_push(self._sess, buf, n)
            return _parse_session_events(res)

    def finish(self) -> dict[str, Any]:
        with self._lock:
            if not self._sess:
                return {"commit": "", "partial": None, "eou": False}
            res = self._lib.tinyasr_session_finish(self._sess)
            return _parse_session_events(res)

    def close(self) -> None:
        with self._lock:
            if self._sess:
                self._lib.tinyasr_session_free(self._sess)
                self._sess = None

    def __enter__(self) -> "TinyASRSession":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()


_engine_lock = threading.Lock()
_engine_instance: Optional[TinyASREngine] = None
_engine_failed = False


def is_available() -> bool:
    if os.environ.get("TINYASR_DISABLED", "").lower() in ("1", "true", "yes"):
        return False
    lib_path, model_path, vad_path = _resolve_paths()
    return lib_path.is_file() and model_path.is_file() and vad_path.is_file()


def available_languages() -> list[str]:
    engine = get_engine()
    return engine.languages() if engine is not None else []


def get_engine() -> Optional[TinyASREngine]:
    global _engine_instance, _engine_failed
    if _engine_failed or not is_available():
        return None
    with _engine_lock:
        if _engine_instance is not None:
            return _engine_instance
        lib_path, model_path, vad_path = _resolve_paths()
        try:
            threads = int(os.environ.get("TINYASR_THREADS", "4"))
            _engine_instance = TinyASREngine(lib_path, model_path, vad_path, threads=threads)
            log.info("TinyASR loaded (%s)", model_path.name)
            return _engine_instance
        except Exception:
            _engine_failed = True
            log.warning("TinyASR failed to load; falling back to browser SpeechRecognition", exc_info=True)
            return None
