"""Mobile-first Sign Language -> Text & Speech FastAPI server (iPhone Safari PWA).

Usage:
  ./app/run_app.sh [--checkpoint nzsl] [--port 8765]
"""
import argparse, asyncio, gc, inspect, os, signal, sys, tempfile, threading, time, uuid
from collections import OrderedDict
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "shubert-demo"), str(ROOT / "vendor/fairseq-0.12.2")]

from fastapi import FastAPI, File, Form, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse, Response
import uvicorn

from sign2speech import Translator, DEV
from state import JsonStore, claim_name
from signs import get_lookup, match_signs
from learner import SignLearner
from cognee_memory import CogneeMemory

app = FastAPI(title="NZSL / ASL Sign-to-Speech")
_lock = threading.Lock()
_translators = {}
_learner = SignLearner()
_memory = CogneeMemory()
_recent_clips: "OrderedDict[str, dict]" = OrderedDict()
MAX_RECENT_CLIPS = 16
_rooms: dict[str, set[WebSocket]] = {}
_lobby: dict[str, WebSocket] = {}
_push_subs = JsonStore("push")
MAX_ROOM_PEERS = 3  # 2 callers + 1 slot so a reconnect is not refused while a stale socket lingers
_default_ckpt = os.environ.get("SIGN_CHECKPOINT", "nzsl")
_last_activity = time.monotonic()
_idle_unload_seconds = float(os.environ.get("SMARTASL_IDLE_UNLOAD_SECONDS", "600"))
_idle_exit_seconds = float(os.environ.get("SMARTASL_IDLE_EXIT_SECONDS", "0"))
_vapid_public = os.environ.get("VAPID_PUBLIC_KEY", "").strip()
_vapid_private = os.environ.get("VAPID_PRIVATE_KEY", "").strip()
_vapid_subject = os.environ.get("VAPID_SUBJECT", "mailto:support@trendi.nz")


def _send_web_push(target: str, caller: str, room: str) -> bool:
    sub = _push_subs.get(target.strip().lower())
    if not sub or not _vapid_private:
        return False

    def _run():
        try:
            import json
            from pywebpush import webpush
            payload = json.dumps({
                "title": f"SmartASL Call from {caller}",
                "body": "Tap to join video call & live signing",
                "url": f"/call/{room}",
            })
            webpush(
                subscription_info=sub,
                data=payload,
                vapid_private_key=_vapid_private,
                vapid_claims={"sub": _vapid_subject},
                ttl=60,
            )
        except Exception as e:
            print(f"WebPush error for {target}: {e}", flush=True)

    threading.Thread(target=_run, daemon=True).start()
    return True


# Confidence bands for the beam score (geometric-mean probability per output byte).
# Calibrated on the NZSL test set (2026-12-28, n=520): medium = 60% of sentences reach chrF 30;
# high = lowest cut where every sentence reaches chrF 30 (n=27; 67% reach chrF 50).
# Raised from 0.92 (92% reach chrF 30) so "high" means every test sentence reached chrF 30.
# The beam score cannot detect out-of-domain input by itself; treat "high" as in-domain only.
CONF_HIGH, CONF_MEDIUM = 0.93, 0.856


def confidence_level(conf):
    if conf is None:
        return None
    return "high" if conf >= CONF_HIGH else "medium" if conf >= CONF_MEDIUM else "low"


def _cache_clip(feats, checkpoint: str, text: str) -> Optional[str]:
    if not feats:
        return None
    clip_id = uuid.uuid4().hex[:12]
    _recent_clips[clip_id] = {"feats": feats, "checkpoint": checkpoint, "text": text}
    while len(_recent_clips) > MAX_RECENT_CLIPS:
        _recent_clips.popitem(last=False)
    return clip_id


def _result(text, timings, checkpoint, tr):
    conf = getattr(tr, "last_confidence", None)
    source = getattr(tr, "last_source", "model")
    learned_match = getattr(tr, "last_learned_match", None)
    clip_id = _cache_clip(getattr(tr, "last_features", None), checkpoint, text)
    conf_level = confidence_level(conf)
    out = {
        "text": text,
        "timings": timings,
        "checkpoint": checkpoint,
        "confidence": conf,
        "confidence_level": conf_level,
        "source": source,
    }
    if learned_match is not None:
        out["learned_match"] = learned_match
    if clip_id is not None:
        out["clip_id"] = clip_id
    # Surface Cognee confusion-memory suggestion when the base model is not high-confidence
    if source == "model" and text and conf_level != "high":
        suggestion = _memory.suggest_from_confusion(text, checkpoint=checkpoint)
        if suggestion is not None:
            out["memory_suggestion"] = suggestion
    return out


def _call_translate_frames(tr, stack, fps: float = 15.0):
    params = inspect.signature(tr.translate_frames).parameters
    if "learner" in params:
        return tr.translate_frames(stack, fps=fps, learner=_learner)
    return tr.translate_frames(stack, fps=fps)


def _call_translate_video(tr, tmp_path):
    params = inspect.signature(tr.__call__).parameters
    if "learner" in params:
        return tr(tmp_path, learner=_learner)
    return tr(tmp_path)


async def _decode_uploaded_frames(frames: list[UploadFile]):
    import cv2
    import numpy as np
    imgs = []
    target_shape = None
    for f in frames[:150]:
        raw = await f.read()
        if not raw:
            continue
        arr = np.frombuffer(raw, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if target_shape is None:
            target_shape = (rgb.shape[1], rgb.shape[0])
        elif (rgb.shape[1], rgb.shape[0]) != target_shape:
            rgb = cv2.resize(rgb, target_shape)
        imgs.append(rgb)
    if len(imgs) < 4:
        return None
    return np.stack(imgs, axis=0)


@app.get("/api/signs")
def signs_for_text(text: str = ""):
    """Dictionary sign videos for the words in text (speaker captions -> signer's screen)."""
    return {"signs": match_signs(text[:500], get_lookup())}


def touch_activity() -> None:
    global _last_activity
    _last_activity = time.monotonic()


def unload_translators() -> list[str]:
    """Free loaded PyTorch/MediaPipe weights from RAM/VRAM when idle."""
    unloaded = list(_translators.keys())
    if not unloaded and not _recent_clips:
        return []
    _translators.clear()
    _recent_clips.clear()
    gc.collect()
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None:
        try:
            if getattr(torch_mod, "cuda", None) and torch_mod.cuda.is_available():
                torch_mod.cuda.empty_cache()
            mps = getattr(getattr(torch_mod, "backends", None), "mps", None)
            if mps and mps.is_available() and hasattr(torch_mod, "mps") and hasattr(torch_mod.mps, "empty_cache"):
                torch_mod.mps.empty_cache()
        except Exception:
            pass
    return unloaded


def check_idle_once(now: Optional[float] = None) -> dict:
    """Unload ML models if idle past threshold; signal exit if idle-exit is configured."""
    t = time.monotonic() if now is None else now
    idle = t - _last_activity
    result = {"idle_seconds": round(idle, 1), "unloaded": [], "exiting": False}
    if _idle_unload_seconds > 0 and idle >= _idle_unload_seconds and _translators and not _rooms:
        if _lock.acquire(blocking=False):
            try:
                unloaded = unload_translators()
                if unloaded:
                    print(f"[idle] Unloaded checkpoints {unloaded} after {idle:.0f}s idle", flush=True)
                    result["unloaded"] = unloaded
            finally:
                _lock.release()
    if _idle_exit_seconds > 0 and idle >= _idle_exit_seconds and not _rooms and not _lobby:
        result["exiting"] = True
    return result


def _start_idle_watchdog() -> None:
    if _idle_unload_seconds <= 0 and _idle_exit_seconds <= 0:
        return

    def _loop():
        while True:
            time.sleep(30)
            res = check_idle_once()
            if res["exiting"]:
                print(f"[idle] Shutting down SmartASL server after {res['idle_seconds']}s idle", flush=True)
                with _lock:
                    unload_translators()
                os.kill(os.getpid(), signal.SIGTERM)
                return

    threading.Thread(target=_loop, daemon=True, name="smartasl-idle-watchdog").start()


def get_translator(ckpt: str) -> Translator:
    touch_activity()
    if ckpt not in _translators:
        _translators[ckpt] = Translator(DEV, ckpt)
    return _translators[ckpt]


@app.get("/", response_class=HTMLResponse)
def index():
    return (Path(__file__).parent / "index.html").read_text(encoding="utf-8")


@app.get("/manifest.json")
def manifest():
    import json
    return JSONResponse(json.loads((Path(__file__).parent / "manifest.json").read_text(encoding="utf-8")))


@app.get("/sw.js")
def service_worker():
    return Response(
        (Path(__file__).parent / "sw.js").read_text(encoding="utf-8"),
        media_type="application/javascript",
    )


@app.get("/icon-512.png")
def icon_512():
    return Response((Path(__file__).parent / "icon-512.png").read_bytes(), media_type="image/png")


@app.get("/icon-180.png")
def icon_180():
    return Response((Path(__file__).parent / "icon-180.png").read_bytes(), media_type="image/png")


@app.get("/install", response_class=HTMLResponse)
def install_page():
    return (Path(__file__).parent / "install.html").read_text(encoding="utf-8")


@app.get("/call/{room}", response_class=HTMLResponse)
def call_page(room: str):
    return (Path(__file__).parent / "call.html").read_text(encoding="utf-8")


@app.websocket("/ws/lobby/{username}")
async def lobby_ws(ws: WebSocket, username: str):
    key = username.strip().lower()
    await ws.accept()
    if not claim_name(key, ws.query_params.get("token", "")):
        await ws.send_json({"type": "error", "code": "name_taken",
                            "message": f"The name '{username}' is already used on another device. Pick another name."})
        await ws.close(code=4003)
        return
    old = _lobby.get(key)
    _lobby[key] = ws
    if old is not None and old is not ws:
        try:
            await old.close(code=4001)
        except Exception:
            pass

    async def broadcast_online():
        users = sorted(_lobby.keys())
        for u, sock in list(_lobby.items()):
            try:
                await sock.send_json({"type": "online", "users": users})
            except Exception:
                _lobby.pop(u, None)

    await broadcast_online()
    try:
        while True:
            msg = await ws.receive_json()
            t = msg.get("type")
            target = (msg.get("to") or "").strip().lower()
            if t in ("ring", "accept", "decline"):
                if t == "ring" and target:
                    _send_web_push(target, key, msg.get("room") or key)
                    if target not in _lobby:
                        await ws.send_json({"type": "offline", "to": target})
                if target in _lobby:
                    try:
                        await _lobby[target].send_json({**msg, "from": key})
                    except Exception:
                        _lobby.pop(target, None)
    except WebSocketDisconnect:
        if _lobby.get(key) is ws:
            _lobby.pop(key, None)
        await broadcast_online()


@app.websocket("/ws/call/{room}")
async def call_ws(ws: WebSocket, room: str):
    await ws.accept()
    peers = _rooms.setdefault(room, set())
    if len(peers) >= MAX_ROOM_PEERS:
        await ws.send_json({"type": "room_full"})
        await ws.close(code=4009)
        return
    for p in list(peers):
        try:
            await p.send_json({"type": "peer_joined"})
        except Exception:
            peers.discard(p)
    peers.add(ws)
    for p in list(peers):
        try:
            await p.send_json({"type": "peer_count", "count": len(peers)})
        except Exception:
            peers.discard(p)
    try:
        while True:
            data = await ws.receive_text()
            for p in list(peers):
                if p is not ws:
                    try:
                        await p.send_text(data)
                    except Exception:
                        peers.discard(p)
    except WebSocketDisconnect:
        peers.discard(ws)
        for p in list(peers):
            try:
                await p.send_json({"type": "peer_count", "count": len(peers)})
            except Exception:
                peers.discard(p)
        if not peers:
            _rooms.pop(room, None)


@app.get("/api/asr/status")
def asr_status():
    import asr as _asr
    avail = _asr.is_available()
    langs = _asr.available_languages() if avail else []
    default_lang = "en" if "en" in langs else (langs[0] if langs else "en")
    return {
        "available": avail,
        "engine": "tinyasr" if avail else None,
        "lang": default_lang,
        "languages": langs,
    }


@app.websocket("/ws/asr")
async def asr_ws(ws: WebSocket, lang: str = "en"):
    import json as _json
    import asr as _asr
    await ws.accept()
    engine = _asr.get_engine()
    if engine is None:
        await ws.send_json({"type": "error", "message": "TinyASR unavailable"})
        await ws.close(code=1011)
        return
    resolved_lang = engine.resolve_lang(lang)
    try:
        sess = engine.new_session(lang=resolved_lang)
    except Exception as exc:
        await ws.send_json({"type": "error", "message": str(exc)})
        await ws.close(code=1011)
        return
    await ws.send_json({"type": "ready", "engine": "tinyasr", "lang": resolved_lang})
    try:
        while True:
            msg = await ws.receive()
            if msg.get("type") == "websocket.disconnect":
                break
            if msg.get("bytes"):
                ev = sess.push(msg["bytes"])
                if ev["commit"] or ev["partial"] is not None or ev["eou"]:
                    await ws.send_json({"type": "transcript", **ev})
            elif msg.get("text"):
                try:
                    data = _json.loads(msg["text"])
                except Exception:
                    data = {}
                if data.get("type") == "finish":
                    ev = sess.finish()
                    if ev["commit"] or ev["partial"] is not None or ev["eou"]:
                        await ws.send_json({"type": "transcript", **ev})
                    await ws.send_json({"type": "done"})
                    await ws.close()
                    break
    except WebSocketDisconnect:
        pass
    finally:
        sess.close()


@app.get("/install/iphone.mobileconfig")
def iphone_mobileconfig(request: Request):
    import base64
    base_url = str(request.base_url).rstrip("/")
    proto = request.headers.get("x-forwarded-proto")
    if proto == "https" and base_url.startswith("http://"):
        base_url = "https://" + base_url[len("http://"):]
    icon_b64 = base64.b64encode((Path(__file__).parent / "icon-180.png").read_bytes()).decode("ascii")
    xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>PayloadContent</key>
  <array>
    <dict>
      <key>FullScreen</key>
      <true/>
      <key>Icon</key>
      <data>{icon_b64}</data>
      <key>IsRemovable</key>
      <true/>
      <key>Label</key>
      <string>SmartASL</string>
      <key>PayloadDescription</key>
      <string>Adds SmartASL (NZSL &amp; ASL Sign-to-Speech) to your iPhone Home Screen.</string>
      <key>PayloadDisplayName</key>
      <string>SmartASL</string>
      <key>PayloadIdentifier</key>
      <string>com.trendiisales.smartasl.webclip</string>
      <key>PayloadType</key>
      <string>com.apple.webClip.managed</string>
      <key>PayloadUUID</key>
      <string>7B3A9E21-4F12-4A8D-9C6E-112233445566</string>
      <key>PayloadVersion</key>
      <integer>1</integer>
      <key>Precomposed</key>
      <true/>
      <key>URL</key>
      <string>{base_url}/</string>
    </dict>
  </array>
  <key>PayloadDescription</key>
  <string>Installs the SmartASL Sign Language to Speech web app on your iPhone Home Screen.</string>
  <key>PayloadDisplayName</key>
  <string>SmartASL</string>
  <key>PayloadIdentifier</key>
  <string>com.trendiisales.smartasl.profile</string>
  <key>PayloadOrganization</key>
  <string>SmartASL</string>
  <key>PayloadRemovalDisallowed</key>
  <false/>
  <key>PayloadType</key>
  <string>Configuration</string>
  <key>PayloadUUID</key>
  <string>8C4B0F32-5A23-4B9E-8D7F-665544332211</string>
  <key>PayloadVersion</key>
  <integer>1</integer>
</dict>
</plist>
"""
    return Response(
        content=xml,
        media_type="application/x-apple-aspen-config",
        headers={"Content-Disposition": 'attachment; filename="SmartASL.mobileconfig"'},
    )


@app.get("/api/push/public-key")
def push_public_key():
    return {"publicKey": _vapid_public, "enabled": bool(_vapid_public and _vapid_private)}


@app.post("/api/push/subscribe")
async def push_subscribe(request: Request):
    body = await request.json()
    user = (body.get("username") or "").strip().lower()
    sub = body.get("subscription")
    if not user or not isinstance(sub, dict):
        return JSONResponse({"error": "missing username or subscription"}, status_code=400)
    if not claim_name(user, body.get("token") or ""):
        return JSONResponse({"error": "name used on another device"}, status_code=403)
    _push_subs.set(user, sub)
    return {"ok": True, "username": user}


@app.post("/api/push/ring")
async def push_ring(request: Request):
    body = await request.json()
    target = (body.get("to") or "").strip().lower()
    caller = (body.get("from") or "").strip()
    if not caller or not claim_name(caller.lower(), body.get("token") or ""):
        return JSONResponse({"error": "caller not verified"}, status_code=403)
    room = (body.get("room") or target or "call").strip()
    sent = _send_web_push(target, caller, room) if target else False
    return {"ok": True, "push_sent": sent}


@app.get("/api/ice")
def ice_servers():
    """STUN always; TURN relay when TURN_URLS/TURN_USERNAME/TURN_CREDENTIAL are set,
    or short-lived Cloudflare TURN credentials when CF_TURN_KEY_ID/CF_TURN_API_TOKEN are set."""
    servers = [{"urls": ["stun:stun.l.google.com:19302", "stun:stun.cloudflare.com:3478"]}]
    key_id = os.environ.get("CF_TURN_KEY_ID", "").strip()
    api_token = os.environ.get("CF_TURN_API_TOKEN", "").strip()
    if key_id and api_token:
        try:
            import json, urllib.request
            req = urllib.request.Request(
                f"https://rtc.live.cloudflare.com/v1/turn/keys/{key_id}/credentials/generate-ice-servers",
                data=json.dumps({"ttl": 86400}).encode(),
                headers={"Authorization": f"Bearer {api_token}", "Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=5) as r:
                return {"iceServers": json.loads(r.read())["iceServers"], "turn": True}
        except Exception as e:
            print(f"Cloudflare TURN error: {e}", flush=True)
    urls = [u.strip() for u in os.environ.get("TURN_URLS", "").split(",") if u.strip()]
    if urls:
        servers.append({"urls": urls, "username": os.environ.get("TURN_USERNAME", ""),
                        "credential": os.environ.get("TURN_CREDENTIAL", "")})
    return {"iceServers": servers, "turn": bool(urls)}


@app.get("/api/health")
def health():
    summary = _learner.list_signs()
    mem = _memory.status(learner_summary=summary)
    return {
        "ok": True,
        "device": DEV,
        "default_checkpoint": _default_ckpt,
        "loaded": list(_translators.keys()),
        "idle_seconds": round(max(0.0, time.monotonic() - _last_activity), 1),
        "idle_unload_seconds": _idle_unload_seconds,
        "idle_exit_seconds": _idle_exit_seconds,
        "learned_signs": summary["total_signs"],
        "learned_samples": summary["total_samples"],
        "cognee_active": mem["cognee_active"],
        "memory_events": mem["total_events"],
    }


@app.post("/api/unload")
def api_unload():
    with _lock:
        unloaded = unload_translators()
    return {"ok": True, "unloaded": unloaded}


@app.get("/api/memory/status")
def memory_status(checkpoint: Optional[str] = None):
    return _memory.status(learner_summary=_learner.list_signs(checkpoint=checkpoint))


@app.get("/api/memory/search")
async def memory_search(q: str = "", checkpoint: Optional[str] = None):
    return await _memory.search(query=q, checkpoint=checkpoint)


@app.post("/api/memory/feedback")
async def memory_feedback(request: Request):
    body = await request.json()
    prediction = (body.get("prediction") or "").strip()
    if not prediction:
        return JSONResponse({"error": "prediction is required"}, status_code=400)
    ev = _memory.record_feedback(
        prediction=prediction,
        helpful=bool(body.get("helpful", True)),
        checkpoint=body.get("checkpoint") or _default_ckpt,
        note=body.get("note") or "",
    )
    _memory.schedule_background_sync(checkpoint=ev["checkpoint"])
    return {"ok": True, "event": ev}


@app.post("/api/memory/improve")
async def memory_improve(checkpoint: Optional[str] = None):
    return await _memory.sync_and_improve(run_improve=True, checkpoint=checkpoint)


@app.get("/api/learned")
def list_learned(checkpoint: Optional[str] = None):
    return _learner.list_signs(checkpoint=checkpoint)


@app.get("/api/learned/export")
def export_learned(checkpoint: Optional[str] = None):
    return _learner.export_training_metadata(checkpoint=checkpoint)


@app.post("/api/learned/teach")
async def teach_sign(
    label: str = Form(...),
    checkpoint: str = Form(default="nzsl"),
    frames: Optional[list[UploadFile]] = File(default=None),
    video: Optional[UploadFile] = File(default=None),
):
    if checkpoint not in ("nzsl", "asl", "base"):
        return JSONResponse({"error": "invalid checkpoint"}, status_code=400)
    clean_label = " ".join((label or "").strip().split())
    if not clean_label:
        return JSONResponse({"error": "enter the English word or phrase for this sign"}, status_code=400)

    stack = None
    tmp_path = None
    if frames:
        if len(frames) < 4:
            return JSONResponse({"error": "recording too short — sign for at least 1 second"}, status_code=400)
        stack = await _decode_uploaded_frames(frames)
        if stack is None:
            return JSONResponse({"error": "could not decode camera frames"}, status_code=400)
    elif video is not None:
        suffix = Path(video.filename or "clip.mp4").suffix or ".mp4"
        data = await video.read()
        if len(data) < 500:
            return JSONResponse({"error": "recording too short"}, status_code=400)
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(data)
            tmp_path = Path(tmp.name)
    else:
        return JSONResponse({"error": "provide camera frames or a video file"}, status_code=400)

    def _run_extract():
        with _lock:
            tr = get_translator(checkpoint)
            rgb_stack = stack
            cut_time = 0.0
            if rgb_stack is None:
                rgb_stack, cut_time = tr.extract_video_frames(tmp_path)
            feats, timings, _ = tr.extract_features(rgb_stack, fps=15.0, cut_time=cut_time)
            return feats, timings

    try:
        feats, timings = await asyncio.to_thread(_run_extract)
        if feats is None:
            return JSONResponse(
                {"error": "no hands detected — keep your hands clearly in frame and try again"},
                status_code=400,
            )
        rec = _learner.learn(label=clean_label, feats=feats, checkpoint=checkpoint, source="teach")
        _memory.record_teach(rec)
        _memory.schedule_background_sync(checkpoint=checkpoint)
        return {"ok": True, "sample": rec, "timings": {k: round(v, 2) for k, v in timings.items()}}
    except ValueError as e:
        return JSONResponse({"error": str(e)}, status_code=400)
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


@app.post("/api/learned/correct")
async def correct_sign(request: Request):
    """Save a recently translated clip under the user's corrected English label."""
    body = await request.json()
    clip_id = (body.get("clip_id") or "").strip()
    label = " ".join((body.get("label") or "").strip().split())
    if not clip_id or clip_id not in _recent_clips:
        return JSONResponse({"error": "clip expired — please re-record using Teach Sign"}, status_code=404)
    if not label:
        return JSONResponse({"error": "label is required"}, status_code=400)
    cached = _recent_clips[clip_id]
    ckpt = (body.get("checkpoint") or cached["checkpoint"]).strip().lower()
    try:
        rec = _learner.learn(
            label=label,
            feats=cached["feats"],
            checkpoint=ckpt,
            source="correction",
            original_prediction=cached.get("text"),
        )
        _memory.record_correction(rec, original_prediction=cached.get("text"))
        _memory.schedule_background_sync(checkpoint=ckpt)
        return {"ok": True, "sample": rec}
    except ValueError as e:
        return JSONResponse({"error": str(e)}, status_code=400)


@app.delete("/api/learned/{sample_id}")
def delete_learned_sample(sample_id: str):
    if not _learner.delete_sample(sample_id):
        return JSONResponse({"error": "sample not found"}, status_code=404)
    return {"ok": True, "deleted": sample_id}


@app.delete("/api/learned/label/{label:path}")
def delete_learned_label(label: str, checkpoint: Optional[str] = None):
    count = _learner.delete_label(label, checkpoint=checkpoint)
    if count == 0:
        return JSONResponse({"error": "sign not found"}, status_code=404)
    return {"ok": True, "deleted_count": count, "label": label}


@app.post("/api/translate")
async def translate(
    video: UploadFile = File(...),
    checkpoint: str = Form(default="nzsl"),
):
    if checkpoint not in ("nzsl", "asl", "base"):
        return JSONResponse({"error": "invalid checkpoint"}, status_code=400)
    suffix = Path(video.filename or "clip.mp4").suffix or ".mp4"
    data = await video.read()
    if len(data) < 500:
        return JSONResponse({"error": "recording too short"}, status_code=400)
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(data)
        tmp_path = Path(tmp.name)

    def _run():
        with _lock:
            tr = get_translator(checkpoint)
            text, timings = _call_translate_video(tr, tmp_path)
            return _result(text, timings, checkpoint, tr)

    try:
        return await asyncio.to_thread(_run)
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)
    finally:
        tmp_path.unlink(missing_ok=True)


@app.post("/api/translate_frames")
async def translate_frames(
    frames: list[UploadFile] = File(...),
    checkpoint: str = Form(default="nzsl"),
):
    if checkpoint not in ("nzsl", "asl", "base"):
        return JSONResponse({"error": "invalid checkpoint"}, status_code=400)
    if len(frames) < 4:
        return JSONResponse({"error": "recording too short — sign for at least 1 second"}, status_code=400)
    stack = await _decode_uploaded_frames(frames)
    if stack is None:
        return JSONResponse({"error": "could not decode camera frames"}, status_code=400)

    def _run():
        with _lock:
            tr = get_translator(checkpoint)
            text, timings = _call_translate_frames(tr, stack, fps=15.0)
            return _result(text, timings, checkpoint, tr)

    try:
        return await asyncio.to_thread(_run)
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default=_default_ckpt)
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--idle-unload-seconds", type=float, default=_idle_unload_seconds,
                   help="Unload ML weights after N idle seconds (0 = never, default 600)")
    p.add_argument("--idle-exit-seconds", type=float, default=_idle_exit_seconds,
                   help="Exit server after N idle seconds with no callers (0 = never)")
    p.add_argument("--lazy", action="store_true", help="Do not preload ML weights until first request")
    a = p.parse_args()
    _default_ckpt = a.checkpoint
    _idle_unload_seconds = a.idle_unload_seconds
    _idle_exit_seconds = a.idle_exit_seconds
    if not a.lazy:
        print(f"Preloading checkpoint '{a.checkpoint}' on {DEV}...", flush=True)
        get_translator(a.checkpoint)
    _start_idle_watchdog()
    uvicorn.run(app, host=a.host, port=a.port)
