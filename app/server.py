"""Mobile-first Sign Language -> Text & Speech FastAPI server (iPhone Safari PWA).

Usage:
  ./app/run_app.sh [--checkpoint nzsl] [--port 8765]
"""
import argparse, os, sys, tempfile, threading
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "shubert-demo"), str(ROOT / "vendor/fairseq-0.12.2")]

from fastapi import FastAPI, File, Form, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse, Response
from starlette.concurrency import run_in_threadpool
import asyncio, json, time, uuid
import uvicorn

from push_store import open_store
from sign2speech import Translator, DEV

app = FastAPI(title="NZSL / ASL Sign-to-Speech")
_lock = threading.Lock()
_translators = {}
_rooms: dict[str, dict[str, WebSocket]] = {}  # room -> {client id: socket}
_lobby: dict[str, WebSocket] = {}
_rings: dict[str, dict] = {}  # caller -> {"id", "to", "room", "expires", "answer"}
_RING_TTL = 50  # seconds; slightly longer than the 45 s the caller's screen rings for
_push_store = open_store()
_default_ckpt = os.environ.get("SIGN_CHECKPOINT", "nzsl")
_vapid_private = os.environ.get("VAPID_PRIVATE_KEY", "").strip()
_vapid_subject = os.environ.get("VAPID_SUBJECT", "mailto:support@trendi.nz")


def _public_key(private_key: str) -> str:
    """The public half of the alert key, which browsers need in order to sign up."""
    if not private_key:
        return ""
    import base64
    from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat
    from py_vapid import Vapid
    point = Vapid.from_string(private_key).public_key.public_bytes(Encoding.X962, PublicFormat.UncompressedPoint)
    return base64.urlsafe_b64encode(point).decode().rstrip("=")


_vapid_public = _public_key(_vapid_private)


def _send_web_push(target: str, caller: str, room: str) -> bool:
    """Alert every device this person signed up. False if there are none."""
    if not _vapid_private:
        return False
    try:
        subs = _push_store.find(target)
    except Exception as e:
        print(f"Could not look up call alerts for {target}: {e}", flush=True)
        return False
    payload = json.dumps({
        "title": f"SmartASL Call from {caller}",
        "body": "Tap to join video call & live signing",
        "url": f"/call/{room}",
    })

    def _run(sub: dict):
        from pywebpush import WebPushException, webpush
        try:
            webpush(
                subscription_info=sub,
                data=payload,
                vapid_private_key=_vapid_private,
                vapid_claims={"sub": _vapid_subject},
                headers={"Urgency": "high"},  # wake a sleeping phone now, not at its next check
                ttl=60,
                timeout=10,
            )
        except WebPushException as e:
            if e.response is not None and e.response.status_code in (404, 410):
                _push_store.remove(sub)  # alerts were turned off or the app was removed
            else:
                print(f"WebPush error for {target}: {e}", flush=True)
        except Exception as e:
            print(f"WebPush error for {target}: {e}", flush=True)

    for sub in subs:
        threading.Thread(target=_run, args=(sub,), daemon=True).start()
    return bool(subs)


def get_translator(ckpt: str) -> Translator:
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


async def _lobby_send(user: str, msg: dict) -> bool:
    """Send to someone on the home screen. False if they are not connected."""
    sock = _lobby.get(user)
    if sock is None:
        return False
    try:
        await sock.send_json(msg)
        return True
    except Exception:
        if _lobby.get(user) is sock:
            _lobby.pop(user, None)
        return False


def _live_ring(caller: str) -> dict | None:
    ring = _rings.get(caller)
    if ring and ring["expires"] < time.monotonic():
        _rings.pop(caller, None)
        return None
    return ring


async def _answer_ring(caller: str, msg: dict):
    """Tell the caller the outcome, or keep it until their connection is back."""
    if await _lobby_send(caller, msg):
        _rings.pop(caller, None)
    else:
        _rings[caller]["answer"] = msg


_alert_tasks: set[asyncio.Task] = set()  # asyncio itself only keeps weak references


async def _alert_phones(target: str, caller: str, room: str, delivered: bool):
    pushed = await run_in_threadpool(_send_web_push, target, caller, room)
    if not delivered and not pushed:
        await _lobby_send(caller, {"type": "unavailable", "from": target})


async def _deliver_missed(user: str):
    """Rings and answers that happened while this person was reconnecting."""
    for caller in list(_rings):
        ring = _live_ring(caller)
        if not ring:
            continue
        if ring["answer"]:
            if caller == user:
                await _answer_ring(caller, ring["answer"])
        elif ring["to"] == user:
            await _lobby_send(user, {"type": "ring", "id": ring["id"], "to": user, "room": ring["room"], "from": caller})


@app.websocket("/ws/lobby/{username}")
async def lobby_ws(ws: WebSocket, username: str):
    key = username.strip().lower()
    await ws.accept()
    _lobby[key] = ws

    async def broadcast_online():
        users = sorted(_lobby.keys())
        for u in list(_lobby):
            await _lobby_send(u, {"type": "online", "users": users})

    try:
        await broadcast_online()
        await _deliver_missed(key)
        while True:
            msg = await ws.receive_json()
            t = msg.get("type")
            target = (msg.get("to") or "").strip().lower()
            if t == "ping":
                await ws.send_json({"type": "pong"})
            elif t == "ring" and target:
                room = msg.get("room") or key
                _rings[key] = {"id": msg.get("id"), "to": target, "room": room,
                               "expires": time.monotonic() + _RING_TTL, "answer": None}
                delivered = await _lobby_send(target, {**msg, "room": room, "from": key})
                # In the background, so a slow lookup can't hold up the caller's Cancel.
                task = asyncio.create_task(_alert_phones(target, key, room, delivered))
                _alert_tasks.add(task)
                task.add_done_callback(_alert_tasks.discard)
            elif t == "cancel" and target:
                _rings.pop(key, None)
                await _lobby_send(target, {**msg, "from": key})
            elif t in ("accept", "decline") and target:
                ring = _live_ring(target)
                if ring and ring["to"] == key:
                    await _answer_ring(target, {**msg, "room": ring["room"], "from": key})
    except WebSocketDisconnect:
        pass
    finally:
        if _lobby.get(key) is ws:
            _lobby.pop(key, None)
            await broadcast_online()


@app.websocket("/ws/call/{room}")
async def call_ws(ws: WebSocket, room: str):
    await ws.accept()
    # Each open call page has its own id, so a reconnect replaces that page's old
    # socket instead of looking like an extra person.
    cid = ws.query_params.get("cid") or uuid.uuid4().hex
    peers = _rooms.setdefault(room, {})
    peers[cid] = ws

    async def send_others(text: str):
        for other, sock in list(peers.items()):
            if other != cid:
                try:
                    await sock.send_text(text)
                except Exception:
                    if peers.get(other) is sock:
                        peers.pop(other, None)

    async def broadcast_count():
        for other, sock in list(peers.items()):
            try:
                await sock.send_json({"type": "peer_count", "count": len(peers)})
            except Exception:
                if peers.get(other) is sock:
                    peers.pop(other, None)

    try:
        await send_others(json.dumps({"type": "peer_joined", "id": cid}))
        await broadcast_count()
        # Someone who opens the call from a phone alert or link never taps Accept,
        # so joining the room is what tells the waiting caller.
        for caller in list(_rings):
            ring = _live_ring(caller)
            if ring and ring["room"] == room and not ring["answer"]:
                await _answer_ring(caller, {"type": "accept", "room": room, "from": ring["to"]})
        while True:
            data = await ws.receive_text()
            if data == '{"type":"ping"}':
                await ws.send_text('{"type":"pong"}')
            else:
                await send_others(data)
    except WebSocketDisconnect:
        pass
    finally:
        if peers.get(cid) is ws:
            peers.pop(cid, None)
            await broadcast_count()
        if not peers and _rooms.get(room) is peers:
            _rooms.pop(room, None)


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
    if not str(sub.get("endpoint") or "").startswith("https://") or not isinstance(sub.get("keys"), dict):
        return JSONResponse({"error": "invalid subscription"}, status_code=400)
    try:
        await run_in_threadpool(_push_store.save, user, sub)
    except Exception as e:
        print(f"Could not save call alerts for {user}: {e}", flush=True)
        return JSONResponse({"error": "could not save call alerts, please try again"}, status_code=503)
    return {"ok": True, "username": user}


@app.get("/api/health")
def health():
    return {"ok": True, "device": DEV, "default_checkpoint": _default_ckpt, "loaded": list(_translators.keys())}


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
    try:
        with _lock:
            tr = get_translator(checkpoint)
            text, timings = tr(tmp_path)
        return {"text": text, "timings": timings, "checkpoint": checkpoint}
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)
    finally:
        tmp_path.unlink(missing_ok=True)


@app.post("/api/translate_frames")
async def translate_frames(
    frames: list[UploadFile] = File(...),
    checkpoint: str = Form(default="nzsl"),
):
    import cv2
    import numpy as np
    if checkpoint not in ("nzsl", "asl", "base"):
        return JSONResponse({"error": "invalid checkpoint"}, status_code=400)
    if len(frames) < 4:
        return JSONResponse({"error": "recording too short — sign for at least 1 second"}, status_code=400)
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
        return JSONResponse({"error": "could not decode camera frames"}, status_code=400)
    try:
        stack = np.stack(imgs, axis=0)
        with _lock:
            tr = get_translator(checkpoint)
            text, timings = tr.translate_frames(stack, fps=12.0)
        return {"text": text, "timings": timings, "checkpoint": checkpoint}
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default=_default_ckpt)
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8765)
    a = p.parse_args()
    _default_ckpt = a.checkpoint
    print(f"Preloading checkpoint '{a.checkpoint}' on {DEV}...", flush=True)
    get_translator(a.checkpoint)
    uvicorn.run(app, host=a.host, port=a.port)
