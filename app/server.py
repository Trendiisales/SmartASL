"""Mobile-first Sign Language -> Text & Speech FastAPI server (iPhone Safari PWA).

Usage:
  ./app/run_app.sh [--checkpoint nzsl] [--port 8765]
"""
import argparse, asyncio, os, sys, tempfile, threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "shubert-demo"), str(ROOT / "vendor/fairseq-0.12.2")]

from fastapi import FastAPI, File, Form, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse, Response
import uvicorn

from sign2speech import Translator, DEV

app = FastAPI(title="NZSL / ASL Sign-to-Speech")
# All model work (loading and translating) runs on this one thread. That keeps the event loop
# free for calls, and overlapping requests queue so the model never runs twice at once.
_model_thread = ThreadPoolExecutor(max_workers=1, thread_name_prefix="translate")
_translators = {}
_rooms: dict[str, set[WebSocket]] = {}
_lobby: dict[str, WebSocket] = {}
_push_subs: dict[str, dict] = {}
_default_ckpt = os.environ.get("SIGN_CHECKPOINT", "nzsl")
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


def get_translator(ckpt: str) -> Translator:
    if ckpt not in _translators:
        _translators[ckpt] = Translator(DEV, ckpt)
    return _translators[ckpt]


async def _on_model_thread(fn, *args):
    return await asyncio.get_running_loop().run_in_executor(_model_thread, fn, *args)


def _translate_video(data: bytes, suffix: str, checkpoint: str):
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(data)
        tmp_path = Path(tmp.name)
    try:
        return get_translator(checkpoint)(tmp_path)
    finally:
        tmp_path.unlink(missing_ok=True)


def _decode_frames(raws: list[bytes]) -> list:
    import cv2
    import numpy as np
    imgs = []
    target_shape = None
    for raw in raws:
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
    return imgs


def _translate_images(imgs: list, checkpoint: str):
    import numpy as np
    stack = np.stack(imgs, axis=0)
    return get_translator(checkpoint).translate_frames(stack, fps=12.0)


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
    _lobby[key] = ws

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
    _push_subs[user] = sub
    return {"ok": True, "username": user}


@app.post("/api/push/ring")
async def push_ring(request: Request):
    body = await request.json()
    target = (body.get("to") or "").strip().lower()
    caller = (body.get("from") or "Someone").strip()
    room = (body.get("room") or target or "call").strip()
    sent = _send_web_push(target, caller, room) if target else False
    return {"ok": True, "push_sent": sent}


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
    try:
        text, timings = await _on_model_thread(_translate_video, data, suffix, checkpoint)
        return {"text": text, "timings": timings, "checkpoint": checkpoint}
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)


@app.post("/api/translate_frames")
async def translate_frames(
    frames: list[UploadFile] = File(...),
    checkpoint: str = Form(default="nzsl"),
):
    if checkpoint not in ("nzsl", "asl", "base"):
        return JSONResponse({"error": "invalid checkpoint"}, status_code=400)
    if len(frames) < 4:
        return JSONResponse({"error": "recording too short — sign for at least 1 second"}, status_code=400)
    raws = [raw for f in frames[:150] if (raw := await f.read())]
    imgs = await _on_model_thread(_decode_frames, raws)
    if len(imgs) < 4:
        return JSONResponse({"error": "could not decode camera frames"}, status_code=400)
    try:
        text, timings = await _on_model_thread(_translate_images, imgs, checkpoint)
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
    _model_thread.submit(get_translator, a.checkpoint).result()
    uvicorn.run(app, host=a.host, port=a.port)
