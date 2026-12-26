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
import uvicorn

from sign2speech import Translator, DEV

app = FastAPI(title="NZSL / ASL Sign-to-Speech")
_lock = threading.Lock()
_translators = {}
_rooms: dict[str, set[WebSocket]] = {}
_lobby: dict[str, WebSocket] = {}
_default_ckpt = os.environ.get("SIGN_CHECKPOINT", "nzsl")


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
            if t in ("ring", "accept", "decline") and target in _lobby:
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
