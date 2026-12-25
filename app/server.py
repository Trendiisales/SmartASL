"""Mobile-first Sign Language -> Text & Speech FastAPI server (iPhone Safari PWA).

Usage:
  ./app/run_app.sh [--checkpoint nzsl] [--port 8765]
"""
import argparse, os, sys, tempfile, threading
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "shubert-demo"), str(ROOT / "vendor/fairseq-0.12.2")]

from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
import uvicorn

from sign2speech import Translator, DEV

app = FastAPI(title="NZSL / ASL Sign-to-Speech")
_lock = threading.Lock()
_translators = {}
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
