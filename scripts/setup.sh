#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

echo "=== SmartASL Setup (macOS / Linux) ==="

if ! command -v ffmpeg >/dev/null 2>&1; then
  echo "ERROR: ffmpeg is required. Install with: brew install ffmpeg (macOS) or sudo apt install ffmpeg (Ubuntu/Debian)"
  exit 1
fi

if command -v uv >/dev/null 2>&1; then
  uv venv --python 3.10 .venv
  PIP="uv pip install --python .venv/bin/python"
else
  python3.10 -m venv .venv 2>/dev/null || python3 -m venv .venv
  PIP=".venv/bin/python -m pip install"
fi

echo "Installing Python dependencies..."
$PIP 'numpy>=1.24,<2' 'torch>=2.2,<2.5' 'torchvision>=0.17,<0.20' \
     'transformers==4.30.2' 'accelerate>=0.30' 'mediapipe==0.10.21' \
     eva-decord opencv-python-headless scipy einops sacrebleu pillow tqdm \
     fastapi uvicorn python-multipart

.venv/bin/python -m pip install -q --no-deps 'omegaconf==2.0.6' 'hydra-core==1.0.7' 'antlr4-python3-runtime==4.8' bitarray PyYAML regex

echo "Downloading SHuBERT MIT base weights + fairseq source..."
.venv/bin/python tools/download_weights.py

chmod +x app/run_app.sh tools/run.sh tools/run_extract.sh scripts/start_phone.sh 2>/dev/null || true
echo ""
echo "Setup complete! Start SmartASL with:"
echo "  ./app/run_app.sh --checkpoint base --port 8765"
echo "  (Use --checkpoint nzsl or --checkpoint asl if you have fine-tuned checkpoints in finetuned/)"
