#!/usr/bin/env bash
# Double-click this file on macOS to automatically install (first run) and open SmartASL.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

echo "============================================"
echo "  SmartASL — 1-Click Installer & Launcher"
echo "============================================"
echo ""

# 1. Auto-install ffmpeg via Homebrew if missing
if ! command -v ffmpeg >/dev/null 2>&1; then
  if command -v brew >/dev/null 2>&1; then
    echo "Installing ffmpeg via Homebrew..."
    brew install ffmpeg
  else
    echo "Installing Homebrew + ffmpeg..."
    /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
    eval "$(/opt/homebrew/bin/brew shellenv 2>/dev/null || /usr/local/bin/brew shellenv 2>/dev/null || true)"
    brew install ffmpeg
  fi
fi

# 2. Auto-install uv if missing (handles Python 3.10 automatically)
if ! command -v uv >/dev/null 2>&1; then
  echo "Installing uv (fast Python installer)..."
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

# 3. First-run setup (venv + dependencies + AI weights)
if [ ! -x "$ROOT/.venv/bin/python" ] || [ ! -f "$ROOT/shubert-weights/checkpoint-11625/pytorch_model.bin" ]; then
  echo "Running first-time setup (downloads open-source AI model weights)..."
  bash "$ROOT/scripts/setup.sh"
fi

# 4. Pick best available checkpoint
CKPT="base"
[ -f "$ROOT/finetuned/checkpoint-nzsl/pytorch_model.bin" ] && CKPT="nzsl"

PORT=8765
echo ""
echo "Starting SmartASL ($CKPT) on http://127.0.0.1:$PORT ..."
"$ROOT/app/run_app.sh" --checkpoint "$CKPT" --port "$PORT" &
SRV_PID=$!
trap "kill $SRV_PID 2>/dev/null || true" EXIT

for _ in $(seq 1 90); do
  if curl -sf "http://127.0.0.1:$PORT/api/health" >/dev/null 2>&1; then
    break
  fi
  sleep 1
done

open "http://127.0.0.1:$PORT"
echo ""
echo "SmartASL is open in your browser! Keep this window open while using it."
echo "Press Ctrl+C to stop."
wait "$SRV_PID"
