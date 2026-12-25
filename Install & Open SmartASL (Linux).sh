#!/usr/bin/env bash
# 1-Click installer & launcher for Linux.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

if [ ! -x "$ROOT/.venv/bin/python" ] || [ ! -f "$ROOT/shubert-weights/checkpoint-11625/pytorch_model.bin" ]; then
  bash "$ROOT/scripts/setup.sh"
fi

CKPT="base"
[ -f "$ROOT/finetuned/checkpoint-nzsl/pytorch_model.bin" ] && CKPT="nzsl"

PORT=8765
"$ROOT/app/run_app.sh" --checkpoint "$CKPT" --port "$PORT" &
SRV_PID=$!
trap "kill $SRV_PID 2>/dev/null || true" EXIT

for _ in $(seq 1 90); do
  curl -sf "http://127.0.0.1:$PORT/api/health" >/dev/null 2>&1 && break
  sleep 1
done

xdg-open "http://127.0.0.1:$PORT" >/dev/null 2>&1 || true
echo "SmartASL is running at http://127.0.0.1:$PORT (Press Ctrl+C to stop)"
wait "$SRV_PID"
