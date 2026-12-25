#!/usr/bin/env bash
# Start SmartASL and expose an instant HTTPS URL for iPhone / Android Safari/Chrome.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PORT="${PORT:-8765}"
CKPT="${1:-nzsl}"

if [ "$CKPT" = "nzsl" ] && [ ! -f "$ROOT/finetuned/checkpoint-nzsl/pytorch_model.bin" ]; then
  echo "Note: finetuned/checkpoint-nzsl not found; falling back to 'base' SHuBERT checkpoint."
  CKPT="base"
fi

"$ROOT/app/run_app.sh" --checkpoint "$CKPT" --port "$PORT" &
SRV_PID=$!
trap "kill $SRV_PID 2>/dev/null || true" EXIT

echo "Waiting for SmartASL server on port $PORT..."
for _ in $(seq 1 60); do
  if curl -sf "http://127.0.0.1:$PORT/api/health" >/dev/null 2>&1; then
    break
  fi
  sleep 1
done

if command -v cloudflared >/dev/null 2>&1; then
  echo "Starting Cloudflare HTTPS tunnel — open the https://*.trycloudflare.com URL on your iPhone or Android:"
  cloudflared tunnel --url "http://127.0.0.1:$PORT"
else
  echo "SmartASL is running at: http://127.0.0.1:$PORT"
  echo "For iPhone/Android camera access over HTTPS, install cloudflared (brew install cloudflared) or use Tailscale Serve."
  wait "$SRV_PID"
fi
