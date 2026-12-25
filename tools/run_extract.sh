#!/bin/bash
R="$(cd "$(dirname "$0")/.." && pwd)"
export TORCH_HOME="$R/.torch" PYTORCH_ENABLE_MPS_FALLBACK=1
exec "$R/.venv/bin/python" "$R/tools/extract_features.py" "$@"
