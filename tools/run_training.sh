#!/bin/bash
# Full ASL training on a 16 GB Mac. Carries on where it stopped, and retries twice after an error.
#   nohup caffeinate -i nice -n 10 tools/run_training.sh > results/train_asl.log 2>&1 &
cd "$(dirname "$0")/.." || exit 1
export TORCH_HOME="$PWD/.torch" PYTORCH_ENABLE_MPS_FALLBACK=1
progress=finetuned/checkpoint-asl-full-work/progress.json

if pgrep -f "tools/train_asl.py" > /dev/null; then
  echo "STOPPED: training is already running"
  exit 1
fi
for attempt in 1 2 3; do
  free_gb=$(df -Pk . | awk 'NR==2 {print int($4 / 1048576)}')
  if [ "$free_gb" -lt 12 ]; then
    echo "STOPPED: only ${free_gb} GB of disk is free"
    exit 1
  fi
  resume=""
  [ -f "$progress" ] && resume="--resume"
  echo "ATTEMPT $attempt started $(date)"
  if .venv/bin/python -u tools/train_asl.py --clips-per-process 25 $resume "$@"; then
    echo "FULL RUN DONE $(date)"
    exit 0
  fi
  echo "ATTEMPT $attempt failed $(date)"
  pkill -f "tools/train_asl.py"
  sleep 20
done
echo "STOPPED: failed three times"
exit 1
