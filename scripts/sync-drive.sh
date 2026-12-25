#!/usr/bin/env bash
# Sync SmartASL large checkpoints & datasets to your 5 TB Google Drive via rclone.
# First-time auth (if token expired): rclone config reconnect gdrive:
set -euo pipefail
REMOTE="${RCLONE_REMOTE:-gdrive:SmartASL}"
SRC="${1:-$HOME/work-staging/sign-language}"

echo "Syncing fine-tuned checkpoints & report -> $REMOTE/finetuned/"
rclone copy "$SRC/finetuned" "$REMOTE/finetuned" --progress

if [ -d "$SRC/nzsl-sentences" ]; then
  echo "Syncing NZSL sentences -> $REMOTE/datasets/nzsl-sentences/"
  rclone copy "$SRC/nzsl-sentences" "$REMOTE/datasets/nzsl-sentences" --progress
fi

echo "Done! Checkpoints & datasets are backed up to $REMOTE"
