"""Extract SHuBERT 4-stream features (.npz, float16) for FLEURS-ASL or NZSL.

Usage:
  tools/run_extract.sh --dataset asl --split si_train --limit 200
  tools/run_extract.sh --dataset nzsl --limit 300
  tools/run_extract.sh --dataset asl --shard 0/3     # one of three parallel workers

To extract every ASL clip with parallel workers, use tools/extract_all.py.
A clip that cannot be processed gets a <example_id>.failed file, so it is not
retried forever. Delete that file to try the clip again.
"""
import argparse, json, os, subprocess, sys, tempfile, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "shubert-demo"), str(ROOT / "vendor/fairseq-0.12.2")]
import numpy as np
import torch

_load = torch.load
def _safe_load(*a, **k):
    k["weights_only"] = True
    return _load(*a, **k)
torch.load = _safe_load

import decord
from body_features import process_pose_landmarks
from crop_face import FaceExtractor
from crop_hands import HandExtractor
from dinov2_features import DINOEmbedder
from kpe_mediapipe import video_holistic

W = ROOT / "shubert-weights"
DEV = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")


def extract_one(hand_emb, face_emb, video_path: Path, start=None, end=None):
    with tempfile.TemporaryDirectory() as d:
        clip = f"{d}/c.mp4"
        cut = (["-ss", str(start)] if start is not None else []) + (
            ["-t", str(end - (start or 0))] if end is not None else [])
        subprocess.run(
            ["ffmpeg", "-v", "error", "-y", *cut, "-i", str(video_path), "-an",
             "-vf", "fps=15,scale=-2:min(720\\,ih)", "-crf", "16", clip],
            stdin=subprocess.DEVNULL,
            check=True,
        )
        frames = decord.VideoReader(clip)[:].asnumpy()
    if len(frames) < 3:
        return None
    lm = video_holistic(
        video_input=frames,
        face_model_path=str(W / "face_landmarker_v2_with_blendshapes.task"),
        hand_model_path=str(W / "hand_landmarker.task"),
    )
    left, right = HandExtractor().extract_hand_frames(frames, lm)
    face = FaceExtractor().extract_face_frames(frames, lm)
    return {
        "face_features": np.asarray(face_emb.extract_embeddings_from_frames(face), dtype=np.float16),
        "left_hand_features": np.asarray(hand_emb.extract_embeddings_from_frames(left), dtype=np.float16),
        "right_hand_features": np.asarray(hand_emb.extract_embeddings_from_frames(right), dtype=np.float16),
        "pose_features": np.asarray(process_pose_landmarks(lm), dtype=np.float16),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=["asl", "nzsl"], required=True)
    p.add_argument("--split", default="all", help="For asl: si_train, si_val, si_test, all")
    p.add_argument("--limit", type=int, default=0, help="0 = no limit")
    p.add_argument("--batch-max", type=int, default=0, help="Stop after N new clips (for OOM-safe looping)")
    p.add_argument("--shard", default="0/1", help="i/n: only process every n-th clip, starting at i")
    p.add_argument("--device", default=DEV)
    a = p.parse_args()
    shard, shards = (int(x) for x in a.shard.split("/"))
    if not 0 <= shard < shards:
        p.error("--shard must be i/n with 0 <= i < n")

    if a.dataset == "asl":
        base = ROOT / "fleurs-asl" / "fleurs-asl-v1"
        rows = json.loads((base / "metadata.json").read_text())
        if a.split != "all":
            sp = a.split.replace("si_", "")
            rows = [r for r in rows if r.get("si_split") == sp]
        out_dir = ROOT / "features" / "asl"
    else:
        base = ROOT / "nzsl-sentences"
        rows = json.loads((base / "metadata.json").read_text())
        out_dir = ROOT / "features" / "nzsl"

    if a.limit > 0:
        rows = rows[: a.limit]
    rows = rows[shard::shards]
    out_dir.mkdir(parents=True, exist_ok=True)

    def mark_failed(row, reason):
        (out_dir / f"{row['example_id']}.failed").write_text(reason + "\n")
        print(f"  FAIL {row['example_id']}: {reason}", flush=True)

    todo = [r for r in rows if not (out_dir / f"{r['example_id']}.npz").exists()
            and not (out_dir / f"{r['example_id']}.failed").exists()]
    print(f"[{a.dataset}] total={len(rows)}, already_done={len(rows)-len(todo)}, todo={len(todo)}", flush=True)
    if not todo:
        return
    if a.batch_max > 0:
        todo = todo[: a.batch_max]

    hand_emb = DINOEmbedder(str(W / "dinov2hand.pth"), 32, a.device)
    face_emb = DINOEmbedder(str(W / "dinov2face.pth"), 32, a.device)

    t0 = time.time()
    ok, fail = 0, 0
    for i, r in enumerate(todo, 1):
        vid = base / "videos" / r["video_name"]
        if not vid.exists():
            fail += 1
            mark_failed(r, f"video not found: {vid.name}")
            continue
        try:
            feats = extract_one(hand_emb, face_emb, vid, r.get("start_time_sec"), r.get("end_time_sec"))
            if feats is None:
                fail += 1
                mark_failed(r, "fewer than 3 frames")
                continue
            # Write then rename, so an interrupted run never leaves a broken .npz behind.
            tmp = out_dir / f".{r['example_id']}.tmp.npz"
            np.savez_compressed(tmp, **feats)
            os.replace(tmp, out_dir / f"{r['example_id']}.npz")
            ok += 1
        except Exception as e:
            fail += 1
            mark_failed(r, f"{type(e).__name__}: {e}")
        if i % 10 == 0 or i == len(todo):
            elapsed = time.time() - t0
            rate = i / max(elapsed, 0.1)
            eta = (len(todo) - i) / max(rate, 1e-6)
            print(f"  [{i}/{len(todo)}] ok={ok} fail={fail} ({elapsed:.0f}s elapsed, ETA {eta/60:.1f}m)", flush=True)


if __name__ == "__main__":
    main()
