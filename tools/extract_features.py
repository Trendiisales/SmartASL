"""Extract SHuBERT 4-stream features (.npz, float16) for FLEURS-ASL or NZSL.

Usage:
  tools/run_extract.sh --dataset asl --split si_train --limit 200
  tools/run_extract.sh --dataset nzsl --limit 300
"""
import argparse, json, subprocess, sys, tempfile, time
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
DEV = "mps" if torch.backends.mps.is_available() else "cpu"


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
    p.add_argument("--device", default=DEV)
    a = p.parse_args()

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
    out_dir.mkdir(parents=True, exist_ok=True)

    todo = [r for r in rows if not (out_dir / f"{r['example_id']}.npz").exists()]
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
            continue
        try:
            feats = extract_one(hand_emb, face_emb, vid, r.get("start_time_sec"), r.get("end_time_sec"))
            if feats is None:
                fail += 1
                continue
            np.savez_compressed(out_dir / f"{r['example_id']}.npz", **feats)
            ok += 1
        except Exception as e:
            fail += 1
            print(f"  FAIL {r['example_id']}: {e}", flush=True)
        if i % 10 == 0 or i == len(todo):
            elapsed = time.time() - t0
            rate = i / max(elapsed, 0.1)
            eta = (len(todo) - i) / max(rate, 1e-6)
            print(f"  [{i}/{len(todo)}] ok={ok} fail={fail} ({elapsed:.0f}s elapsed, ETA {eta/60:.1f}m)", flush=True)


if __name__ == "__main__":
    main()
