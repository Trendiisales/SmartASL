"""ASL video -> English text -> speech, fully local (SHuBERT + ByT5 + macOS `say`).

Usage (from anywhere):
  tools/run.sh clip.mp4 [--start S --end S] [--speak out.aiff]
  tools/run.sh --bench N [--seed 1]     N FLEURS-ASL test sentences, results in results/
"""
import argparse, json, random, subprocess, sys, tempfile, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "shubert-demo"), str(ROOT / "vendor/fairseq-0.12.2")]
import numpy as np
import torch

_load = torch.load
def _safe_load(*a, **k):  # downloaded pickles: tensors only, never run embedded code
    k["weights_only"] = True
    return _load(*a, **k)
torch.load = _safe_load

import decord
from body_features import process_pose_landmarks
from crop_face import FaceExtractor
from crop_hands import HandExtractor
from dinov2_features import DINOEmbedder
from inference import SignLanguageByT5ForConditionalGeneration
from kpe_mediapipe import HolisticDetector, video_holistic
from transformers import ByT5Tokenizer

W = ROOT / "shubert-weights"
DEV = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")


class Translator:
    def __init__(self, dev=DEV, checkpoint=None):
        self.dev = dev
        self.length_penalty = 1.1 if checkpoint == "asl" else 1.0
        self.hand = DINOEmbedder(str(W / "dinov2hand.pth"), 32, dev)
        self.face = DINOEmbedder(str(W / "dinov2face.pth"), 32, dev)
        ckpt_map = {
            "base": W / "checkpoint-11625",
            "asl": ROOT / "finetuned" / "checkpoint-asl",
            "nzsl": ROOT / "finetuned" / "checkpoint-nzsl",
        }
        ckpt_path = ckpt_map.get(checkpoint or "base", Path(checkpoint)) if checkpoint else ckpt_map["base"]
        self.model, info = SignLanguageByT5ForConditionalGeneration.from_pretrained(
            str(ckpt_path), output_loading_info=True)
        missing = [k for k in info["missing_keys"] if k != "decoder.embed_tokens.weight"]
        assert not missing, missing[:5]
        self.model.tie_weights()
        self.model.to(dev).eval()
        self.tok = ByT5Tokenizer.from_pretrained(str(W / "byt5_base"))
        self.holistic = HolisticDetector(
            face_model_path=str(W / "face_landmarker_v2_with_blendshapes.task"),
            hand_model_path=str(W / "hand_landmarker.task"),
        )

    def translate_frames(self, frames: np.ndarray, fps: float = 15.0, cut_time: float = 0.0):
        t = {"cut": cut_time}
        t0 = time.time() - cut_time
        t1 = time.time()
        lm = self.holistic.process_video(video_input=frames, save_results=False)
        t["landmarks"] = time.time() - t1; t1 = time.time()
        hand_frames = sum(1 for v in lm.values() if isinstance(v, dict) and v.get("hand_landmarks"))
        self.last_confidence = None
        if hand_frames < 2:
            t["features"] = 0.0
            t["translate"] = 0.0
            t["video_seconds"] = len(frames) / fps
            t["total"] = time.time() - t0
            return "", {k: round(v, 1) for k, v in t.items()}
        left, right = HandExtractor().extract_hand_frames(frames, lm)
        face = FaceExtractor().extract_face_frames(frames, lm)
        feats = dict(face_features=self.face.extract_embeddings_from_frames(face),
                     left_hand_features=self.hand.extract_embeddings_from_frames(left),
                     right_hand_features=self.hand.extract_embeddings_from_frames(right),
                     pose_features=process_pose_landmarks(lm))
        t["features"] = time.time() - t1; t1 = time.time()
        feats = {k: torch.tensor(np.asarray(v), dtype=torch.float32)[None].to(self.dev) for k, v in feats.items()}
        with torch.no_grad():
            out = self.model.generate(**feats, max_length=512, num_beams=5, length_penalty=self.length_penalty, early_stopping=True,
                                      pad_token_id=self.tok.pad_token_id, eos_token_id=self.tok.eos_token_id,
                                      output_scores=True, return_dict_in_generate=True)
        t["translate"] = time.time() - t1
        t["video_seconds"] = len(frames) / fps
        t["total"] = time.time() - t0
        # Beam score = length-normalised log-probability of the output; exp() gives the
        # geometric-mean probability per byte, shown to users as a rough confidence.
        self.last_confidence = round(float(torch.exp(out.sequences_scores[0]).item()), 3)
        return self.tok.decode(out.sequences[0], skip_special_tokens=True), {k: round(v, 1) for k, v in t.items()}

    def __call__(self, video, start=None, end=None):
        t0 = time.time()
        with tempfile.TemporaryDirectory() as d:
            clip = f"{d}/c.mp4"
            cut = (["-ss", str(start)] if start is not None else []) + (
                ["-t", str(end - (start or 0))] if end is not None else [])
            subprocess.run(["ffmpeg", "-v", "error", "-y", *cut, "-i", str(video), "-an",
                            "-vf", "fps=15,scale=-2:min(720\\,ih)", "-crf", "16", clip], check=True)
            frames = decord.VideoReader(clip)[:].asnumpy()
        return self.translate_frames(frames, fps=15.0, cut_time=time.time() - t0)


def bench(tr, n, seed):
    from sacrebleu import corpus_bleu, corpus_chrf
    base = next((ROOT / "fleurs-asl").glob("**/metadata.json")).parent
    rows = [r for r in json.loads((base / "metadata.json").read_text()) if r["zs_split"] == "test"]
    picked = pick(rows, n, seed)
    out = ROOT / "results"; out.mkdir(exist_ok=True)
    res = []
    for r in picked:
        hyp, t = tr(base / "videos" / r["video_name"], r["start_time_sec"], r["end_time_sec"])
        res.append(dict(id=r["example_id"], signer=r["signer"], reference=r["eng"], output=hyp, seconds=t))
        print(json.dumps(res[-1], indent=1), flush=True)
    h, g = [x["output"] for x in res], [[x["reference"] for x in res]]
    summary = dict(n=n, seed=seed, device=tr.dev, bleu=round(corpus_bleu(h, g).score, 1), chrf=round(corpus_chrf(h, g).score, 1),
                   compute_per_video_second=round(sum(x["seconds"]["total"] for x in res) / sum(x["seconds"]["video_seconds"] for x in res), 2))
    (out / f"bench_n{n}_seed{seed}.json").write_text(json.dumps(dict(summary=summary, rows=res), indent=1))
    print("SUMMARY", summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("video", nargs="?"); p.add_argument("--start", type=float); p.add_argument("--end", type=float)
    p.add_argument("--speak"); p.add_argument("--bench", type=int); p.add_argument("--seed", type=int, default=1)
    p.add_argument("--device", default=DEV)
    p.add_argument("--checkpoint", default="base", help="base, asl, nzsl, or path to checkpoint dir")
    a = p.parse_args()
    if not a.video and not a.bench: p.error("give a video or --bench N")
    tr = Translator(a.device, a.checkpoint)
    if a.bench: bench(tr, a.bench, a.seed)
    if a.video:
        text, t = tr(a.video, a.start, a.end)
        print("TEXT:", text); print("TIMES:", t)
        if a.speak: subprocess.run(["say", "-o", a.speak, text], check=True); print("SPEECH:", a.speak)
