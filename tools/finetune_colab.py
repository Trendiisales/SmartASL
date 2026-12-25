"""Two-stage SHuBERT + ByT5 fine-tuning on Colab T4 GPU:
  Stage 1: Fine-tune on FLEURS-ASL (ASL basis)
  Stage 2: Fine-tune on NZSL starting from Stage 1 ASL checkpoint

Expects /content/work/ to contain:
  - shubert-demo/ (inference.py, shubert.py, ...)
  - vendor/fairseq-0.12.2/
  - shubert-weights/ (checkpoint-11625/, byt5_base/)
  - features/asl/*.npz + asl_meta.json
  - features/nzsl/*.npz + nzsl_meta.json
"""
import argparse, copy, dataclasses, json, os, random, sys, time
from pathlib import Path

# Python 3.11+ compatibility shim for fairseq==0.12.2 mutable dataclass defaults
_orig_get_field = dataclasses._get_field
def _compat_get_field(cls, a_name, a_type, kw_only):
    try:
        return _orig_get_field(cls, a_name, a_type, kw_only)
    except ValueError as e:
        if "mutable default" in str(e):
            val = getattr(cls, a_name)
            setattr(cls, a_name, dataclasses.field(default_factory=lambda v=val: copy.deepcopy(v)))
            f = _orig_get_field(cls, a_name, a_type, kw_only)
            f.default = val
            return f
        raise
dataclasses._get_field = _compat_get_field

WORK = Path("/content/work")
sys.path[:0] = [str(WORK / "shubert-demo"), str(WORK / "vendor/fairseq-0.12.2")]

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import ByT5Tokenizer
from sacrebleu import corpus_bleu, corpus_chrf

# Safe torch.load
_orig_load = torch.load
def _safe_load(*a, **k):
    k["weights_only"] = True
    return _orig_load(*a, **k)
torch.load = _safe_load

from inference import SignLanguageByT5ForConditionalGeneration


class SignFeatureDataset(Dataset):
    def __init__(self, items, feat_dir: Path, max_frames: int = 300):
        self.items = [it for it in items if (feat_dir / f"{it['example_id']}.npz").exists()]
        self.feat_dir = feat_dir
        self.max_frames = max_frames

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        it = self.items[idx]
        z = np.load(self.feat_dir / f"{it['example_id']}.npz")
        return {
            "id": it["example_id"],
            "eng": it["eng"],
            "face": z["face_features"][: self.max_frames].astype(np.float32),
            "left": z["left_hand_features"][: self.max_frames].astype(np.float32),
            "right": z["right_hand_features"][: self.max_frames].astype(np.float32),
            "pose": z["pose_features"][: self.max_frames].astype(np.float32),
        }


def collate_fn(batch, tokenizer, max_target_len=256):
    # Pad temporal dimension T to max in batch
    T = max(x["face"].shape[0] for x in batch)
    B = len(batch)
    face = torch.zeros(B, T, batch[0]["face"].shape[1], dtype=torch.float32)
    left = torch.zeros(B, T, batch[0]["left"].shape[1], dtype=torch.float32)
    right = torch.zeros(B, T, batch[0]["right"].shape[1], dtype=torch.float32)
    pose = torch.zeros(B, T, batch[0]["pose"].shape[1], dtype=torch.float32)
    for i, x in enumerate(batch):
        t = x["face"].shape[0]
        face[i, :t] = torch.from_numpy(x["face"])
        left[i, :t] = torch.from_numpy(x["left"])
        right[i, :t] = torch.from_numpy(x["right"])
        pose[i, :t] = torch.from_numpy(x["pose"])

    texts = [x["eng"] for x in batch]
    tok = tokenizer(texts, padding=True, truncation=True, max_length=max_target_len, return_tensors="pt")
    labels = tok.input_ids.clone()
    labels[labels == tokenizer.pad_token_id] = -100
    return {
        "face_features": face,
        "left_hand_features": left,
        "right_hand_features": right,
        "pose_features": pose,
        "labels": labels,
        "refs": texts,
        "ids": [x["id"] for x in batch],
    }


@torch.no_grad()
def evaluate(model, loader, tokenizer, device, max_samples=20):
    model.eval()
    hyps, refs = [], []
    for batch in loader:
        if len(hyps) >= max_samples:
            break
        feats = {k: batch[k].to(device) for k in ("face_features", "left_hand_features", "right_hand_features", "pose_features")}
        with torch.cuda.amp.autocast(dtype=torch.float16):
            ids = model.generate(
                **feats,
                max_length=192,
                num_beams=3,
                early_stopping=True,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        decoded = tokenizer.batch_decode(ids, skip_special_tokens=True)
        hyps.extend(decoded)
        refs.extend(batch["refs"])
    bleu = round(corpus_bleu(hyps, [refs]).score, 2)
    chrf = round(corpus_chrf(hyps, [refs]).score, 2)
    return {"bleu": bleu, "chrf": chrf, "n": len(hyps), "samples": list(zip(refs[:3], hyps[:3]))}


def train_stage(model, tokenizer, train_ds, val_ds, out_dir: Path, stage_name: str,
                epochs: int, lr: float, grad_accum: int, device: str):
    print(f"\n=== {stage_name}: train={len(train_ds)} val={len(val_ds)} epochs={epochs} lr={lr} ===", flush=True)
    # Freeze SHuBERT encoder to fit cleanly in 16GB T4 and preserve visual representations
    for name, p in model.named_parameters():
        if "signhubert_adapter" in name:
            p.requires_grad = False
        else:
            p.requires_grad = True

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"Trainable params: {trainable/1e6:.1f}M / {total/1e6:.1f}M", flush=True)

    train_loader = DataLoader(train_ds, batch_size=1, shuffle=True,
                              collate_fn=lambda b: collate_fn(b, tokenizer))
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False,
                            collate_fn=lambda b: collate_fn(b, tokenizer))

    before = evaluate(model, val_loader, tokenizer, device)
    print(f"[{stage_name}] BEFORE: BLEU={before['bleu']} chrF={before['chrf']} (n={before['n']})", flush=True)
    for ref, hyp in before["samples"]:
        print(f"  REF: {ref}\n  HYP: {hyp}", flush=True)

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
    scaler = torch.cuda.amp.GradScaler()

    best_chrf = before["chrf"]
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out_dir))

    for ep in range(1, epochs + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        losses = []
        t0 = time.time()
        for step, batch in enumerate(train_loader, 1):
            feats = {k: batch[k].to(device) for k in ("face_features", "left_hand_features", "right_hand_features", "pose_features", "labels")}
            with torch.cuda.amp.autocast(dtype=torch.float16):
                out = model(**feats)
                loss = out.loss / grad_accum
            scaler.scale(loss).backward()
            losses.append(out.loss.item())
            if step % grad_accum == 0 or step == len(train_loader):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
        ev = evaluate(model, val_loader, tokenizer, device)
        print(f"[{stage_name}] Epoch {ep}/{epochs}: loss={np.mean(losses):.3f} BLEU={ev['bleu']} chrF={ev['chrf']} ({time.time()-t0:.0f}s)", flush=True)
        if ev["chrf"] >= best_chrf:
            best_chrf = ev["chrf"]
            model.save_pretrained(str(out_dir))

    # Reload best
    best_model = SignLanguageByT5ForConditionalGeneration.from_pretrained(str(out_dir)).to(device)
    after = evaluate(best_model, val_loader, tokenizer, device)
    print(f"[{stage_name}] AFTER (best): BLEU={after['bleu']} chrF={after['chrf']}", flush=True)
    for ref, hyp in after["samples"]:
        print(f"  REF: {ref}\n  HYP: {hyp}", flush=True)
    return best_model, {"before": before, "after": after}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--asl-epochs", type=int, default=4)
    p.add_argument("--nzsl-epochs", type=int, default=6)
    p.add_argument("--asl-lr", type=float, default=5e-5)
    p.add_argument("--nzsl-lr", type=float, default=5e-5)
    p.add_argument("--grad-accum", type=int, default=4)
    a, _ = p.parse_known_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if device=='cuda' else 'cpu'})", flush=True)

    tokenizer = ByT5Tokenizer.from_pretrained(str(WORK / "shubert-weights/byt5_base"))
    model = SignLanguageByT5ForConditionalGeneration.from_pretrained(str(WORK / "shubert-weights/checkpoint-11625")).to(device)

    # Stage 1: FLEURS-ASL
    asl_meta = json.loads((WORK / "asl_meta.json").read_text())
    asl_train = SignFeatureDataset([r for r in asl_meta if r.get("si_split") == "train"], WORK / "features/asl")
    asl_val = SignFeatureDataset([r for r in asl_meta if r.get("si_split") == "val"], WORK / "features/asl")
    model, asl_metrics = train_stage(
        model, tokenizer, asl_train, asl_val,
        WORK / "out/checkpoint-asl", "STAGE1_ASL",
        epochs=a.asl_epochs, lr=a.asl_lr, grad_accum=a.grad_accum, device=device,
    )

    # Stage 2: NZSL on top of Stage 1 ASL checkpoint
    nzsl_meta = json.loads((WORK / "nzsl_meta.json").read_text())
    random.Random(42).shuffle(nzsl_meta)
    split_idx = max(1, int(len(nzsl_meta) * 0.85))
    nzsl_train = SignFeatureDataset(nzsl_meta[:split_idx], WORK / "features/nzsl")
    nzsl_val = SignFeatureDataset(nzsl_meta[split_idx:], WORK / "features/nzsl")
    model, nzsl_metrics = train_stage(
        model, tokenizer, nzsl_train, nzsl_val,
        WORK / "out/checkpoint-nzsl", "STAGE2_NZSL",
        epochs=a.nzsl_epochs, lr=a.nzsl_lr, grad_accum=a.grad_accum, device=device,
    )

    report = {"stage1_asl": asl_metrics, "stage2_nzsl": nzsl_metrics}
    (WORK / "out/report.json").write_text(json.dumps(report, indent=2))
    print("\nALL DONE. Report written to /content/work/out/report.json", flush=True)


if __name__ == "__main__":
    main()
