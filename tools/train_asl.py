"""Fine-tune SHuBERT + ByT5 on all available FLEURS-ASL clips and score the result.

Runs on an NVIDIA GPU, an Apple Silicon Mac, or (slowly) a CPU:
  .venv/bin/python tools/extract_all.py            # features first
  .venv/bin/python tools/train_asl.py              # then train and score
  .venv/bin/python tools/train_asl.py --resume     # carry on after an interruption

Data (FLEURS-ASL "si" splits):
  test   the full test split. Never used for training or for choosing a checkpoint.
  dev    --dev clips held back from the training pool, used to choose the best epoch.
  train  everything else in train + val (--data standard uses only the train split).
Any sentence that appears in test is removed from train and dev, and any sentence in
dev is removed from train, so the model is never scored on English it was trained on.
The people signing in test also appear in training with --data all, so its score says
less about unseen signers than --data standard does.

The new checkpoint goes to finetuned/checkpoint-asl-full. finetuned/checkpoint-asl,
which the app uses, is not touched.

Every epoch and every batch of translations runs in its own process. On a Mac, PyTorch
keeps compiled GPU work for each new clip and sentence length until the process ends, so
one long process would slowly fill the memory.
"""
import argparse, copy, dataclasses, json, math, os, random, shutil, subprocess, sys, time
from pathlib import Path

# Python 3.11+ compatibility shim for fairseq==0.12.2 mutable dataclass defaults
_orig_get_field = dataclasses._get_field
def _compat_get_field(cls, a_name, a_type, kw_only=False):
    args = (cls, a_name, a_type) + ((kw_only,) if sys.version_info >= (3, 10) else ())
    try:
        return _orig_get_field(*args)
    except ValueError as e:
        if "mutable default" not in str(e):
            raise
        val = getattr(cls, a_name)
        setattr(cls, a_name, dataclasses.field(default_factory=lambda v=val: copy.deepcopy(v)))
        f = _orig_get_field(*args)
        f.default = val
        return f
dataclasses._get_field = _compat_get_field

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "shubert-demo"), str(ROOT / "vendor/fairseq-0.12.2")]

# By default PyTorch on a Mac keeps freed memory until it holds more than the GPU's recommended
# limit, which swaps heavily on a 16 GB machine. Start releasing it much earlier instead.
os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "1.0")
os.environ.setdefault("PYTORCH_MPS_LOW_WATERMARK_RATIO", "0.6")

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from sacrebleu.metrics import BLEU, CHRF
from sacrebleu.significance import PairedTest
from transformers import ByT5Tokenizer
from transformers.optimization import Adafactor

_orig_load = torch.load
def _safe_load(*a, **k):
    k["weights_only"] = True
    return _orig_load(*a, **k)
torch.load = _safe_load

from inference import SignLanguageByT5ForConditionalGeneration as Model

STREAMS = {"face_features": 384, "left_hand_features": 384, "right_hand_features": 384, "pose_features": 14}
FRAME_STEP, TEXT_STEP = 40, 48  # training lengths are multiples of these, to keep the variety small


def make_splits(rows, data, n_dev, seed):
    """Return train, dev, test with no English sentence shared between them."""
    test = [r for r in rows if r["si_split"] == "test"]
    pool_splits = ("train", "val") if data == "all" else ("train",)
    text = lambda r: " ".join(r["eng"].lower().split())
    test_keys = {r["sentence_id"] for r in test} | {text(r) for r in test}
    clean = [r for r in rows if r["si_split"] != "test"
             and r["sentence_id"] not in test_keys and text(r) not in test_keys]
    dev_source = clean if data == "all" else [r for r in clean if r["si_split"] == "val"]
    shuffled = dev_source[:]
    random.Random(seed).shuffle(shuffled)
    dev = shuffled[:n_dev]
    dev_keys = {r["sentence_id"] for r in dev} | {text(r) for r in dev}
    train = [r for r in clean if r["si_split"] in pool_splits
             and r["sentence_id"] not in dev_keys and text(r) not in dev_keys]
    return train, dev, test


def load_features(row, feat_dir):
    with np.load(feat_dir / f"{row['example_id']}.npz") as z:
        return {k: z[k].astype(np.float32) for k in STREAMS}


def change_speed(feats, rng):
    """Resample in time by 0.8x to 1.25x, to a length that is a multiple of FRAME_STEP.

    The phone app records at 12 fps instead of 15, so signing speed varies in real use.
    """
    n = len(feats["face_features"])
    lengths = [m for m in range(FRAME_STEP, n * 2 + FRAME_STEP, FRAME_STEP) if n / 1.25 <= m <= n / 0.8]
    target = rng.choice(lengths) if lengths else max(FRAME_STEP, round(n / FRAME_STEP) * FRAME_STEP)
    idx = np.round(np.linspace(0, n - 1, target)).astype(int)
    return {k: v[idx] for k, v in feats.items()}


def make_labels(tok, text, device):
    """Pad with -100 at the end, which the loss ignores and the causal decoder never looks ahead to."""
    ids = tok(text, return_tensors="pt").input_ids
    return F.pad(ids, (0, -ids.shape[1] % TEXT_STEP), value=-100).to(device)


def to_batch(feats, device):
    return {k: torch.from_numpy(v)[None].to(device) for k, v in feats.items()}


def autocast(device):
    return torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda")


def save_activation_memory(model, device):
    """Recompute each ByT5 block during the backward pass instead of storing its activations.

    PyTorch cannot save the Mac GPU's random state for this, so the wrapper does it: dropout
    must be the same in both passes for the gradients to be right.
    """
    rng = torch.mps if device == "mps" else torch.cuda if device == "cuda" else torch

    def wrap(block):
        forward = block.forward

        def wrapped(*args, **kwargs):
            if not (block.training and torch.is_grad_enabled()):
                return forward(*args, **kwargs)
            saved = []

            def run(*inner):
                if not saved:
                    saved.append(rng.get_rng_state())
                    return forward(*inner, **kwargs)
                current = rng.get_rng_state()
                rng.set_rng_state(saved[0])
                try:
                    return forward(*inner, **kwargs)
                finally:
                    rng.set_rng_state(current)

            return checkpoint(run, *args, use_reentrant=False, preserve_rng_state=False)

        block.forward = wrapped

    for block in list(model.encoder.block) + list(model.decoder.block):
        wrap(block)


def load_model(path, device):
    model, info = Model.from_pretrained(str(path), output_loading_info=True)
    missing = [k for k in info["missing_keys"] if k != "decoder.embed_tokens.weight"]
    if missing:
        raise RuntimeError(f"{path} is missing weights: {missing[:5]}")
    model.tie_weights()
    return model.float().to(device)


@torch.no_grad()
def translate(model, tok, rows, feat_dir, device, label):
    """Same decoding settings as the app (tools/sign2speech.py)."""
    model.eval()
    hyps, t0 = [], time.time()
    for i, r in enumerate(rows, 1):
        with autocast(device):
            ids = model.generate(**to_batch(load_features(r, feat_dir), device), max_length=512, num_beams=5,
                                 early_stopping=True, pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
        hyps.append(tok.decode(ids[0], skip_special_tokens=True))
        if i % 50 == 0:
            print(f"  [{label}] {i}/{len(rows)} translated ({time.time() - t0:.0f}s)", flush=True)
    return hyps


def score(hyps, rows):
    refs = [[r["eng"] for r in rows]]
    return {"bleu": round(BLEU().corpus_score(hyps, refs).score, 2),
            "chrf": round(CHRF().corpus_score(hyps, refs).score, 2), "n": len(rows)}


def save_checkpoint(model, path):
    """Save in half precision (1.3 GB), the same format as the released checkpoints."""
    state = {k: (v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu())
             for k, v in model.state_dict().items()}
    model.save_pretrained(str(path), state_dict=state, safe_serialization=False)


def train_epoch(a, train_rows, ep):
    """Worker: train one epoch, then save the resume file and an epoch checkpoint."""
    device, feat_dir = a.device, Path(a.features)
    torch.manual_seed(a.seed * 1000 + ep)
    model = load_model(a.start, device)
    for name, p in model.named_parameters():
        p.requires_grad = "signhubert_adapter" not in name
    params = [p for p in model.parameters() if p.requires_grad]
    save_activation_memory(model, device)

    steps = math.ceil(len(train_rows) / a.grad_accum) * a.epochs
    warmup = max(1, steps // 20)
    if a.optimizer == "adafactor":  # T5's own optimizer; needs about 4.5 GB less memory than AdamW
        opt = Adafactor(params, lr=a.lr, weight_decay=0.01, scale_parameter=False, relative_step=False,
                        warmup_init=False)
    else:
        opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / warmup, 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps)))))
    scaler = torch.cuda.amp.GradScaler(enabled=device == "cuda")
    if resume_path(a).exists():
        st = torch.load(resume_path(a), map_location="cpu")
        if st["epoch"] == ep:  # stopped just after saving; only the loss file is missing
            return write_json(epoch_path(a, ep) / "loss.json", st["loss"])
        if st["epoch"] != ep - 1:
            raise SystemExit(f"Resume file is from epoch {st['epoch']}, expected {ep - 1}")
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        scaler.load_state_dict(st["scaler"])
        del st

    model.train()
    model.encoder.adapter.signhubert_adapter.eval()  # frozen, so no dropout in it either
    rng = random.Random(a.seed * 1000 + ep)
    order = train_rows[:]
    rng.shuffle(order)
    losses, t0 = [], time.time()
    for i in range(0, len(order), a.grad_accum):
        group = order[i:i + a.grad_accum]
        for r in group:
            feats = change_speed(load_features(r, feat_dir), rng)
            labels = make_labels(tokenizer(a), r["eng"], device)
            with autocast(device):
                logits = model(**to_batch(feats, device), labels=labels, use_cache=False).logits
            loss = F.cross_entropy(logits.float().view(-1, logits.size(-1)), labels.view(-1),
                                   label_smoothing=a.label_smoothing)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Loss is not finite on {r['example_id']}")
            scaler.scale(loss / len(group)).backward()
            losses.append(loss.item())
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        sched.step()
        if device == "mps":
            torch.mps.empty_cache()
        done = i + len(group)
        if done % 96 < a.grad_accum or done == len(order):
            print(f"  [epoch {ep}] {done}/{len(order)} loss={np.mean(losses[-100:]):.3f} "
                  f"({time.time() - t0:.0f}s)", flush=True)

    save_checkpoint(model, epoch_path(a, ep))
    tmp = resume_path(a).with_suffix(".tmp")
    torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                    scaler=scaler.state_dict(), epoch=ep, loss=round(float(np.mean(losses)), 4)), tmp)
    os.replace(tmp, resume_path(a))
    write_json(epoch_path(a, ep) / "loss.json", round(float(np.mean(losses)), 4))


def resume_path(a):
    return Path(a.out + "-resume.pt")


def epoch_path(a, ep):
    return Path(f"{a.out}-epoch{ep}")


_tok = None
def tokenizer(a):
    global _tok
    _tok = _tok or ByT5Tokenizer.from_pretrained(a.tokenizer)
    return _tok


def write_json(path, data):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(data, indent=1))
    os.replace(tmp, path)


def run_worker(a, *extra):
    """Run one job in a fresh process with the same settings."""
    args = [f"--{k.replace('_', '-')}={v}" for k, v in vars(a).items()
            if k not in ("allow_missing", "resume", "eval_only") and not k.startswith("worker")]
    if a.allow_missing:
        args.append("--allow-missing")
    subprocess.run([sys.executable, str(Path(__file__).resolve()), *args, *extra], check=True)


def translate_split(a, model_path, split, rows, name):
    """Translate a split a few clips per process. Finished clips are kept if the run is interrupted."""
    path = Path(f"{a.out}-work") / f"{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    while True:
        done = json.loads(path.read_text()) if path.exists() else {}
        left = [r for r in rows if r["example_id"] not in done]
        if not left:
            return [done[r["example_id"]] for r in rows]
        print(f"  [{name}] {len(rows) - len(left)}/{len(rows)} translated", flush=True)
        run_worker(a, "--worker=translate", f"--worker-model={model_path}", f"--worker-split={split}",
                   f"--worker-file={path}")


def translate_worker(a, rows):
    path = Path(a.worker_file)
    done = json.loads(path.read_text()) if path.exists() else {}
    todo = [r for r in rows if r["example_id"] not in done][:a.clips_per_process]
    device = a.device
    if device == "mps":
        # On the Mac GPU, memory grows with every word of a long translation and can pass 14 GB.
        # The CPU gives the same text in about 5 GB. More threads are slower when the Mac is busy.
        device = "cpu"
        torch.set_num_threads(4)
    model = load_model(a.worker_model, device)
    hyps = translate(model, tokenizer(a), todo, Path(a.features), device, path.stem)
    done.update({r["example_id"]: h for r, h in zip(todo, hyps)})
    write_json(path, done)


def train(a, train_rows, dev_rows):
    """Run the epochs, keep the one with the best dev chrF in --out, and return the dev history."""
    out, progress = Path(a.out), Path(f"{a.out}-work") / "progress.json"
    settings = dict(train_ids=[r["example_id"] for r in train_rows], dev_ids=[r["example_id"] for r in dev_rows],
                    **{k: getattr(a, k) for k in ("epochs", "lr", "optimizer", "grad_accum", "label_smoothing",
                                                  "seed", "start")})
    if a.resume and progress.exists():
        state = json.loads(progress.read_text())
        if state["settings"] != settings:
            raise SystemExit("--resume needs the same data and settings as the interrupted run")
        print(f"Resuming after epoch {len(state['history']) - 1}", flush=True)
    else:
        shutil.rmtree(progress.parent, ignore_errors=True)
        resume_path(a).unlink(missing_ok=True)
        progress.parent.mkdir(parents=True)
        s = score(translate_split(a, a.start, "dev", dev_rows, "dev-before"), dev_rows)
        print(f"[dev] before training: BLEU={s['bleu']} chrF={s['chrf']}", flush=True)
        state = dict(settings=settings, history=[dict(epoch=0, **s)], best_epoch=0)
        write_json(progress, state)

    for ep in range(len(state["history"]), a.epochs + 1):
        t0, folder = time.time(), epoch_path(a, ep)
        if not (folder / "loss.json").exists():  # written last, so its presence means the epoch finished
            run_worker(a, f"--worker=epoch{ep}")
        loss = json.loads((folder / "loss.json").read_text())
        s = score(translate_split(a, folder, "dev", dev_rows, f"dev-epoch{ep}"), dev_rows)
        print(f"[dev] epoch {ep}/{a.epochs}: loss={loss:.3f} BLEU={s['bleu']} chrF={s['chrf']} "
              f"({time.time() - t0:.0f}s)", flush=True)
        best_chrf = state["history"][state["best_epoch"]]["chrf"]
        if s["chrf"] > best_chrf:
            shutil.copytree(folder, out, dirs_exist_ok=True)
            state["best_epoch"] = ep
        state["history"].append(dict(epoch=ep, loss=loss, **s))
        write_json(progress, state)
        shutil.rmtree(folder)
    if state["best_epoch"] == 0:
        print("No epoch beat the starting model on dev, so no new checkpoint was kept.", flush=True)
    return state


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", choices=["all", "standard"], default="all")
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--optimizer", choices=["adafactor", "adamw"], default="adafactor")
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--label-smoothing", type=float, default=0.1)
    p.add_argument("--max-seconds", type=float, default=40, help="Leave longer clips out of training")
    p.add_argument("--dev", type=int, default=80)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--limit", type=int, default=0, help="Quick check: use only N clips per split")
    p.add_argument("--allow-missing", action="store_true", help="Run even if some features are not extracted")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--eval-only", action="store_true", help="Only score existing checkpoints on test")
    p.add_argument("--clips-per-process", type=int, default=25, help="Clips to translate before restarting")
    for name in ("worker", "worker-model", "worker-split", "worker-file"):  # used internally
        p.add_argument(f"--{name}", default="", help=argparse.SUPPRESS)
    p.add_argument("--start", default=str(ROOT / "shubert-weights/checkpoint-11625"))
    p.add_argument("--compare", default=str(ROOT / "finetuned/checkpoint-asl"), help="Older checkpoint to score too")
    p.add_argument("--out", default=str(ROOT / "finetuned/checkpoint-asl-full"))
    p.add_argument("--tokenizer", default=str(ROOT / "shubert-weights/byt5_base"))
    p.add_argument("--features", default=str(ROOT / "features/asl"))
    p.add_argument("--meta", default=str(ROOT / "fleurs-asl/fleurs-asl-v1/metadata.json"))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available()
                   else "mps" if torch.backends.mps.is_available() else "cpu")
    a = p.parse_args()
    feat_dir, out_dir = Path(a.features), Path(a.out)
    splits = make_splits(json.loads(Path(a.meta).read_text()), a.data, a.dev, a.seed)
    usable, missing = [], 0
    for rows in splits:
        have = [r for r in rows if (feat_dir / f"{r['example_id']}.npz").exists()]
        missing += len(rows) - len(have)
        usable.append(have)
    if missing and not a.allow_missing:
        raise SystemExit(f"{missing} clips have no features. Run tools/extract_all.py, or pass --allow-missing.")
    train_rows, dev_rows, test_rows = usable
    train_rows = [r for r in train_rows if r["end_time_sec"] - r["start_time_sec"] <= a.max_seconds]
    if a.limit:
        train_rows, dev_rows, test_rows = (x[:a.limit] for x in (train_rows, dev_rows, test_rows))
    if a.worker == "translate":
        return translate_worker(a, dev_rows if a.worker_split == "dev" else test_rows)
    if a.worker:
        return train_epoch(a, train_rows, int(a.worker.removeprefix("epoch")))
    hours = sum(r["end_time_sec"] - r["start_time_sec"] for r in train_rows) / 3600
    print(f"Device {a.device}. train={len(train_rows)} ({hours:.1f} h) dev={len(dev_rows)} "
          f"test={len(test_rows)} missing={missing}", flush=True)
    if not (train_rows and dev_rows and test_rows):
        raise SystemExit("A split is empty")

    out_dir.parent.mkdir(parents=True, exist_ok=True)
    if a.eval_only and not a.resume:
        for old in Path(f"{a.out}-work").glob("test-*.json"):
            old.unlink()
    state = {} if a.eval_only else train(a, train_rows, dev_rows)

    systems = {"base": a.start, "previous": a.compare, "new": str(out_dir)}
    if state.get("best_epoch") == 0:
        del systems["new"]
    outputs, scores = {}, {}
    for name, path in systems.items():
        if not (Path(path) / "pytorch_model.bin").exists():
            print(f"[test] {name}: no checkpoint at {path}, skipped", flush=True)
            continue
        outputs[name] = translate_split(a, path, "test", test_rows, f"test-{name}")
        scores[name] = score(outputs[name], test_rows)
        print(f"[test] {name}: BLEU={scores[name]['bleu']} chrF={scores[name]['chrf']} (n={len(test_rows)})", flush=True)

    significance = {}
    if "new" in outputs:
        for other in ("base", "previous"):
            if other in outputs and outputs[other] == outputs["new"]:
                significance[f"new_vs_{other}"] = "identical translations"
            elif other in outputs:
                _, res = PairedTest([(other, outputs[other]), ("new", outputs["new"])],
                                    {"BLEU": BLEU(references=[[r["eng"] for r in test_rows]]),
                                     "chrF": CHRF(references=[[r["eng"] for r in test_rows]])},
                                    None, test_type="bs", n_samples=1000)()
                significance[f"new_vs_{other}"] = {m: v[1].p_value for m, v in res.items() if m != "System"}

    report = dict(data=a.data, train=len(train_rows), train_hours=round(hours, 2), dev=len(dev_rows),
                  test=len(test_rows), missing=missing, settings={k: v for k, v in vars(a).items() if not k.startswith("worker")},
                  dev_history=state.get("history"), best_epoch=state.get("best_epoch"), test_scores=scores, p_values=significance,
                  outputs=[dict(id=r["example_id"], signer=r["signer"], reference=r["eng"],
                                **{k: v[i] for k, v in outputs.items()}) for i, r in enumerate(test_rows)])
    path = out_dir.parent / f"report-{out_dir.name.removeprefix('checkpoint-')}.json"
    write_json(path, report)
    print(f"P-VALUES {significance}\nDONE. Report: {path}", flush=True)


if __name__ == "__main__":
    main()
