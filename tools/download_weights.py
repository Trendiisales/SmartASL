"""Download SmartASL base + fine-tuned weights and fairseq-0.12.2 on any OS.

All weights are hosted on our own GitHub Release (no Hugging Face dependency).

Usage:
  python tools/download_weights.py
"""
import tarfile, time, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
W = ROOT / "shubert-weights"
VENDOR = ROOT / "vendor"

FAIRSEQ_URL = "https://files.pythonhosted.org/packages/source/f/fairseq/fairseq-0.12.2.tar.gz"
RELEASE_BASE = "https://github.com/Trendiisales/SmartASL/releases/download/v1.0-checkpoints"  # ASL OpenASL BLEU 22.54 / chrF 48.65 (out4 midpoint, 2026-12-30) + NZSL chrF 33.64 (2026-12-28)
FINETUNED = ROOT / "finetuned"


def download(url: str, dest: Path):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  [skip] {dest.relative_to(ROOT)} (already exists)")
        return
    print(f"  [get]  {dest.relative_to(ROOT)} ...")
    for attempt in range(1, 5):
        try:
            urllib.request.urlretrieve(url, dest)
            return
        except Exception as e:
            dest.unlink(missing_ok=True)
            if attempt == 4:
                raise
            wait = 5 * attempt
            print(f"  [retry {attempt}/3] {e}; sleeping {wait}s...")
            time.sleep(wait)


def main():
    print("1/3 Downloading SmartASL base embedders & tokenizer from GitHub Release (~234 MB)...")
    W.mkdir(parents=True, exist_ok=True)
    if not (W / "dinov2face.pth").exists() or not (W / "byt5_base/config.json").exists():
        emb_tar = W / "shubert-base-embedders.tar"
        download(f"{RELEASE_BASE}/shubert-base-embedders.tar", emb_tar)
        with tarfile.open(emb_tar, "r:") as tf:
            tf.extractall(W)
        emb_tar.unlink(missing_ok=True)
    else:
        print("  [skip] shubert-weights base embedders (already present)")

    if not (W / "checkpoint-11625/pytorch_model.bin").exists():
        print("    Downloading base SHuBERT checkpoint parts from GitHub Release (~2.5 GB)...")
        parts = [W / "shubert-base-ckpt.tar.partaa", W / "shubert-base-ckpt.tar.partab"]
        for p in parts:
            download(f"{RELEASE_BASE}/{p.name}", p)
        joined = W / "shubert-base-ckpt.tar"
        with joined.open("wb") as out_f:
            for p in parts:
                out_f.write(p.read_bytes())
                p.unlink(missing_ok=True)
        with tarfile.open(joined, "r:") as tf:
            tf.extractall(W)
        joined.unlink(missing_ok=True)
    else:
        print("  [skip] shubert-weights/checkpoint-11625 (already present)")

    fairseq_dir = VENDOR / "fairseq-0.12.2"
    if not fairseq_dir.exists():
        print("2/3 Downloading fairseq-0.12.2 Python source (no C++ build required)...")
        tgz = VENDOR / "fairseq-0.12.2.tar.gz"
        download(FAIRSEQ_URL, tgz)
        with tarfile.open(tgz, "r:gz") as tf:
            tf.extractall(VENDOR)
        tgz.unlink(missing_ok=True)
    else:
        print("2/3 fairseq-0.12.2 already present.")

    print("3/3 Downloading SmartASL fine-tuned NZSL & ASL checkpoints (~2.5 GB total)...")
    FINETUNED.mkdir(parents=True, exist_ok=True)
    for name in ("checkpoint-nzsl", "checkpoint-asl"):
        if (FINETUNED / name / "pytorch_model.bin").exists():
            print(f"  [skip] finetuned/{name} (already exists)")
            continue
        tar_path = FINETUNED / f"{name}.tar"
        download(f"{RELEASE_BASE}/{name}.tar", tar_path)
        print(f"  [unpack] finetuned/{name} ...")
        with tarfile.open(tar_path, "r:") as tf:
            tf.extractall(FINETUNED)
        tar_path.unlink(missing_ok=True)

    print("Done! All base + fine-tuned NZSL/ASL weights and dependencies are ready.")


if __name__ == "__main__":
    main()
