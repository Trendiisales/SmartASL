"""Download SHuBERT MIT base weights + fairseq-0.12.2 Python source on any OS.

Usage:
  python tools/download_weights.py
"""
import tarfile, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
W = ROOT / "shubert-weights"
VENDOR = ROOT / "vendor"

HF_BASE = "https://huggingface.co/ShesterG/SHuBERT/resolve/main/models"
FILES = [
    "dinov2face.pth",
    "dinov2hand.pth",
    "face_landmarker_v2_with_blendshapes.task",
    "hand_landmarker.task",
    "byt5_base/config.json",
    "byt5_base/generation_config.json",
    "byt5_base/special_tokens_map.json",
    "byt5_base/tokenizer_config.json",
    "checkpoint-11625/config.json",
    "checkpoint-11625/generation_config.json",
    "checkpoint-11625/pytorch_model.bin",
]

FAIRSEQ_URL = "https://files.pythonhosted.org/packages/source/f/fairseq/fairseq-0.12.2.tar.gz"


def download(url: str, dest: Path):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  [skip] {dest.relative_to(ROOT)} (already exists)")
        return
    print(f"  [get]  {dest.relative_to(ROOT)} ...")
    urllib.request.urlretrieve(url, dest)


def main():
    print("1/2 Downloading SHuBERT MIT base weights from Hugging Face (~2.9 GB total)...")
    for f in FILES:
        download(f"{HF_BASE}/{f}", W / f)

    fairseq_dir = VENDOR / "fairseq-0.12.2"
    if not fairseq_dir.exists():
        print("2/2 Downloading fairseq-0.12.2 Python source (no C++ build required)...")
        tgz = VENDOR / "fairseq-0.12.2.tar.gz"
        download(FAIRSEQ_URL, tgz)
        with tarfile.open(tgz, "r:gz") as tf:
            tf.extractall(VENDOR)
        tgz.unlink(missing_ok=True)
    else:
        print("2/2 fairseq-0.12.2 already present.")

    print("Done! All base weights and dependencies are ready.")


if __name__ == "__main__":
    main()
