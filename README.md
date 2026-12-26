# SmartASL — Sign Language to Text & Speech (ASL & NZSL)

**SmartASL** translates **American Sign Language (ASL)** and **New Zealand Sign Language (NZSL)** video into English text and spoken audio, running locally on any computer (**macOS Apple Silicon, Windows, Linux**) and usable from any **iPhone** or **Android** smartphone via a mobile-first PWA.

Built on **SHuBERT + ByT5** (MIT-licensed open weights), using **ASL (FLEURS-ASL)** as the fine-tuning basis and transferring to **NZSL** (`nzsl.nz` example sentences).

---

## 1. Quick Start — Laptop / Desktop (macOS, Windows, Linux)

### Prerequisites
- **Python 3.10** (or [`uv`](https://docs.astral.sh/uv/) which installs Python 3.10 automatically)
- **FFmpeg**
  - macOS: `brew install ffmpeg`
  - Windows: `winget install Gyan.FFmpeg`
  - Ubuntu/Debian: `sudo apt update && sudo apt install -y ffmpeg`
- **Hardware:** Works on Apple Silicon (`mps`), NVIDIA GPUs (`cuda`), or CPU (slower). At least **8 GB RAM** and **6 GB free disk** for base weights.

### Install (one command)
**macOS / Linux:**
```bash
git clone https://github.com/Trendiisales/SmartASL.git
cd SmartASL
chmod +x scripts/setup.sh
./scripts/setup.sh
```

**Windows (PowerShell):**
```powershell
git clone https://github.com/Trendiisales/SmartASL.git
cd SmartASL
.\scripts\setup.ps1
```

The setup script creates `.venv`, installs dependencies, downloads the MIT-licensed SHuBERT base weights (~2.9 GB) from Hugging Face, and sets up `fairseq-0.12.2` without needing a C++ compiler.

### Run on your Laptop / Desktop
```bash
# macOS / Linux
./app/run_app.sh --checkpoint base --port 8765

# Windows
.\.venv\Scripts\python.exe app\server.py --checkpoint base --port 8765
```
Open **`http://127.0.0.1:8765`** in Chrome, Safari, or Edge:
1. Allow camera access when prompted.
2. Pick **NZSL** or **ASL** at the top right.
3. Click **REC**, sign a sentence, then click **STOP**.
4. SmartASL translates the clip to English text and reads it aloud automatically (`Replay` / `Mute` buttons at the bottom).

> **Using fine-tuned NZSL / ASL checkpoints:** Place your fine-tuned `checkpoint-nzsl/` and `checkpoint-asl/` folders inside `finetuned/`, then start with `--checkpoint nzsl` or `--checkpoint asl`.

---

## 2. How to Install & Use on iPhone (Safari PWA)

> **Why HTTPS is required:** iOS Safari blocks camera access (`getUserMedia`) on plain `http://` LAN addresses. You need an `https://` URL pointing to your laptop/server.

### Step 1: Start SmartASL with an instant HTTPS link (on your Mac/PC)
Install [`cloudflared`](https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/downloads/) (`brew install cloudflared` on macOS, `winget install Cloudflare.cloudflared` on Windows), then run:
```bash
./scripts/start_phone.sh nzsl   # or: ./scripts/start_phone.sh base
```
It prints a public HTTPS URL like `https://something-random.trycloudflare.com`.
*(Alternative: use [Tailscale Serve](https://tailscale.com/kb/1242/tailscale-serve) for a private HTTPS URL on your own devices only.)*

### Step 2: Install on your iPhone (one-tap install file)
1. Open **`https://<your-url>/install`** on your iPhone in **Safari**.
2. Tap **Download iPhone Install File** (`SmartASL.mobileconfig`) → tap **Allow**.
3. Open **Settings → Profile Downloaded → Install**.
4. **SmartASL** appears directly on your iPhone Home Screen as a full-screen app.

*(Manual alternative: open `https://<your-url>/` in Safari → tap Share → Add to Home Screen.)*

### Step 3: Sign & Speak on iPhone
1. Tap **Allow** when iOS asks for Camera permission.
2. Choose **NZSL** or **ASL** in the top-right toggle (use **Flip** to switch between front and rear cameras).
3. Tap **REC**, sign your sentence, then tap **STOP**.
4. Wait a few seconds for translation — the English text appears and your iPhone speaks it aloud in `en-NZ` (NZSL) or `en-US` (ASL).

---

## 3. How to Install & Use on Android (Chrome PWA)

1. Start SmartASL with `./scripts/start_phone.sh` (same HTTPS URL as above).
2. Open the **`https://...`** URL in **Chrome** on your Android phone.
3. Tap the **⋮ menu** (top right) → **Add to Home screen** / **Install app**.
4. Open **SmartASL** from your Home Screen, allow Camera access, and tap **REC** → sign → **STOP**.

---

## 4. Command-Line Usage (Batch / Video Files)

Translate any `.mp4` / `.mov` / `.webm` file directly to text and speech:
```bash
# Translate + generate spoken audio (macOS `say`)
./tools/run.sh path/to/video.mp4 --checkpoint nzsl --speak out.aiff

# Use ASL fine-tuned checkpoint or base SHuBERT
./tools/run.sh path/to/video.mp4 --checkpoint asl
./tools/run.sh path/to/video.mp4 --checkpoint base
```

---

## 5. Two-Stage Fine-Tuning (ASL Basis → NZSL) on Google Colab

SmartASL's training pipeline uses **FLEURS-ASL** as the Stage 1 basis and transfers to **NZSL** in Stage 2:

1. **Fetch NZSL example sentence videos** (`nzsl.nz` via `Bluebie/NZSL-Dictionary` IDs):
   ```bash
   python3 tools/fetch_nzsl.py --limit 600 --workers 8
   ```
2. **Extract 4-stream features** (`face`, `left_hand`, `right_hand`, `pose` as `.npz`):
   ```bash
   ./tools/run_extract.sh --dataset asl --split si_train --limit 250 --batch-max 30
   ./tools/run_extract.sh --dataset nzsl --limit 350 --batch-max 30
   ```
3. **Run two-stage fine-tuning on Colab GPU** (`tools/finetune_colab.py`):
   - **Stage 1 (`STAGE1_ASL`):** Fine-tunes ByT5 + projection head on FLEURS-ASL (`si_train` / `si_val`).
   - **Stage 2 (`STAGE2_NZSL`):** Fine-tunes on NZSL starting from the Stage 1 ASL checkpoint.

### Training on all of FLEURS-ASL (ASL only)

The two-stage run above used 134 of the 1,749 FLEURS-ASL sentences. These two scripts use all of them except the test split, which is kept for scoring, and need no NZSL data:

```bash
.venv/bin/python tools/extract_all.py --workers 3   # hours; safe to stop and restart
.venv/bin/python tools/train_asl.py                 # add --resume to carry on after an interruption
tools/run_training.sh                               # or this, on a Mac with 16 GB of memory
```

`train_asl.py` trains on about 1,050 sentences, picks the best epoch on 80 others, then scores the base model, the previous ASL checkpoint and the new one on the same 558 test sentences. It writes `finetuned/checkpoint-asl-full/` and `finetuned/report-asl-full.json`, and leaves `finetuned/checkpoint-asl/`, which the app uses, as it is.

### Measured Two-Stage Benchmark (Colab Tesla T4)
Full report: [`finetuned/report.json`](finetuned/report.json)

| Stage | Basis | Train / Val | BLEU (before → after) | chrF (before → after) |
|---|---|---|---:|---:|
| **Stage 1: ASL** | Base SHuBERT | 134 / 20 FLEURS-ASL | `6.30` → **`7.38`** | `36.16` → **`38.02`** |
| **Stage 2: NZSL** | **Stage 1 ASL** | 292 / 58 NZSL | `1.30` → **`6.61`** | `21.35` → **`27.91`** |

---

## Architecture & Notes
- **Pipeline:** Video (15 fps) → MediaPipe Holistic landmarks → DINOv2-ViT-S face/hand crops + body pose → SHuBERT 4-stream encoder → ByT5-base decoder → English text → Speech (`SpeechSynthesis` on phone/browser, `say` on macOS CLI).
- **On-device offline smartphone note:** Because SHuBERT + ByT5-base is 671M parameters (~1.34 GB fp16) plus two DINOv2 encoders, running 100% offline inside iOS RAM requires a separate CoreML/INT4 port. The PWA architecture gives immediate full-accuracy smartphone support backed by your laptop or GPU server.
- **Licences:** SHuBERT base weights are MIT-licensed; FLEURS-ASL is Google Research's public dataset; NZSL example sentences are sourced from the NZSL Dictionary (`nzsl.nz`).
