$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Set-Location $Root

Write-Host "=== SmartASL Setup (Windows PowerShell) ===" -ForegroundColor Cyan

if (-not (Get-Command ffmpeg -ErrorAction SilentlyContinue)) {
    Write-Error "ffmpeg is required. Install with: winget install Gyan.FFmpeg"
    exit 1
}

if (Get-Command uv -ErrorAction SilentlyContinue) {
    uv venv --python 3.10 .venv
    uv pip install --python .venv\Scripts\python.exe "numpy>=1.24,<2" "torch>=2.2,<2.5" "torchvision>=0.17,<0.20" `
        "transformers==4.30.2" "accelerate>=0.30" "mediapipe==0.10.21" `
        eva-decord opencv-python-headless scipy einops sacrebleu pillow tqdm `
        fastapi "uvicorn[standard]" websockets python-multipart
    uv pip install --no-deps --python .venv\Scripts\python.exe "omegaconf==2.0.6" "hydra-core==1.0.7" "antlr4-python3-runtime==4.8" bitarray PyYAML regex
} else {
    py -3.10 -m venv .venv
    .\.venv\Scripts\python.exe -m pip install "numpy>=1.24,<2" "torch>=2.2,<2.5" "torchvision>=0.17,<0.20" `
        "transformers==4.30.2" "accelerate>=0.30" "mediapipe==0.10.21" `
        eva-decord opencv-python-headless scipy einops sacrebleu pillow tqdm `
        fastapi "uvicorn[standard]" websockets python-multipart
    .\.venv\Scripts\python.exe -m pip install -q --no-deps "omegaconf==2.0.6" "hydra-core==1.0.7" "antlr4-python3-runtime==4.8" bitarray PyYAML regex
}
.\.venv\Scripts\python.exe tools\download_weights.py

Write-Host "`nSetup complete! Start SmartASL with:" -ForegroundColor Green
Write-Host "  .\.venv\Scripts\python.exe app\server.py --checkpoint base --port 8765"
