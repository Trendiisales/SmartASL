@echo off
title SmartASL — 1-Click Installer & Launcher
cd /d "%~dp0"

echo ============================================
echo   SmartASL — 1-Click Installer ^& Launcher
echo ============================================
echo.

where ffmpeg >nul 2>nul
if errorlevel 1 (
    echo Installing FFmpeg via winget...
    winget install --id Gyan.FFmpeg -e --accept-source-agreements --accept-package-agreements
)

if not exist ".venv\Scripts\python.exe" (
    echo Running first-time setup...
    powershell -ExecutionPolicy Bypass -File "scripts\setup.ps1"
) else if not exist "shubert-weights\checkpoint-11625\pytorch_model.bin" (
    echo Downloading AI model weights...
    .\.venv\Scripts\python.exe tools\download_weights.py
)

set CKPT=base
if exist "finetuned\checkpoint-nzsl\pytorch_model.bin" set CKPT=nzsl

echo.
echo Starting SmartASL (%CKPT%)...
start "" "http://127.0.0.1:8765"
.\.venv\Scripts\python.exe app\server.py --checkpoint %CKPT% --port 8765
pause
