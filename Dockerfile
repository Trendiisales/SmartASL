FROM python:3.10-slim

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    MPLBACKEND=Agg \
    TORCH_HOME=/app/.torch \
    SIGN_CHECKPOINT=nzsl

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg curl ca-certificates libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY . /app

RUN pip install --no-cache-dir \
    'numpy>=1.24,<2' 'torch>=2.2,<2.5' 'torchvision>=0.17,<0.20' \
    'transformers==4.30.2' 'accelerate>=0.30' 'mediapipe==0.10.21' \
    eva-decord opencv-python-headless scipy einops sacrebleu pillow tqdm \
    fastapi uvicorn python-multipart && \
    pip install --no-cache-dir --no-deps \
    'omegaconf==2.0.6' 'hydra-core==1.0.7' 'antlr4-python3-runtime==4.8' bitarray PyYAML regex

# Pre-bake base SHuBERT + fine-tuned NZSL/ASL checkpoints so cold starts are fast
RUN python3 /app/tools/download_weights.py

EXPOSE 8080
CMD ["python3", "/app/app/server.py", "--checkpoint", "nzsl", "--host", "0.0.0.0", "--port", "8080"]
