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

# 1. Cached Python deps layer (including websockets for /ws/call/{room})
RUN pip install --no-cache-dir \
    'numpy>=1.24,<2' 'torch>=2.2,<2.5' 'torchvision>=0.17,<0.20' \
    'transformers==4.30.2' 'accelerate>=0.30' 'mediapipe==0.10.21' \
    eva-decord opencv-python-headless scipy einops sacrebleu pillow tqdm \
    fastapi 'uvicorn[standard]' websockets python-multipart && \
    pip install --no-cache-dir --no-deps \
    'omegaconf==2.0.6' 'hydra-core==1.0.7' 'antlr4-python3-runtime==4.8' bitarray PyYAML regex

# 2. Cached weights layer (only re-runs if download_weights.py changes)
COPY tools/download_weights.py /app/tools/download_weights.py
RUN python3 /app/tools/download_weights.py

# 2b. Web Push dependency (for lock-screen incoming call vibration/alerts)
RUN pip install --no-cache-dir pywebpush

# 2c. Pinned DINOv2 hub code, loaded with source='local' (see dinov2_hub_args): fetching it from GitHub
#     at startup hit the API rate limit (403) and failed cold starts.
ARG DINOV2_SHA=7764ea0f912e53c92e82eb78a2a1631e92725fc8
RUN mkdir -p /app/.torch/hub && \
    curl -fsSL https://codeload.github.com/facebookresearch/dinov2/tar.gz/${DINOV2_SHA} | tar xz -C /app/.torch/hub && \
    mv /app/.torch/hub/dinov2-${DINOV2_SHA} /app/.torch/hub/facebookresearch_dinov2_main && \
    test -f /app/.torch/hub/facebookresearch_dinov2_main/hubconf.py

# 3. App code layer (fast rebuilds when UI/server changes)
COPY . /app

EXPOSE 8080
CMD ["python3", "/app/app/server.py", "--checkpoint", "nzsl", "--host", "0.0.0.0", "--port", "8080"]
