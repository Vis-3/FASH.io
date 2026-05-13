# FASH.io — production image (CPU inference, ONNX Runtime for CLIP)
# Prerequisites: run `python scripts/export_onnx.py` before building
#                to generate artifacts/clip_visual.onnx

FROM python:3.12-slim

WORKDIR /app

# System libs: libgomp (FAISS), OpenCV headless, curl (healthcheck)
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgomp1 libglib2.0-0 libsm6 libxrender1 libxext6 curl \
    && rm -rf /var/lib/apt/lists/*

# Install CPU-only PyTorch first (smaller than default CUDA bundle)
RUN pip install --no-cache-dir \
        torch==2.3.0+cpu torchvision==0.18.0+cpu \
        --index-url https://download.pytorch.org/whl/cpu

# Remaining Python deps
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Source code
COPY config.py .
COPY backend/  backend/
COPY monitoring/ monitoring/
COPY dashboard/ dashboard/

# Artifacts (weights, FAISS index, ONNX model)
# Large files — mount as volume in production; COPY here for self-contained image
COPY artifacts/ artifacts/

# Runtime dirs
RUN mkdir -p data logs

ENV FASH_ENV=prod \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    HF_HUB_DISABLE_PROGRESS_BARS=1 \
    HF_HUB_DISABLE_SYMLINKS_WARNING=1

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]
