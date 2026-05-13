# FASH.io — HuggingFace Spaces image (CPU inference, ONNX Runtime)
# Large artifacts are downloaded from HF Hub at startup via scripts/download_artifacts.py
# Set HF_ARTIFACTS_REPO and HF_TOKEN as Space secrets.

FROM python:3.12-slim

WORKDIR /app

# System libs: libgomp (FAISS), OpenCV headless, curl (healthcheck)
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgomp1 libglib2.0-0 libsm6 libxrender1 libxext6 curl \
    && rm -rf /var/lib/apt/lists/*

# CPU-only PyTorch (avoids pulling the 2GB CUDA bundle)
RUN pip install --no-cache-dir \
        torch==2.3.0+cpu torchvision==0.18.0+cpu \
        --index-url https://download.pytorch.org/whl/cpu

# Python deps
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Source code
COPY config.py .
COPY backend/  backend/
COPY monitoring/ monitoring/
COPY dashboard/ dashboard/
COPY scripts/  scripts/
COPY assets/   assets/

# Small artifacts that are safe to include in the image
COPY artifacts/preprocessing_config.json  artifacts/
COPY artifacts/baseline_metrics.json      artifacts/
COPY artifacts/embedding_baseline_distribution.json artifacts/
COPY artifacts/qwen_metrics.json          artifacts/

# Entrypoint
COPY docker/entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh

# Runtime dirs
RUN mkdir -p data logs

ENV FASH_ENV=prod \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    HF_HUB_DISABLE_PROGRESS_BARS=1 \
    HF_HUB_DISABLE_SYMLINKS_WARNING=1 \
    PORT=7860

EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=10s --start-period=180s --retries=5 \
    CMD curl -f http://localhost:7860/health || exit 1

ENTRYPOINT ["/entrypoint.sh"]
