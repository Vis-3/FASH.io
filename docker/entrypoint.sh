#!/bin/bash
set -e

echo "=== FASH.io Startup ==="

# Download large artifacts from HF Hub (no-op if HF_ARTIFACTS_REPO not set)
python scripts/download_artifacts.py

echo "=== Starting API on port ${PORT:-7860} ==="
exec uvicorn backend.main:app \
    --host 0.0.0.0 \
    --port "${PORT:-7860}" \
    --workers 1
