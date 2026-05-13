"""
Download large artifacts from HF Hub dataset at Space startup.

Required env vars:
  HF_ARTIFACTS_REPO  — e.g. "yourname/fash-io-artifacts"
  HF_TOKEN           — HF access token (set as Space secret for private repos)
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
ARTIFACTS_DIR = ROOT / "artifacts"
DATA_DIR = ROOT / "data"

ARTIFACTS_DIR.mkdir(exist_ok=True)
DATA_DIR.mkdir(exist_ok=True)

REPO_ID = os.environ.get("HF_ARTIFACTS_REPO", "")
TOKEN = os.environ.get("HF_TOKEN")

if not REPO_ID:
    print("HF_ARTIFACTS_REPO not set — skipping artifact download (local mode)")
    sys.exit(0)

try:
    from huggingface_hub import hf_hub_download
except ImportError:
    print("huggingface_hub not installed — skipping download")
    sys.exit(0)

ARTIFACT_FILES = [
    "best_clip_fashion.pt",
    "category_classifier.pt",
    "clip_visual.onnx",
    "catalog_faiss.index",
    "catalog_embeddings.npy",
    "catalog_metadata.csv",
    "label_encoder.pkl",
    "demo.csv",
    "demo_product.jpg",
]

DATA_FILES = [
    "fash_io.db",
]

def download(filename: str, local_dir: Path) -> None:
    dest = local_dir / filename
    if dest.exists():
        print(f"  ✓ {filename} (cached)")
        return
    print(f"  ↓ {filename} ...", flush=True)
    hf_hub_download(
        repo_id=REPO_ID,
        filename=filename,
        repo_type="dataset",
        local_dir=str(local_dir),
        token=TOKEN,
    )
    print(f"  ✓ {filename}")

print(f"Downloading artifacts from {REPO_ID} ...")
for f in ARTIFACT_FILES:
    download(f, ARTIFACTS_DIR)

print("Downloading data files ...")
for f in DATA_FILES:
    download(f, DATA_DIR)

print("All artifacts ready.")
