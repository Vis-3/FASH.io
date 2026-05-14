# FASH.io

**Production-grade multimodal AI system that converts a product photo into a complete e-commerce listing — auto-generating descriptions, categorizing, detecting duplicates, and indexing for visual search.**

Live demo: [Dashboard](https://huggingface.co/spaces/Sanskar1120/fash-io-dashboard) · [API](https://huggingface.co/spaces/Sanskar1120/fash-io)

---

## The Problem

Small and mid-sized sellers on marketplaces spend hours writing product listings : descriptions, categories, tags. Most write bad ones. This system automates the entire catalog ingestion pipeline: seller uploads a photo, system handles the rest in under 100ms.

---

## Architecture

```mermaid
flowchart LR
    IMG[Product Image] --> VAL[Validation\nsize · format · blur]
    VAL --> CLIP[CLIP ViT-B/32\nONNX Runtime]
    CLIP --> EMB[512-dim\nembedding]
    EMB --> CLS[Category Classifier\n90 classes]
    EMB --> FAISS[FAISS IndexFlatIP\ncatalog search]
    EMB --> DEDUP[Duplicate Detection\ncosine > 0.97]
    IMG --> VLM[Moondream2 VLM\ndescription generation]
    CLS --> RESP[IngestResponse]
    FAISS --> RESP
    DEDUP --> RESP
    VLM --> RESP
    RESP --> DB[(SQLite\nproduct catalog)]
    RESP --> IDX[(FAISS Index\n+ metadata CSV)]
```

**Two-stage pipeline** — CLIP handles high-volume retrieval in milliseconds; Moondream handles low-volume generation in seconds. They never block each other.

| Component | Role | Latency |
|---|---|---|
| CLIP ViT-B/32 (ONNX) | Embedding + classification + dedup | ~8ms |
| Moondream2 VLM | Description generation | 2–3s |
| FAISS IndexFlatIP | Vector similarity search | <5ms |
| SQLite | Catalog persistence + review queue | <1ms |

---

## Production Metrics

Measured over 500 real requests, Dockerized, CPU-only:

| Metric | Value | Target |
|---|---|---|
| P50 latency | 67ms | — |
| P95 latency | 81ms | — |
| P99 latency | 92ms | 500ms |
| SLA (P99 ≤ 500ms) | 100% | ≥ 99% |
| Throughput | 56 rpm | — |

---

## Model Metrics

### Retrieval (fine-tuned CLIP)

| Metric | Value |
|---|---|
| R@1 | 0.454 |
| R@5 | 0.793 |
| R@10 | 0.892 |

Baseline (pretrained CLIP, no fine-tuning): R@1 ≈ 0.30. Fine-tuning improved R@1 by ~50%.

### Classification

| Metric | Value |
|---|---|
| Top-1 Accuracy | 88.2% |
| AUC-ROC | 0.994 |
| ECE | 0.013 |
| Cohen's Kappa | 0.875 |
| MCC | 0.875 |

### Description Generation (Qwen2-VL-2B QLoRA — trained, Moondream2 used for serving)

| Metric | Value |
|---|---|
| ROUGE-L | 0.678 |
| BLEU | 0.474 |

### ONNX Export

| | PyTorch | ONNX |
|---|---|---|
| Model size | 813MB | 351MB |
| CPU inference | 1× | 1.82× faster |

---

## Training

All training ran on Kaggle (T4 GPU).

### Dataset
- 44,035 fashion product images + text descriptions
- 90 clothing categories

### CLIP Fine-tuning
- Base: `openai/clip-vit-b-32`
- Unfroze: last 3 transformer blocks + projection heads (20.5% trainable params)
- Loss: NT-Xent contrastive loss
- Optimizer: AdamW, lr=1e-5
- Batch size: 128
- Epochs: 9
- Experiment tracking: W&B

### VLM Fine-tuning (Qwen2-VL-2B QLoRA)
- 2,000 (image, description) pairs
- QLoRA: r=16, alpha=32, 4-bit nf4 quantization
- Epochs: 3
- Replaced with Moondream2 for serving — Qwen runs ~8s/image on CPU vs Moondream's ~2s

### Train/Serve Skew Prevention
Preprocessing config (resize, normalization, augmentation params) is exported from training as `artifacts/preprocessing_config.json` and loaded exactly at inference time. No hardcoded constants in serving code.

---

## Quickstart

### Docker (recommended)

```bash
docker compose -f docker/docker-compose.yml up
```

API at `http://localhost:8000` · Dashboard at `http://localhost:8501`

### Local

```bash
pip install -r requirements.txt

# API
uvicorn backend.main:app --reload

# Dashboard (separate terminal)
streamlit run dashboard/app.py
```

---

## API Reference

### POST /ingest
```bash
curl -X POST http://localhost:8000/ingest \
  -F "file=@product.jpg" \
  -F "save=true"
```

```json
{
  "product_id": 42,
  "category": "Casual Shirts",
  "category_confidence": 0.91,
  "top5_categories": [["Casual Shirts", 0.91], ["Formal Shirts", 0.06]],
  "description": "A slim-fit navy blue cotton shirt with a button-down collar...",
  "is_duplicate": false,
  "needs_review": false,
  "similar_products": [...],
  "latency": {"total_ms": 74, "embed_ms": 8, "classify_ms": 3, "search_ms": 4, "generate_ms": 2890}
}
```

### POST /search/text
```bash
curl -X POST http://localhost:8000/search/text \
  -H "Content-Type: application/json" \
  -d '{"query": "red floral summer dress", "k": 10}'
```

### POST /search/image
```bash
curl -X POST http://localhost:8000/search/image \
  -F "file=@query.jpg" \
  -G -d "k=10"
```

### GET /health
```json
{
  "status": "ok",
  "index_size": 538,
  "components": {
    "clip":      {"status": "ok"},
    "faiss":     {"status": "ok", "detail": "538 vectors"},
    "generator": {"status": "ok", "detail": "CLIP zero-shot (no download)"},
    "database":  {"status": "ok"}
  }
}
```

### GET /metrics
Returns P50/P95/P99 latency, throughput, SLA, category distribution, embedding drift score, and review queue size.

---

## Monitoring

| Signal | Implementation |
|---|---|
| Latency (P50/P95/P99) | Rolling deque, configurable window |
| SLA compliance | % requests with P99 ≤ 500ms |
| Embedding drift | PSI vs baseline distribution captured post-training |
| Category distribution | Per-class count tracking |
| Confidence scores | Rolling mean + std |
| Review queue | Low-confidence predictions flagged for human review |
| Alerting | JSONL alert log, background thread, threshold-based |

**Drift detection**: PSI > 0.25 → warning; PSI > 0.50 → critical alert. Requires 500 samples before firing to avoid false positives on cold start.

---

## Project Structure

```
.
├── backend/
│   ├── main.py          # FastAPI app, all endpoints
│   ├── inference.py     # CLIP ONNX inference
│   ├── retrieval.py     # FAISS index load/search/persist
│   ├── generation.py    # Moondream2 description generation
│   ├── database.py      # SQLite catalog + review queue
│   ├── validation.py    # Image validation (size, blur, format)
│   └── schemas.py       # Pydantic request/response models
├── monitoring/
│   ├── metrics.py       # Rolling latency, throughput, confidence
│   ├── drift.py         # PSI embedding drift detection
│   ├── alerts.py        # Threshold alerting, background thread
│   └── logger.py        # Structured request logging
├── dashboard/
│   └── app.py           # Streamlit seller UI + ops monitoring
├── scripts/
│   ├── bulk_ingest.py          # Batch ingest from directory
│   ├── download_artifacts.py   # Pull models from HF Hub at startup
│   └── export_onnx.py          # Export CLIP to ONNX
├── tests/
│   ├── test_api.py
│   ├── test_pipeline.py
│   └── test_data_validation.py
├── docker/
│   ├── docker-compose.yml
│   ├── Dockerfile
│   └── entrypoint.sh
├── artifacts/
│   ├── preprocessing_config.json             # Exported from training
│   ├── baseline_metrics.json                 # Post-training eval results
│   └── embedding_baseline_distribution.json  # PSI baseline
├── config.py    # All paths, thresholds, env-based config
└── Dockerfile   # HuggingFace Spaces Docker image
```

---

## Design Decisions

**Why CLIP + VLM instead of just VLM?**
Retrieval at catalog scale requires embedding similarity, not generation. A VLM can describe an image but cannot search 500k products in 5ms. CLIP embeddings are the retrieval backbone; the VLM only runs once per ingest for description generation.

**Why fine-tune CLIP?**
Pretrained CLIP is trained on internet images and captions — not structured fashion photography. R@1 on our dataset was ~0.30 out of the box. Fine-tuning on 44k domain-specific pairs with contrastive loss brought it to 0.454 (+50%). The key was unfreezing only the last 3 transformer blocks to preserve general visual representations while adapting to fashion-specific features.

**Why ONNX?**
Target deployment is CPU-only (HuggingFace Spaces free tier). ONNX Runtime delivers 1.82× CPU speedup over PyTorch inference and cuts model size from 813MB to 351MB. This is what makes sub-100ms P99 achievable without a GPU.

**Why two-stage pipeline?**
CLIP embedding runs in ~8ms and handles all latency-sensitive operations (search, dedup, classify). Moondream generation runs in 2–3s but is called only once per new product. These are fully decoupled — `/search` never touches the VLM.

**Why Moondream2 instead of Qwen2-VL for serving?**
QLoRA fine-tuned Qwen2-VL-2B achieves better ROUGE-L (0.678) but runs at ~8s/image on CPU. At 50 products per batch that's 6+ minutes of blocking time — not viable. Moondream2 runs at ~2s with acceptable quality for the listing generation use case.

**Why SQLite?**
The catalog problem at small/mid seller scale doesn't need a distributed database. SQLite handles concurrent reads, has zero operational overhead, and persists to a single file that can be versioned and uploaded to an artifact store. Single container, no external dependencies.

---

## What's Next

- [ ] CI/CD: auto-retrain trigger when PSI drift > 0.5 sustained for 48h
- [ ] Load testing: k6 scripts for throughput benchmarking under concurrent load
- [ ] Reranking: cross-encoder rerank top-K CLIP results for higher R@1
- [ ] Batch ingest API: async job queue for bulk catalog uploads
- [ ] Active learning: route low-confidence predictions to labeling pipeline
- [ ] INT8 quantization: further CPU speedup via ONNX INT8 export

---

## Stack

| Layer | Technology |
|---|---|
| Training | PyTorch, open-clip, PEFT, bitsandbytes, Weights & Biases |
| Serving | FastAPI, ONNX Runtime, FAISS, SQLite |
| Monitoring | Evidently AI, PSI drift, rolling metrics, structured logging |
| Dashboard | Streamlit |
| Infra | Docker, Docker Compose, HuggingFace Spaces |
