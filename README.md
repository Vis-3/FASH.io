---
title: FASH.io
emoji: 👗
colorFrom: purple
colorTo: indigo
sdk: docker
pinned: false
app_port: 7860
---

# FASH.io — Fashion Intelligence Platform

A production-grade fashion product intelligence API built on fine-tuned CLIP (ViT-B/32).

## What it does

- **Ingest** fashion product images → auto-classifies category, generates attribute descriptions, detects duplicates, and adds to the searchable catalog
- **Search** the catalog by image or text query using FAISS similarity search
- **Monitor** pipeline health, latency SLAs, and embedding drift in real time

## Architecture

```
Image Upload → Blur/Product Validation → CLIP Embedding (ONNX Runtime, ~67ms P50)
            → Zero-shot Category Classification → Attribute Description Generation
            → FAISS Duplicate Detection → SQLite Storage → FAISS Index Update
```

**Stack:** FastAPI · CLIP ViT-B/32 (fine-tuned on fashion) · ONNX Runtime · FAISS · SQLite · Streamlit

## API

Interactive docs at `/docs` (Swagger UI).

| Endpoint | Description |
|---|---|
| `POST /ingest` | Upload image → full pipeline |
| `POST /search/image` | Image similarity search |
| `POST /search/text` | Text similarity search |
| `GET /health` | Component health check |
| `GET /metrics` | Latency / drift / throughput stats |

## Notes

- First startup takes ~2–3 minutes (downloading model weights ~1.8 GB)
- Ingested products persist for the session; index resets on Space restart
- ONNX Runtime CPU inference: P50 ~67ms, P99 ~92ms end-to-end
