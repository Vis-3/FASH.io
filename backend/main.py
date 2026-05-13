"""
FASH.io FastAPI backend.

Endpoints:
  POST /ingest        — full pipeline: validate → embed → classify → generate → dedup → store
  POST /search/image  — image-based similarity search
  POST /search/text   — text-based similarity search
  GET  /product/{id}  — retrieve product by id
  GET  /health        — pipeline component health check
  GET  /metrics       — latency/throughput/drift stats
  GET  /demo-image    — serve demo_product.jpg artifact
  GET  /alerts        — recent alert log entries (last 50)

All responses include X-Latency-Total-Ms and X-P99-Ms headers.
Low-confidence predictions (< threshold) are flagged for the review queue.
"""

from __future__ import annotations

import io
import sys
import threading
import time
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

# Add project root to path so absolute imports work when uvicorn is run from
# any working directory.
sys.path.insert(0, str(Path(__file__).parent.parent))

import config
import backend.database as db
import backend.inference as inference
import backend.retrieval as retrieval
import backend.generation as generation
import backend.validation as validation
from backend.schemas import (
    HealthResponse, ComponentHealth,
    IngestResponse, LatencyBreakdown,
    MetricsResponse, LatencyStats,
    ProductResponse, SearchResponse, SearchResult,
    TextSearchRequest,
)
from monitoring import alerts, drift, metrics, logger


# ---------------------------------------------------------------------------
# Lifespan — load models on startup
# ---------------------------------------------------------------------------


@asynccontextmanager
async def lifespan(app: FastAPI):
    db.init_db()
    retrieval.load_index()        # load FAISS first to avoid OpenMP/BLAS conflicts with PyTorch
    inference.load_models()
    generation._attr_embeddings()  # pre-warm zero-shot attribute cache
    metrics.seed_metrics_from_db()  # replay ingestion history so dashboard shows stats on startup
    _start_background_alert_thread()
    yield


def _start_background_alert_thread() -> None:
    def _loop() -> None:
        while True:
            time.sleep(60)
            dr = drift.compute_drift()
            alerts.check_all(drift_score=dr.overall_score, drift_flagged=dr.flagged)

    t = threading.Thread(target=_loop, daemon=True, name="alert-loop")
    t.start()


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

app = FastAPI(
    title="FASH.io",
    description="Multimodal fashion product catalog API",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Middleware — measure total latency and attach to response header
# ---------------------------------------------------------------------------


@app.middleware("http")
async def latency_header_middleware(request: Request, call_next):
    t0 = time.perf_counter()
    response = await call_next(request)
    total_ms = (time.perf_counter() - t0) * 1000
    response.headers["X-Latency-Total-Ms"] = f"{total_ms:.2f}"
    stats = metrics.get_stats()
    response.headers["X-P99-Ms"] = f"{stats.p99_ms:.2f}"
    return response


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _read_upload(file: UploadFile) -> bytes:
    return file.file.read()


def _pil_from_bytes(raw: bytes):
    from PIL import Image
    return Image.open(io.BytesIO(raw)).convert("RGB")


def _model_versions() -> dict[str, str]:
    return {
        "clip": config.CLIP_MODEL_VERSION,
        "classifier": config.CLASSIFIER_VERSION,
        "generator": config.GENERATOR_VERSION,
    }


# ---------------------------------------------------------------------------
# POST /ingest
# ---------------------------------------------------------------------------


@app.post("/ingest", response_model=IngestResponse)
async def ingest(
    file: UploadFile = File(..., description="Product image (JPEG/PNG/WEBP)"),
    save: bool = Form(default=True, description="Persist to database"),
):
    """
    Full ingestion pipeline:
    1. Validate image
    2. Embed (CLIP retrieval model)
    3. Classify category
    4. Generate description (Qwen2-VL)
    5. Detect duplicates (FAISS)
    6. Store in SQLite + refresh index
    """
    t_total = time.perf_counter()
    image_bytes = _read_upload(file)
    image_path = file.filename or "upload.jpg"
    review_reasons: list[str] = []

    # --- 1. Fast validate (format + size + blur, no CLIP) ---
    t0 = time.perf_counter()
    val_result = validation.validate_image(image_bytes, run_product_check=False)
    validate_ms = (time.perf_counter() - t0) * 1000

    if not val_result.valid:
        total_ms = (time.perf_counter() - t_total) * 1000
        db.log_ingestion(
            product_id=None, image_path=image_path, status="invalid",
            validate_ms=validate_ms, total_ms=total_ms,
            error_detail="; ".join(val_result.reasons),
        )
        logger.log_ingestion_event(
            product_id=None, image_path=image_path, status="invalid",
            validate_ms=validate_ms, total_ms=total_ms,
            error_detail="; ".join(val_result.reasons),
        )
        metrics.record_request(total_ms, success=True)  # validation reject is expected, not a pipeline failure
        raise HTTPException(422, detail={"validation_failed": val_result.reasons})

    image = _pil_from_bytes(image_bytes)

    # --- 2. Embed (one CLIP forward pass — shared by product check + retrieval) ---
    t0 = time.perf_counter()
    emb_result = inference.get_image_embedding(image)
    embed_ms = emb_result.latency_ms

    # --- 2b. Product detection — reuses embedding, no extra CLIP pass ---
    product_score = validation.check_product_from_embedding(emb_result.embedding)
    if product_score < config.NON_PRODUCT_SIMILARITY_THRESHOLD:
        total_ms = (time.perf_counter() - t_total) * 1000
        reason = f"non_product:score={product_score:.3f}"
        db.log_ingestion(
            product_id=None, image_path=image_path, status="invalid",
            validate_ms=validate_ms, embed_ms=embed_ms, total_ms=total_ms,
            error_detail=reason,
        )
        logger.log_ingestion_event(
            product_id=None, image_path=image_path, status="invalid",
            validate_ms=validate_ms, embed_ms=embed_ms, total_ms=total_ms,
            error_detail=reason,
        )
        metrics.record_request(total_ms, success=True)  # non-product reject is expected
        raise HTTPException(422, detail={"validation_failed": [reason]})

    # --- 3. Classify (head-only — reuses retrieval embedding, no second CLIP pass) ---
    t0 = time.perf_counter()
    clf_result = inference.classify_from_embedding(emb_result.embedding)
    classify_ms = clf_result.latency_ms

    if clf_result.confidence < config.LOW_CONFIDENCE_FLAG:
        review_reasons.append(f"low_classifier_confidence:{clf_result.confidence:.3f}")
    if clf_result.confidence < config.CONFIDENCE_THRESHOLD:
        review_reasons.append("confidence_below_threshold")

    # --- 4. Generate description ---
    t0 = time.perf_counter()
    gen_result = generation.generate_description(
        image, embedding=emb_result.embedding, category=clf_result.category
    )
    generate_ms = gen_result.latency_ms

    if gen_result.needs_review:
        review_reasons.append(f"generation_flagged:{gen_result.failure_reason}")

    # --- 5. Duplicate detection + similar products ---
    t0 = time.perf_counter()
    is_dup, dup_idx, dup_sim = retrieval.detect_duplicate(emb_result.embedding)
    similar = retrieval.get_similar_products(emb_result.embedding, k=6) if not is_dup else []
    search_ms = (time.perf_counter() - t0) * 1000

    total_ms = (time.perf_counter() - t_total) * 1000

    # Only flag latency exceedance when generation actually ran (< 1ms means skipped)
    if total_ms > config.LATENCY_BUDGET_MS and generate_ms >= 1.0:
        review_reasons.append(f"latency_budget_exceeded:{total_ms:.0f}ms")

    needs_review = len(review_reasons) > 0
    lat = LatencyBreakdown(
        validate_ms=validate_ms,
        embed_ms=embed_ms,
        classify_ms=classify_ms,
        generate_ms=generate_ms,
        search_ms=search_ms,
        total_ms=total_ms,
    )

    # --- 6. Store ---
    product_id = 0
    if save and not is_dup:
        db_t0 = time.perf_counter()
        product_id = db.insert_product(
            image_path=image_path,
            embedding=emb_result.embedding,
            description=gen_result.description,
            category=clf_result.category,
            category_confidence=clf_result.confidence,
            top5_categories=clf_result.top5,
            is_duplicate=is_dup,
            duplicate_of=dup_idx,
            duplicate_similarity=dup_sim,
            needs_review=needs_review,
            review_reasons=review_reasons,
        )
        lat.db_ms = (time.perf_counter() - db_t0) * 1000
        retrieval.refresh_index(
            emb_result.embedding,
            product_id,
            image_path=image_path,
            display_name=Path(image_path).stem,
            category=clf_result.category,
            description=gen_result.description,
        )
        retrieval.persist_index()

    # Record metrics
    metrics.record_request(total_ms, success=True)
    metrics.record_confidence(clf_result.confidence)
    metrics.record_category(clf_result.category)
    metrics.record_latency("total", total_ms)
    drift.push_embedding(emb_result.embedding, clf_result.category)

    # Log
    db.log_ingestion(
        product_id=product_id, image_path=image_path,
        status="duplicate" if is_dup else "ok",
        category=clf_result.category,
        category_confidence=clf_result.confidence,
        is_duplicate=is_dup, needs_review=needs_review,
        validate_ms=validate_ms, embed_ms=embed_ms,
        classify_ms=classify_ms, generate_ms=generate_ms,
        search_ms=search_ms, total_ms=total_ms,
    )
    logger.log_ingestion_event(
        product_id=product_id, image_path=image_path,
        status="duplicate" if is_dup else "ok",
        category=clf_result.category,
        category_confidence=clf_result.confidence,
        is_duplicate=is_dup, needs_review=needs_review,
        validate_ms=validate_ms, embed_ms=embed_ms,
        classify_ms=classify_ms, generate_ms=generate_ms,
        search_ms=search_ms, total_ms=total_ms,
    )

    return IngestResponse(
        product_id=product_id,
        image_path=image_path,
        description=gen_result.description,
        category=clf_result.category,
        category_confidence=clf_result.confidence,
        top5_categories=clf_result.top5,
        is_duplicate=is_dup,
        duplicate_of=dup_idx,
        duplicate_similarity=dup_sim,
        similar_products=similar,
        needs_review=needs_review,
        review_reasons=review_reasons,
        latency=lat,
        model_versions=_model_versions(),
    )


# ---------------------------------------------------------------------------
# POST /search/image
# ---------------------------------------------------------------------------


@app.post("/search/image", response_model=SearchResponse)
async def search_by_image(
    file: UploadFile = File(...),
    k: int = Query(default=10, ge=1, le=50),
    category_filter: str | None = Query(default=None),
):
    t0 = time.perf_counter()

    image_bytes = _read_upload(file)
    image = _pil_from_bytes(image_bytes)

    emb_result = inference.get_image_embedding(image)
    results, search_ms = retrieval.search_similar(
        emb_result.embedding, k=k, category_filter=category_filter
    )

    total_ms = (time.perf_counter() - t0) * 1000
    lat = LatencyBreakdown(embed_ms=emb_result.latency_ms, search_ms=search_ms, total_ms=total_ms)

    logger.log_query_event(
        query_type="image", result_count=len(results),
        embed_ms=emb_result.latency_ms, search_ms=search_ms, total_ms=total_ms,
    )
    db.log_query(
        query_type="image", result_count=len(results),
        embed_ms=emb_result.latency_ms, search_ms=search_ms, total_ms=total_ms,
    )

    return SearchResponse(
        query_type="image",
        results=results,
        total_found=len(results),
        latency=lat,
    )


# ---------------------------------------------------------------------------
# POST /search/text
# ---------------------------------------------------------------------------


@app.post("/search/text", response_model=SearchResponse)
async def search_by_text(body: TextSearchRequest):
    t0 = time.perf_counter()

    emb_result = inference.get_text_embedding(body.query)
    results, search_ms = retrieval.search_similar(
        emb_result.embedding, k=body.k, category_filter=body.category_filter
    )

    total_ms = (time.perf_counter() - t0) * 1000
    lat = LatencyBreakdown(embed_ms=emb_result.latency_ms, search_ms=search_ms, total_ms=total_ms)

    logger.log_query_event(
        query_type="text", query_text=body.query[:200],
        result_count=len(results),
        embed_ms=emb_result.latency_ms, search_ms=search_ms, total_ms=total_ms,
    )
    db.log_query(
        query_type="text", query_text=body.query[:200],
        result_count=len(results),
        embed_ms=emb_result.latency_ms, search_ms=search_ms, total_ms=total_ms,
    )

    return SearchResponse(
        query_type="text",
        results=results,
        total_found=len(results),
        latency=lat,
    )


# ---------------------------------------------------------------------------
# GET /product/{id}
# ---------------------------------------------------------------------------


@app.get("/product/{product_id}", response_model=ProductResponse)
async def get_product(product_id: int):
    row = db.get_product(product_id)
    if row is None:
        raise HTTPException(404, detail=f"Product {product_id} not found")

    return ProductResponse(
        product_id=row["id"],
        image_path=row["image_path"],
        description=row["description"],
        category=row["category"],
        category_confidence=row["category_confidence"],
        is_duplicate=bool(row["is_duplicate"]),
        duplicate_of=row["duplicate_of"],
        timestamp=datetime.fromisoformat(row["timestamp"]),
        model_versions={
            "clip": row["clip_model_version"],
            "classifier": row["classifier_version"],
            "generator": row["generator_version"],
        },
    )


# ---------------------------------------------------------------------------
# GET /health
# ---------------------------------------------------------------------------


@app.get("/health", response_model=HealthResponse)
async def health():
    components: dict[str, ComponentHealth] = {}

    # CLIP models
    try:
        inference._ensure_loaded()
        components["clip"] = ComponentHealth(status="ok")
    except Exception as exc:
        components["clip"] = ComponentHealth(status="down", detail=str(exc))

    # FAISS
    try:
        retrieval._ensure_loaded()
        components["faiss"] = ComponentHealth(
            status="ok", detail=f"{retrieval.index_size()} vectors"
        )
    except Exception as exc:
        components["faiss"] = ComponentHealth(status="down", detail=str(exc))

    # Generation
    components["generator"] = ComponentHealth(status="ok", detail="CLIP zero-shot (no download)")

    # Database
    try:
        db.review_queue_size()
        components["database"] = ComponentHealth(status="ok")
    except Exception as exc:
        components["database"] = ComponentHealth(status="down", detail=str(exc))

    overall = "ok"
    if any(c.status == "down" for c in components.values()):
        overall = "degraded"

    stats = metrics.get_stats()
    return HealthResponse(
        status=overall,
        components=components,
        uptime_s=stats.uptime_s,
        index_size=retrieval.index_size(),
    )


# ---------------------------------------------------------------------------
# GET /metrics
# ---------------------------------------------------------------------------


@app.get("/metrics", response_model=MetricsResponse)
async def get_metrics():
    stats = metrics.get_stats()
    dr = drift.compute_drift()
    freshness = None
    if retrieval.index_freshness():
        freshness = datetime.utcfromtimestamp(retrieval.index_freshness())

    return MetricsResponse(
        latency=LatencyStats(
            p50_ms=stats.p50_ms,
            p95_ms=stats.p95_ms,
            p99_ms=stats.p99_ms,
            mean_ms=stats.mean_ms,
            sample_count=stats.latency_sample_count,
        ),
        throughput_rpm=stats.throughput_rpm,
        confidence_mean=stats.confidence_mean,
        confidence_std=stats.confidence_std,
        sla_pct=stats.sla_pct,
        requests_total=stats.requests_total,
        failures_total=stats.failures_total,
        failure_rate=stats.failure_rate,
        category_counts=stats.category_counts,
        drift_score=dr.overall_score,
        drift_flagged=dr.flagged,
        drift_sample_count=dr.sample_count,
        review_queue_size=db.review_queue_size(),
        index_freshness=freshness,
    )


# ---------------------------------------------------------------------------
# GET /demo-image
# ---------------------------------------------------------------------------


@app.get("/demo-image")
async def demo_image():
    from fastapi.responses import FileResponse
    path = config.ARTIFACTS_DIR / "demo_product.jpg"
    if not path.exists():
        raise HTTPException(status_code=404, detail="Demo image not available")
    return FileResponse(str(path), media_type="image/jpeg")


# ---------------------------------------------------------------------------
# GET /alerts
# ---------------------------------------------------------------------------


@app.get("/alerts")
async def get_alerts():
    alert_path = config.ALERT_LOG_PATH
    if not alert_path.exists():
        return {"alerts": []}
    import json as _json
    entries = []
    for line in alert_path.read_text(encoding="utf-8").strip().splitlines():
        try:
            entries.append(_json.loads(line))
        except Exception:
            pass
    return {"alerts": entries[-50:]}


# ---------------------------------------------------------------------------
# Dev entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("backend.main:app", host="0.0.0.0", port=8000, reload=config.DEBUG)
