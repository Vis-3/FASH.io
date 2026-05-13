"""Pydantic request/response schemas for all FASH.io API endpoints."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field, field_validator


# ---------------------------------------------------------------------------
# Shared sub-models
# ---------------------------------------------------------------------------


class LatencyBreakdown(BaseModel):
    validate_ms: float = 0.0
    embed_ms: float = 0.0
    classify_ms: float = 0.0
    generate_ms: float = 0.0
    search_ms: float = 0.0
    db_ms: float = 0.0
    total_ms: float = 0.0


class SimilarProduct(BaseModel):
    product_id: int
    image_path: str
    display_name: str
    category: str
    similarity_score: float = Field(ge=0.0, le=1.0)
    description: str | None = None


# ---------------------------------------------------------------------------
# Ingest
# ---------------------------------------------------------------------------


class IngestResponse(BaseModel):
    product_id: int
    image_path: str
    description: str
    category: str
    category_confidence: float = Field(ge=0.0, le=1.0)
    top5_categories: list[tuple[str, float]] = Field(default_factory=list)
    is_duplicate: bool
    duplicate_of: int | None = None
    duplicate_similarity: float | None = None
    similar_products: list[SimilarProduct] = Field(default_factory=list)
    needs_review: bool
    review_reasons: list[str] = Field(default_factory=list)
    latency: LatencyBreakdown
    model_versions: dict[str, str] = Field(default_factory=dict)
    timestamp: datetime = Field(default_factory=datetime.utcnow)


# ---------------------------------------------------------------------------
# Search
# ---------------------------------------------------------------------------


class TextSearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=1000)
    k: int = Field(default=10, ge=1, le=50)
    category_filter: str | None = None


class SearchResult(BaseModel):
    rank: int
    product_id: int
    image_path: str
    display_name: str
    category: str
    similarity_score: float = Field(ge=0.0, le=1.0)
    description: str | None = None


class SearchResponse(BaseModel):
    query_type: str  # "image" | "text"
    results: list[SearchResult]
    total_found: int
    latency: LatencyBreakdown
    timestamp: datetime = Field(default_factory=datetime.utcnow)


# ---------------------------------------------------------------------------
# Product retrieval
# ---------------------------------------------------------------------------


class ProductResponse(BaseModel):
    product_id: int
    image_path: str
    description: str
    category: str
    category_confidence: float
    is_duplicate: bool
    duplicate_of: int | None = None
    timestamp: datetime
    model_versions: dict[str, str]


# ---------------------------------------------------------------------------
# Health / metrics
# ---------------------------------------------------------------------------


class ComponentHealth(BaseModel):
    status: str  # "ok" | "degraded" | "down"
    latency_ms: float | None = None
    detail: str | None = None


class HealthResponse(BaseModel):
    status: str
    components: dict[str, ComponentHealth]
    uptime_s: float
    index_size: int
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class LatencyStats(BaseModel):
    p50_ms: float
    p95_ms: float
    p99_ms: float
    mean_ms: float
    sample_count: int


class MetricsResponse(BaseModel):
    latency: LatencyStats
    throughput_rpm: float
    confidence_mean: float
    confidence_std: float
    sla_pct: float          # % requests under latency budget
    requests_total: int
    failures_total: int
    failure_rate: float
    category_counts: dict[str, int]
    drift_score: float | None = None
    drift_flagged: bool = False
    drift_sample_count: int = 0
    review_queue_size: int
    index_freshness: datetime | None = None
    timestamp: datetime = Field(default_factory=datetime.utcnow)


# ---------------------------------------------------------------------------
# Validation result (internal, also surfaced to callers)
# ---------------------------------------------------------------------------


class ValidationResult(BaseModel):
    valid: bool
    blur_score: float
    is_blurry: bool
    is_product: bool
    product_confidence: float
    format_ok: bool
    image_format: str
    width: int
    height: int
    reasons: list[str] = Field(default_factory=list)
