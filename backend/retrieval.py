"""
FAISS-backed similarity search and duplicate detection.

Index uses inner-product metric on L2-normalized embeddings (equivalent to
cosine similarity). Circuit breaker protects the search path if FAISS
encounters repeated failures.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import faiss
import numpy as np
import pandas as pd

import config
from backend.schemas import SimilarProduct, SearchResult
from monitoring.metrics import record_latency


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------

_index: faiss.Index | None = None
_embeddings: np.ndarray | None = None          # (N, 512) float32, L2-normalized
_metadata: pd.DataFrame | None = None
_index_lock = threading.Lock()
_index_updated_at: float | None = None

# Circuit breaker
_cb_failures: int = 0
_cb_open_since: float | None = None
_CB_THRESHOLD: int = config.CIRCUIT_BREAKER_THRESHOLD
_CB_RESET_S: int = config.CIRCUIT_BREAKER_RESET_S


# ---------------------------------------------------------------------------
# Load
# ---------------------------------------------------------------------------


def load_index() -> None:
    """Load FAISS index + catalog metadata. Call once at startup."""
    global _index, _embeddings, _metadata, _index_updated_at

    # Prevent OpenMP thread contention when FAISS and PyTorch share BLAS
    faiss.omp_set_num_threads(1)

    with _index_lock:
        _index = faiss.read_index(str(config.FAISS_INDEX_PATH))
        _embeddings = np.load(str(config.CATALOG_EMBEDDINGS_PATH)).astype(np.float32)
        _metadata = pd.read_csv(config.CATALOG_METADATA_PATH).reset_index(drop=True)
        _metadata.index = _metadata.index.astype(int)
        _index_updated_at = time.time()


def _ensure_loaded() -> None:
    if _index is None:
        load_index()


# ---------------------------------------------------------------------------
# Circuit breaker helpers
# ---------------------------------------------------------------------------


def _is_circuit_open() -> bool:
    global _cb_open_since
    if _cb_open_since is None:
        return False
    if time.time() - _cb_open_since >= _CB_RESET_S:
        _cb_open_since = None
        return False
    return True


def _cb_record_failure() -> None:
    global _cb_failures, _cb_open_since
    _cb_failures += 1
    if _cb_failures >= _CB_THRESHOLD:
        _cb_open_since = time.time()


def _cb_record_success() -> None:
    global _cb_failures, _cb_open_since
    _cb_failures = 0
    _cb_open_since = None


# ---------------------------------------------------------------------------
# Core search
# ---------------------------------------------------------------------------


def _row_to_search_result(rank: int, idx: int, score: float) -> SearchResult:
    if idx < 0 or idx >= len(_metadata):
        return SearchResult(
            rank=rank, product_id=idx, image_path="", display_name="unknown",
            category="unknown", similarity_score=float(score),
        )
    row = _metadata.iloc[idx]
    return SearchResult(
        rank=rank,
        product_id=int(idx),
        image_path=str(row.get("image", "")),
        display_name=str(row.get("display_name", "")),
        category=str(row.get("category", "")),
        similarity_score=float(np.clip(score, 0.0, 1.0)),
        description=str(row.get("text", "")) if pd.notna(row.get("text")) else None,
    )


def _row_to_similar(idx: int, score: float) -> SimilarProduct:
    if idx < 0 or idx >= len(_metadata):
        return SimilarProduct(
            product_id=idx, image_path="", display_name="unknown",
            category="unknown", similarity_score=float(score),
        )
    row = _metadata.iloc[idx]
    return SimilarProduct(
        product_id=int(idx),
        image_path=str(row.get("image", "")),
        display_name=str(row.get("display_name", "")),
        category=str(row.get("category", "")),
        similarity_score=float(np.clip(score, 0.0, 1.0)),
        description=str(row.get("text", "")) if pd.notna(row.get("text")) else None,
    )


def search_similar(
    embedding: np.ndarray,
    k: int = config.DEFAULT_SEARCH_K,
    category_filter: str | None = None,
) -> tuple[list[SearchResult], float]:
    """
    Return top-k similar products.
    Returns (results, latency_ms).
    On circuit breaker open → returns ([], 0.0).
    """
    _ensure_loaded()
    t0 = time.perf_counter()

    if _is_circuit_open():
        return [], 0.0

    try:
        q = embedding.reshape(1, -1).astype(np.float32)
        # Fetch extra results if we'll filter by category
        fetch_k = k * 4 if category_filter else k
        with _index_lock:
            scores, indices = _index.search(q, fetch_k)

        results: list[SearchResult] = []
        rank = 1
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            row = _metadata.iloc[idx]
            if category_filter and str(row.get("category", "")) != category_filter:
                continue
            results.append(_row_to_search_result(rank, idx, score))
            rank += 1
            if len(results) >= k:
                break

        _cb_record_success()
        latency_ms = (time.perf_counter() - t0) * 1000
        record_latency("search", latency_ms)
        return results, latency_ms

    except Exception as exc:  # noqa: BLE001
        _cb_record_failure()
        import logging
        logging.getLogger(__name__).error("FAISS search error: %s", exc)
        latency_ms = (time.perf_counter() - t0) * 1000
        return [], latency_ms


def detect_duplicate(
    embedding: np.ndarray,
    threshold: float = config.DUPLICATE_SIMILARITY_THRESHOLD,
) -> tuple[bool, int | None, float | None]:
    """
    Check if embedding matches an existing catalog entry above threshold.
    Returns (is_duplicate, matching_idx, similarity_score).
    """
    _ensure_loaded()

    if _is_circuit_open():
        return False, None, None

    try:
        q = embedding.reshape(1, -1).astype(np.float32)
        with _index_lock:
            scores, indices = _index.search(q, 1)

        top_score = float(scores[0][0])
        top_idx = int(indices[0][0])

        if top_idx >= 0 and top_score >= threshold:
            return True, top_idx, top_score
        return False, None, None

    except Exception as exc:  # noqa: BLE001
        _cb_record_failure()
        import logging
        logging.getLogger(__name__).error("FAISS duplicate check error: %s", exc)
        return False, None, None


def get_similar_products(
    embedding: np.ndarray, k: int = 6
) -> list[SimilarProduct]:
    """Lightweight helper — returns SimilarProduct list (for /ingest response)."""
    _ensure_loaded()

    if _is_circuit_open():
        return []

    try:
        q = embedding.reshape(1, -1).astype(np.float32)
        with _index_lock:
            scores, indices = _index.search(q, k)
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx >= 0:
                results.append(_row_to_similar(idx, score))
        return results
    except Exception:  # noqa: BLE001
        return []


# ---------------------------------------------------------------------------
# Index refresh (called after new products are stored)
# ---------------------------------------------------------------------------


def refresh_index(
    new_embedding: np.ndarray,
    product_id: int,
    image_path: str = "",
    display_name: str = "",
    category: str = "",
    description: str = "",
) -> None:
    """
    Append a single new embedding + metadata row to the live FAISS index.
    The persisted .index file is NOT updated here — call persist_index() after.
    """
    global _embeddings, _metadata, _index_updated_at

    with _index_lock:
        vec = new_embedding.reshape(1, -1).astype(np.float32)
        _index.add(vec)
        _embeddings = np.vstack([_embeddings, vec])
        new_row = pd.DataFrame([{
            "image":        image_path,
            "display_name": display_name or Path(image_path).stem,
            "category":     category,
            "text":         description,
        }])
        _metadata = pd.concat([_metadata, new_row], ignore_index=True)
        _index_updated_at = time.time()


def persist_index() -> None:
    """Write the current in-memory FAISS index and metadata back to disk."""
    with _index_lock:
        faiss.write_index(_index, str(config.FAISS_INDEX_PATH))
        _metadata.to_csv(config.CATALOG_METADATA_PATH, index=False)


def index_size() -> int:
    if _index is None:
        return 0
    return int(_index.ntotal)


def index_freshness() -> float | None:
    return _index_updated_at
