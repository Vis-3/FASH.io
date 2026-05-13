"""
Structured JSON request logger.

Writes to a rotating JSONL file AND inserts into the SQLite ingestion/query log.
Every log entry carries timestamp, latency breakdown, confidence, category, flags,
and model versions for future retraining provenance.
"""

from __future__ import annotations

import json
import logging
import logging.handlers
import time
from datetime import datetime
from pathlib import Path

import config


# ---------------------------------------------------------------------------
# Rotating file logger
# ---------------------------------------------------------------------------

_file_logger: logging.Logger | None = None


def _get_file_logger() -> logging.Logger:
    global _file_logger
    if _file_logger is not None:
        return _file_logger

    logger = logging.getLogger("fash_io.requests")
    logger.setLevel(logging.DEBUG)

    if not logger.handlers:
        handler = logging.handlers.RotatingFileHandler(
            str(config.REQUEST_LOG_PATH),
            maxBytes=50 * 1024 * 1024,   # 50 MB
            backupCount=5,
            encoding="utf-8",
        )
        handler.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(handler)

        # Also log to stdout in dev
        if config.DEBUG:
            stream = logging.StreamHandler()
            stream.setFormatter(logging.Formatter("[%(asctime)s] %(message)s"))
            logger.addHandler(stream)

    _file_logger = logger
    return _file_logger


# ---------------------------------------------------------------------------
# Alert logger
# ---------------------------------------------------------------------------

_alert_logger: logging.Logger | None = None


def _get_alert_logger() -> logging.Logger:
    global _alert_logger
    if _alert_logger is not None:
        return _alert_logger

    logger = logging.getLogger("fash_io.alerts")
    logger.setLevel(logging.DEBUG)

    if not logger.handlers:
        handler = logging.handlers.RotatingFileHandler(
            str(config.ALERT_LOG_PATH),
            maxBytes=10 * 1024 * 1024,
            backupCount=3,
            encoding="utf-8",
        )
        handler.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(handler)

        stream = logging.StreamHandler()
        stream.setFormatter(
            logging.Formatter("[%(levelname)s %(asctime)s] %(message)s")
        )
        logger.addHandler(stream)

    _alert_logger = logger
    return _alert_logger


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def log_ingestion_event(
    *,
    product_id: int | None,
    image_path: str,
    status: str,
    category: str | None = None,
    category_confidence: float | None = None,
    is_duplicate: bool = False,
    needs_review: bool = False,
    validate_ms: float = 0.0,
    embed_ms: float = 0.0,
    classify_ms: float = 0.0,
    generate_ms: float = 0.0,
    search_ms: float = 0.0,
    total_ms: float = 0.0,
    error_detail: str = "",
) -> None:
    entry = {
        "event": "ingest",
        "timestamp": datetime.utcnow().isoformat(),
        "product_id": product_id,
        "image_path": image_path,
        "status": status,
        "category": category,
        "category_confidence": category_confidence,
        "is_duplicate": is_duplicate,
        "needs_review": needs_review,
        "latency": {
            "validate_ms": validate_ms,
            "embed_ms": embed_ms,
            "classify_ms": classify_ms,
            "generate_ms": generate_ms,
            "search_ms": search_ms,
            "total_ms": total_ms,
        },
        "model_versions": {
            "clip": config.CLIP_MODEL_VERSION,
            "classifier": config.CLASSIFIER_VERSION,
            "generator": config.GENERATOR_VERSION,
        },
        "error": error_detail or None,
    }
    _get_file_logger().info(json.dumps(entry, ensure_ascii=False))


def log_query_event(
    *,
    query_type: str,
    query_text: str | None = None,
    result_count: int = 0,
    embed_ms: float = 0.0,
    search_ms: float = 0.0,
    total_ms: float = 0.0,
) -> None:
    entry = {
        "event": "search",
        "timestamp": datetime.utcnow().isoformat(),
        "query_type": query_type,
        "query_text": query_text,
        "result_count": result_count,
        "latency": {
            "embed_ms": embed_ms,
            "search_ms": search_ms,
            "total_ms": total_ms,
        },
        "model_versions": {
            "clip": config.CLIP_MODEL_VERSION,
        },
    }
    _get_file_logger().info(json.dumps(entry, ensure_ascii=False))


def log_alert(level: str, message: str, details: dict | None = None) -> None:
    entry = {
        "event": "alert",
        "level": level,
        "timestamp": datetime.utcnow().isoformat(),
        "message": message,
        "details": details or {},
    }
    _get_alert_logger().warning(json.dumps(entry, ensure_ascii=False))
