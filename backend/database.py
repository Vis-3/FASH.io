"""
SQLite persistence layer.

Tables:
  products      — one row per accepted (non-duplicate) product
  ingestion_log — one row per /ingest call (success or failure)
  query_log     — one row per /search call

Embeddings are stored as BLOB (numpy float32 bytes). All writes are synchronous
(WAL mode, thread-safe via connection pooling).
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import numpy as np

import config


# ---------------------------------------------------------------------------
# Connection pool (one connection per thread)
# ---------------------------------------------------------------------------

_local = threading.local()


def _get_conn() -> sqlite3.Connection:
    if not hasattr(_local, "conn") or _local.conn is None:
        _local.conn = sqlite3.connect(
            str(config.DB_PATH), check_same_thread=False
        )
        _local.conn.execute("PRAGMA journal_mode=WAL")
        _local.conn.execute("PRAGMA synchronous=NORMAL")
        _local.conn.row_factory = sqlite3.Row
    return _local.conn


@contextmanager
def _tx():
    conn = _get_conn()
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise


# ---------------------------------------------------------------------------
# Schema init
# ---------------------------------------------------------------------------

_SCHEMA = """
CREATE TABLE IF NOT EXISTS products (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    image_path      TEXT    NOT NULL,
    embedding       BLOB    NOT NULL,
    description     TEXT    NOT NULL DEFAULT '',
    category        TEXT    NOT NULL,
    category_confidence REAL NOT NULL DEFAULT 0.0,
    top5_categories TEXT    NOT NULL DEFAULT '[]',
    is_duplicate    INTEGER NOT NULL DEFAULT 0,
    duplicate_of    INTEGER,
    duplicate_similarity REAL,
    needs_review    INTEGER NOT NULL DEFAULT 0,
    review_reasons  TEXT    NOT NULL DEFAULT '[]',
    clip_model_version  TEXT NOT NULL DEFAULT '',
    classifier_version  TEXT NOT NULL DEFAULT '',
    generator_version   TEXT NOT NULL DEFAULT '',
    timestamp       TEXT    NOT NULL
);

CREATE TABLE IF NOT EXISTS ingestion_log (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    product_id      INTEGER,
    image_path      TEXT,
    status          TEXT    NOT NULL,  -- 'ok' | 'duplicate' | 'invalid' | 'error'
    category        TEXT,
    category_confidence REAL,
    is_duplicate    INTEGER DEFAULT 0,
    needs_review    INTEGER DEFAULT 0,
    validate_ms     REAL DEFAULT 0,
    embed_ms        REAL DEFAULT 0,
    classify_ms     REAL DEFAULT 0,
    generate_ms     REAL DEFAULT 0,
    search_ms       REAL DEFAULT 0,
    total_ms        REAL DEFAULT 0,
    clip_model_version  TEXT DEFAULT '',
    classifier_version  TEXT DEFAULT '',
    generator_version   TEXT DEFAULT '',
    error_detail    TEXT DEFAULT '',
    timestamp       TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS query_log (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    query_type      TEXT    NOT NULL,  -- 'image' | 'text'
    query_text      TEXT,
    result_count    INTEGER DEFAULT 0,
    embed_ms        REAL DEFAULT 0,
    search_ms       REAL DEFAULT 0,
    total_ms        REAL DEFAULT 0,
    timestamp       TEXT NOT NULL
);
"""


def init_db() -> None:
    """Create tables if they don't exist. Safe to call multiple times."""
    conn = _get_conn()
    conn.executescript(_SCHEMA)
    conn.commit()


# ---------------------------------------------------------------------------
# Products
# ---------------------------------------------------------------------------


def insert_product(
    image_path: str,
    embedding: np.ndarray,
    description: str,
    category: str,
    category_confidence: float,
    top5_categories: list[tuple[str, float]],
    is_duplicate: bool,
    duplicate_of: int | None,
    duplicate_similarity: float | None,
    needs_review: bool,
    review_reasons: list[str],
) -> int:
    """Insert a product row and return its new id."""
    with _tx() as conn:
        cur = conn.execute(
            """
            INSERT INTO products
              (image_path, embedding, description, category, category_confidence,
               top5_categories, is_duplicate, duplicate_of, duplicate_similarity,
               needs_review, review_reasons,
               clip_model_version, classifier_version, generator_version, timestamp)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            """,
            (
                image_path,
                embedding.astype(np.float32).tobytes(),
                description,
                category,
                category_confidence,
                json.dumps(top5_categories),
                int(is_duplicate),
                duplicate_of,
                duplicate_similarity,
                int(needs_review),
                json.dumps(review_reasons),
                config.CLIP_MODEL_VERSION,
                config.CLASSIFIER_VERSION,
                config.GENERATOR_VERSION,
                datetime.utcnow().isoformat(),
            ),
        )
        return cur.lastrowid


def get_product(product_id: int) -> sqlite3.Row | None:
    conn = _get_conn()
    return conn.execute(
        "SELECT * FROM products WHERE id = ?", (product_id,)
    ).fetchone()


def get_all_products(limit: int = 1000, offset: int = 0) -> list[sqlite3.Row]:
    conn = _get_conn()
    return conn.execute(
        "SELECT * FROM products ORDER BY id DESC LIMIT ? OFFSET ?",
        (limit, offset),
    ).fetchall()


def get_review_queue(limit: int = 50) -> list[sqlite3.Row]:
    conn = _get_conn()
    return conn.execute(
        "SELECT * FROM products WHERE needs_review = 1 ORDER BY timestamp DESC LIMIT ?",
        (limit,),
    ).fetchall()


def review_queue_size() -> int:
    conn = _get_conn()
    row = conn.execute(
        "SELECT COUNT(*) as cnt FROM products WHERE needs_review = 1"
    ).fetchone()
    return int(row["cnt"])


# ---------------------------------------------------------------------------
# Ingestion log
# ---------------------------------------------------------------------------


def log_ingestion(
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
    with _tx() as conn:
        conn.execute(
            """
            INSERT INTO ingestion_log
              (product_id, image_path, status, category, category_confidence,
               is_duplicate, needs_review,
               validate_ms, embed_ms, classify_ms, generate_ms, search_ms, total_ms,
               clip_model_version, classifier_version, generator_version,
               error_detail, timestamp)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            """,
            (
                product_id, image_path, status, category, category_confidence,
                int(is_duplicate), int(needs_review),
                validate_ms, embed_ms, classify_ms, generate_ms, search_ms, total_ms,
                config.CLIP_MODEL_VERSION, config.CLASSIFIER_VERSION,
                config.GENERATOR_VERSION, error_detail,
                datetime.utcnow().isoformat(),
            ),
        )


# ---------------------------------------------------------------------------
# Query log
# ---------------------------------------------------------------------------


def log_query(
    *,
    query_type: str,
    query_text: str | None = None,
    result_count: int = 0,
    embed_ms: float = 0.0,
    search_ms: float = 0.0,
    total_ms: float = 0.0,
) -> None:
    with _tx() as conn:
        conn.execute(
            """
            INSERT INTO query_log
              (query_type, query_text, result_count, embed_ms, search_ms, total_ms, timestamp)
            VALUES (?,?,?,?,?,?,?)
            """,
            (
                query_type, query_text, result_count,
                embed_ms, search_ms, total_ms,
                datetime.utcnow().isoformat(),
            ),
        )


# ---------------------------------------------------------------------------
# Stats helpers (used by monitoring)
# ---------------------------------------------------------------------------


def get_recent_ingestion_stats(limit: int = config.METRICS_WINDOW_SIZE) -> list[dict]:
    conn = _get_conn()
    rows = conn.execute(
        """
        SELECT total_ms, category_confidence, category, status, needs_review
        FROM ingestion_log
        ORDER BY id DESC LIMIT ?
        """,
        (limit,),
    ).fetchall()
    return [dict(r) for r in rows]


def get_category_counts() -> dict[str, int]:
    conn = _get_conn()
    rows = conn.execute(
        "SELECT category, COUNT(*) as cnt FROM products GROUP BY category"
    ).fetchall()
    return {r["category"]: r["cnt"] for r in rows}


def get_failure_rate(limit: int = 1000) -> float:
    conn = _get_conn()
    row = conn.execute(
        """
        SELECT
            COUNT(*) as total,
            SUM(CASE WHEN status='error' THEN 1 ELSE 0 END) as errors
        FROM (SELECT status FROM ingestion_log ORDER BY id DESC LIMIT ?)
        """,
        (limit,),
    ).fetchone()
    if not row or row["total"] == 0:
        return 0.0
    return row["errors"] / row["total"]
