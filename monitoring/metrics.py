"""
Rolling latency/throughput metrics with no external dependencies.

record_latency(tag, ms) — called from inference/retrieval/validation modules.
get_stats()             — returns MetricsSnapshot (used by /metrics endpoint + dashboard).

Thread-safe via a single lock around deque appends.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime

import numpy as np

import config


# ---------------------------------------------------------------------------
# Storage
# ---------------------------------------------------------------------------

_lock = threading.Lock()

# (timestamp, latency_ms, tag) triples
_records: deque[tuple[float, float, str]] = deque(maxlen=config.METRICS_WINDOW_SIZE)

# Confidence scores per ingestion (for drift/quality tracking)
_confidence_scores: deque[float] = deque(maxlen=config.METRICS_WINDOW_SIZE)

# Category predictions
_category_counts: dict[str, int] = {}

# Request timestamps for throughput calculation
_request_times: deque[float] = deque(maxlen=config.METRICS_WINDOW_SIZE)

# Per-component latency stores
_component_records: dict[str, deque[float]] = {}

# Counters
_total_requests: int = 0
_total_failures: int = 0

# Server start time
_start_time: float = time.time()


# ---------------------------------------------------------------------------
# Public writers (called from hot paths)
# ---------------------------------------------------------------------------


def record_latency(tag: str, latency_ms: float) -> None:
    with _lock:
        _records.append((time.time(), latency_ms, tag))
        if tag not in _component_records:
            _component_records[tag] = deque(maxlen=config.METRICS_WINDOW_SIZE)
        _component_records[tag].append(latency_ms)


def record_request(latency_ms: float, success: bool = True) -> None:
    global _total_requests, _total_failures
    with _lock:
        _request_times.append(time.time())
        _total_requests += 1
        if not success:
            _total_failures += 1


def record_confidence(score: float) -> None:
    with _lock:
        _confidence_scores.append(score)


def record_category(category: str) -> None:
    with _lock:
        _category_counts[category] = _category_counts.get(category, 0) + 1


# ---------------------------------------------------------------------------
# Percentile helpers
# ---------------------------------------------------------------------------


def _percentiles(values: list[float]) -> tuple[float, float, float, float]:
    """Returns (p50, p95, p99, mean). Safe on empty list."""
    if not values:
        return 0.0, 0.0, 0.0, 0.0
    arr = np.array(values)
    return (
        float(np.percentile(arr, 50)),
        float(np.percentile(arr, 95)),
        float(np.percentile(arr, 99)),
        float(arr.mean()),
    )


# ---------------------------------------------------------------------------
# Snapshot dataclass
# ---------------------------------------------------------------------------


@dataclass
class MetricsSnapshot:
    # Latency (end-to-end)
    p50_ms: float = 0.0
    p95_ms: float = 0.0
    p99_ms: float = 0.0
    mean_ms: float = 0.0

    # Per-component latency p99s
    component_p99: dict[str, float] = field(default_factory=dict)

    # Throughput
    throughput_rpm: float = 0.0

    # Quality
    confidence_mean: float = 0.0
    confidence_std: float = 0.0

    # SLA compliance (% requests under LATENCY_BUDGET_MS)
    sla_pct: float = 100.0

    # Counters
    requests_total: int = 0
    failures_total: int = 0
    failure_rate: float = 0.0

    # Category distribution
    category_counts: dict[str, int] = field(default_factory=dict)

    # Window sample counts
    latency_sample_count: int = 0

    # Uptime
    uptime_s: float = 0.0


def get_stats() -> MetricsSnapshot:
    with _lock:
        # End-to-end latency from "total" tag or all records
        total_lats = [ms for _, ms, tag in _records if tag == "total"]
        if not total_lats:
            total_lats = [ms for _, ms, _ in _records]

        p50, p95, p99, mean = _percentiles(total_lats)

        sla_budget = config.LATENCY_BUDGET_MS
        sla_pct = (
            100.0 * sum(1 for v in total_lats if v <= sla_budget) / len(total_lats)
            if total_lats else 100.0
        )

        # Per-component p99s
        comp_p99: dict[str, float] = {}
        for tag, dq in _component_records.items():
            vals = list(dq)
            if vals:
                comp_p99[tag] = float(np.percentile(vals, 99))

        # Throughput: requests in last 60 s
        now = time.time()
        recent = sum(1 for t in _request_times if now - t <= 60.0)
        throughput_rpm = recent  # already per-minute window

        # Confidence
        conf_arr = np.array(list(_confidence_scores)) if _confidence_scores else np.array([])
        conf_mean = float(conf_arr.mean()) if len(conf_arr) else 0.0
        conf_std = float(conf_arr.std()) if len(conf_arr) else 0.0

        # Failure rate
        failure_rate = _total_failures / _total_requests if _total_requests else 0.0

        return MetricsSnapshot(
            p50_ms=p50, p95_ms=p95, p99_ms=p99, mean_ms=mean,
            component_p99=comp_p99,
            throughput_rpm=throughput_rpm,
            confidence_mean=conf_mean, confidence_std=conf_std,
            sla_pct=sla_pct,
            requests_total=_total_requests,
            failures_total=_total_failures,
            failure_rate=failure_rate,
            category_counts=dict(_category_counts),
            latency_sample_count=len(total_lats),
            uptime_s=now - _start_time,
        )


def get_component_latency_series(tag: str, n: int = 200) -> list[float]:
    """Return last n latency values for a component tag."""
    with _lock:
        dq = _component_records.get(tag, deque())
        return list(dq)[-n:]


def seed_metrics_from_db() -> None:
    """
    Replay ingestion_log from SQLite into the in-memory metrics store at startup.
    This ensures the dashboard shows populated stats immediately after a restart.
    Throughput (rpm) is intentionally left unseeded — it's a live-only metric.
    """
    global _total_requests, _total_failures

    import sqlite3
    import config as _cfg

    db_path = _cfg.DB_PATH
    if not db_path.exists():
        return

    try:
        conn = sqlite3.connect(str(db_path))
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            """
            SELECT total_ms, embed_ms, classify_ms, generate_ms, search_ms,
                   validate_ms, category_confidence, category, status
            FROM ingestion_log
            ORDER BY id DESC
            LIMIT ?
            """,
            (config.METRICS_WINDOW_SIZE,),
        ).fetchall()
        conn.close()
    except Exception:
        return

    with _lock:
        for row in reversed(rows):  # oldest first so deques fill chronologically
            total_ms = row["total_ms"] or 0.0
            if total_ms <= 0:
                continue

            # End-to-end and per-stage latency
            _records.append((time.time(), total_ms, "total"))
            for tag, col in (
                ("embed",    "embed_ms"),
                ("classify", "classify_ms"),
                ("generate", "generate_ms"),
                ("search",   "search_ms"),
                ("validate", "validate_ms"),
            ):
                ms = row[col] or 0.0
                if ms > 0:
                    if tag not in _component_records:
                        _component_records[tag] = deque(maxlen=config.METRICS_WINDOW_SIZE)
                    _component_records[tag].append(ms)

            # Confidence
            conf = row["category_confidence"]
            if conf is not None:
                _confidence_scores.append(float(conf))

            # Category
            cat = row["category"]
            if cat:
                _category_counts[cat] = _category_counts.get(cat, 0) + 1

            # Counters
            _total_requests += 1
            if row["status"] not in ("ok", "duplicate"):
                _total_failures += 1
