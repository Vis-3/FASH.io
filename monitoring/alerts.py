"""
Threshold-based alerting system.

check_all() is called periodically (e.g. every 60 s from a background thread).
All alerts are written to the structured alert log and optionally forwarded
to W&B (if WANDB_API_KEY is set).

Alert conditions:
  - Drift score > DRIFT_THRESHOLD          → CRITICAL
  - P99 latency > P99_LATENCY_WARN_MS      → WARNING
  - Confidence mean drops > 10%            → WARNING
  - Pipeline failure rate > 1%             → CRITICAL
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import config
from monitoring.logger import log_alert
from monitoring.metrics import get_stats

# ---------------------------------------------------------------------------
# Alert state (suppress repeat alerts within a cooldown window)
# ---------------------------------------------------------------------------

_last_alert_times: dict[str, float] = {}
_COOLDOWN_S = 300   # re-alert at most every 5 minutes per alert type

# Baseline confidence mean (from baseline_metrics — used for relative drop check)
# We approximate from config; in production this would be a stored value.
_BASELINE_CONFIDENCE_MEAN: float = 0.65   # reasonable prior for 88.2% accuracy model


def _should_alert(key: str) -> bool:
    now = time.time()
    last = _last_alert_times.get(key, 0.0)
    if now - last >= _COOLDOWN_S:
        _last_alert_times[key] = now
        return True
    return False


# ---------------------------------------------------------------------------
# W&B integration
# ---------------------------------------------------------------------------


def _wandb_log(data: dict[str, Any]) -> None:
    if not config.WANDB_ENABLED:
        return
    try:
        import wandb
        if wandb.run is None:
            wandb.init(project=config.WANDB_PROJECT, reinit=False)
        wandb.log(data)
    except Exception:  # noqa: BLE001
        pass


# ---------------------------------------------------------------------------
# Individual checks
# ---------------------------------------------------------------------------


def check_drift(drift_score: float, flagged: bool) -> list[str]:
    alerts: list[str] = []
    if flagged and _should_alert("drift"):
        msg = f"Embedding drift score {drift_score:.4f} exceeds threshold {config.DRIFT_THRESHOLD}"
        log_alert("CRITICAL", msg, {"drift_score": drift_score, "threshold": config.DRIFT_THRESHOLD})
        _wandb_log({"alert/drift_score": drift_score, "alert/drift_flagged": 1})
        alerts.append(msg)
    return alerts


def check_latency(p99_ms: float) -> list[str]:
    alerts: list[str] = []
    if p99_ms > config.P99_LATENCY_WARN_MS and _should_alert("latency_p99"):
        msg = f"P99 latency {p99_ms:.1f}ms exceeds warning threshold {config.P99_LATENCY_WARN_MS}ms"
        log_alert("WARNING", msg, {"p99_ms": p99_ms, "threshold_ms": config.P99_LATENCY_WARN_MS})
        _wandb_log({"alert/p99_ms": p99_ms})
        alerts.append(msg)
    return alerts


def check_confidence(confidence_mean: float, sample_count: int = 0) -> list[str]:
    alerts: list[str] = []
    if sample_count < 20:   # need real data before comparing against baseline
        return alerts
    drop = _BASELINE_CONFIDENCE_MEAN - confidence_mean
    if drop > config.CONFIDENCE_DROP_THRESHOLD and _should_alert("confidence_drop"):
        msg = (
            f"Confidence mean {confidence_mean:.3f} dropped {drop:.3f} "
            f"from baseline {_BASELINE_CONFIDENCE_MEAN:.3f}"
        )
        log_alert(
            "WARNING", msg,
            {"confidence_mean": confidence_mean, "drop": drop, "baseline": _BASELINE_CONFIDENCE_MEAN},
        )
        _wandb_log({"alert/confidence_mean": confidence_mean, "alert/confidence_drop": drop})
        alerts.append(msg)
    return alerts


def check_failure_rate(failure_rate: float) -> list[str]:
    alerts: list[str] = []
    if failure_rate > config.FAILURE_RATE_THRESHOLD and _should_alert("failure_rate"):
        msg = (
            f"Pipeline failure rate {failure_rate:.2%} exceeds threshold "
            f"{config.FAILURE_RATE_THRESHOLD:.2%}"
        )
        log_alert(
            "CRITICAL", msg,
            {"failure_rate": failure_rate, "threshold": config.FAILURE_RATE_THRESHOLD},
        )
        _wandb_log({"alert/failure_rate": failure_rate})
        alerts.append(msg)
    return alerts


def check_sla(sla_pct: float) -> list[str]:
    alerts: list[str] = []
    if sla_pct < 95.0 and _should_alert("sla"):
        msg = f"SLA compliance {sla_pct:.1f}% — fewer than 95% of requests under {config.LATENCY_BUDGET_MS}ms"
        log_alert("WARNING", msg, {"sla_pct": sla_pct})
        alerts.append(msg)
    return alerts


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------


@dataclass
class AlertSummary:
    critical: list[str]
    warning: list[str]
    checked_at: float


_MIN_SAMPLES_FOR_ALERTS: int = 10   # don't alert before we have real traffic


def check_all(drift_score: float = 0.0, drift_flagged: bool = False) -> AlertSummary:
    """
    Run all alert checks against the current metrics snapshot.
    Returns a summary of fired alerts.
    """
    stats = get_stats()
    critical: list[str] = []
    warning: list[str] = []

    # Skip all checks until we have meaningful traffic data
    if stats.requests_total < _MIN_SAMPLES_FOR_ALERTS:
        return AlertSummary(critical=[], warning=[], checked_at=time.time())

    for msg in check_drift(drift_score, drift_flagged):
        critical.append(msg)

    for msg in check_latency(stats.p99_ms):
        warning.append(msg)

    for msg in check_confidence(stats.confidence_mean, stats.latency_sample_count):
        warning.append(msg)

    for msg in check_failure_rate(stats.failure_rate):
        critical.append(msg)

    for msg in check_sla(stats.sla_pct):
        warning.append(msg)

    # Log aggregate W&B metrics
    _wandb_log({
        "metrics/p50_ms": stats.p50_ms,
        "metrics/p99_ms": stats.p99_ms,
        "metrics/throughput_rpm": stats.throughput_rpm,
        "metrics/confidence_mean": stats.confidence_mean,
        "metrics/failure_rate": stats.failure_rate,
        "metrics/sla_pct": stats.sla_pct,
        "metrics/drift_score": drift_score,
    })

    return AlertSummary(critical=critical, warning=warning, checked_at=time.time())
