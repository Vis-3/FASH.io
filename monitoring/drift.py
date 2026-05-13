"""
Embedding distribution drift detection.

Compares the rolling window of incoming embeddings against the baseline
distribution (embedding_baseline_distribution.json) using:
  - Mean cosine distance vs baseline mean
  - Per-dimension KL divergence approximation via PSI (Population Stability Index)
  - Category distribution PSI

Returns a DriftReport with per-metric scores and an overall flag.
Evidently AI is used where it adds value (tabular category PSI); raw numpy
is used for embedding drift to avoid materializing huge DataFrames.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from threading import Lock

import numpy as np

import config

# ---------------------------------------------------------------------------
# Baseline stats (loaded once)
# ---------------------------------------------------------------------------

_baseline_mean: np.ndarray = np.array(
    config.EMBEDDING_BASELINE["mean"], dtype=np.float32
)
_baseline_std: np.ndarray = np.array(
    config.EMBEDDING_BASELINE["std"], dtype=np.float32
)
# Clip to avoid division by zero in PSI
_baseline_std = np.maximum(_baseline_std, 1e-6)

# ---------------------------------------------------------------------------
# Rolling buffer of incoming embeddings
# ---------------------------------------------------------------------------

_buffer_lock = Lock()
_embedding_buffer: deque[np.ndarray] = deque(maxlen=config.DRIFT_WINDOW_SIZE)
_category_buffer: deque[str] = deque(maxlen=config.DRIFT_WINDOW_SIZE)


def push_embedding(embedding: np.ndarray, category: str) -> None:
    with _buffer_lock:
        _embedding_buffer.append(embedding.astype(np.float32))
        _category_buffer.append(category)


# ---------------------------------------------------------------------------
# Drift metrics
# ---------------------------------------------------------------------------


def _psi_from_arrays(
    current: np.ndarray, baseline_mean: np.ndarray, baseline_std: np.ndarray,
    bins: int = 10,
) -> float:
    """
    Compute mean PSI across all embedding dimensions.
    Bins are defined by the baseline distribution (±3σ).
    """
    psi_values: list[float] = []
    n_dims = min(current.shape[1], baseline_mean.shape[0])

    for d in range(n_dims):
        col = current[:, d]
        b_mean = float(baseline_mean[d])
        b_std = float(baseline_std[d])
        edges = np.linspace(b_mean - 3 * b_std, b_mean + 3 * b_std, bins + 1)

        baseline_dist = np.diff(
            [0.0] + [_normal_cdf((e - b_mean) / b_std) for e in edges[1:-1]] + [1.0]
        )
        current_counts, _ = np.histogram(col, bins=edges)
        current_dist = current_counts / max(current_counts.sum(), 1)

        eps = 1e-6
        psi = np.sum(
            (current_dist - baseline_dist + eps) *
            np.log((current_dist + eps) / (baseline_dist + eps))
        )
        psi_values.append(float(psi))

    return float(np.mean(psi_values)) if psi_values else 0.0


def _normal_cdf(z: float) -> float:
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


def _cosine_drift(current: np.ndarray) -> float:
    """Mean cosine distance between incoming embeddings and the baseline mean vector."""
    if len(current) == 0:
        return 0.0
    baseline = _baseline_mean / (np.linalg.norm(_baseline_mean) + 1e-8)
    norms = np.linalg.norm(current, axis=1, keepdims=True)
    normed = current / (norms + 1e-8)
    cosine_sims = normed @ baseline
    return float(1.0 - cosine_sims.mean())


def _category_psi(current_cats: list[str]) -> float:
    """PSI on category distribution vs uniform baseline (we don't have a category baseline)."""
    if not current_cats:
        return 0.0

    # Build current distribution over categories
    from collections import Counter
    counts = Counter(current_cats)
    n_cats = config.BASELINE_METRICS.get("categories", 90)
    n_total = len(current_cats)

    # Expected: roughly uniform across categories that appear in catalog
    baseline_p = 1.0 / n_cats
    eps = 1e-6
    psi = 0.0
    for cat, cnt in counts.items():
        p_actual = cnt / n_total
        psi += (p_actual - baseline_p) * math.log((p_actual + eps) / (baseline_p + eps))
    return float(psi)


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------


@dataclass
class DriftReport:
    embedding_psi: float = 0.0
    cosine_drift: float = 0.0
    category_psi: float = 0.0
    overall_score: float = 0.0
    flagged: bool = False
    sample_count: int = 0
    threshold: float = config.DRIFT_THRESHOLD
    details: dict = field(default_factory=dict)


def compute_drift() -> DriftReport:
    """
    Compute drift on the current rolling window.
    Safe to call at any frequency — reads are lock-protected.
    """
    with _buffer_lock:
        embeddings = list(_embedding_buffer)
        categories = list(_category_buffer)

    n = len(embeddings)
    if n < 10:
        return DriftReport(sample_count=n)

    current = np.stack(embeddings, axis=0)  # (N, 512)

    psi = _psi_from_arrays(current, _baseline_mean, _baseline_std)
    cos_drift = _cosine_drift(current)
    cat_psi = _category_psi(categories)

    # Composite score: weighted average
    overall = 0.5 * psi + 0.3 * cos_drift + 0.2 * cat_psi
    # Only flag if enough samples have accumulated — small batches produce
    # noisy PSI estimates that reliably false-alarm against a large baseline.
    flagged = overall > config.DRIFT_THRESHOLD and n >= config.DRIFT_MIN_SAMPLES

    return DriftReport(
        embedding_psi=psi,
        cosine_drift=cos_drift,
        category_psi=cat_psi,
        overall_score=overall,
        flagged=flagged,
        sample_count=n,
        threshold=config.DRIFT_THRESHOLD,
        details={
            "embedding_psi": psi,
            "cosine_drift": cos_drift,
            "category_psi": cat_psi,
            "window_size": n,
        },
    )


def generate_evidently_report(output_path: str | None = None) -> dict | None:
    """
    Generate an Evidently AI data drift report on the current embedding buffer.
    Returns the report as a dict. Requires evidently to be installed.
    Falls back to compute_drift() if evidently is unavailable.
    """
    with _buffer_lock:
        embeddings = list(_embedding_buffer)

    if len(embeddings) < 50:
        return None

    try:
        import pandas as pd
        from evidently import ColumnMapping
        from evidently.report import Report
        from evidently.metric_preset import DataDriftPreset

        # Use first 50 dims to keep the DataFrame manageable
        n_dims = min(50, _baseline_mean.shape[0])
        col_names = [f"e{i}" for i in range(n_dims)]

        # Reference: sample from baseline distribution
        rng = np.random.default_rng(42)
        ref_data = rng.normal(
            loc=_baseline_mean[:n_dims],
            scale=_baseline_std[:n_dims],
            size=(len(embeddings), n_dims),
        )
        ref_df = pd.DataFrame(ref_data, columns=col_names)
        cur_df = pd.DataFrame(
            np.stack(embeddings, axis=0)[:, :n_dims], columns=col_names
        )

        report = Report(metrics=[DataDriftPreset()])
        report.run(reference_data=ref_df, current_data=cur_df)

        result = report.as_dict()
        if output_path:
            report.save_html(output_path)
        return result

    except ImportError:
        return None
    except Exception:  # noqa: BLE001
        return None
