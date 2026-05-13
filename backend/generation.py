"""
CLIP zero-shot description generation.

Uses the retrieval CLIP model already loaded by inference.py to classify
color, material, and style via cosine similarity against text embeddings.
No model downloads. Attribute embeddings are cached on first call (~30ms),
subsequent calls take ~5ms.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from PIL import Image

import config
from monitoring.metrics import record_latency

_log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Attribute vocabularies
# ---------------------------------------------------------------------------

_COLORS = [
    "red", "blue", "green", "black", "white", "grey", "pink",
    "yellow", "orange", "purple", "brown", "beige", "navy", "multicolor",
]

_MATERIALS = [
    "cotton", "denim", "leather", "polyester", "silk",
    "wool", "linen", "mesh", "knit", "synthetic",
]

_STYLES = [
    "casual", "formal", "sporty", "ethnic", "floral printed",
    "striped", "solid colored", "graphic printed", "minimalist",
]


# ---------------------------------------------------------------------------
# Result type
# ---------------------------------------------------------------------------


@dataclass
class GenerationResult:
    description: str
    quality_ok: bool
    latency_ms: float
    needs_review: bool
    failure_reason: str = ""


# ---------------------------------------------------------------------------
# Attribute embedding cache
# ---------------------------------------------------------------------------


@lru_cache(maxsize=1)
def _attr_embeddings() -> dict:
    """
    Compute and cache text embeddings for all attribute options.
    Called lazily on first generate_description() call — inference models
    must already be loaded (they always are, loaded before ingest requests).
    """
    from backend.inference import get_text_embedding

    def embed_options(options: list[str], template: str) -> np.ndarray:
        vecs = [get_text_embedding(template.format(o)).embedding for o in options]
        return np.stack(vecs)  # (N, 512)

    return {
        "colors":    (_COLORS,    embed_options(_COLORS,    "a {} colored fashion product")),
        "materials": (_MATERIALS, embed_options(_MATERIALS, "a fashion item made of {}")),
        "styles":    (_STYLES,    embed_options(_STYLES,    "a {} fashion item")),
    }


def _best_attr(embedding: np.ndarray, key: str) -> str:
    options, matrix = _attr_embeddings()[key]
    sims = matrix @ embedding  # (N,)
    return options[int(np.argmax(sims))]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def load_generator() -> bool:
    return True  # nothing to load; models come from inference.py


def generate_description(
    image: Image.Image,
    embedding: "np.ndarray | None" = None,
    category: str = "",
) -> GenerationResult:
    """
    Generate a short description using CLIP zero-shot attribute detection.

    Pass the already-computed image embedding (from get_image_embedding) to
    skip a redundant CLIP forward pass. Falls back to model_unavailable if
    embedding is missing (shouldn't happen in normal pipeline flow).
    """
    t0 = time.perf_counter()

    if embedding is None:
        return GenerationResult(
            description="",
            quality_ok=False,
            latency_ms=0.0,
            needs_review=True,
            failure_reason="no_embedding_provided",
        )

    try:
        color    = _best_attr(embedding, "colors")
        material = _best_attr(embedding, "materials")
        style    = _best_attr(embedding, "styles")

        cat = category.lower() if category else "fashion item"
        description = (
            f"A {color} {cat} in {material} fabric with a {style} design, "
            f"suitable for everyday wear."
        )

        latency_ms = (time.perf_counter() - t0) * 1000
        record_latency("generate", latency_ms)

        return GenerationResult(
            description=description,
            quality_ok=True,
            latency_ms=latency_ms,
            needs_review=False,
            failure_reason="",
        )

    except Exception as exc:
        latency_ms = (time.perf_counter() - t0) * 1000
        _log.error("Generation error: %s", exc)
        return GenerationResult(
            description="",
            quality_ok=False,
            latency_ms=latency_ms,
            needs_review=True,
            failure_reason=str(exc)[:200],
        )


def generator_available() -> bool:
    return True


def lora_weights_ready() -> bool:
    return True
