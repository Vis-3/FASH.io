"""
Image validation pipeline — runs BEFORE any model inference.

Checks (in order):
  1. Format & size — format must be in ALLOWED_IMAGE_FORMATS, ≥ MIN_IMAGE_DIMENSION
  2. Blur — Laplacian variance below BLUR_THRESHOLD → reject
  3. Zero-shot product detection via CLIP — classify against two text anchors
     "a product photo" vs "not a product photo" using cosine similarity.

All thresholds come from config.py. Returns ValidationResult — never raises.
"""

from __future__ import annotations

import io
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

import config
from backend.schemas import ValidationResult
from monitoring.metrics import record_latency


# ---------------------------------------------------------------------------
# Blur detection
# ---------------------------------------------------------------------------


def _laplacian_variance(image: Image.Image) -> float:
    """Higher = sharper. Computed on grayscale 256×256 crop for speed."""
    import cv2

    img_gray = np.array(image.convert("L").resize((256, 256)))
    lap = cv2.Laplacian(img_gray, cv2.CV_64F)
    return float(lap.var())


# ---------------------------------------------------------------------------
# CLIP zero-shot product detection
# ---------------------------------------------------------------------------

# Text anchors for zero-shot classification
_PRODUCT_PROMPTS = [
    "a product photo of a fashion item on a clean background",
    "a photograph of a clothing or accessory product",
]
_NON_PRODUCT_PROMPTS = [
    "a person, selfie, or lifestyle photo that is not a product listing",
    "a landscape, food, animal, or random photo unrelated to fashion products",
]

_text_features_cache: dict[str, torch.Tensor] | None = None


def _get_text_features() -> dict[str, torch.Tensor]:
    global _text_features_cache
    if _text_features_cache is not None:
        return _text_features_cache

    from backend.inference import _retrieval_clip, _ensure_loaded, get_device
    import open_clip

    _ensure_loaded()
    tokenizer = open_clip.get_tokenizer(config.MODEL_NAME)

    def _encode(prompts: list[str]) -> torch.Tensor:
        tokens = tokenizer(prompts, context_length=config.MAX_TEXT_LENGTH).to(get_device())
        with torch.no_grad():
            feats = _retrieval_clip.encode_text(tokens)
            feats = F.normalize(feats, dim=-1)
        return feats.mean(dim=0, keepdim=True)  # (1, 512)

    _text_features_cache = {
        "product": _encode(_PRODUCT_PROMPTS),
        "non_product": _encode(_NON_PRODUCT_PROMPTS),
    }
    return _text_features_cache


def check_product_from_embedding(embedding: "np.ndarray") -> float:
    """
    Product detection using an already-computed L2-normalized image embedding.
    Avoids a second CLIP forward pass — call this AFTER get_image_embedding().

    Returns a score in [0, 1] (higher = more likely a product photo).
    """
    import numpy as np

    text_feats = _get_text_features()

    img_feat = torch.from_numpy(embedding).unsqueeze(0)   # (1, 512)
    sim_product = (img_feat @ text_feats["product"].cpu().T).item()
    sim_non_product = (img_feat @ text_feats["non_product"].cpu().T).item()

    logits = torch.tensor([sim_product, sim_non_product]) / 0.07
    probs = F.softmax(logits, dim=0)
    return float(probs[0])


def _clip_product_score(image: Image.Image) -> float:
    """
    Full CLIP pass for product detection. Only used when an embedding isn't
    already available (e.g. standalone validation without the ingest pipeline).
    """
    from backend.inference import _retrieval_preprocess, _retrieval_clip, _ensure_loaded, get_device

    _ensure_loaded()
    text_feats = _get_text_features()

    tensor = _retrieval_preprocess(image.convert(config.INPUT_FORMAT)).unsqueeze(0).to(get_device())
    with torch.no_grad():
        img_feat = _retrieval_clip.encode_image(tensor)
        img_feat = F.normalize(img_feat, dim=-1)

    sim_product = (img_feat @ text_feats["product"].T).item()
    sim_non_product = (img_feat @ text_feats["non_product"].T).item()

    logits = torch.tensor([sim_product, sim_non_product]) / 0.07
    probs = F.softmax(logits, dim=0)
    return float(probs[0])


# ---------------------------------------------------------------------------
# Main validation entry point
# ---------------------------------------------------------------------------


def validate_image(
    image_bytes: bytes,
    run_product_check: bool = True,
) -> ValidationResult:
    """
    Full validation pipeline. Returns ValidationResult — never raises.

    Args:
        image_bytes: Raw bytes of the uploaded image.
        run_product_check: Set False in tests to skip CLIP zero-shot check.
    """
    t0 = time.perf_counter()
    reasons: list[str] = []

    # --- 1. Open image ---
    try:
        image = Image.open(io.BytesIO(image_bytes))
        image_format = image.format or "UNKNOWN"
        width, height = image.size
    except Exception as exc:  # noqa: BLE001
        latency_ms = (time.perf_counter() - t0) * 1000
        return ValidationResult(
            valid=False,
            blur_score=0.0,
            is_blurry=False,
            is_product=False,
            product_confidence=0.0,
            format_ok=False,
            image_format="UNKNOWN",
            width=0,
            height=0,
            reasons=[f"cannot_open_image: {exc}"],
        )

    # --- 2. Format check ---
    format_ok = image_format.upper() in config.ALLOWED_IMAGE_FORMATS
    if not format_ok:
        reasons.append(f"unsupported_format:{image_format}")

    # --- 3. Size check ---
    size_ok = width >= config.MIN_IMAGE_DIMENSION and height >= config.MIN_IMAGE_DIMENSION
    if not size_ok:
        reasons.append(f"image_too_small:{width}x{height}")

    if len(image_bytes) > config.MAX_IMAGE_BYTES:
        reasons.append("image_too_large")

    # --- 4. Blur detection ---
    try:
        blur_score = _laplacian_variance(image)
        is_blurry = blur_score < config.BLUR_THRESHOLD
        if is_blurry:
            reasons.append(f"blurry:score={blur_score:.1f}")
    except Exception:  # noqa: BLE001
        blur_score = 0.0
        is_blurry = False   # don't reject on detection failure

    # --- 5. Zero-shot product detection ---
    is_product = True
    product_confidence = 1.0
    if run_product_check and format_ok and size_ok:
        try:
            product_confidence = _clip_product_score(image)
            is_product = product_confidence >= config.NON_PRODUCT_SIMILARITY_THRESHOLD
            if not is_product:
                reasons.append(f"non_product:score={product_confidence:.3f}")
        except Exception:  # noqa: BLE001
            is_product = True   # fail open — don't reject on detection failure

    valid = format_ok and size_ok and not is_blurry and is_product

    latency_ms = (time.perf_counter() - t0) * 1000
    record_latency("validate", latency_ms)

    return ValidationResult(
        valid=valid,
        blur_score=blur_score,
        is_blurry=is_blurry,
        is_product=is_product,
        product_confidence=product_confidence,
        format_ok=format_ok,
        image_format=image_format,
        width=width,
        height=height,
        reasons=reasons,
    )
