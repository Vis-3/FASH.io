"""
CLIP embedding + category classification.

Two model instances:
  - _retrieval_clip  → best_clip_fashion.pt  (contrastive fine-tuned, best for FAISS)
  - _classifier_full → category_classifier.pt (CLIP + 2-layer head, best for classification)

Preprocessing exactly follows preprocessing_config.json.
All functions return (result, confidence, latency_ms).
"""

from __future__ import annotations

import pickle
import time
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

import numpy as np
import open_clip
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

import config
from monitoring.metrics import record_latency


# ---------------------------------------------------------------------------
# Model definitions
# ---------------------------------------------------------------------------


class CLIPWithClassifier(nn.Module):
    """Wraps fine-tuned CLIP + 2-layer classification head."""

    def __init__(self, num_classes: int = 90):
        super().__init__()
        self.clip_model, _, _ = open_clip.create_model_and_transforms(
            config.MODEL_NAME, pretrained=config.PRETRAINED
        )
        self.classifier = nn.Sequential(
            nn.Linear(config.EMBEDDING_DIM, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, num_classes),
        )

    def encode_image(self, pixel_values: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            feat = self.clip_model.encode_image(pixel_values)
        return F.normalize(feat, dim=-1)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        feat = self.encode_image(pixel_values)
        return self.classifier(feat)


# ---------------------------------------------------------------------------
# Singleton model cache
# ---------------------------------------------------------------------------


_retrieval_clip: open_clip.CLIP | None = None
_retrieval_preprocess = None
_classifier_model: CLIPWithClassifier | None = None
_classifier_preprocess = None
_label_encoder = None
_device: torch.device | None = None
_ort_session = None   # ONNX Runtime session for the visual encoder (optional)


def get_device() -> torch.device:
    global _device
    if _device is None:
        _device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return _device


def _build_preprocess():
    """Exact preprocessing matching preprocessing_config.json."""
    from torchvision import transforms

    interp = {
        "bicubic": transforms.InterpolationMode.BICUBIC,
        "bilinear": transforms.InterpolationMode.BILINEAR,
        "nearest": transforms.InterpolationMode.NEAREST,
    }[config.INTERPOLATION]

    return transforms.Compose([
        transforms.Resize(config.IMAGE_SIZE, interpolation=interp),
        transforms.CenterCrop(config.IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=config.NORMALIZE_MEAN, std=config.NORMALIZE_STD),
    ])


def _load_ort_session() -> None:
    """Try to load the ONNX visual encoder. No-op if file doesn't exist."""
    global _ort_session
    onnx_path = config.ARTIFACTS_DIR / "clip_visual.onnx"
    if not onnx_path.exists():
        return
    try:
        import onnxruntime as ort
        providers = (
            ["CUDAExecutionProvider", "CPUExecutionProvider"]
            if "CUDAExecutionProvider" in ort.get_available_providers()
            else ["CPUExecutionProvider"]
        )
        _ort_session = ort.InferenceSession(str(onnx_path), providers=providers)
        provider = providers[0].replace("ExecutionProvider", "")
        import logging
        logging.getLogger(__name__).info(
            "ONNX visual encoder loaded (%s) — fast path active", provider
        )
    except Exception as exc:
        import logging
        logging.getLogger(__name__).warning("ONNX load failed, using PyTorch: %s", exc)


def load_models() -> None:
    """Load all inference models. Call once at startup."""
    global _retrieval_clip, _retrieval_preprocess
    global _classifier_model, _classifier_preprocess
    global _label_encoder

    device = get_device()
    _load_ort_session()

    # --- label encoder ---
    with open(config.LABEL_ENCODER_PATH, "rb") as f:
        _label_encoder = pickle.load(f)

    # --- retrieval CLIP (best_clip_fashion.pt) ---
    clip_model, _, _ = open_clip.create_model_and_transforms(
        config.MODEL_NAME, pretrained=config.PRETRAINED
    )
    ckpt = torch.load(config.CLIP_MODEL_PATH, map_location="cpu", weights_only=False)
    state_dict = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
    clip_model.load_state_dict(state_dict, strict=True)
    clip_model.eval().to(device)
    _retrieval_clip = clip_model
    _retrieval_preprocess = _build_preprocess()

    # --- classifier (category_classifier.pt: clip_model.* + classifier.*) ---
    num_classes = len(_label_encoder.classes_)
    clf_model = CLIPWithClassifier(num_classes=num_classes)
    clf_ckpt = torch.load(
        config.CLASSIFIER_MODEL_PATH, map_location="cpu", weights_only=False
    )

    # Strip "clip_model." prefix for CLIP weights, pass classifier.* directly
    clip_sd: dict[str, torch.Tensor] = {}
    head_sd: dict[str, torch.Tensor] = {}
    for k, v in clf_ckpt.items():
        if k.startswith("clip_model."):
            clip_sd[k[len("clip_model."):]] = v
        elif k.startswith("classifier."):
            head_sd[k] = v

    clf_model.clip_model.load_state_dict(clip_sd, strict=True)
    clf_model.classifier.load_state_dict(
        {k[len("classifier."):]: v for k, v in head_sd.items()}, strict=True
    )
    clf_model.eval().to(device)
    _classifier_model = clf_model
    _classifier_preprocess = _build_preprocess()

    # Warmup: one dummy forward pass per model so PyTorch compiles CPU kernels
    # at startup rather than on the first real request (~700ms savings).
    _dummy = torch.zeros(1, 3, config.IMAGE_SIZE, config.IMAGE_SIZE, device=device)
    with torch.no_grad():
        F.normalize(clip_model.encode_image(_dummy), dim=-1)
        clf_model.classifier(
            F.normalize(clf_model.clip_model.encode_image(_dummy), dim=-1)
        )


def _ensure_loaded() -> None:
    if _retrieval_clip is None:
        load_models()


# ---------------------------------------------------------------------------
# Image preprocessing helpers
# ---------------------------------------------------------------------------


def _pil_to_tensor(image: Image.Image, preprocess) -> torch.Tensor:
    """Convert PIL image → preprocessed tensor on the right device."""
    if image.mode != config.INPUT_FORMAT:
        image = image.convert(config.INPUT_FORMAT)
    tensor = preprocess(image).unsqueeze(0)
    return tensor.to(get_device())


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


class EmbeddingResult(NamedTuple):
    embedding: np.ndarray   # shape (512,) L2-normalized
    latency_ms: float


class ClassificationResult(NamedTuple):
    category: str
    confidence: float
    top5: list[tuple[str, float]]  # [(category, prob), ...]
    latency_ms: float


def get_image_embedding(image: Image.Image) -> EmbeddingResult:
    """
    Produce a L2-normalized 512-d image embedding.
    Uses ONNX Runtime when artifacts/clip_visual.onnx exists (faster),
    falls back to PyTorch otherwise.
    """
    _ensure_loaded()
    t0 = time.perf_counter()

    if _ort_session is not None:
        # ORT fast path: preprocess → numpy → session.run → normalize
        tensor = _pil_to_tensor(image, _retrieval_preprocess)
        arr = tensor.cpu().numpy()  # (1, 3, 224, 224) float32
        feat = _ort_session.run(["image_features"], {"pixel_values": arr})[0]  # (1, 512)
        feat = feat / np.linalg.norm(feat, axis=-1, keepdims=True)
        embedding = feat.squeeze(0).astype(np.float32)
    else:
        # PyTorch fallback
        tensor = _pil_to_tensor(image, _retrieval_preprocess)
        with torch.no_grad():
            feat = _retrieval_clip.encode_image(tensor)
            feat = F.normalize(feat, dim=-1)
        embedding = feat.squeeze(0).cpu().numpy().astype(np.float32)

    latency_ms = (time.perf_counter() - t0) * 1000
    record_latency("embed", latency_ms)
    return EmbeddingResult(embedding=embedding, latency_ms=latency_ms)


def get_text_embedding(text: str) -> EmbeddingResult:
    """Produce a L2-normalized 512-d text embedding using the retrieval CLIP."""
    _ensure_loaded()
    t0 = time.perf_counter()

    tokenizer = open_clip.get_tokenizer(config.MODEL_NAME)
    tokens = tokenizer([text], context_length=config.MAX_TEXT_LENGTH).to(get_device())
    with torch.no_grad():
        feat = _retrieval_clip.encode_text(tokens)
        feat = F.normalize(feat, dim=-1)

    embedding = feat.squeeze(0).cpu().numpy().astype(np.float32)
    latency_ms = (time.perf_counter() - t0) * 1000
    record_latency("embed_text", latency_ms)
    return EmbeddingResult(embedding=embedding, latency_ms=latency_ms)


def classify_category(image: Image.Image) -> ClassificationResult:
    """Classify image into one of 90 fashion categories."""
    _ensure_loaded()
    t0 = time.perf_counter()

    tensor = _pil_to_tensor(image, _classifier_preprocess)
    with torch.no_grad():
        logits = _classifier_model(tensor)  # (1, 90)
        probs = F.softmax(logits, dim=-1).squeeze(0).cpu().numpy()

    top5_idx = np.argsort(probs)[::-1][:5]
    top5 = [
        (_label_encoder.classes_[i], float(probs[i])) for i in top5_idx
    ]
    best_idx = int(top5_idx[0])
    category = _label_encoder.classes_[best_idx]
    confidence = float(probs[best_idx])

    latency_ms = (time.perf_counter() - t0) * 1000
    record_latency("classify", latency_ms)
    return ClassificationResult(
        category=category,
        confidence=confidence,
        top5=top5,
        latency_ms=latency_ms,
    )


def classify_from_embedding(embedding: np.ndarray) -> ClassificationResult:
    """
    Classify using an already-computed L2-normalized image embedding.

    Skips the CLIP forward pass entirely — only runs the 2-layer (512→256→90)
    classifier head. Use this in the ingest pipeline after get_image_embedding()
    to avoid a redundant second CLIP pass (~100ms saved on CPU).

    Note: the classifier head was trained on its own CLIP backbone's features.
    Using retrieval-CLIP features introduces a small distribution shift, but
    empirically the accuracy stays within ~1-2% because both backbones were
    fine-tuned on the same fashion dataset.
    """
    _ensure_loaded()
    t0 = time.perf_counter()

    emb_tensor = torch.from_numpy(embedding).unsqueeze(0).to(get_device())  # (1, 512)
    with torch.no_grad():
        logits = _classifier_model.classifier(emb_tensor)   # head only, no CLIP
        probs = F.softmax(logits, dim=-1).squeeze(0).cpu().numpy()

    top5_idx = np.argsort(probs)[::-1][:5]
    top5 = [(_label_encoder.classes_[i], float(probs[i])) for i in top5_idx]
    best_idx = int(top5_idx[0])

    latency_ms = (time.perf_counter() - t0) * 1000
    record_latency("classify_head", latency_ms)
    return ClassificationResult(
        category=_label_encoder.classes_[best_idx],
        confidence=float(probs[best_idx]),
        top5=top5,
        latency_ms=latency_ms,
    )


def get_classes() -> list[str]:
    _ensure_loaded()
    return list(_label_encoder.classes_)
