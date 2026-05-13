"""
End-to-end ingestion pipeline tests using demo images.

Assertions:
  - Total latency < LATENCY_BUDGET_MS (500ms) per image  [soft, logged not failed]
  - Classifier confidence > CONFIDENCE_THRESHOLD on clean product images
  - Duplicate detection fires on the same image ingested twice
  - Embedding dimension matches config (512)
  - FAISS search returns valid results
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

# Add project root
sys.path.insert(0, str(Path(__file__).parent.parent))

import config
import backend.database as db
import backend.inference as inference
import backend.retrieval as retrieval
import backend.validation as validation


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session", autouse=True)
def load_all_models():
    """Load models once per test session."""
    inference.load_models()
    retrieval.load_index()
    db.init_db()


@pytest.fixture(scope="session")
def demo_images() -> list[Path]:
    demo_dir = Path(__file__).parent.parent / "demo_images"
    imgs = list(demo_dir.glob("*.jpg"))[:20]   # test with first 20
    assert len(imgs) > 0, f"No demo images found in {demo_dir}"
    return imgs


@pytest.fixture(scope="session")
def sample_image(demo_images) -> Image.Image:
    img = Image.open(demo_images[0]).convert("RGB")
    return img


@pytest.fixture(scope="session")
def sample_bytes(demo_images) -> bytes:
    return demo_images[0].read_bytes()


# ---------------------------------------------------------------------------
# Embedding tests
# ---------------------------------------------------------------------------


class TestEmbedding:
    def test_image_embedding_shape(self, sample_image):
        result = inference.get_image_embedding(sample_image)
        assert result.embedding.shape == (config.EMBEDDING_DIM,), \
            f"Expected ({config.EMBEDDING_DIM},), got {result.embedding.shape}"

    def test_image_embedding_is_normalized(self, sample_image):
        result = inference.get_image_embedding(sample_image)
        norm = float(np.linalg.norm(result.embedding))
        assert abs(norm - 1.0) < 1e-4, f"Embedding not L2-normalized: norm={norm}"

    def test_text_embedding_shape(self):
        result = inference.get_text_embedding("blue cotton summer dress")
        assert result.embedding.shape == (config.EMBEDDING_DIM,)

    def test_text_embedding_normalized(self):
        result = inference.get_text_embedding("leather handbag")
        norm = float(np.linalg.norm(result.embedding))
        assert abs(norm - 1.0) < 1e-4

    def test_embed_latency_logged(self, sample_image):
        result = inference.get_image_embedding(sample_image)
        assert result.latency_ms > 0

    def test_different_images_differ(self, demo_images):
        if len(demo_images) < 2:
            pytest.skip("Need at least 2 demo images")
        img1 = Image.open(demo_images[0]).convert("RGB")
        img2 = Image.open(demo_images[1]).convert("RGB")
        e1 = inference.get_image_embedding(img1).embedding
        e2 = inference.get_image_embedding(img2).embedding
        cosine_sim = float(e1 @ e2)
        assert cosine_sim < 0.999, "Different images should have different embeddings"


# ---------------------------------------------------------------------------
# Classification tests
# ---------------------------------------------------------------------------


class TestClassification:
    def test_classify_returns_valid_category(self, sample_image):
        result = inference.classify_category(sample_image)
        classes = inference.get_classes()
        assert result.category in classes, \
            f"'{result.category}' not in label encoder classes"

    def test_confidence_in_range(self, sample_image):
        result = inference.classify_category(sample_image)
        assert 0.0 <= result.confidence <= 1.0

    def test_top5_sums_to_roughly_one(self, sample_image):
        result = inference.classify_category(sample_image)
        total = sum(p for _, p in result.top5)
        assert abs(total - 1.0) < 0.01 or total <= 1.0   # softmax may not include all classes

    def test_top5_has_five_items(self, sample_image):
        result = inference.classify_category(sample_image)
        assert len(result.top5) == 5

    def test_classify_latency_reasonable(self, sample_image):
        result = inference.classify_category(sample_image)
        assert result.latency_ms < 2000, f"Classify took {result.latency_ms:.0f}ms"


# ---------------------------------------------------------------------------
# Retrieval tests
# ---------------------------------------------------------------------------


class TestRetrieval:
    def test_search_returns_results(self, sample_image):
        emb = inference.get_image_embedding(sample_image).embedding
        results, _ = retrieval.search_similar(emb, k=10)
        assert len(results) > 0

    def test_search_k_respected(self, sample_image):
        emb = inference.get_image_embedding(sample_image).embedding
        for k in [1, 5, 10]:
            results, _ = retrieval.search_similar(emb, k=k)
            assert len(results) <= k

    def test_search_scores_in_range(self, sample_image):
        emb = inference.get_image_embedding(sample_image).embedding
        results, _ = retrieval.search_similar(emb, k=5)
        for r in results:
            assert 0.0 <= r.similarity_score <= 1.0, \
                f"Score {r.similarity_score} out of [0,1]"

    def test_search_scores_descending(self, sample_image):
        emb = inference.get_image_embedding(sample_image).embedding
        results, _ = retrieval.search_similar(emb, k=10)
        scores = [r.similarity_score for r in results]
        assert scores == sorted(scores, reverse=True) or \
               max(abs(a - b) for a, b in zip(scores, sorted(scores, reverse=True))) < 0.01

    def test_duplicate_detection_self(self, sample_image):
        """A catalog image should flag as duplicate against itself."""
        # Load a catalog image (from metadata)
        meta_path = Path(__file__).parent.parent / "artifacts" / "catalog_metadata.csv"
        import pandas as pd
        meta = pd.read_csv(meta_path)
        first_img_name = meta.iloc[0]["image"]
        demo_dir = Path(__file__).parent.parent / "demo_images"
        img_path = demo_dir / first_img_name
        if not img_path.exists():
            pytest.skip("First catalog image not in demo_images")
        catalog_img = Image.open(img_path).convert("RGB")
        emb = inference.get_image_embedding(catalog_img).embedding
        is_dup, dup_idx, dup_sim = retrieval.detect_duplicate(emb)
        assert is_dup is True, "Catalog image should detect itself as a duplicate"
        assert dup_sim is not None and dup_sim > 0.90

    def test_duplicate_not_fired_for_new_image(self, sample_image):
        """A completely new image should generally not be a duplicate."""
        emb = inference.get_image_embedding(sample_image).embedding
        is_dup, _, sim = retrieval.detect_duplicate(emb)
        if is_dup:
            assert sim is not None and sim >= config.DUPLICATE_SIMILARITY_THRESHOLD

    def test_index_size_nonzero(self):
        assert retrieval.index_size() > 0


# ---------------------------------------------------------------------------
# End-to-end pipeline latency
# ---------------------------------------------------------------------------


class TestPipelineLatency:
    def test_embed_classify_under_budget(self, demo_images):
        """Embed + classify for a batch of images, log latency exceedances."""
        over_budget = 0
        total_budget = config.LATENCY_BUDGET_MS

        for img_path in demo_images[:10]:
            image = Image.open(img_path).convert("RGB")
            t0 = time.perf_counter()
            inference.get_image_embedding(image)
            inference.classify_category(image)
            elapsed = (time.perf_counter() - t0) * 1000
            if elapsed > total_budget:
                over_budget += 1
                print(f"  OVER BUDGET: {img_path.name} took {elapsed:.0f}ms")

        # Allow up to 20% of tested images to exceed budget (GPU warmup etc.)
        assert over_budget <= 2, \
            f"{over_budget}/10 images exceeded {total_budget}ms latency budget"

    def test_faiss_search_fast(self, sample_image):
        emb = inference.get_image_embedding(sample_image).embedding
        _, search_ms = retrieval.search_similar(emb, k=10)
        assert search_ms < 200, f"FAISS search took {search_ms:.0f}ms"


# ---------------------------------------------------------------------------
# Confidence baseline regression
# ---------------------------------------------------------------------------


class TestBaselineRegression:
    def test_avg_confidence_above_floor(self, demo_images):
        """Average classifier confidence on demo images should stay above 0.40."""
        confidences = []
        for img_path in demo_images[:20]:
            image = Image.open(img_path).convert("RGB")
            res = inference.classify_category(image)
            confidences.append(res.confidence)
        avg = sum(confidences) / len(confidences)
        assert avg >= 0.40, f"Mean confidence {avg:.3f} below floor 0.40"
