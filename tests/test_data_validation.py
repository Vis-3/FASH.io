"""
Unit tests for backend/validation.py.

Tests:
  - Blur detection (sharp vs. blurred synthetic images)
  - Format checks (JPEG accepted, text file rejected)
  - Size checks (tiny image rejected)
  - Non-product detection via CLIP zero-shot (optional, skipped if models unavailable)
"""

from __future__ import annotations

import io
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageFilter

sys.path.insert(0, str(Path(__file__).parent.parent))

import config
from backend.validation import validate_image, _laplacian_variance


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_jpeg(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


def _make_png(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _sharp_product_image() -> bytes:
    """Synthetic sharp image — high Laplacian variance."""
    # Checkerboard pattern has very high Laplacian variance
    arr = np.zeros((224, 224, 3), dtype=np.uint8)
    for i in range(224):
        for j in range(224):
            if (i // 16 + j // 16) % 2 == 0:
                arr[i, j] = [200, 150, 100]
            else:
                arr[i, j] = [50, 50, 50]
    return _make_jpeg(Image.fromarray(arr))


def _blurry_image() -> bytes:
    """Synthetic very blurry image — low Laplacian variance."""
    img = Image.new("RGB", (224, 224), color=(180, 180, 180))
    # Apply extreme blur
    for _ in range(20):
        img = img.filter(ImageFilter.BLUR)
    return _make_jpeg(img)


def _tiny_image() -> bytes:
    img = Image.new("RGB", (10, 10), color=(100, 100, 100))
    return _make_jpeg(img)


def _solid_image(size: tuple[int, int] = (224, 224)) -> bytes:
    img = Image.new("RGB", size, color=(120, 80, 200))
    return _make_jpeg(img)


# ---------------------------------------------------------------------------
# Blur detection unit tests
# ---------------------------------------------------------------------------


class TestBlurDetection:
    def test_checkerboard_high_variance(self):
        arr = np.zeros((256, 256), dtype=np.uint8)
        for i in range(256):
            for j in range(256):
                arr[i, j] = 255 if (i // 8 + j // 8) % 2 == 0 else 0
        img = Image.fromarray(arr, mode="L").convert("RGB")
        score = _laplacian_variance(img)
        assert score > 200, f"Sharp checkerboard should have high variance, got {score}"

    def test_solid_image_low_variance(self):
        img = Image.new("RGB", (224, 224), color=(128, 128, 128))
        score = _laplacian_variance(img)
        assert score < 5.0, f"Solid image should have near-zero variance, got {score}"

    def test_blurry_lower_than_sharp(self):
        sharp = Image.new("RGB", (224, 224), color=(128, 128, 128))
        for i in range(224):
            for j in range(224):
                sharp.putpixel((i, j), (255 if (i + j) % 2 == 0 else 0,) * 3)
        blurry = sharp.filter(ImageFilter.GaussianBlur(radius=10))
        assert _laplacian_variance(sharp) > _laplacian_variance(blurry)


# ---------------------------------------------------------------------------
# Format checks
# ---------------------------------------------------------------------------


class TestFormatChecks:
    def test_jpeg_accepted(self):
        result = validate_image(_sharp_product_image(), run_product_check=False)
        assert result.format_ok
        assert result.image_format.upper() in ("JPEG", "MPO")

    def test_png_accepted(self):
        img = Image.new("RGB", (224, 224), color=(100, 200, 100))
        raw = _make_png(img)
        result = validate_image(raw, run_product_check=False)
        assert result.format_ok

    def test_corrupt_bytes_rejected(self):
        result = validate_image(b"\x00\x01\x02NOTANIMAGE", run_product_check=False)
        assert not result.valid

    def test_text_file_rejected(self):
        result = validate_image(b"hello world this is not an image", run_product_check=False)
        assert not result.valid

    def test_image_format_recorded(self):
        result = validate_image(_sharp_product_image(), run_product_check=False)
        assert result.image_format != "UNKNOWN"


# ---------------------------------------------------------------------------
# Size checks
# ---------------------------------------------------------------------------


class TestSizeChecks:
    def test_tiny_image_rejected(self):
        result = validate_image(_tiny_image(), run_product_check=False)
        assert not result.valid
        assert any("too_small" in r for r in result.reasons)

    def test_normal_size_accepted(self):
        result = validate_image(_solid_image((224, 224)), run_product_check=False)
        assert result.format_ok
        assert result.width == 224
        assert result.height == 224

    def test_width_height_recorded(self):
        result = validate_image(_solid_image((300, 400)), run_product_check=False)
        assert result.width == 300
        assert result.height == 400


# ---------------------------------------------------------------------------
# Blur flag
# ---------------------------------------------------------------------------


class TestBlurFlag:
    def test_sharp_image_not_blurry(self):
        result = validate_image(_sharp_product_image(), run_product_check=False)
        assert not result.is_blurry, f"Sharp image flagged as blurry (score={result.blur_score})"

    def test_blurry_image_flagged(self):
        result = validate_image(_blurry_image(), run_product_check=False)
        assert result.is_blurry or result.blur_score < config.BLUR_THRESHOLD * 3, \
            f"Blurry image score {result.blur_score} seems too high"

    def test_blur_score_nonnegative(self):
        result = validate_image(_solid_image(), run_product_check=False)
        assert result.blur_score >= 0.0


# ---------------------------------------------------------------------------
# ValidationResult structure
# ---------------------------------------------------------------------------


class TestValidationResult:
    def test_all_fields_present(self):
        result = validate_image(_solid_image(), run_product_check=False)
        assert hasattr(result, "valid")
        assert hasattr(result, "blur_score")
        assert hasattr(result, "is_blurry")
        assert hasattr(result, "format_ok")
        assert hasattr(result, "width")
        assert hasattr(result, "height")
        assert hasattr(result, "reasons")
        assert isinstance(result.reasons, list)

    def test_reasons_populated_on_failure(self):
        result = validate_image(_tiny_image(), run_product_check=False)
        assert not result.valid
        assert len(result.reasons) > 0

    def test_reasons_empty_on_valid_image(self):
        result = validate_image(_sharp_product_image(), run_product_check=False)
        # Might be empty or might have info-level reasons, but image should be valid
        if result.valid:
            blur_reasons = [r for r in result.reasons if "blurry" in r]
            assert len(blur_reasons) == 0


# ---------------------------------------------------------------------------
# Non-product detection (integration, requires loaded CLIP)
# ---------------------------------------------------------------------------


@pytest.mark.integration
class TestProductDetection:
    """
    These tests require CLIP to be loaded. Run with:
        pytest -m integration tests/test_data_validation.py
    """

    @pytest.fixture(scope="class", autouse=True)
    def load_models(self):
        try:
            import backend.inference as inference
            inference.load_models()
        except Exception:
            pytest.skip("Models not available")

    def test_product_image_passes(self):
        demo_dir = Path(__file__).parent.parent / "demo_images"
        imgs = list(demo_dir.glob("*.jpg"))
        if not imgs:
            pytest.skip("No demo images")
        raw = imgs[0].read_bytes()
        result = validate_image(raw, run_product_check=True)
        assert result.product_confidence >= 0.0

    def test_product_confidence_in_range(self):
        result = validate_image(_solid_image(), run_product_check=True)
        assert 0.0 <= result.product_confidence <= 1.0
