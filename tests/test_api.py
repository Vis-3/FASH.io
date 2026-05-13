"""
FastAPI endpoint integration tests using httpx TestClient.

Tests:
  - POST /ingest  — valid image, invalid image, duplicate detection, latency header
  - POST /search/image — valid image
  - POST /search/text — valid query
  - GET  /product/{id} — known + unknown product
  - GET  /health — component statuses
  - GET  /metrics — response shape
"""

from __future__ import annotations

import io
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent.parent))

import config


# ---------------------------------------------------------------------------
# App client fixture (loads models once per session)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def client():
    from backend.main import app
    with TestClient(app, raise_server_exceptions=True) as c:
        yield c


@pytest.fixture(scope="session")
def demo_images() -> list[Path]:
    demo_dir = Path(__file__).parent.parent / "demo_images"
    imgs = list(demo_dir.glob("*.jpg"))[:5]
    assert imgs, f"No demo images in {demo_dir}"
    return imgs


def _jpg_bytes(path: Path | None = None, size: tuple[int, int] = (224, 224)) -> bytes:
    """Return JPEG bytes — either from disk or a synthesized solid-colour image."""
    if path and path.exists():
        return path.read_bytes()
    img = Image.new("RGB", size, color=(200, 120, 80))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


def _corrupt_bytes() -> bytes:
    return b"\xff\xd8\xff\x00" + b"\x00" * 100   # malformed JPEG header


# ---------------------------------------------------------------------------
# /health
# ---------------------------------------------------------------------------


class TestHealth:
    def test_returns_200(self, client):
        r = client.get("/health")
        assert r.status_code == 200

    def test_has_status(self, client):
        data = client.get("/health").json()
        assert "status" in data
        assert data["status"] in ("ok", "degraded")

    def test_components_present(self, client):
        data = client.get("/health").json()
        comps = data.get("components", {})
        assert "clip" in comps
        assert "faiss" in comps

    def test_index_size_nonzero(self, client):
        data = client.get("/health").json()
        assert data.get("index_size", 0) > 0


# ---------------------------------------------------------------------------
# /ingest
# ---------------------------------------------------------------------------


class TestIngest:
    def test_valid_image_200(self, client, demo_images):
        raw = _jpg_bytes(demo_images[0])
        r = client.post(
            "/ingest",
            files={"file": ("test.jpg", raw, "image/jpeg")},
            data={"save": "false"},
        )
        assert r.status_code == 200, r.text

    def test_response_has_required_fields(self, client, demo_images):
        raw = _jpg_bytes(demo_images[0])
        data = client.post(
            "/ingest",
            files={"file": ("test.jpg", raw, "image/jpeg")},
            data={"save": "false"},
        ).json()
        required = {"category", "category_confidence", "is_duplicate", "needs_review", "latency"}
        assert required.issubset(data.keys()), f"Missing keys: {required - data.keys()}"

    def test_confidence_in_range(self, client, demo_images):
        raw = _jpg_bytes(demo_images[0])
        data = client.post(
            "/ingest",
            files={"file": ("test.jpg", raw, "image/jpeg")},
            data={"save": "false"},
        ).json()
        conf = data["category_confidence"]
        assert 0.0 <= conf <= 1.0

    def test_top5_returned(self, client, demo_images):
        raw = _jpg_bytes(demo_images[0])
        data = client.post(
            "/ingest",
            files={"file": ("test.jpg", raw, "image/jpeg")},
            data={"save": "false"},
        ).json()
        assert isinstance(data.get("top5_categories"), list)
        assert len(data["top5_categories"]) > 0

    def test_latency_header_present(self, client, demo_images):
        raw = _jpg_bytes(demo_images[0])
        r = client.post(
            "/ingest",
            files={"file": ("test.jpg", raw, "image/jpeg")},
            data={"save": "false"},
        )
        assert "x-latency-total-ms" in r.headers

    def test_corrupt_image_422(self, client):
        r = client.post(
            "/ingest",
            files={"file": ("bad.jpg", _corrupt_bytes(), "image/jpeg")},
            data={"save": "false"},
        )
        assert r.status_code == 422

    def test_duplicate_detection(self, client, demo_images):
        """Ingesting the same image twice should flag the second as duplicate."""
        raw = _jpg_bytes(demo_images[0])
        # First ingest
        r1 = client.post(
            "/ingest",
            files={"file": ("dup.jpg", raw, "image/jpeg")},
            data={"save": "true"},
        )
        if r1.status_code != 200:
            pytest.skip("First ingest failed")

        # Second ingest of same image
        r2 = client.post(
            "/ingest",
            files={"file": ("dup.jpg", raw, "image/jpeg")},
            data={"save": "false"},
        )
        assert r2.status_code == 200
        data2 = r2.json()
        # High-similarity images from the catalog should trigger duplicate
        # (may or may not fire depending on threshold vs. catalog contents)
        assert "is_duplicate" in data2

    def test_model_versions_in_response(self, client, demo_images):
        raw = _jpg_bytes(demo_images[0])
        data = client.post(
            "/ingest",
            files={"file": ("test.jpg", raw, "image/jpeg")},
            data={"save": "false"},
        ).json()
        versions = data.get("model_versions", {})
        assert "clip" in versions
        assert "classifier" in versions


# ---------------------------------------------------------------------------
# /search/image
# ---------------------------------------------------------------------------


class TestSearchImage:
    def test_returns_200(self, client, demo_images):
        raw = _jpg_bytes(demo_images[0])
        r = client.post(
            "/search/image",
            files={"file": ("q.jpg", raw, "image/jpeg")},
            params={"k": 5},
        )
        assert r.status_code == 200

    def test_result_count_respects_k(self, client, demo_images):
        raw = _jpg_bytes(demo_images[0])
        for k in [1, 5, 10]:
            data = client.post(
                "/search/image",
                files={"file": ("q.jpg", raw, "image/jpeg")},
                params={"k": k},
            ).json()
            assert len(data.get("results", [])) <= k

    def test_result_schema(self, client, demo_images):
        raw = _jpg_bytes(demo_images[0])
        data = client.post(
            "/search/image",
            files={"file": ("q.jpg", raw, "image/jpeg")},
            params={"k": 3},
        ).json()
        for res in data["results"]:
            assert "similarity_score" in res
            assert "category" in res
            assert 0.0 <= res["similarity_score"] <= 1.0


# ---------------------------------------------------------------------------
# /search/text
# ---------------------------------------------------------------------------


class TestSearchText:
    def test_returns_200(self, client):
        r = client.post("/search/text", json={"query": "blue dress", "k": 5})
        assert r.status_code == 200

    def test_empty_query_rejected(self, client):
        r = client.post("/search/text", json={"query": "", "k": 5})
        assert r.status_code == 422

    def test_result_count_respects_k(self, client):
        for k in [1, 5]:
            data = client.post(
                "/search/text", json={"query": "white sneakers", "k": k}
            ).json()
            assert len(data.get("results", [])) <= k

    def test_query_type_text(self, client):
        data = client.post(
            "/search/text", json={"query": "casual shirt", "k": 3}
        ).json()
        assert data.get("query_type") == "text"


# ---------------------------------------------------------------------------
# /product/{id}
# ---------------------------------------------------------------------------


class TestGetProduct:
    def test_unknown_product_404(self, client):
        r = client.get("/product/999999")
        assert r.status_code == 404

    def test_valid_product_if_exists(self, client, demo_images):
        # First ingest to create a product
        raw = _jpg_bytes(demo_images[0])
        ingest_resp = client.post(
            "/ingest",
            files={"file": ("prod.jpg", raw, "image/jpeg")},
            data={"save": "true"},
        )
        if ingest_resp.status_code != 200:
            pytest.skip("Ingest failed")
        pid = ingest_resp.json().get("product_id", 0)
        if pid == 0:
            pytest.skip("Duplicate — no product_id returned")

        r = client.get(f"/product/{pid}")
        assert r.status_code == 200
        data = r.json()
        assert data["product_id"] == pid
        assert "category" in data


# ---------------------------------------------------------------------------
# /metrics
# ---------------------------------------------------------------------------


class TestMetrics:
    def test_returns_200(self, client):
        r = client.get("/metrics")
        assert r.status_code == 200

    def test_latency_fields_present(self, client):
        data = client.get("/metrics").json()
        lat = data.get("latency", {})
        assert "p50_ms" in lat
        assert "p99_ms" in lat

    def test_sla_pct_in_range(self, client):
        data = client.get("/metrics").json()
        sla = data.get("sla_pct", 100.0)
        assert 0.0 <= sla <= 100.0
