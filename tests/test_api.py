"""
tests/test_api.py - Automated API & Forensic Utility Tests for ForensIQ
"""

import base64
import io
import os
import sys
import tempfile

import pytest
from PIL import Image

# Isolate test database before importing api.app
_tmp_db = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
_tmp_db.close()
os.environ["FORENSIQ_DB_PATH"] = _tmp_db.name

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# Isolate test database before importing backend.app
from backend.app import app
from src.database import ScanDatabase, compute_phash, compute_sha256


def _make_test_image_b64(fmt: str = "JPEG", color=(40, 110, 180), quality: int = 95) -> str:
    img = Image.new("RGB", (256, 256), color=color)
    buf = io.BytesIO()
    if fmt.upper() == "JPEG":
        img.save(buf, format="JPEG", quality=quality)
    else:
        img.save(buf, format=fmt)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


@pytest.fixture
def client():
    app.config["TESTING"] = True
    with app.test_client() as test_client:
        yield test_client


@pytest.fixture
def temp_db(tmp_path):
    return ScanDatabase(db_path=str(tmp_path / "unit_test.db"))


# ------------------------------------------------------------------
# Core Health & Stats
# ------------------------------------------------------------------
def test_health_endpoint(client):
    res = client.get("/health")
    assert res.status_code == 200
    data = res.get_json()
    assert data["status"] == "healthy"
    assert "detectors" in data
    assert data["detectors"]["sqlite"] == "active"
    assert data["detectors"]["ela"] == "active"
    assert data["detectors"]["sift"] == "active"


def test_stats_endpoint(client):
    res = client.get("/stats")
    assert res.status_code == 200
    data = res.get_json()
    assert "database" in data
    assert "total_scans" in data["database"]
    assert "detectors_available" in data


# ------------------------------------------------------------------
# Request Validation
# ------------------------------------------------------------------
def test_detect_missing_image_returns_400(client):
    res = client.post("/detect", json={})
    assert res.status_code == 400
    assert "error" in res.get_json()


def test_detect_ai_missing_image_returns_400(client):
    res = client.post("/detect-ai", json={})
    assert res.status_code == 400
    assert "error" in res.get_json()


def test_detect_invalid_method_returns_400(client):
    res = client.post(
        "/detect",
        json={"image": _make_test_image_b64(), "methods": ["invalid_method"]},
    )
    assert res.status_code == 400


def test_results_not_found_returns_404(client):
    res = client.get("/results/nonexistent-id-12345")
    assert res.status_code == 404


# ------------------------------------------------------------------
# SSRF Protection (/fetch-image)
# ------------------------------------------------------------------
@pytest.mark.parametrize(
    "blocked_url",
    [
        "http://127.0.0.1/secret.jpg",
        "http://localhost:5000/health",
        "http://169.254.169.254/latest/meta-data/",
        "http://192.168.1.1/admin.png",
        "file:///etc/passwd",
        "ftp://example.com/image.jpg",
        "http://user:pass@example.com/image.jpg",
    ],
)
def test_fetch_image_blocks_ssrf_urls(client, blocked_url):
    res = client.post("/fetch-image", json={"url": blocked_url})
    assert res.status_code == 400
    assert "error" in res.get_json()


def test_fetch_image_missing_url_returns_400(client):
    res = client.post("/fetch-image", json={})
    assert res.status_code == 400


# ------------------------------------------------------------------
# SQLite + SHA-256 + pHash Persistence
# ------------------------------------------------------------------
def test_database_save_and_exact_match(temp_db):
    raw_bytes = base64.b64decode(_make_test_image_b64("JPEG", quality=95))
    img = Image.open(io.BytesIO(raw_bytes))
    sha = compute_sha256(raw_bytes)
    ph = compute_phash(img)

    payload = {
        "request_id": "test0001",
        "verdict": "AUTHENTIC",
        "confidence": 0.91,
        "timestamp": "2026-12-21T12:00:00+00:00",
    }
    temp_db.save_scan(
        request_id="test0001",
        endpoint="/detect",
        sha256=sha,
        phash=ph,
        verdict="AUTHENTIC",
        confidence=0.91,
        c2pa_status="not_found",
        exif_info={"Make": "TestCam"},
        response_payload=payload,
    )

    loaded = temp_db.get_scan("test0001")
    assert loaded is not None
    assert loaded["verdict"] == "AUTHENTIC"

    match = temp_db.find_similar(sha, ph, endpoint="/detect")
    assert match is not None
    assert match["match_type"] == "exact_sha256"
    assert match["distance"] == 0
    assert match["request_id"] == "test0001"


def test_database_phash_near_duplicate(temp_db):
    bytes_q95 = base64.b64decode(_make_test_image_b64("JPEG", color=(45, 115, 185), quality=95))
    bytes_q40 = base64.b64decode(_make_test_image_b64("JPEG", color=(45, 115, 185), quality=40))

    img_q95 = Image.open(io.BytesIO(bytes_q95))
    img_q40 = Image.open(io.BytesIO(bytes_q40))

    sha_q95, ph_q95 = compute_sha256(bytes_q95), compute_phash(img_q95)
    sha_q40, ph_q40 = compute_sha256(bytes_q40), compute_phash(img_q40)

    assert sha_q95 != sha_q40

    temp_db.save_scan(
        request_id="dup00001",
        endpoint="/detect-ai",
        sha256=sha_q95,
        phash=ph_q95,
        verdict="REAL",
        confidence=0.88,
        c2pa_status="not_found",
        exif_info={},
        response_payload={"request_id": "dup00001", "verdict": "REAL"},
    )

    match = temp_db.find_similar(sha_q40, ph_q40, endpoint="/detect-ai")
    assert match is not None
    assert match["match_type"] == "near_duplicate_phash"
    assert match["request_id"] == "dup00001"


# ------------------------------------------------------------------
# ELA Heatmap Endpoint
# ------------------------------------------------------------------
def test_ela_heatmap_endpoint(client):
    res = client.post(
        "/ela-heatmap",
        json={"image": _make_test_image_b64("JPEG"), "quality": 85, "amplify": 15},
    )
    assert res.status_code == 200
    data = res.get_json()
    assert "heatmap_base64" in data
    assert data["quality"] == 85
    assert data["amplify"] == 15