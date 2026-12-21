"""
api/app.py - Flask REST API for Image Forgery Detection
=========================================================

Endpoints:
    POST /detect         - Main forgery detection endpoint
    GET  /health         - Health check
    GET  /results/<id>   - Retrieve a past result
    GET  /stats          - API usage statistics

Request format (POST /detect):
    Content-Type: application/json
    {
        "image": "<base64-encoded image data>",
        "filename": "photo.jpg",
        "methods": ["ela", "sift", "cnn"]  // optional, default: all
    }

Response format:
    {
        "request_id": "abc123",
        "verdict": "FORGED",
        "confidence": 0.87,
        "ensemble_score": 0.87,
        "is_forged": true,
        "component_scores": {
            "ela": {"raw": 0.22, "normalized": 0.78},
            "sift": {"raw": 14, "normalized": 0.65},
            "cnn": {"raw": 0.91, "normalized": 0.91}
        },
        "explanation": "...",
        "heatmap_base64": "<base64 ELA heatmap>",
        "processing_time_ms": 234.5
    }
"""

import os
import io
import uuid
import time
import base64
import logging
from datetime import datetime
from functools import wraps
from typing import Dict, Optional

import numpy as np
from PIL import Image
from flask import Flask, request, jsonify, abort
from flask_cors import CORS

# Import our modules
import sys
sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from src.ela import ELADetector
from src.sift import SIFTCopyMoveDetector
from src.ensemble import ForgeryEnsemble

# ------------------------------------------------------------------
# App Configuration
# ------------------------------------------------------------------
app = Flask(__name__)
CORS(app, resources={r"/*": {"origins": "*"}})  # Enable CORS for frontend requests

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

# In-memory result store (use Redis/DB in production)
results_store: Dict = {}
request_count = 0

# Rate limiting (simple in-memory)
rate_limit_store: Dict = {}
RATE_LIMIT = 30  # requests per minute per IP

# Configuration
MAX_FILE_SIZE_MB = 10
SUPPORTED_FORMATS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}
CNN_MODEL_PATH = os.environ.get("MODEL_PATH", "models/best_model.h5")

# ------------------------------------------------------------------
# Initialize Detectors
# ------------------------------------------------------------------
ela_detector = ELADetector(quality=90, amplify=20, threshold=0.15)
sift_detector = SIFTCopyMoveDetector(ratio_threshold=0.75, min_matches=10)
ensemble = ForgeryEnsemble(ela_weight=0.30, sift_weight=0.30, cnn_weight=0.40)

# Load CNN model (optional — may not be available)
cnn_model = None
try:
    from src.cnn_model import ForgeryDetectionCNN
    if os.path.exists(CNN_MODEL_PATH):
        cnn_model = ForgeryDetectionCNN()
        cnn_model.load(CNN_MODEL_PATH)
        logger.info(f"CNN model loaded from {CNN_MODEL_PATH}")
    else:
        logger.warning(f"CNN model not found at {CNN_MODEL_PATH}. Running without CNN.")
except Exception as e:
    logger.warning(f"Could not load CNN model: {e}. Running without CNN.")


# ------------------------------------------------------------------
# Utilities
# ------------------------------------------------------------------
def decode_base64_image(b64_string: str) -> Image.Image:
    """Decode base64 string to PIL Image."""
    # Strip data URL prefix if present
    if "," in b64_string:
        b64_string = b64_string.split(",")[1]
    img_bytes = base64.b64decode(b64_string)
    img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    return img


def encode_image_to_base64(img: Image.Image, fmt: str = "JPEG") -> str:
    """Encode PIL Image to base64 string."""
    buffer = io.BytesIO()
    img.save(buffer, fmt, quality=85)
    buffer.seek(0)
    return base64.b64encode(buffer.read()).decode("utf-8")


def save_temp_image(img: Image.Image, suffix: str = ".jpg") -> str:
    """Save PIL image to a temp file for processing."""
    import tempfile
    fd, path = tempfile.mkstemp(suffix=suffix)
    os.close(fd)
    img.save(path, "JPEG", quality=90)
    return path


def cleanup_temp(path: str):
    """Delete temp file."""
    try:
        os.remove(path)
    except Exception:
        pass


# ------------------------------------------------------------------
# Rate Limiting Decorator
# ------------------------------------------------------------------
def rate_limited(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        client_ip = request.remote_addr or "unknown"
        now = time.time()
        window_start = now - 60  # 1-minute window

        # Clean old entries
        rate_limit_store[client_ip] = [
            t for t in rate_limit_store.get(client_ip, []) if t > window_start
        ]

        if len(rate_limit_store[client_ip]) >= RATE_LIMIT:
            return jsonify({
                "error": "Rate limit exceeded",
                "message": f"Maximum {RATE_LIMIT} requests per minute",
                "retry_after_seconds": 60
            }), 429

        rate_limit_store[client_ip].append(now)
        return f(*args, **kwargs)
    return decorated


# ------------------------------------------------------------------
# Input Validation
# ------------------------------------------------------------------
def validate_request(data: dict) -> Optional[str]:
    """Validate incoming request data. Returns error message or None."""
    if "image" not in data:
        return "Missing required field: 'image'"

    b64 = data["image"]
    # Check approximate file size (base64 is ~4/3 of original)
    size_bytes = len(b64) * 3 / 4
    size_mb = size_bytes / (1024 * 1024)
    if size_mb > MAX_FILE_SIZE_MB:
        return f"File too large: {size_mb:.1f} MB (max {MAX_FILE_SIZE_MB} MB)"

    # Validate methods if provided
    valid_methods = {"ela", "sift", "cnn"}
    if "methods" in data:
        requested = set(data["methods"])
        invalid = requested - valid_methods
        if invalid:
            return f"Invalid methods: {invalid}. Valid: {valid_methods}"

    return None


# ------------------------------------------------------------------
# Core Detection Logic
# ------------------------------------------------------------------
def run_detection(image_path: str, methods: list) -> dict:
    """Run requested detection methods and compute ensemble."""
    ela_score = None
    sift_inliers = None
    cnn_prob = None
    component_details = {}

    if "ela" in methods:
        try:
            ela_result = ela_detector.analyze(image_path)
            ela_score = ela_result["score"]
            component_details["ela"] = {
                "raw_score": ela_score,
                "is_forged": ela_result["is_forged"],
            }
        except Exception as e:
            component_details["ela"] = {"error": str(e)}

    if "sift" in methods:
        try:
            sift_result = sift_detector.detect(image_path)
            sift_inliers = sift_result["num_inliers"]
            component_details["sift"] = {
                "num_keypoints": sift_result["num_keypoints"],
                "num_good_matches": sift_result["num_good_matches"],
                "num_inliers": sift_inliers,
                "is_forged": sift_result["is_forged"],
            }
        except Exception as e:
            component_details["sift"] = {"error": str(e)}

    if "cnn" in methods and cnn_model is not None:
        try:
            cnn_result = cnn_model.predict_single(image_path)
            cnn_prob = cnn_result["forgery_probability"]
            component_details["cnn"] = {
                "probability": cnn_prob,
                "is_forged": cnn_result["is_forged"],
            }
        except Exception as e:
            component_details["cnn"] = {"error": str(e)}

    # Ensemble
    ensemble_result = ensemble.predict(
        ela_score=ela_score,
        sift_inliers=sift_inliers,
        cnn_prob=cnn_prob,
    )

    return {
        "ensemble": ensemble_result,
        "components": component_details,
    }


# ------------------------------------------------------------------
# API Endpoints
# ------------------------------------------------------------------
@app.route("/health", methods=["GET"])
def health():
    """Health check endpoint."""
    return jsonify({
        "status": "healthy",
        "timestamp": datetime.utcnow().isoformat(),
        "version": "1.0.0",
        "detectors": {
            "ela": "active",
            "sift": "active",
            "cnn": "active" if cnn_model is not None else "not loaded",
        },
        "total_requests": request_count,
    })


@app.route("/detect", methods=["POST"])
@rate_limited
def detect():
    """
    Main forgery detection endpoint.
    
    POST /detect
    Body (JSON):
        image: base64-encoded image (required)
        filename: original filename (optional)
        methods: list of methods to use (optional, default: all)
    """
    global request_count
    request_count += 1
    request_id = str(uuid.uuid4())[:8]
    start_time = time.time()

    # Parse request
    data = request.get_json(silent=True)
    if not data:
        return jsonify({"error": "Invalid JSON", "request_id": request_id}), 400

    # Validate
    error = validate_request(data)
    if error:
        return jsonify({"error": error, "request_id": request_id}), 400

    # Determine methods to use
    methods = data.get("methods", ["ela", "sift", "cnn"])
    if cnn_model is None and "cnn" in methods:
        methods.remove("cnn")
        logger.info("CNN model not available, using ELA+SIFT only")

    # Decode image
    temp_path = None
    try:
        img = decode_base64_image(data["image"])
        temp_path = save_temp_image(img)
    except Exception as e:
        return jsonify({"error": f"Cannot decode image: {e}", "request_id": request_id}), 400

    try:
        # Run detection
        detection = run_detection(temp_path, methods)
        ensemble_result = detection["ensemble"]

        # Generate ELA heatmap for response
        heatmap_b64 = None
        try:
            if "ela" in methods:
                ela_full = ela_detector.analyze(temp_path)
                heatmap_img = Image.fromarray(ela_full["heatmap"])
                heatmap_b64 = encode_image_to_base64(heatmap_img)
        except Exception:
            pass

        elapsed_ms = (time.time() - start_time) * 1000

        response = {
            "request_id": request_id,
            "verdict": str(ensemble_result["verdict"]),
            "is_forged": bool(ensemble_result["is_forged"]),
            "confidence": float(ensemble_result["confidence"]),
            "ensemble_score": float(ensemble_result["ensemble_score"]),
            "component_scores": ensemble_result["component_scores"],
            "explanation": str(ensemble_result["explanation"]),
            "heatmap_base64": heatmap_b64 if heatmap_b64 else None,
            "methods_used": methods,
            "processing_time_ms": float(round(elapsed_ms, 2)),
            "timestamp": datetime.utcnow().isoformat(),
        }

        # Store result
        results_store[request_id] = response

        logger.info(
            f"[{request_id}] verdict={response['verdict']} "
            f"confidence={response['confidence']:.3f} "
            f"time={elapsed_ms:.1f}ms"
        )

        return jsonify(response)

    except Exception as e:
        logger.error(f"[{request_id}] Detection failed: {e}")
        return jsonify({
            "request_id": request_id,
            "error": "Detection failed",
            "details": str(e),
        }), 500

    finally:
        if temp_path:
            cleanup_temp(temp_path)


@app.route("/results/<request_id>", methods=["GET"])
def get_result(request_id: str):
    """Retrieve a previous detection result by ID."""
    result = results_store.get(request_id)
    if not result:
        return jsonify({"error": f"Result not found: {request_id}"}), 404
    return jsonify(result)


@app.route("/stats", methods=["GET"])
def stats():
    """API usage statistics."""
    return jsonify({
        "total_requests": request_count,
        "stored_results": len(results_store),
        "detectors_available": {
            "ela": True,
            "sift": True,
            "cnn": cnn_model is not None,
        },
    })


@app.errorhandler(404)
def not_found(e):
    return jsonify({"error": "Endpoint not found"}), 404


@app.errorhandler(500)
def server_error(e):
    return jsonify({"error": "Internal server error"}), 500


# ------------------------------------------------------------------
# Run
# ------------------------------------------------------------------
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    debug = os.environ.get("DEBUG", "false").lower() == "true"
    logger.info(f"Starting Image Forgery Detection API on port {port}")
    app.run(host="0.0.0.0", port=port, debug=debug)
