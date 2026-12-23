"""
api/app.py - Flask REST API for ForensIQ
=========================================================

Endpoints:
    GET  /               - Serve frontend (index.html)
    POST /detect         - Traditional Forgery Detection (ELA + SIFT + CNN + C2PA)
    POST /detect-ai      - AI Generation Detection (Dual-Branch: ViT + SCRFD + Frequency + EXIF Prior + C2PA)
    POST /fetch-image    - SSRF-safe server-side image URL proxy (avoids browser CORS blocks)
    POST /ela-heatmap    - Custom ELA heatmap regeneration
    GET  /health         - Health check
    GET  /results/<id>   - Retrieve a past result (persisted in SQLite)
    GET  /stats          - API usage statistics
"""

import os

# ─── MUST be before ANY TensorFlow-triggering import ───
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['ABSL_LOGGING_MIN_LOG_LEVEL'] = '3'
os.environ['GRPC_VERBOSITY'] = 'ERROR'
# ──────────────────────────────────────────────────────

import io
import sys
import json
import time
import uuid
import base64
import socket
import logging
import tempfile
import threading
import ipaddress
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from functools import wraps
from typing import Dict, Optional

import cv2
from PIL import Image, ImageOps
from PIL.ExifTags import TAGS, GPSTAGS
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS

try:
    import c2pa
    HAS_C2PA = True
except ImportError:
    c2pa = None
    HAS_C2PA = False

try:
    import exifread
    HAS_EXIFREAD = True
except ImportError:
    exifread = None
    HAS_EXIFREAD = False

# Silence logging AFTER imports
logging.getLogger('tensorflow').setLevel(logging.ERROR)
try:
    import absl.logging
    absl.logging.set_verbosity(absl.logging.ERROR)
except ImportError:
    pass

# Project imports
sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from src.ela import ELADetector
from src.sift import SIFTCopyMoveDetector
from src.ensemble import ForgeryEnsemble
from src.database import ScanDatabase, HAS_IMAGEHASH, compute_phash, compute_sha256

# ------------------------------------------------------------------
# App Configuration
# ------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Match 'Frontend' (actual folder name) on case-sensitive Linux/Docker hosts
_frontend_upper = os.path.join(BASE_DIR, "Frontend")
_frontend_lower = os.path.join(BASE_DIR, "frontend")
FRONTEND_DIR = _frontend_upper if os.path.isdir(_frontend_upper) else _frontend_lower
MODEL_PATH = os.environ.get("MODEL_PATH", os.path.join(BASE_DIR, "models", "best_model.h5"))
CNN_MODEL_URL = os.environ.get("CNN_MODEL_URL", "").strip()

# Auto-enable lazy loading on Vercel / when fetching CNN weights remotely so startup
# stays fast and avoids loading PyTorch + TF + InsightFace together on boot.
# Override explicitly with LAZY_LOAD_MODELS=true or LAZY_LOAD_MODELS=false.
_lazy_default = "true" if (os.environ.get("VERCEL") or CNN_MODEL_URL) else "false"
LAZY_LOAD_MODELS = os.environ.get("LAZY_LOAD_MODELS", _lazy_default).lower() in ("1", "true", "yes")

app = Flask(__name__)
CORS(app, resources={r"/*": {"origins": "*"}})

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

# Persistent SQLite store & in-memory runtime counters
scan_db = ScanDatabase()
request_count = 0
rate_limit_store: Dict = {}
RATE_LIMIT = 30
MAX_FILE_SIZE_MB = 25
SUPPORTED_FORMATS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}

# SSRF & C2PA Configuration
MAX_FETCH_REDIRECTS = 3
ALLOWED_FETCH_PORTS = {80, 443}
AI_C2PA_SOURCE_TYPES = {
    "trainedAlgorithmicMedia",
    "compositeWithTrainedAlgorithmicMedia",
    "compositeSynthetic",
    "algorithmicMedia",
}

# ------------------------------------------------------------------
# Detectors (lightweight initialized eagerly; heavy ML lazy-capable)
# ------------------------------------------------------------------
ela_detector = ELADetector(quality=90, amplify=20, threshold=0.15)
sift_detector = SIFTCopyMoveDetector(ratio_threshold=0.75, min_matches=10)

ensemble = ForgeryEnsemble(
    ela_weight=0.20,
    sift_weight=0.10,
    cnn_weight=0.70,
    threshold=0.45,
)

AI_DETECTOR_VERSION = "lazy"
ai_detector = None
_ai_load_attempted = False
_ai_lock = threading.Lock()

cnn_model = None
_cnn_load_attempted = False
_cnn_lock = threading.Lock()


def ensure_cnn_model_file() -> Optional[str]:
    """Locate models/best_model.h5 locally or download it from CNN_MODEL_URL."""
    fallback_path = os.path.join(
        tempfile.gettempdir(), "forensiq_models", os.path.basename(MODEL_PATH)
    )
    for existing in (MODEL_PATH, fallback_path):
        if os.path.isfile(existing) and os.path.getsize(existing) > 0:
            return existing

    if not CNN_MODEL_URL:
        return None

    if not CNN_MODEL_URL.lower().startswith(("https://", "http://")):
        logger.warning(f"Ignoring invalid CNN_MODEL_URL scheme: {CNN_MODEL_URL}")
        return None

    candidates = [MODEL_PATH]
    if os.path.abspath(fallback_path) != os.path.abspath(MODEL_PATH):
        candidates.append(fallback_path)

    for target_path in candidates:
        tmp_path = f"{target_path}.part"
        try:
            os.makedirs(os.path.dirname(os.path.abspath(target_path)), exist_ok=True)
            out_file = open(tmp_path, "wb")
        except OSError as exc:
            logger.warning(f"Cannot write CNN model to {target_path}: {exc}")
            continue

        try:
            print(f"[API] Downloading CNN model from {CNN_MODEL_URL} -> {target_path} ...")
            req = urllib.request.Request(
                CNN_MODEL_URL,
                headers={"User-Agent": "ForensIQ/1.0"},
            )
            with out_file, urllib.request.urlopen(req, timeout=120) as resp:
                while True:
                    chunk = resp.read(1024 * 1024)
                    if not chunk:
                        break
                    out_file.write(chunk)
            if os.path.getsize(tmp_path) == 0:
                raise RuntimeError("Downloaded model file is empty")
            os.replace(tmp_path, target_path)
            size_mb = os.path.getsize(target_path) / (1024 * 1024)
            print(f"[API] CNN model download complete ({size_mb:.1f} MB)")
            return target_path
        except Exception as exc:
            try:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
            except OSError:
                pass
            logger.warning(f"Failed to download CNN model from {CNN_MODEL_URL}: {exc}")
            print(f"[API] ERROR downloading CNN model: {exc}")
            return None

    return None


def get_ai_detector():
    """Load AIImageDetector once (dual-branch v2 with v1 fallback)."""
    global ai_detector, _ai_load_attempted, AI_DETECTOR_VERSION
    if ai_detector is not None or _ai_load_attempted:
        return ai_detector

    with _ai_lock:
        if ai_detector is not None or _ai_load_attempted:
            return ai_detector
        _ai_load_attempted = True
        try:
            try:
                from src.ai_detector_v2 import AIImageDetector
                AI_DETECTOR_VERSION = "v2-dual-branch"
            except ImportError as e:
                print(f"[API] WARNING: Could not import ai_detector_v2 ({e}); falling back to v1")
                from src.ai_detector import AIImageDetector
                AI_DETECTOR_VERSION = "v1-frequency-only"
            ai_detector = AIImageDetector()
        except Exception as e:
            AI_DETECTOR_VERSION = "unavailable"
            logger.error(f"Could not initialize AI detector: {e}")
            print(f"[API] ERROR loading AI detector: {e}")
            ai_detector = None
    return ai_detector


def get_cnn_model():
    """Download (if configured) and load the Keras CNN model once."""
    global cnn_model, _cnn_load_attempted, MODEL_PATH
    if cnn_model is not None or _cnn_load_attempted:
        return cnn_model

    with _cnn_lock:
        if cnn_model is not None or _cnn_load_attempted:
            return cnn_model
        _cnn_load_attempted = True
        print(f"[API] Looking for model at: {MODEL_PATH}")
        resolved_path = ensure_cnn_model_file()
        print(f"[API] Model exists: {resolved_path is not None}")
        if resolved_path is None:
            logger.warning(f"CNN model NOT FOUND at {MODEL_PATH}")
            print("[API] WARNING: CNN disabled — model missing")
            return None
        MODEL_PATH = resolved_path
        try:
            from src.cnn_model import ForgeryDetectionCNN
            loaded = ForgeryDetectionCNN()
            loaded.load(MODEL_PATH)
            cnn_model = loaded
            logger.info(f"✓ CNN model loaded from {MODEL_PATH}")
            print("[API] CNN loaded successfully")
        except Exception as e:
            logger.warning(f"Could not load CNN model: {e}. Running without CNN.")
            print(f"[API] ERROR loading CNN: {e}")
            cnn_model = None
    return cnn_model


if not LAZY_LOAD_MODELS:
    get_ai_detector()
    get_cnn_model()
else:
    logger.info("LAZY_LOAD_MODELS enabled — AI detector and CNN will load on first request")
    print("[API] Lazy loading enabled — AI detector and CNN will load on first request")


# ------------------------------------------------------------------
# Utilities
# ------------------------------------------------------------------
def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def decode_base64_bytes(b64_string: str) -> bytes:
    """Decode a raw or data-URL base64 string into raw image bytes."""
    if "," in b64_string:
        b64_string = b64_string.split(",", 1)[1]
    return base64.b64decode(b64_string)


def decode_base64_image(b64_string: str) -> Image.Image:
    return Image.open(io.BytesIO(decode_base64_bytes(b64_string)))


def encode_image_to_base64(img: Image.Image, fmt: str = "JPEG") -> str:
    buffer = io.BytesIO()
    img.save(buffer, fmt, quality=85)
    buffer.seek(0)
    return base64.b64encode(buffer.read()).decode("utf-8")


def save_temp_image(img: Image.Image, suffix: str = ".png") -> str:
    """
    Save as lossless PNG instead of JPEG so compression does not destroy
    high-frequency AI artifacts. Call ImageOps.exif_transpose() BEFORE this
    because saving to PNG discards JPEG EXIF orientation metadata.
    """
    fd, path = tempfile.mkstemp(suffix=suffix)
    os.close(fd)
    img.save(path, "PNG")
    return path


def cleanup_temp(path: str):
    try:
        os.remove(path)
    except Exception:
        pass


def verify_c2pa(img_bytes: bytes, mime_type: Optional[str] = None) -> dict:
    """
    Inspect embedded C2PA Content Credentials from raw image bytes.
    Disables remote manifest & OCSP fetches to prevent file-triggered SSRF.
    """
    if not HAS_C2PA:
        return {
            "status": "unavailable",
            "has_manifest": False,
            "note": "c2pa-python is not installed",
        }

    ctx = None
    try:
        ctx = c2pa.Context.from_dict({
            "verify": {
                "remote_manifest_fetch": False,
                "ocsp_fetch": False,
            }
        })
    except Exception:
        ctx = None

    try:
        stream = io.BytesIO(img_bytes)
        if hasattr(c2pa.Reader, "try_create"):
            reader = c2pa.Reader.try_create(mime_type or None, stream, context=ctx)
            if reader is None:
                return {
                    "status": "not_found",
                    "has_manifest": False,
                    "note": "No C2PA Content Credentials found (common after social-media re-encoding).",
                }
        else:
            reader = c2pa.Reader(mime_type or "image/jpeg", stream, context=ctx)

        with reader:
            store = json.loads(reader.json())
    except Exception as e:
        err_name = type(e).__name__
        if "ManifestNotFound" in err_name or "not found" in str(e).lower() or "no jumbf" in str(e).lower():
            return {
                "status": "not_found",
                "has_manifest": False,
                "note": "No C2PA Content Credentials found (common after social-media re-encoding).",
            }
        return {
            "status": "error",
            "has_manifest": False,
            "note": f"Could not parse C2PA data: {err_name}",
        }

    active_id = store.get("active_manifest")
    manifests = store.get("manifests") or {}
    active = manifests.get(active_id, {}) if active_id else {}

    validation_entries = store.get("validation_status") or []
    error_codes = [str(v.get("code", "")) for v in validation_entries if isinstance(v, dict)]
    codes_lower = " ".join(error_codes).lower()

    if any(k in codes_lower for k in ("mismatch", "invalid", "corrupt", "tamper")):
        status = "tampered"
    elif any(k in codes_lower for k in ("untrusted", "signingcredential")):
        status = "untrusted_signer"
    elif error_codes:
        status = "validation_warning"
    else:
        status = "verified"

    source_types = []
    actions_list = []
    for assertion in active.get("assertions") or []:
        label = str(assertion.get("label", ""))
        if label.startswith("c2pa.actions"):
            for act in (assertion.get("data") or {}).get("actions") or []:
                act_name = act.get("action")
                if act_name:
                    actions_list.append(str(act_name))
                dst = act.get("digitalSourceType")
                if dst:
                    source_types.append(str(dst).rsplit("/", 1)[-1])

    sig_info = active.get("signature_info") or {}
    declares_ai = any(s in AI_C2PA_SOURCE_TYPES for s in source_types)

    return {
        "status": status,
        "has_manifest": True,
        "claim_generator": active.get("claim_generator") or None,
        "issuer": sig_info.get("issuer") or None,
        "signed_at": sig_info.get("time") or None,
        "actions": sorted(set(actions_list)),
        "digital_source_types": sorted(set(source_types)),
        "declares_ai_generated": declares_ai,
        "validation_codes": error_codes,
    }


def _ratio_to_float(val) -> float:
    """Convert an exifread Ratio or numeric value to float."""
    if hasattr(val, "num") and hasattr(val, "den"):
        return float(val.num) / float(val.den) if val.den else 0.0
    return float(val)


def _dms_to_decimal(dms, ref: str) -> Optional[float]:
    try:
        deg = _ratio_to_float(dms[0])
        minutes = _ratio_to_float(dms[1])
        seconds = _ratio_to_float(dms[2])
        dec = deg + (minutes / 60.0) + (seconds / 3600.0)
        if str(ref).strip().upper() in ("S", "W"):
            dec = -dec
        return round(dec, 6)
    except Exception:
        return None


def extract_exif(img: Image.Image, raw_bytes: Optional[bytes] = None) -> dict:
    """Automatically extract camera EXIF & embedded GPS using exifread (with Pillow fallback)."""
    exif_data = {}

    # 1. Primary: exifread (supports JPEG, PNG, WebP, TIFF, HEIC, RAW)
    if HAS_EXIFREAD and raw_bytes:
        try:
            tags = exifread.process_file(io.BytesIO(raw_bytes), details=False)
            tag_map = {
                "Image Make": "Make",
                "Image Model": "Model",
                "Image Software": "Software",
                "Image DateTime": "DateTime",
                "EXIF DateTimeOriginal": "DateTimeOriginal",
                "EXIF ISOSpeedRatings": "ISOSpeedRatings",
                "EXIF PhotographicSensitivity": "PhotographicSensitivity",
                "EXIF ExposureTime": "ExposureTime",
                "EXIF FNumber": "FNumber",
            }
            for src_key, dst_key in tag_map.items():
                if src_key in tags:
                    exif_data[dst_key] = str(tags[src_key]).strip()

            lat_tag = tags.get("GPS GPSLatitude")
            lat_ref_tag = tags.get("GPS GPSLatitudeRef")
            lon_tag = tags.get("GPS GPSLongitude")
            lon_ref_tag = tags.get("GPS GPSLongitudeRef")

            if lat_tag and lat_ref_tag and lon_tag and lon_ref_tag:
                lat = _dms_to_decimal(lat_tag.values, lat_ref_tag.values)
                lon = _dms_to_decimal(lon_tag.values, lon_ref_tag.values)
                if lat is not None and lon is not None:
                    exif_data["GPS Latitude"] = f"{lat:.4f}"
                    exif_data["GPS Longitude"] = f"{lon:.4f}"
                    exif_data["GPSCoordinates"] = f"{lat:.4f}, {lon:.4f}"
                    exif_data["MapsLink"] = f"https://maps.google.com/?q={lat:.4f},{lon:.4f}"

            alt_tag = tags.get("GPS GPSAltitude")
            alt_ref_tag = tags.get("GPS GPSAltitudeRef")
            if alt_tag and alt_tag.values:
                alt = _ratio_to_float(alt_tag.values[0])
                if alt_ref_tag and alt_ref_tag.values and alt_ref_tag.values[0] == 1:
                    alt *= -1
                exif_data["GPS Altitude"] = f"{alt:.1f} m"
        except Exception:
            pass

    # 2. Fallback: Pillow (fills any missing tags or GPS)
    try:
        info = img._getexif()
        if info:
            for tag, value in info.items():
                decoded = TAGS.get(tag, tag)
                if decoded in [
                    'Make', 'Model', 'Software', 'DateTime', 'DateTimeOriginal',
                    'ISOSpeedRatings', 'PhotographicSensitivity', 'ExposureTime', 'FNumber'
                ] and decoded not in exif_data:
                    if isinstance(value, bytes):
                        value = value.decode('utf-8', errors='ignore').strip('\x00')
                    exif_data[decoded] = str(value).strip()

                elif decoded == 'GPSInfo' and isinstance(value, dict) and "GPSCoordinates" not in exif_data:
                    gps = {GPSTAGS.get(k, k): v for k, v in value.items()}
                    lat = _dms_to_decimal(gps.get("GPSLatitude"), gps.get("GPSLatitudeRef", "N"))
                    lon = _dms_to_decimal(gps.get("GPSLongitude"), gps.get("GPSLongitudeRef", "E"))
                    if lat is not None and lon is not None:
                        exif_data["GPS Latitude"] = f"{lat:.4f}"
                        exif_data["GPS Longitude"] = f"{lon:.4f}"
                        exif_data["GPSCoordinates"] = f"{lat:.4f}, {lon:.4f}"
                        exif_data["MapsLink"] = f"https://maps.google.com/?q={lat:.4f},{lon:.4f}"
    except Exception:
        pass

    return exif_data


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Prevent urllib from auto-following redirects before SSRF validation."""
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _is_public_ip(ip_str: str) -> bool:
    ip_obj = ipaddress.ip_address(ip_str)
    # Unwrap IPv4-mapped IPv6 addresses like ::ffff:127.0.0.1
    if isinstance(ip_obj, ipaddress.IPv6Address) and ip_obj.ipv4_mapped is not None:
        ip_obj = ip_obj.ipv4_mapped
    return (
        ip_obj.is_global
        and not ip_obj.is_private
        and not ip_obj.is_loopback
        and not ip_obj.is_link_local
        and not ip_obj.is_multicast
        and not ip_obj.is_reserved
        and not ip_obj.is_unspecified
    )


def _validate_public_url(url: str) -> str:
    """Validate URL syntax, port, and every resolved DNS IP against private/internal ranges."""
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise ValueError("Only http:// and https:// URLs are allowed")
    if parsed.username or parsed.password:
        raise ValueError("URLs with embedded credentials are not allowed")
    if not parsed.hostname:
        raise ValueError("URL must include a valid hostname")

    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    if port not in ALLOWED_FETCH_PORTS:
        raise ValueError(f"Port {port} is not allowed (only 80 and 443 are permitted)")

    try:
        addr_info = socket.getaddrinfo(parsed.hostname, port, type=socket.SOCK_STREAM)
    except socket.gaierror as e:
        raise ValueError(f"Could not resolve hostname: {e}")

    if not addr_info:
        raise ValueError("Hostname resolved to no addresses")

    for _, _, _, _, sockaddr in addr_info:
        ip_str = sockaddr[0]
        if not _is_public_ip(ip_str):
            raise ValueError(f"Blocked non-public destination IP: {ip_str}")

    return url


def get_ai_status() -> dict:
    """Report the current AI detector configuration (safe for v1, v2, and lazy mode)."""
    if ai_detector is None:
        state = "lazy" if (LAZY_LOAD_MODELS and not _ai_load_attempted) else "unavailable"
        return {
            "version": AI_DETECTOR_VERSION,
            "device": "cpu",
            "spatial_branch": state,
            "face_ai_branch": state,
            "face_detector": state,
            "frequency_branch": state,
        }

    spatial_available = bool(
        getattr(ai_detector, "models", None)
        or getattr(ai_detector, "vit_model", None)
    )
    face_ai_available = getattr(ai_detector, "face_model", None) is not None

    if getattr(ai_detector, "scrfd", None) is not None:
        face_detector = "SCRFD-2.5GF"
    elif getattr(ai_detector, "face_cascade", None) is not None:
        face_detector = "Haar Cascade (fallback)"
    else:
        face_detector = "unavailable"

    return {
        "version": AI_DETECTOR_VERSION,
        "device": getattr(ai_detector, "device", "cpu"),
        "spatial_branch": "active" if spatial_available else "unavailable",
        "face_ai_branch": "active" if face_ai_available else "unavailable",
        "face_detector": face_detector,
        "frequency_branch": "active",
    }


def validate_base64_size(b64: str) -> Optional[str]:
    if not isinstance(b64, str) or not b64.strip():
        return "Field 'image' must be a non-empty base64 string"
    payload = b64.split(",", 1)[1] if "," in b64 else b64
    size_mb = (len(payload) * 3 / 4) / (1024 * 1024)
    if size_mb > MAX_FILE_SIZE_MB:
        return f"File too large: {size_mb:.1f} MB (max {MAX_FILE_SIZE_MB} MB)"
    return None


def validate_request(data: dict) -> Optional[str]:
    if "image" not in data:
        return "Missing required field: 'image'"
    size_err = validate_base64_size(data["image"])
    if size_err:
        return size_err
    valid_methods = {"ela", "sift", "cnn"}
    if "methods" in data:
        invalid = set(data["methods"]) - valid_methods
        if invalid:
            return f"Invalid methods: {invalid}. Valid: {valid_methods}"
    return None


# ------------------------------------------------------------------
# Rate limiting
# ------------------------------------------------------------------
def rate_limited(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        client_ip = request.remote_addr or "unknown"
        now = time.time()
        window_start = now - 60
        rate_limit_store[client_ip] = [
            t for t in rate_limit_store.get(client_ip, []) if t > window_start
        ]
        if len(rate_limit_store[client_ip]) >= RATE_LIMIT:
            return jsonify({
                "error": "Rate limit exceeded",
                "message": f"Maximum {RATE_LIMIT} requests per minute",
                "retry_after_seconds": 60,
            }), 429
        rate_limit_store[client_ip].append(now)
        return f(*args, **kwargs)
    return decorated


# ------------------------------------------------------------------
# Core detection (Traditional Forgery)
# ------------------------------------------------------------------
def run_detection(image_path: str, methods: list) -> dict:
    ela_score = None
    sift_inliers = None
    cnn_prob = None
    component_details = {}

    if "ela" in methods:
        try:
            r = ela_detector.analyze(image_path)
            ela_score = r["score"]
            component_details["ela"] = {"raw_score": ela_score, "is_forged": r["is_forged"]}
        except Exception as e:
            component_details["ela"] = {"error": str(e)}

    if "sift" in methods:
        try:
            r = sift_detector.detect(image_path)
            sift_inliers = r["num_inliers"]
            component_details["sift"] = {
                "num_keypoints": r["num_keypoints"],
                "num_good_matches": r["num_good_matches"],
                "num_inliers": sift_inliers,
                "is_forged": r["is_forged"],
            }
        except Exception as e:
            component_details["sift"] = {"error": str(e)}

    if "cnn" in methods:
        active_cnn = get_cnn_model()
        if active_cnn is not None:
            try:
                r = active_cnn.predict_single(image_path)
                cnn_prob = r["forgery_probability"]
                component_details["cnn"] = {"probability": cnn_prob, "is_forged": r["is_forged"]}
            except Exception as e:
                component_details["cnn"] = {"error": str(e)}

    ensemble_result = ensemble.predict(
        ela_score=ela_score,
        sift_inliers=sift_inliers,
        cnn_prob=cnn_prob,
    )
    return {"ensemble": ensemble_result, "components": component_details}


# ------------------------------------------------------------------
# Routes — FRONTEND
# ------------------------------------------------------------------
@app.route("/", methods=["GET"])
def serve_frontend():
    index_path = os.path.join(FRONTEND_DIR, "index.html")
    if not os.path.exists(index_path):
        return jsonify({
            "error": "Frontend not found",
            "expected_path": index_path,
            "hint": "Check Frontend/index.html",
        }), 404
    return send_from_directory(FRONTEND_DIR, "index.html")


@app.route("/<path:path>", methods=["GET"])
def serve_static(path):
    full = os.path.join(FRONTEND_DIR, path)
    if os.path.isfile(full):
        return send_from_directory(FRONTEND_DIR, path)
    return send_from_directory(FRONTEND_DIR, "index.html")


# ------------------------------------------------------------------
# Routes — API
# ------------------------------------------------------------------
@app.route("/health", methods=["GET"])
def health():
    cnn_status = (
        "active"
        if cnn_model is not None
        else ("lazy" if (LAZY_LOAD_MODELS and not _cnn_load_attempted) else "not loaded")
    )
    return jsonify({
        "status": "healthy",
        "timestamp": utc_now_iso(),
        "version": "1.1.0",
        "detectors": {
            "ela": "active",
            "sift": "active",
            "cnn": cnn_status,
            "c2pa": "active" if HAS_C2PA else "not installed",
            "exifread": "active" if HAS_EXIFREAD else "pillow-fallback",
            "sqlite": "active",
            "phash": "active" if HAS_IMAGEHASH else "not installed",
            "ai_detector": get_ai_status(),
        },
        "total_requests": request_count,
    })


@app.route("/detect", methods=["POST"])
@rate_limited
def detect():
    global request_count
    request_count += 1
    request_id = str(uuid.uuid4())[:8]
    start_time = time.time()

    data = request.get_json(silent=True)
    if not data:
        return jsonify({"error": "Invalid JSON", "request_id": request_id}), 400

    error = validate_request(data)
    if error:
        return jsonify({"error": error, "request_id": request_id}), 400

    methods = list(data.get("methods", ["ela", "sift", "cnn"]))

    temp_path = None
    exif_info = {}
    c2pa_info = {}
    sha256_hash = None
    phash_val = None
    previous_match = None
    try:
        img_bytes = decode_base64_bytes(data["image"])
        img = Image.open(io.BytesIO(img_bytes))
        mime_type = Image.MIME.get(img.format) if img.format else None
        c2pa_info = verify_c2pa(img_bytes, mime_type=mime_type)
        exif_info = extract_exif(img, raw_bytes=img_bytes)
        img = ImageOps.exif_transpose(img).convert("RGB")
        sha256_hash = compute_sha256(img_bytes)
        phash_val = compute_phash(img)
        previous_match = scan_db.find_similar(sha256_hash, phash_val, endpoint="/detect")
        temp_path = save_temp_image(img)
    except Exception as e:
        return jsonify({"error": f"Cannot decode image: {e}", "request_id": request_id}), 400

    try:
        # Lazy-load CNN only after image validation/decoding succeeds
        if "cnn" in methods and get_cnn_model() is None:
            methods.remove("cnn")
            logger.info("CNN model not available, using ELA+SIFT only")

        detection = run_detection(temp_path, methods)
        ensemble_result = detection["ensemble"]

        # 1. Generate ELA Heatmap
        heatmap_b64 = None
        try:
            if "ela" in methods:
                ela_full = ela_detector.analyze(temp_path)
                heatmap_img = Image.fromarray(ela_full["heatmap"])
                heatmap_b64 = encode_image_to_base64(heatmap_img)
        except Exception:
            pass

        # 2. Generate SIFT Visualizer Map
        sift_map_b64 = None
        try:
            if "sift" in methods:
                sift_full = sift_detector.detect(temp_path)
                if sift_full.get("match_image") is not None:
                    match_img = sift_full["match_image"]
                    match_img_rgb = cv2.cvtColor(match_img, cv2.COLOR_BGR2RGB)
                    pil_img = Image.fromarray(match_img_rgb)
                    sift_map_b64 = encode_image_to_base64(pil_img)
        except Exception as e:
            logger.error(f"SIFT map generation failed: {e}")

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
            "sift_map_base64": sift_map_b64 if sift_map_b64 else None,
            "methods_used": methods,
            "processing_time_ms": float(round(elapsed_ms, 2)),
            "timestamp": utc_now_iso(),
            "exif": exif_info,
            "c2pa": c2pa_info,
            "hashes": {
                "sha256": sha256_hash,
                "phash": phash_val,
            },
            "previous_match": previous_match,
        }

        scan_db.save_scan(
            request_id=request_id,
            endpoint="/detect",
            sha256=sha256_hash,
            phash=phash_val,
            verdict=response["verdict"],
            confidence=response["confidence"],
            c2pa_status=c2pa_info.get("status"),
            exif_info=exif_info,
            response_payload=response,
        )
        logger.info(
            f"[{request_id}] verdict={response['verdict']} "
            f"confidence={response['confidence']:.3f} "
            f"c2pa={c2pa_info.get('status', 'n/a')} "
            f"match={previous_match['match_type'] if previous_match else 'none'} "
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


@app.route("/detect-ai", methods=["POST"])
@rate_limited
def detect_ai():
    """Dual-Branch AI Generation Detection (SCRFD + Ateeqq + Rel. Frequency + EXIF Prior + C2PA)."""
    global request_count
    request_count += 1
    request_id = str(uuid.uuid4())[:8]
    start_time = time.time()

    data = request.get_json(silent=True)
    if not data or "image" not in data:
        logger.warning(f"[{request_id}] /detect-ai 400: Missing image")
        return jsonify({"error": "Missing image", "request_id": request_id}), 400

    size_err = validate_base64_size(data["image"])
    if size_err:
        logger.warning(f"[{request_id}] /detect-ai 400: {size_err}")
        return jsonify({"error": size_err, "request_id": request_id}), 400

    temp_path = None
    exif_info = {}
    c2pa_info = {}
    sha256_hash = None
    phash_val = None
    previous_match = None
    try:
        img_bytes = decode_base64_bytes(data["image"])
        img = Image.open(io.BytesIO(img_bytes))
        mime_type = Image.MIME.get(img.format) if img.format else None
        # Verify C2PA & extract EXIF BEFORE saving lossless PNG (PNG strips JPEG headers/JUMBF)
        c2pa_info = verify_c2pa(img_bytes, mime_type=mime_type)
        exif_info = extract_exif(img, raw_bytes=img_bytes)
        # Preserve smartphone orientation BEFORE saving to lossless PNG
        img = ImageOps.exif_transpose(img).convert("RGB")
        sha256_hash = compute_sha256(img_bytes)
        phash_val = compute_phash(img)
        previous_match = scan_db.find_similar(sha256_hash, phash_val, endpoint="/detect-ai")
        temp_path = save_temp_image(img)
    except Exception as e:
        logger.warning(f"[{request_id}] /detect-ai 400: Cannot decode image: {e}")
        return jsonify({"error": f"Cannot decode image: {e}", "request_id": request_id}), 400

    try:
        active_ai = get_ai_detector()
        if active_ai is None:
            return jsonify({
                "error": "AI detector is unavailable",
                "request_id": request_id,
            }), 503

        try:
            ai_result = active_ai.detect(temp_path, exif_data=exif_info)
        except TypeError:
            ai_result = active_ai.detect(temp_path)

        if not isinstance(ai_result, dict) or "error" in ai_result:
            err_msg = ai_result.get("error", "AI detection failed") if isinstance(ai_result, dict) else "AI detection failed"
            logger.warning(f"[{request_id}] /detect-ai 400: {err_msg}")
            return jsonify({"error": err_msg, "request_id": request_id}), 400

        # 1. Convert FFT map to base64
        fft_map_b64 = None
        if ai_result.get("fft_map") is not None:
            fft_img = Image.fromarray(ai_result["fft_map"])
            fft_map_b64 = encode_image_to_base64(fft_img)
            del ai_result["fft_map"]

        # 2. Convert Annotated Map (Red / Yellow-Amber / Blue Boxes) to base64
        ai_map_b64 = None
        if ai_result.get("annotated_map") is not None:
            ann_img = Image.fromarray(ai_result["annotated_map"])
            ai_map_b64 = encode_image_to_base64(ann_img)
            del ai_result["annotated_map"]

        # 3. Convert Noise Residual Map to base64
        noise_map_b64 = None
        if ai_result.get("noise_map") is not None:
            noise_img = Image.fromarray(ai_result["noise_map"])
            noise_map_b64 = encode_image_to_base64(noise_img)
            del ai_result["noise_map"]

        elapsed_ms = (time.time() - start_time) * 1000

        response = {
            "request_id": request_id,
            "ai_detection": ai_result,
            "fft_map_base64": fft_map_b64,
            "ai_map_base64": ai_map_b64,
            "noise_map_base64": noise_map_b64,
            "ai_detector_version": AI_DETECTOR_VERSION,
            "processing_time_ms": float(round(elapsed_ms, 2)),
            "timestamp": utc_now_iso(),
            "exif": exif_info,
            "c2pa": c2pa_info,
            "hashes": {
                "sha256": sha256_hash,
                "phash": phash_val,
            },
            "previous_match": previous_match,
        }

        scan_db.save_scan(
            request_id=request_id,
            endpoint="/detect-ai",
            sha256=sha256_hash,
            phash=phash_val,
            verdict=str(ai_result.get("verdict", "AI" if ai_result.get("is_ai") else "REAL")),
            confidence=float(ai_result.get("ai_confidence", 0.0)),
            c2pa_status=c2pa_info.get("status"),
            exif_info=exif_info,
            response_payload=response,
        )

        logger.info(
            f"[{request_id}] AI Detection ({AI_DETECTOR_VERSION}): "
            f"is_ai={ai_result.get('is_ai')} "
            f"conf={ai_result.get('ai_confidence', 0):.2f} "
            f"c2pa={c2pa_info.get('status', 'n/a')} "
            f"match={previous_match['match_type'] if previous_match else 'none'} "
            f"mode={ai_result.get('fusion_note', 'n/a')} "
            f"time={elapsed_ms:.1f}ms"
        )
        return jsonify(response)

    except Exception as e:
        logger.error(f"[{request_id}] AI Detection failed: {e}")
        return jsonify({"error": str(e), "request_id": request_id}), 500
    finally:
        if temp_path:
            cleanup_temp(temp_path)


@app.route("/fetch-image", methods=["POST"])
@rate_limited
def fetch_image():
    """SSRF-safe server-side image URL proxy."""
    data = request.get_json(silent=True) or {}
    current_url = str(data.get("url", "")).strip()
    if not current_url:
        return jsonify({"error": "Missing required field: 'url'"}), 400

    opener = urllib.request.build_opener(_NoRedirectHandler)
    max_bytes = MAX_FILE_SIZE_MB * 1024 * 1024

    try:
        resp = None
        for _ in range(MAX_FETCH_REDIRECTS + 1):
            _validate_public_url(current_url)
            req = urllib.request.Request(current_url, headers={"User-Agent": "ForensIQ/1.0"})
            try:
                resp = opener.open(req, timeout=10)
                break
            except urllib.error.HTTPError as e:
                status_code = e.code
                location = e.headers.get("Location") if e.headers else None
                e.close()
                if status_code in (301, 302, 303, 307, 308):
                    if not location:
                        return jsonify({"error": "Redirect missing Location header"}), 400
                    current_url = urllib.parse.urljoin(current_url, location)
                    continue
                raise
        else:
            return jsonify({"error": f"Too many redirects (max {MAX_FETCH_REDIRECTS})"}), 400

        with resp:
            content_type = resp.headers.get("Content-Type", "").split(";")[0].strip().lower()
            if not content_type.startswith("image/"):
                return jsonify({"error": f"URL did not return an image ({content_type or 'unknown'})"}), 400

            chunks = []
            total = 0
            while True:
                chunk = resp.read(65536)
                if not chunk:
                    break
                total += len(chunk)
                if total > max_bytes:
                    return jsonify({"error": f"Remote image exceeds {MAX_FILE_SIZE_MB} MB limit"}), 400
                chunks.append(chunk)

        raw = b"".join(chunks)
        b64 = base64.b64encode(raw).decode("utf-8")
        return jsonify({"data_url": f"data:{content_type};base64,{b64}", "size": len(raw)})

    except ValueError as e:
        logger.warning(f"/fetch-image SSRF/validation blocked ({current_url}): {e}")
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        logger.warning(f"/fetch-image failed for {current_url}: {e}")
        return jsonify({"error": f"Could not fetch image: {e}"}), 400


@app.route("/results/<request_id>", methods=["GET"])
def get_result(request_id: str):
    result = scan_db.get_scan(request_id)
    if not result:
        return jsonify({"error": f"Result not found: {request_id}"}), 404
    return jsonify(result)


@app.route("/stats", methods=["GET"])
def stats():
    db_stats = scan_db.get_stats()
    return jsonify({
        "total_requests": request_count,
        "stored_results": db_stats["total_scans"],
        "database": db_stats,
        "detectors_available": {
            "ela": True,
            "sift": True,
            "cnn": cnn_model is not None,
            "c2pa": HAS_C2PA,
            "exifread": HAS_EXIFREAD,
            "sqlite": True,
            "phash": HAS_IMAGEHASH,
            "ai_detector": get_ai_status(),
        },
    })


@app.errorhandler(404)
def not_found(e):
    return jsonify({"error": "Endpoint not found"}), 404


@app.errorhandler(500)
def server_error(e):
    return jsonify({"error": "Internal server error"}), 500


@app.route("/ela-heatmap", methods=["POST"])
def ela_heatmap():
    data = request.get_json(silent=True)
    if not data or "image" not in data:
        return jsonify({"error": "Missing 'image' field"}), 400

    size_err = validate_base64_size(data["image"])
    if size_err:
        return jsonify({"error": size_err}), 400

    temp_path = None
    try:
        quality = int(data.get("quality", 90))
        amplify = int(data.get("amplify", 20))
        quality = max(50, min(99, quality))
        amplify = max(5, min(50, amplify))

        img = decode_base64_image(data["image"])
        img = ImageOps.exif_transpose(img).convert("RGB")
        temp_path = save_temp_image(img)

        custom_ela = ELADetector(quality=quality, amplify=amplify, threshold=0.15)
        result = custom_ela.analyze(temp_path)
        heatmap_img = Image.fromarray(result["heatmap"])
        heatmap_b64 = encode_image_to_base64(heatmap_img)

        return jsonify({
            "heatmap_base64": heatmap_b64,
            "score": float(result["score"]),
            "quality": quality,
            "amplify": amplify,
        })

    except Exception as e:
        logger.error(f"ELA heatmap failed: {e}")
        return jsonify({"error": str(e)}), 500
    finally:
        if temp_path:
            cleanup_temp(temp_path)


# ------------------------------------------------------------------
# Run
# ------------------------------------------------------------------
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    debug = os.environ.get("DEBUG", "false").lower() == "true"
    logger.info(f"Starting Image Forgery Detection API on port {port}")
    ai_status = get_ai_status()
    cnn_label = (
        "✓ loaded"
        if cnn_model
        else ("◷ lazy (loads on first /detect)" if (LAZY_LOAD_MODELS and not _cnn_load_attempted) else "✗ NOT LOADED")
    )
    print(f"\n{'='*60}")
    print("  ForensIQ API")
    print(f"  Frontend dir: {FRONTEND_DIR}")
    print(f"  Frontend:     http://localhost:{port}")
    print(f"  Forgery API:  http://localhost:{port}/detect")
    print(f"  AI API:       http://localhost:{port}/detect-ai")
    print(f"  Fetch Proxy:  http://localhost:{port}/fetch-image (SSRF-protected)")
    print(f"  Health:       http://localhost:{port}/health")
    print(f"  Database:     ✓ SQLite ({scan_db.db_path})")
    print(f"  pHash:        {'✓ active' if HAS_IMAGEHASH else '✗ not installed (pip install imagehash)'}")
    print(f"  CNN:          {cnn_label}")
    print(f"  C2PA SDK:     {'✓ active' if HAS_C2PA else '✗ not installed (pip install c2pa-python)'}")
    print(f"  ExifRead:     {'✓ active' if HAS_EXIFREAD else '✗ pillow-fallback (pip install exifread)'}")
    print(f"  AI Detector:  {ai_status['version']} ({ai_status['device']})")
    print(f"    ├─ Spatial branch:   {ai_status['spatial_branch']}")
    print(f"    ├─ Face AI branch:   {ai_status['face_ai_branch']}")
    print(f"    ├─ Face detector:    {ai_status['face_detector']}")
    print(f"    └─ Frequency branch: {ai_status['frequency_branch']}")
    print(f"{'='*60}\n")
    app.run(host="0.0.0.0", port=port, debug=debug)