"""
src/database.py - SQLite + SHA-256 + Perceptual Hash (pHash) Persistence for ForensIQ
"""

import hashlib
import json
import os
import sqlite3
from datetime import datetime, timezone
from typing import Dict, List, Optional

from PIL import Image

try:
    import imagehash
    HAS_IMAGEHASH = True
except ImportError:
    imagehash = None
    HAS_IMAGEHASH = False

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_DB_PATH = os.environ.get("FORENSIQ_DB_PATH", os.path.join(BASE_DIR, "forensiq.db"))

# Heavy image blobs excluded from DB storage to keep forensiq.db lightweight
_STRIP_KEYS = {
    "heatmap_base64",
    "sift_map_base64",
    "fft_map_base64",
    "ai_map_base64",
    "noise_map_base64",
}


def compute_sha256(img_bytes: bytes) -> str:
    return hashlib.sha256(img_bytes).hexdigest()


def compute_phash(img: Image.Image) -> Optional[str]:
    if not HAS_IMAGEHASH:
        return None
    return str(imagehash.phash(img))


def _hamming_distance(hex_a: str, hex_b: str) -> Optional[int]:
    if not HAS_IMAGEHASH or not hex_a or not hex_b:
        return None
    try:
        return int(imagehash.hex_to_hash(hex_a) - imagehash.hex_to_hash(hex_b))
    except Exception:
        return None


class ScanDatabase:
    def __init__(self, db_path: str = DEFAULT_DB_PATH):
        self.db_path = db_path
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self):
        with self._connect() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS scans (
                    request_id  TEXT PRIMARY KEY,
                    endpoint    TEXT NOT NULL,
                    sha256      TEXT NOT NULL,
                    phash       TEXT,
                    verdict     TEXT,
                    confidence  REAL,
                    c2pa_status TEXT,
                    exif_json   TEXT,
                    result_json TEXT NOT NULL,
                    created_at  TEXT NOT NULL
                )
            """)
            conn.execute("CREATE INDEX IF NOT EXISTS idx_scans_sha256 ON scans(sha256)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_scans_phash ON scans(phash)")
            conn.commit()

    def save_scan(
        self,
        request_id: str,
        endpoint: str,
        sha256: str,
        phash: Optional[str],
        verdict: str,
        confidence: float,
        c2pa_status: Optional[str],
        exif_info: dict,
        response_payload: dict,
    ):
        light_payload = {k: v for k, v in response_payload.items() if k not in _STRIP_KEYS}
        created_at = response_payload.get("timestamp") or datetime.now(timezone.utc).isoformat()

        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO scans (
                    request_id, endpoint, sha256, phash, verdict,
                    confidence, c2pa_status, exif_json, result_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    request_id,
                    endpoint,
                    sha256,
                    phash,
                    verdict,
                    float(confidence),
                    c2pa_status,
                    json.dumps(exif_info or {}),
                    json.dumps(light_payload),
                    created_at,
                ),
            )
            conn.commit()

    def get_scan(self, request_id: str) -> Optional[dict]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT result_json FROM scans WHERE request_id = ?",
                (request_id,),
            ).fetchone()
        if not row:
            return None
        return json.loads(row["result_json"])

    def find_similar(
        self,
        sha256: str,
        phash: Optional[str],
        endpoint: Optional[str] = None,
        max_distance: int = 8,
    ) -> Optional[dict]:
        """Return the most recent exact (SHA-256) or near-duplicate (pHash) prior scan."""
        with self._connect() as conn:
            if endpoint:
                exact = conn.execute(
                    """
                    SELECT request_id, endpoint, verdict, confidence, created_at, phash
                    FROM scans
                    WHERE sha256 = ? AND endpoint = ?
                    ORDER BY created_at DESC LIMIT 1
                    """,
                    (sha256, endpoint),
                ).fetchone()
            else:
                exact = conn.execute(
                    """
                    SELECT request_id, endpoint, verdict, confidence, created_at, phash
                    FROM scans
                    WHERE sha256 = ?
                    ORDER BY created_at DESC LIMIT 1
                    """,
                    (sha256,),
                ).fetchone()

            if exact:
                return {
                    "match_type": "exact_sha256",
                    "distance": 0,
                    "request_id": exact["request_id"],
                    "endpoint": exact["endpoint"],
                    "verdict": exact["verdict"],
                    "confidence": exact["confidence"],
                    "scanned_at": exact["created_at"],
                }

            if not phash or not HAS_IMAGEHASH:
                return None

            query = "SELECT request_id, endpoint, verdict, confidence, created_at, phash FROM scans WHERE phash IS NOT NULL"
            params: List = []
            if endpoint:
                query += " AND endpoint = ?"
                params.append(endpoint)
            query += " ORDER BY created_at DESC LIMIT 500"

            rows = conn.execute(query, params).fetchall()

        best_match = None
        best_dist = max_distance + 1
        for r in rows:
            dist = _hamming_distance(phash, r["phash"])
            if dist is not None and dist < best_dist:
                best_dist = dist
                best_match = {
                    "match_type": "near_duplicate_phash",
                    "distance": dist,
                    "request_id": r["request_id"],
                    "endpoint": r["endpoint"],
                    "verdict": r["verdict"],
                    "confidence": r["confidence"],
                    "scanned_at": r["created_at"],
                }
        return best_match

    def get_stats(self) -> Dict:
        with self._connect() as conn:
            total = conn.execute("SELECT COUNT(*) FROM scans").fetchone()[0]
            forgery_scans = conn.execute(
                "SELECT COUNT(*) FROM scans WHERE endpoint = '/detect'"
            ).fetchone()[0]
            ai_scans = conn.execute(
                "SELECT COUNT(*) FROM scans WHERE endpoint = '/detect-ai'"
            ).fetchone()[0]
            unique_hashes = conn.execute(
                "SELECT COUNT(DISTINCT sha256) FROM scans"
            ).fetchone()[0]
        return {
            "total_scans": total,
            "forgery_scans": forgery_scans,
            "ai_scans": ai_scans,
            "unique_images": unique_hashes,
        }