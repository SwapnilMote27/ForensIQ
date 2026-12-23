"""
src/ai_detector.py - Fallback Frequency-Only AI Image Detector (v1)
====================================================================
Used by api/app.py only if src.ai_detector_v2 cannot be imported.
Provides the same AIImageDetector interface and map keys expected by /detect-ai.
"""

from typing import Dict, Optional

import cv2
import numpy as np
from PIL import Image, ImageOps


class AIImageDetector:
    MAX_IMAGE_DIM = 2048
    GLOBAL_AI_THRESHOLD = 0.45
    UNCERTAIN_GLOBAL_THRESHOLD = 0.30

    def __init__(self):
        self.device = "cpu"
        self.models = []
        self.face_model = None
        self.scrfd = None
        self.face_cascade = None

    @staticmethod
    def _region_noise_var(img_bgr: np.ndarray) -> float:
        if img_bgr.size == 0:
            return 0.0
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        return float(np.var(cv2.absdiff(gray, cv2.medianBlur(gray, 3))))

    def detect(self, image_path: str, exif_data: Optional[Dict] = None) -> Dict:
        _ = exif_data
        try:
            with Image.open(image_path) as pil_raw:
                pil_fixed = ImageOps.exif_transpose(pil_raw).convert("RGB")
        except Exception:
            return {"error": "Image not found or unreadable"}

        img_bgr = cv2.cvtColor(np.array(pil_fixed), cv2.COLOR_RGB2BGR)
        h0, w0 = img_bgr.shape[:2]
        if max(h0, w0) > self.MAX_IMAGE_DIM:
            scale = self.MAX_IMAGE_DIM / float(max(h0, w0))
            img_bgr = cv2.resize(
                img_bgr,
                (max(1, int(w0 * scale)), max(1, int(h0 * scale))),
                interpolation=cv2.INTER_AREA,
            )

        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        noise = cv2.absdiff(gray, cv2.medianBlur(gray, 3))
        global_var = float(np.var(noise))

        noise_vis = cv2.normalize(noise, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
        noise_map = cv2.cvtColor(noise_vis, cv2.COLOR_GRAY2RGB)

        annotated = img_bgr.copy()
        grid = 10
        ph, pw = max(1, h // grid), max(1, w // grid)
        patch_stats = []
        for i in range(grid):
            for j in range(grid):
                patch = gray[i * ph:(i + 1) * ph, j * pw:(j + 1) * pw]
                if patch.size == 0:
                    continue
                p_noise = cv2.absdiff(patch, cv2.medianBlur(patch, 3))
                p_var = float(np.var(p_noise))
                sx = cv2.Sobel(patch, cv2.CV_64F, 1, 0, ksize=3)
                sy = cv2.Sobel(patch, cv2.CV_64F, 0, 1, ksize=3)
                edge = float(np.mean(np.sqrt(sx ** 2 + sy ** 2)))
                patch_stats.append((i, j, p_var, edge))

        median_var = float(np.median([s[2] for s in patch_stats])) if patch_stats else 0.0
        median_edge = float(np.median([s[3] for s in patch_stats])) if patch_stats else 0.0
        rel_var_thresh = max(0.5, 0.35 * median_var)
        rel_edge_thresh = max(15.0, 0.75 * median_edge)

        ai_patches = 0
        for i, j, p_var, edge in patch_stats:
            if edge > rel_edge_thresh and p_var < rel_var_thresh:
                ai_patches += 1
                cv2.rectangle(
                    annotated,
                    (j * pw, i * ph),
                    (j * pw + pw, i * ph + ph),
                    (0, 165, 255),
                    2,
                )

        fshift = np.fft.fftshift(np.fft.fft2(noise.astype(np.float32)))
        mag_lin = np.abs(fshift)
        mag_norm = cv2.normalize(20.0 * np.log(mag_lin + 1.0), None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
        fft_map = cv2.cvtColor(cv2.applyColorMap(mag_norm, cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)

        freq_score = float(np.clip(ai_patches / 12.0, 0.0, 1.0))
        is_ai = bool(freq_score >= self.GLOBAL_AI_THRESHOLD)
        verdict = "AI" if is_ai else ("UNCERTAIN" if freq_score >= self.UNCERTAIN_GLOBAL_THRESHOLD else "REAL")

        return {
            "is_ai": is_ai,
            "verdict": verdict,
            "ai_threshold": float(self.GLOBAL_AI_THRESHOLD),
            "uncertain_threshold": float(self.UNCERTAIN_GLOBAL_THRESHOLD),
            "ai_confidence": freq_score,
            "spatial_score": None,
            "face_spatial_score": None,
            "slide_spatial_score": None,
            "spatial_avg": 0.0,
            "spatial_max": 0.0,
            "face_scores": [],
            "face_counts": {"ai": 0, "uncertain": 0, "real": 0},
            "face_override_triggered": False,
            "low_noise_face_guard": False,
            "frequency_score": freq_score,
            "noise_variance": global_var,
            "frequency_ratio": float(ai_patches / 100.0),
            "explanation": f"Verdict: {verdict} ({freq_score:.1%}) | Rel. Frequency: {freq_score:.2%} ({ai_patches} patches)",
            "fusion_note": "frequency-only (v1 fallback)",
            "tile_info": None,
            "annotated_map": cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
            "noise_map": noise_map,
            "fft_map": fft_map,
        }