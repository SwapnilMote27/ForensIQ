"""
ai_detector_v2.py - Cleaned Standalone AI & Hybrid Detector (SCRFD + Ateeqq + Rel. Patch Freq)
===============================================================================================
Patched from 92-image ai_eval.csv benchmark:
1. Raw Ateeqq/ai-vs-human-image-detector (temp=8.0) — removed broken 0.70x legacy discount
2. Disabled 4x4 sliding-window override (caused 4/6 real FPs & ~70%+ of CPU latency)
3. Disabled SigLIP2 loading & solo overrides by default (caused 2/6 FPs & JPEG collapse)
4. SCRFD-2.5GF with aspect-ratio visor guard (<=1.85), 5-landmark alignment & 3-state face_status
5. Pure relative smooth-patch frequency score (min(1.0, ai_patches / 12.0)); dropped dead HF penalty
6. 0.80 Global + 0.20 Patch fusion + Ateeqq face+body override (>=0.70) + 3-tier overall verdict
7. Tiling pass for composites is scaffolded but DISABLED (ENABLE_TILING=False). 92-image audit
   showed Slide ViT max AUC = 0.4978 (coin flip); real-photo tile scores 0.65-0.75 exceed
   hybrid tile scores 0.28-0.73, so tile aggregation cannot separate the buckets. Needs a
   dedicated manipulation-localization model (TruFor / CAT-Net / ManTraNet / ELA), not Ateeqq.
8. Low-noise face guard — fixes phone NR false positives when EXIF is stripped.
9. NEW: Gated EXIF camera prior — applies x0.50 global ViT discount when clean camera hardware +
   exposure EXIF is present (no editor/AI software tags) AND all local signals agree (0 AI/suspect
   faces, global < 80%, freq < 25%). Works with 0+ faces; never stacks with low-noise face guard.
"""

import cv2
import numpy as np
from PIL import Image, ImageOps
from PIL.ExifTags import TAGS
from typing import Dict, List, Optional, Tuple

try:
    import torch
    from transformers import AutoImageProcessor, AutoModelForImageClassification
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

try:
    from insightface.app import FaceAnalysis
    HAS_INSIGHTFACE = True
except ImportError:
    HAS_INSIGHTFACE = False


class AIImageDetector:
    # Primary global / face / upper-body ViT
    # Keep temp=8.0 to match Ateeqq's logit scale until fitted via tune_threshold.py
    MODELS = [
        ("Ateeqq/ai-vs-human-image-detector", 1.0, 8.0),
    ]
    # Optional auxiliary 3-class face model (disabled by default after ai_eval.csv audit)
    FACE_MODEL_NAME = "prithivMLmods/AI-vs-Deepfake-vs-Real-Siglip2"
    FACE_MODEL_TEMP = 1.5

    # Feature toggles (flip to True only for controlled experiments in compute_accuracy.py)
    ENABLE_LEGACY_DISCOUNT      = False  # 0.70x discount hurt 61/92 sharp photos; keep False
    ENABLE_SLIDING_WINDOW       = False  # legacy 4x4 grid; superseded by ENABLE_TILING
    ENABLE_SIGLIP_ADVISORY      = False  # False skips loading SigLIP2 (~400 MB RAM + CPU saved)
    ENABLE_SIGLIP_OVERRIDE      = False  # never let solo SigLIP2 override verdict
    ENABLE_PERSON_OVERRIDE      = True   # Ateeqq face+body override (AUC 0.9333 on face subset)
    ENABLE_TILING               = False  # DISABLED: Slide ViT AUC 0.4978 (falsified, see docstring)
    ENABLE_EXIF_CAMERA_PRIOR    = True   # NEW: gated camera EXIF prior (works with 0+ faces)
    ENABLE_LOW_NOISE_FACE_GUARD = True   # fallback when EXIF is stripped

    MAX_IMAGE_DIM             = 2048   # preserve native detail; cap very large phone photos
    MAX_FACES                 = 5      # limit per-image inference calls on crowd photos
    MAX_FACE_ASPECT           = 1.85   # reject narrow non-face detections (e.g., helmet visors)
    PERSON_FACE_WEIGHT        = 0.35   # Ateeqq weight on aligned padded face crop
    PERSON_BODY_WEIGHT        = 0.65   # Ateeqq weight on expanded upper-body crop
    LOW_NOISE_RATIO_FLAG      = 0.55   # flag note when a face is <55% as noisy as group median

    MAX_ROLL_FOR_SIGLIP       = 35.0   # degrees from upright before marking hard pose
    MIN_EYE_RATIO_FRONTAL     = 0.22   # eye_dist / max(w, h); below this => side profile

    # Fusion weights & thresholds (starting points from ai_eval.csv; refine on larger val set)
    GLOBAL_FUSION_WEIGHT       = 0.80
    FREQ_FUSION_WEIGHT         = 0.20
    UNCERTAIN_GLOBAL_THRESHOLD = 0.30  # REAL < 0.30 | UNCERTAIN [0.30, 0.45) | AI >= 0.45
    GLOBAL_AI_THRESHOLD        = 0.45  # final is_ai verdict threshold
    UNCERTAIN_FACE_THRESHOLD   = 0.50  # borderline face score -> SUSPECT (gold/amber) box
    FACE_OVERRIDE_THRESHOLD    = 0.70  # Ateeqq face+body override threshold
    DEEPFAKE_OVERRIDE_THRESH   = 0.65  # used only if ENABLE_SIGLIP_OVERRIDE = True
    SLIDE_OVERRIDE_THRESHOLD   = 0.70  # used only if ENABLE_SLIDING_WINDOW = True

    # Guard 1: Gated EXIF camera prior (never stacks with Guard 2)
    EXIF_PRIOR_GLOBAL_CAP     = 0.80   # don't touch very confident AI detections
    EXIF_PRIOR_FREQ_CAP       = 0.25   # don't discount if frequency says AI-like patches
    EXIF_PRIOR_DISCOUNT       = 0.50   # discount multiplier on global ViT

    # Guard 2: Low-noise face guard (fallback when EXIF is stripped)
    LOW_NOISE_FACE_THRESHOLD  = 8.0    # variance threshold (real multi-face photos: 25-65)
    LOW_NOISE_GLOBAL_CAP      = 0.80   # don't touch very confident AI detections
    LOW_NOISE_GLOBAL_DISCOUNT = 0.70   # discount multiplier on global ViT
    LOW_NOISE_FREQ_CAP        = 0.25   # don't discount if frequency says AI-like patches

    # Tiling configuration (kept for future localization-model swap; ENABLE_TILING is False)
    TILE_SIZE                 = 384
    TILE_STRIDE               = 192
    TILE_MAX_TILES            = 12
    TILE_COVERAGE_BAR         = 0.60
    TILE_MIN_COVERAGE         = 0.15
    TILE_GATE_LOW             = 0.18
    TILE_BOOST_BASE           = 0.50
    REAL_TILE_CALIBRATION     = None

    # Retained as class attribute for compute_accuracy.py logging compatibility only
    LEGACY_NOISE_THRESHOLD    = 25.0

    def __init__(self):
        self.device = "cuda" if (HAS_TORCH and torch.cuda.is_available()) else "cpu"
        self.models: List[Dict] = []
        self.face_model: Optional[Dict] = None

        if HAS_TORCH:
            # 1. Load primary ViT (Ateeqq)
            for name, weight, temp in self.MODELS:
                try:
                    proc = AutoImageProcessor.from_pretrained(name)
                    model = AutoModelForImageClassification.from_pretrained(name).to(self.device)
                    model.eval()
                    id2label = model.config.id2label
                    ai_ids = self._find_ai_labels(id2label)
                    self.models.append({
                        "name": name, "processor": proc, "model": model,
                        "ai_ids": ai_ids, "weight": weight, "temp": temp,
                    })
                    print(f"[AI] Loaded {name} ({self.device}) | labels={id2label} | AI ids={ai_ids}")
                except Exception as e:
                    print(f"[AI] Skip {name}: {type(e).__name__}: {e}")

            if not self.models:
                print("[AI] No global ViT models loaded — spatial branch disabled")

            # 2. Load auxiliary SigLIP2 face model only if explicitly enabled
            if self.ENABLE_SIGLIP_ADVISORY or self.ENABLE_SIGLIP_OVERRIDE:
                try:
                    f_proc = AutoImageProcessor.from_pretrained(self.FACE_MODEL_NAME)
                    f_model = AutoModelForImageClassification.from_pretrained(self.FACE_MODEL_NAME).to(self.device)
                    f_model.eval()
                    f_id2label = {int(k): str(v) for k, v in f_model.config.id2label.items()}
                    self.face_model = {
                        "name": self.FACE_MODEL_NAME,
                        "processor": f_proc,
                        "model": f_model,
                        "id2label": f_id2label,
                    }
                    print(f"[AI] Loaded Face SigLIP2 ({self.device}) | labels={f_id2label}")
                except Exception as e:
                    print(f"[AI] Skip Face SigLIP2 ({self.FACE_MODEL_NAME}): {type(e).__name__}: {e}")
            else:
                print("[AI] SigLIP2 disabled (faster CPU, zero solo overrides)")
        else:
            print("[AI] PyTorch not installed — spatial & face AI branches disabled")

        # 3. Load SCRFD-2.5GF face detector (with Haar Cascade fallback)
        self.scrfd = None
        self.face_cascade = None

        if HAS_INSIGHTFACE:
            try:
                providers = (
                    ["CUDAExecutionProvider", "CPUExecutionProvider"]
                    if self.device == "cuda"
                    else ["CPUExecutionProvider"]
                )
                self.scrfd = FaceAnalysis(
                    name="buffalo_m",
                    allowed_modules=["detection"],
                    providers=providers,
                )
                ctx_id = 0 if self.device == "cuda" else -1
                self.scrfd.prepare(ctx_id=ctx_id, det_size=(640, 640), det_thresh=0.45)
                print(f"[AI] Face detector: SCRFD-2.5GF (buffalo_m, ctx_id={ctx_id})")
            except Exception as e:
                print(f"[AI] SCRFD failed ({type(e).__name__}: {e}), falling back to Haar Cascade")
                self.scrfd = None

        if self.scrfd is None:
            if hasattr(cv2, "CascadeClassifier") and hasattr(cv2, "data"):
                try:
                    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
                    self.face_cascade = cv2.CascadeClassifier(cascade_path)
                    if self.face_cascade.empty():
                        print("[AI] WARNING: Haar Cascade failed to load")
                        self.face_cascade = None
                    else:
                        print("[AI] Face detector: Haar Cascade (fallback)")
                except Exception as e:
                    print(f"[AI] Haar Cascade unavailable ({type(e).__name__}: {e})")
                    self.face_cascade = None
            else:
                self.face_cascade = None
                print("[AI] Haar Cascade unavailable in this OpenCV build; skipping face detection")

        if not self.ENABLE_TILING:
            print("[AI] Tiling disabled (Slide ViT AUC=0.4978 on 92-image audit)")
        if self.ENABLE_EXIF_CAMERA_PRIOR:
            print(
                f"[AI] EXIF camera prior ON "
                f"(G<{self.EXIF_PRIOR_GLOBAL_CAP}, freq<{self.EXIF_PRIOR_FREQ_CAP}, "
                f"discount x{self.EXIF_PRIOR_DISCOUNT})"
            )
        if self.ENABLE_LOW_NOISE_FACE_GUARD:
            print(
                f"[AI] Low-noise face guard ON "
                f"(face_noise<{self.LOW_NOISE_FACE_THRESHOLD}, G<{self.LOW_NOISE_GLOBAL_CAP}, "
                f"freq<{self.LOW_NOISE_FREQ_CAP}, discount x{self.LOW_NOISE_GLOBAL_DISCOUNT})"
            )

    # ------------------------------------------------------------------
    @staticmethod
    def _has_clean_camera_exif(image_path: str, exif_data: Optional[Dict] = None) -> bool:
        """Return True only when genuine camera hardware + exposure EXIF is present without editor/AI software tags."""
        info = dict(exif_data) if isinstance(exif_data, dict) else {}
        if not info:
            try:
                with Image.open(image_path) as im:
                    raw = im._getexif()
                    if raw:
                        for tag, val in raw.items():
                            name = TAGS.get(tag, tag)
                            if name in (
                                "Make", "Model", "Software",
                                "ISOSpeedRatings", "PhotographicSensitivity",
                                "ExposureTime", "FNumber",
                            ):
                                if isinstance(val, bytes):
                                    val = val.decode("utf-8", errors="ignore").strip("\x00")
                                info[name] = str(val).strip()
            except Exception:
                return False

        has_camera = bool(info.get("Make")) and bool(info.get("Model"))
        has_exposure = any(
            info.get(k) for k in ("ISOSpeedRatings", "PhotographicSensitivity", "ExposureTime", "FNumber")
        )
        if not (has_camera and has_exposure):
            return False

        software = str(info.get("Software", "")).lower()
        blocked = (
            "photoshop", "gimp", "lightroom", "canva", "snapseed", "picsart",
            "remini", "faceapp", "midjourney", "dall-e", "stable diffusion",
            "gemini", "firefly", "comfyui", "automatic1111",
        )
        if any(b in software for b in blocked):
            return False

        return True

    @staticmethod
    def _find_ai_labels(id2label: Dict) -> List[int]:
        ai_kw = ["ai", "artificial", "fake", "deepfake", "synthetic", "gan", "diffusion"]
        hum_kw = ["human", "hum", "real", "authentic", "natural", "photo", "camera"]
        ids = []
        for k, v in id2label.items():
            lv = str(v).lower()
            if any(x in lv for x in ai_kw) and not any(x in lv for x in hum_kw):
                ids.append(int(k))
        if not ids:
            hum = [int(k) for k, v in id2label.items() if any(x in str(v).lower() for x in hum_kw)]
            other = [int(k) for k in id2label.keys() if int(k) not in hum]
            ids = other if len(other) == 1 else [max(int(k) for k in id2label.keys())]
        return ids

    @staticmethod
    def _region_noise_var(img_bgr: np.ndarray) -> float:
        if img_bgr.size == 0:
            return 0.0
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        return float(np.var(cv2.absdiff(gray, cv2.medianBlur(gray, 3))))

    def _vit_prob_single(self, pil_img: Image.Image, m: Dict) -> Optional[float]:
        try:
            inputs = m["processor"](images=pil_img, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            with torch.no_grad():
                logits = m["model"](**inputs).logits[0]
            if not m["ai_ids"]:
                return float(torch.softmax(logits, dim=0)[-1].item())
            ai_logit = max(logits[i].item() for i in m["ai_ids"])
            other_logits = [logits[i].item() for i in range(len(logits)) if i not in m["ai_ids"]]
            other_max = max(other_logits) if other_logits else 0.0
            diff = (ai_logit - other_max) / m["temp"]
            return float(1.0 / (1.0 + np.exp(-diff)))
        except Exception as e:
            print(f"[AI] ViT error ({m['name']}): {type(e).__name__}: {e}")
            return None

    def _vit_prob_ensemble(self, pil_img: Image.Image) -> Optional[float]:
        if not self.models:
            return None
        vals, wts = [], []
        for m in self.models:
            p = self._vit_prob_single(pil_img, m)
            if p is not None:
                vals.append(p)
                wts.append(m["weight"])
        if not vals:
            return None
        return float(np.average(vals, weights=wts))

    def _face_ai_probs(self, pil_img: Image.Image) -> Dict:
        """Optional 3-class SigLIP2 face classifier (returns unavailable when disabled)."""
        if self.face_model is not None:
            try:
                inputs = self.face_model["processor"](images=pil_img, return_tensors="pt")
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
                with torch.no_grad():
                    logits = self.face_model["model"](**inputs).logits[0]
                probs = torch.softmax(logits / self.FACE_MODEL_TEMP, dim=0).cpu().numpy()

                id2label = self.face_model["id2label"]
                ai_p, df_p, real_p = 0.0, 0.0, 0.0
                for idx, p in enumerate(probs):
                    lbl = id2label.get(idx, "").lower()
                    if "deepfake" in lbl:
                        df_p += float(p)
                    elif "real" in lbl or "human" in lbl or "authentic" in lbl:
                        real_p += float(p)
                    else:
                        ai_p += float(p)

                synthetic_p = float(np.clip(ai_p + df_p, 0.0, 1.0))
                top_label = "DEEPFAKE" if df_p >= ai_p else "AI"
                return {
                    "available": True,
                    "score": synthetic_p,
                    "ai_prob": ai_p,
                    "deepfake_prob": df_p,
                    "real_prob": real_p,
                    "top_synthetic_label": top_label,
                }
            except Exception as e:
                print(f"[AI] Face SigLIP2 error: {type(e).__name__}: {e}")

        return {
            "available": False,
            "score": 0.0,
            "ai_prob": 0.0,
            "deepfake_prob": 0.0,
            "real_prob": 0.0,
            "top_synthetic_label": "DEEPFAKE",
        }

    # ------------------------------------------------------------------
    def _detect_faces_with_kps(self, img_bgr: np.ndarray) -> List[Dict]:
        h_img, w_img = img_bgr.shape[:2]

        if self.scrfd is not None:
            try:
                min_side = 24
                faces = self.scrfd.get(img_bgr)
                scored = []
                for face in faces:
                    x1, y1, x2, y2 = face.bbox.astype(int)
                    x1 = max(0, int(x1)); y1 = max(0, int(y1))
                    x2 = min(w_img, int(x2)); y2 = min(h_img, int(y2))
                    bw, bh = x2 - x1, y2 - y1
                    if bw >= min_side and bh >= min_side:
                        aspect = max(bw, bh) / float(max(1, min(bw, bh)))
                        if aspect > self.MAX_FACE_ASPECT:
                            continue
                        raw_kps = getattr(face, "kps", None)
                        kps = np.asarray(raw_kps, dtype=np.float32) if raw_kps is not None else None
                        raw_det_score = getattr(face, "det_score", None)
                        det_score = float(raw_det_score) if raw_det_score is not None else None
                        scored.append((bw * bh, {
                            "bbox": (x1, y1, bw, bh),
                            "kps": kps,
                            "det_score": det_score,
                        }))
                scored.sort(key=lambda t: t[0], reverse=True)
                out = [item for _, item in scored[:self.MAX_FACES]]
                print(
                    f"[AI] SCRFD faces: {len(out)} "
                    f"(detected={len(scored)}, kept={len(out)}, max={self.MAX_FACES})"
                )
                return out
            except Exception as e:
                print(f"[AI] SCRFD inference failed ({type(e).__name__}: {e})")

        if self.face_cascade is None:
            return []
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        haar_min = max(40, min(h_img, w_img) // 8)
        faces = self.face_cascade.detectMultiScale(
            gray, scaleFactor=1.08, minNeighbors=5, minSize=(haar_min, haar_min)
        )
        scored = []
        for (x, y, w, h) in faces:
            x1, y1 = max(0, int(x)), max(0, int(y))
            x2, y2 = min(w_img, int(x + w)), min(h_img, int(y + h))
            bw, bh = x2 - x1, y2 - y1
            if bw >= haar_min and bh >= haar_min and 0.65 <= (bw / float(bh)) <= 1.5:
                scored.append((bw * bh, {"bbox": (x1, y1, bw, bh), "kps": None, "det_score": None}))
        scored.sort(key=lambda t: t[0], reverse=True)
        out = [item for _, item in scored[:self.MAX_FACES]]
        print(f"[AI] Haar faces: {len(out)}")
        return out

    def _detect_faces(self, img_bgr: np.ndarray) -> List[Tuple[int, int, int, int]]:
        return [f["bbox"] for f in self._detect_faces_with_kps(img_bgr)]

    @staticmethod
    def _padded_face_crop(img_bgr: np.ndarray, bbox: Tuple[int, int, int, int], pad_ratio: float = 0.25):
        x, y, w, h = bbox
        H, W = img_bgr.shape[:2]
        pad_x = int(w * pad_ratio); pad_y = int(h * pad_ratio)
        x1 = max(0, x - pad_x); y1 = max(0, y - pad_y)
        x2 = min(W, x + w + pad_x); y2 = min(H, y + h + pad_y)
        return img_bgr[y1:y2, x1:x2], (x1, y1, x2 - x1, y2 - y1)

    @classmethod
    def _align_and_crop_face(
        cls, img_bgr, bbox, kps, pad_ratio=0.25,
    ) -> Tuple[np.ndarray, float, float, bool]:
        x, y, w, h = bbox
        if kps is None or kps.shape != (5, 2):
            crop, _ = cls._padded_face_crop(img_bgr, bbox, pad_ratio=pad_ratio)
            asp = max(w, h) / float(max(1, min(w, h)))
            return crop, 0.0, 0.35, bool(asp > 1.45)

        eye_mid = (kps[0] + kps[1]) * 0.5
        mouth_mid = (kps[3] + kps[4]) * 0.5
        v = mouth_mid - eye_mid
        roll_deg = float(np.degrees(np.arctan2(v[0], v[1])))
        eye_dist = float(np.linalg.norm(kps[1] - kps[0]))
        eye_ratio = eye_dist / float(max(1, max(w, h)))
        is_hard_pose = bool(
            (abs(roll_deg) > cls.MAX_ROLL_FOR_SIGLIP) or (eye_ratio < cls.MIN_EYE_RATIO_FRONTAL)
        )
        if abs(roll_deg) <= 15.0:
            crop, _ = cls._padded_face_crop(img_bgr, bbox, pad_ratio=pad_ratio)
            return crop, roll_deg, eye_ratio, is_hard_pose

        cx, cy = x + w * 0.5, y + h * 0.5
        base = float(max(w, h))
        roi_half = max(1, int(base * 1.1))
        H, W = img_bgr.shape[:2]
        x1, y1 = int(cx - roi_half), int(cy - roi_half)
        x2, y2 = int(cx + roi_half), int(cy + roi_half)
        pad_l, pad_t = max(0, -x1), max(0, -y1)
        pad_r, pad_b = max(0, x2 - W), max(0, y2 - H)
        roi = img_bgr[max(0, y1):min(H, y2), max(0, x1):min(W, x2)]
        if roi.size == 0:
            crop, _ = cls._padded_face_crop(img_bgr, bbox, pad_ratio=pad_ratio)
            return crop, roll_deg, eye_ratio, is_hard_pose
        if any((pad_l, pad_t, pad_r, pad_b)):
            roi = cv2.copyMakeBorder(roi, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_REPLICATE)

        rh, rw = roi.shape[:2]
        M = cv2.getRotationMatrix2D((rw * 0.5, rh * 0.5), -roll_deg, 1.0)
        rot = cv2.warpAffine(roi, M, (rw, rh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        crop_half_w = max(1, int(base * (0.50 + pad_ratio * 0.8)))
        crop_half_h = max(1, int(base * (0.55 + pad_ratio * 0.8)))
        rcx, rcy = rw // 2, rh // 2
        crop = rot[
            max(0, rcy - crop_half_h):min(rh, rcy + crop_half_h),
            max(0, rcx - crop_half_w):min(rw, rcx + crop_half_w),
        ]
        return crop, roll_deg, eye_ratio, is_hard_pose

    @staticmethod
    def _upper_body_crop(img_bgr: np.ndarray, bbox: Tuple[int, int, int, int]):
        x, y, w, h = bbox
        H, W = img_bgr.shape[:2]
        x1 = max(0, int(x - 1.0 * w)); y1 = max(0, int(y - 0.5 * h))
        x2 = min(W, int(x + 2.0 * w)); y2 = min(H, int(y + 3.0 * h))
        return img_bgr[y1:y2, x1:x2], (x1, y1, x2 - x1, y2 - y1)

    def _detect_vit_faces(self, img_bgr: np.ndarray) -> Tuple[Optional[float], List[Dict]]:
        if not self.models and self.face_model is None:
            return None, []
        detections = self._detect_faces_with_kps(img_bgr)
        if not detections:
            return None, []

        face_scores = []
        max_score = 0.0
        for det in detections:
            bbox, kps = det["bbox"], det["kps"]
            det_score = det.get("det_score")
            raw_face_crop, _ = self._padded_face_crop(img_bgr, bbox, pad_ratio=0.25)
            if raw_face_crop.size == 0:
                continue
            face_noise = self._region_noise_var(raw_face_crop)
            face_crop, roll_deg, eye_ratio, is_hard_pose = self._align_and_crop_face(
                img_bgr, bbox, kps, pad_ratio=0.25
            )
            if face_crop.size == 0:
                continue
            body_crop, _ = self._upper_body_crop(img_bgr, bbox)
            body_noise = self._region_noise_var(body_crop) if body_crop.size > 0 else 0.0
            pil_face = Image.fromarray(cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB))

            ate_face = self._vit_prob_ensemble(pil_face) if self.models else None
            ate_body = None
            if self.models and body_crop.size > 0:
                pil_body = Image.fromarray(cv2.cvtColor(body_crop, cv2.COLOR_BGR2RGB))
                ate_body = self._vit_prob_ensemble(pil_body)

            if ate_face is not None and ate_body is not None:
                person_ai = float(
                    self.PERSON_FACE_WEIGHT * ate_face + self.PERSON_BODY_WEIGHT * ate_body
                )
            elif ate_body is not None:
                person_ai = float(ate_body)
            elif ate_face is not None:
                person_ai = float(ate_face)
            else:
                person_ai = None

            sig_res = self._face_ai_probs(pil_face)
            sig_score = float(sig_res["score"]) if sig_res["available"] else 0.0
            sig_suppressed = bool(sig_res["available"] and is_hard_pose)

            if self.ENABLE_SIGLIP_OVERRIDE and sig_res["available"] and not is_hard_pose:
                final_score = float(np.clip(max(person_ai or 0.0, sig_score), 0.0, 1.0))
            else:
                final_score = float(np.clip(person_ai if person_ai is not None else 0.0, 0.0, 1.0))

            face_scores.append({
                "bbox": bbox,
                "det_score": round(det_score, 3) if det_score is not None else None,
                "score": final_score,
                "vit_score": float(person_ai) if person_ai is not None else final_score,
                "person_ai_score": person_ai,
                "face_vit_score": float(ate_face) if ate_face is not None else None,
                "body_score": float(ate_body) if ate_body is not None else None,
                "siglip_score": sig_score,
                "siglip_suppressed": sig_suppressed,
                "ai_prob": sig_res["ai_prob"],
                "deepfake_prob": sig_res["deepfake_prob"],
                "real_prob": sig_res["real_prob"],
                "top_synthetic_label": sig_res["top_synthetic_label"],
                "roll_deg": round(roll_deg, 1),
                "eye_ratio": round(eye_ratio, 3),
                "is_hard_pose": bool(is_hard_pose),
                "face_noise_var": face_noise,
                "body_noise_var": body_noise,
                "noise_ratio": None,
                "is_flagged": False,
                "face_status": "REAL",
                "override_source": None,
                "override_tag": "REAL",
                "override_score": 0.0,
            })
            max_score = max(max_score, final_score)

        if len(face_scores) >= 2:
            median_noise = float(np.median([f["face_noise_var"] for f in face_scores]))
            if median_noise > 0.1:
                for f in face_scores:
                    f["noise_ratio"] = float(f["face_noise_var"] / median_noise)

        for f in face_scores:
            d_txt = f"{f['det_score']:.2f}" if f["det_score"] is not None else "n/a"
            f_txt = f"{f['face_vit_score']:.2f}" if f["face_vit_score"] is not None else "n/a"
            b_txt = f"{f['body_score']:.2f}" if f["body_score"] is not None else "n/a"
            p_txt = f"{f['person_ai_score']:.3f}" if f["person_ai_score"] is not None else "n/a"
            nr_txt = f"{f['noise_ratio']:.2f}x" if f["noise_ratio"] is not None else "n/a"
            sig_txt = ""
            if self.face_model is not None:
                sup_txt = ", SUPPRESSED" if f["siglip_suppressed"] else ""
                sig_txt = (
                    f" | SigLIP2(AI={f['ai_prob']:.2f}, DF={f['deepfake_prob']:.2f}, "
                    f"Real={f['real_prob']:.2f}{sup_txt})"
                )
            print(
                f"[AI] Face {f['bbox']} | det={d_txt} roll={f['roll_deg']:.0f}deg eye={f['eye_ratio']:.2f} "
                f"hard={f['is_hard_pose']} | Ateeqq(face={f_txt}, body={b_txt}, person={p_txt})"
                f"{sig_txt} | noise={f['face_noise_var']:.1f} ({nr_txt})"
            )

        return (max_score if face_scores else None), face_scores

    def _detect_vit_sliding(self, img_bgr: np.ndarray, grid: int = 4) -> Tuple[Optional[float], List[Dict]]:
        """Legacy 4x4 grid — kept for ablation only (disabled by default)."""
        if not self.models:
            return None, []
        H, W = img_bgr.shape[:2]
        while grid > 1 and min(H // grid, W // grid) < 96:
            grid -= 1
        if grid <= 1:
            return None, []
        ph, pw = H // grid, W // grid
        scores, max_s = [], 0.0
        for i in range(grid):
            for j in range(grid):
                c = img_bgr[i * ph:(i + 1) * ph, j * pw:(j + 1) * pw]
                if c.size == 0:
                    continue
                pil = Image.fromarray(cv2.cvtColor(c, cv2.COLOR_BGR2RGB))
                p = self._vit_prob_ensemble(pil)
                if p is not None:
                    scores.append({"i": i, "j": j, "score": p})
                    max_s = max(max_s, p)
        return (max_s if scores else None), scores

    # ------------------------------------------------------------------
    # Tiling scaffolding (DISABLED — Slide ViT AUC=0.4978 on 92-image audit).
    # ------------------------------------------------------------------
    def _make_tiles(self, pil_img: Image.Image) -> List[Tuple[Image.Image, Tuple[int, int]]]:
        W, H = pil_img.size
        tile = self.TILE_SIZE
        if min(W, H) < tile:
            return []
        stride = self.TILE_STRIDE
        xs = list(range(0, W - tile + 1, stride))
        ys = list(range(0, H - tile + 1, stride))
        if xs[-1] != W - tile:
            xs.append(W - tile)
        if ys[-1] != H - tile:
            ys.append(H - tile)
        coords = [(x, y) for y in ys for x in xs]
        if len(coords) > self.TILE_MAX_TILES:
            idx = np.linspace(0, len(coords) - 1, self.TILE_MAX_TILES).round().astype(int)
            coords = [coords[i] for i in idx]
        return [(pil_img.crop((x, y, x + tile, y + tile)), (x, y)) for x, y in coords]

    def _calibrate_tile_scores(self, scores: np.ndarray) -> np.ndarray:
        cal = self.REAL_TILE_CALIBRATION
        if not cal:
            return scores
        xs = np.array([p[0] for p in cal], dtype=float)
        ps = np.array([p[1] for p in cal], dtype=float)
        order = np.argsort(xs)
        return np.interp(scores, xs[order], ps[order])

    def _tile_scores(self, pil_img: Image.Image) -> Optional[Dict]:
        if not self.models:
            return None
        tiles = self._make_tiles(pil_img)
        if not tiles:
            return None
        raw = []
        for crop, _ in tiles:
            p = self._vit_prob_ensemble(crop)
            if p is not None:
                raw.append(p)
        if not raw:
            return None
        raw = np.array(raw, dtype=float)
        cal = self._calibrate_tile_scores(raw)
        k = min(3, len(cal))
        top3 = float(np.sort(cal)[-k:].mean())
        coverage = float((cal >= self.TILE_COVERAGE_BAR).mean())
        return {
            "n": int(len(cal)),
            "scores_raw": raw.tolist(),
            "scores_cal": cal.tolist(),
            "top3": top3,
            "max": float(cal.max()),
            "coverage": coverage,
        }

    # ------------------------------------------------------------------
    def _detect_frequency(self, img_color: np.ndarray, global_var: float) -> Dict:
        gray = cv2.cvtColor(img_color, cv2.COLOR_BGR2GRAY)
        H, W = gray.shape
        noise = cv2.absdiff(gray, cv2.medianBlur(gray, 3))
        noise_vis = cv2.normalize(noise, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
        noise_map_rgb = cv2.cvtColor(noise_vis, cv2.COLOR_GRAY2RGB)

        annotated = img_color.copy()
        grid = 10
        ph, pw = max(1, H // grid), max(1, W // grid)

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

        all_vars = np.array([s[2] for s in patch_stats], dtype=np.float64)
        all_edges = np.array([s[3] for s in patch_stats], dtype=np.float64)
        median_var = float(np.median(all_vars)) if len(all_vars) else 0.0
        median_edge = float(np.median(all_edges)) if len(all_edges) else 0.0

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

        f = np.fft.fft2(noise.astype(np.float32))
        fshift = np.fft.fftshift(f)
        mag_lin = np.abs(fshift)
        mag_log = 20.0 * np.log(mag_lin + 1.0)
        mag_norm = cv2.normalize(mag_log, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
        fft_map = cv2.cvtColor(cv2.applyColorMap(mag_norm, cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)

        cy, cx = H // 2, W // 2
        yy, xx = np.ogrid[:H, :W]
        r_norm = np.sqrt(((yy - cy) / max(1, cy)) ** 2 + ((xx - cx) / max(1, cx)) ** 2)
        mid_mask = (r_norm >= 0.15) & (r_norm < 0.45)
        high_mask = (r_norm >= 0.45) & (r_norm <= 0.90)

        if global_var < 0.5 or not np.any(mid_mask) or not np.any(high_mask):
            hf_ratio = 0.0
        else:
            mid_energy = float(np.mean(mag_lin[mid_mask])) + 1e-6
            high_energy = float(np.mean(mag_lin[high_mask]))
            hf_ratio = high_energy / mid_energy

        freq_score = float(np.clip(ai_patches / 12.0, 0.0, 1.0))

        return {
            "freq_score": freq_score,
            "noise_variance": global_var,
            "hf_ratio": float(hf_ratio),
            "ai_patches": ai_patches,
            "annotated_img_raw": annotated,
            "noise_map": noise_map_rgb,
            "fft_map": fft_map,
        }

    # ------------------------------------------------------------------
    def detect(self, image_path: str, exif_data: Optional[Dict] = None) -> Dict:
        try:
            with Image.open(image_path) as pil_raw:
                pil_fixed = ImageOps.exif_transpose(pil_raw).convert("RGB")
        except Exception:
            return {"error": "Image not found or unreadable"}

        img_bgr = cv2.cvtColor(np.array(pil_fixed), cv2.COLOR_RGB2BGR)

        H0, W0 = img_bgr.shape[:2]
        if max(H0, W0) > self.MAX_IMAGE_DIM:
            scale = self.MAX_IMAGE_DIM / float(max(H0, W0))
            img_bgr = cv2.resize(
                img_bgr,
                (max(1, int(W0 * scale)), max(1, int(H0 * scale))),
                interpolation=cv2.INTER_AREA,
            )

        global_noise_var = self._region_noise_var(img_bgr)
        legacy_discount = 0.70 if (self.ENABLE_LEGACY_DISCOUNT and global_noise_var > self.LEGACY_NOISE_THRESHOLD) else 1.0

        global_vit = None
        pil_full = None
        if self.models:
            pil_full = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
            global_vit = self._vit_prob_ensemble(pil_full)
            if global_vit is not None and legacy_discount < 1.0:
                global_vit *= legacy_discount

        face_max, face_scores = self._detect_vit_faces(img_bgr)

        slide_max = None
        if self.ENABLE_SLIDING_WINDOW:
            slide_max, _ = self._detect_vit_sliding(img_bgr, grid=4)
            if slide_max is not None and legacy_discount < 1.0:
                slide_max *= legacy_discount

        freq = self._detect_frequency(img_bgr, global_noise_var)
        freq_score = freq["freq_score"]
        annotated = freq["annotated_img_raw"]

        # Evaluate face statuses and override candidates
        flagged_candidates = []
        for f in face_scores:
            p_sc = f["person_ai_score"]
            s_sc = f["siglip_score"]
            person_hit = self.ENABLE_PERSON_OVERRIDE and (p_sc is not None) and (p_sc >= self.FACE_OVERRIDE_THRESHOLD)
            df_hit = (
                self.ENABLE_SIGLIP_OVERRIDE
                and (not f.get("is_hard_pose", False))
                and (s_sc >= self.DEEPFAKE_OVERRIDE_THRESH)
            )
            if person_hit or df_hit:
                f["is_flagged"] = True
                f["face_status"] = "AI"
                if df_hit and (not person_hit or s_sc >= (p_sc or 0.0)):
                    f["override_source"] = "SigLIP2"
                    f["override_tag"] = f.get("top_synthetic_label", "DEEPFAKE")
                    f["override_score"] = float(s_sc)
                else:
                    f["override_source"] = "Ateeqq face+body"
                    f["override_tag"] = "AI"
                    f["override_score"] = float(p_sc)
                flagged_candidates.append(f)
            elif f["score"] >= self.UNCERTAIN_FACE_THRESHOLD:
                f["is_flagged"] = False
                f["face_status"] = "UNCERTAIN"
                f["override_source"] = None
                f["override_tag"] = "SUSPECT"
                f["override_score"] = float(f["score"])
            else:
                f["is_flagged"] = False
                f["face_status"] = "REAL"
                f["override_source"] = None
                f["override_tag"] = "REAL"
                f["override_score"] = 0.0

        face_counts = {
            "ai": sum(1 for f in face_scores if f["face_status"] == "AI"),
            "uncertain": sum(1 for f in face_scores if f["face_status"] == "UNCERTAIN"),
            "real": sum(1 for f in face_scores if f["face_status"] == "REAL"),
        }

        # =============================================================
        # GUARD 1: Gated EXIF camera prior (works with 0+ faces; never stacks)
        # GUARD 2: Low-noise face guard (fallback when EXIF is stripped)
        # =============================================================
        exif_camera_prior = False
        low_noise_face_guard = False
        has_clean_exif = self._has_clean_camera_exif(image_path, exif_data)
        all_faces_real = all(f.get("face_status") == "REAL" for f in face_scores)

        if (
            self.ENABLE_EXIF_CAMERA_PRIOR
            and has_clean_exif
            and global_vit is not None
            and not flagged_candidates
            and all_faces_real
            and global_vit < self.EXIF_PRIOR_GLOBAL_CAP
            and freq_score < self.EXIF_PRIOR_FREQ_CAP
        ):
            g_before = global_vit
            global_vit = global_vit * self.EXIF_PRIOR_DISCOUNT
            exif_camera_prior = True
            print(
                f"[AI] EXIF camera prior: G {g_before:.2%} -> {global_vit:.2%} "
                f"(faces={len(face_scores)}, freq={freq_score:.2f})"
            )
        elif (
            self.ENABLE_LOW_NOISE_FACE_GUARD
            and face_scores
            and global_vit is not None
            and not flagged_candidates
        ):
            all_low_noise = all(
                f["face_noise_var"] < self.LOW_NOISE_FACE_THRESHOLD for f in face_scores
            )
            if (
                all_low_noise
                and global_vit < self.LOW_NOISE_GLOBAL_CAP
                and freq_score < self.LOW_NOISE_FREQ_CAP
            ):
                g_before = global_vit
                global_vit = global_vit * self.LOW_NOISE_GLOBAL_DISCOUNT
                low_noise_face_guard = True
                print(
                    f"[AI] Low-noise face guard: G {g_before:.2%} -> {global_vit:.2%} "
                    f"(all {len(face_scores)} faces < {self.LOW_NOISE_FACE_THRESHOLD}, "
                    f"freq={freq_score:.2f})"
                )

        # Draw face boxes (BGR -> RGB before return):
        for f in face_scores:
            x, y, w, h = f["bbox"]
            if f["face_status"] == "AI":
                color = (0, 0, 255)
                label = f"{f['override_tag']} {f['override_score'] * 100:.0f}%"
            elif f["face_status"] == "UNCERTAIN":
                color = (0, 215, 255)
                label = f"SUSPECT {f['score'] * 100:.0f}%"
            else:
                color = (255, 128, 0)
                label = f"REAL {(1.0 - f['score']) * 100:.0f}%"
            cv2.rectangle(annotated, (x, y), (x + w, y + h), color, 3)
            cv2.putText(
                annotated, label, (x, max(18, y - 8)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2,
            )

        # =============================================================
        # CLEAN FUSION: 0.80 Global ViT + 0.20 Rel. Patch Freq
        #               (plus Ateeqq face+body override >= 0.70)
        # =============================================================
        spatial_signals = []
        if global_vit is not None:
            spatial_signals.append(global_vit)
        if slide_max is not None:
            spatial_signals.append(slide_max)

        if spatial_signals:
            spatial_avg = float(np.mean(spatial_signals))
            spatial_max = float(max(spatial_signals))
            base_ens = self.GLOBAL_FUSION_WEIGHT * spatial_avg + self.FREQ_FUSION_WEIGHT * freq_score
            trust_mode = (
                f"standard fusion ({self.GLOBAL_FUSION_WEIGHT:.2f} Global + "
                f"{self.FREQ_FUSION_WEIGHT:.2f} Freq)"
            )
        else:
            spatial_avg, spatial_max = 0.0, 0.0
            base_ens = freq_score
            trust_mode = "frequency-only"

        ensemble = float(base_ens)
        fusion_note = trust_mode
        face_override_triggered = False
        low_noise_note = ""

        if flagged_candidates:
            best = max(flagged_candidates, key=lambda c: c["override_score"])
            ensemble = float(max(base_ens, best["override_score"]))
            face_override_triggered = True
            nr = best.get("noise_ratio")
            nr_txt = f", noise ratio {nr:.2f}x" if nr is not None else ""
            if nr is not None and nr < self.LOW_NOISE_RATIO_FLAG:
                low_noise_note = f"Low-noise anomaly ({nr:.2f}x group median)"
            fusion_note = f"Person override ({best['override_source']}): {ensemble:.1%}{nr_txt}"
        elif self.ENABLE_SLIDING_WINDOW and slide_max is not None and slide_max >= self.SLIDE_OVERRIDE_THRESHOLD:
            ensemble = float(max(base_ens, slide_max))
            fusion_note = f"Sliding-window override: {slide_max:.1%}"

        # Tiling override (disabled — kept for future localization-model swap)
        tile_info = None
        tile_max_for_report = None
        if (
            self.ENABLE_TILING
            and self.models
            and pil_full is not None
            and ensemble < self.GLOBAL_AI_THRESHOLD
            and ensemble >= self.TILE_GATE_LOW
        ):
            tile_info = self._tile_scores(pil_full)
            if tile_info is not None:
                tile_max_for_report = float(tile_info["max"])
                cov = float(tile_info["coverage"])
                base_w = self.TILE_BOOST_BASE
                local_boost = float(tile_info["top3"] * (base_w + (1.0 - base_w) * cov))
                if cov >= self.TILE_MIN_COVERAGE and local_boost > ensemble:
                    ensemble = local_boost
                    fusion_note = (
                        f"Tiled override: top3={tile_info['top3']:.2f} cov={cov:.2f} "
                        f"max={tile_info['max']:.2f}"
                    )

        ensemble = float(np.clip(ensemble, 0.0, 1.0))
        is_ai = bool(ensemble >= self.GLOBAL_AI_THRESHOLD)
        if is_ai:
            verdict = "AI"
        elif ensemble >= self.UNCERTAIN_GLOBAL_THRESHOLD:
            verdict = "UNCERTAIN"
        else:
            verdict = "REAL"

        reasons = [f"Verdict: {verdict} ({ensemble:.1%})"]
        if global_vit is not None:
            if exif_camera_prior:
                reasons.append(f"Global ViT: {global_vit:.2%} (EXIF camera prior x{self.EXIF_PRIOR_DISCOUNT})")
            elif low_noise_face_guard:
                reasons.append(f"Global ViT: {global_vit:.2%} (low-noise face guard x{self.LOW_NOISE_GLOBAL_DISCOUNT})")
            else:
                reasons.append(f"Global ViT: {global_vit:.2%}")
        if face_scores:
            person_vals = [f["person_ai_score"] for f in face_scores if f["person_ai_score"] is not None]
            if person_vals:
                reasons.append(f"Person AI (max): {max(person_vals):.2%}")
            if self.face_model is not None:
                sig_suppressed = any(
                    f.get("is_hard_pose") and f["siglip_score"] >= self.DEEPFAKE_OVERRIDE_THRESH
                    for f in face_scores
                )
                sig_max = max((f["siglip_score"] for f in face_scores), default=0.0)
                reasons.append(
                    f"Face SigLIP2 (max): {sig_max:.2%}"
                    + (" [pose-suppressed]" if sig_suppressed else "")
                )
            if face_counts["uncertain"]:
                reasons.append(f"Suspect faces: {face_counts['uncertain']}")
        if slide_max is not None:
            reasons.append(f"Slide ViT: {slide_max:.2%}")
        if tile_info is not None:
            reasons.append(
                f"Tiles: n={tile_info['n']} top3={tile_info['top3']:.2f} "
                f"cov={tile_info['coverage']:.2f} max={tile_info['max']:.2f}"
            )
        if low_noise_note:
            reasons.append(low_noise_note)
        reasons.append(
            f"Rel. Frequency: {freq_score:.2%} ({freq['ai_patches']} patches, HF/MF={freq['hf_ratio']:.2f})"
        )

        return {
            "is_ai": is_ai,
            "verdict": verdict,
            "ai_threshold": float(self.GLOBAL_AI_THRESHOLD),
            "uncertain_threshold": float(self.UNCERTAIN_GLOBAL_THRESHOLD),
            "ai_confidence": float(ensemble),
            "spatial_score": float(global_vit) if global_vit is not None else None,
            "face_spatial_score": float(face_max) if face_max is not None else None,
            "slide_spatial_score": float(tile_max_for_report) if tile_max_for_report is not None else (
                float(slide_max) if slide_max is not None else None
            ),
            "spatial_avg": float(spatial_avg),
            "spatial_max": float(spatial_max),
            "face_scores": face_scores,
            "face_counts": face_counts,
            "face_override_triggered": face_override_triggered,
            "exif_camera_prior": exif_camera_prior,
            "low_noise_face_guard": low_noise_face_guard,
            "frequency_score": float(freq_score),
            "noise_variance": global_noise_var,
            "frequency_ratio": float(freq["ai_patches"] / 100.0),
            "explanation": " | ".join(reasons),
            "fusion_note": fusion_note,
            "tile_info": tile_info,
            "annotated_map": cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
            "noise_map": freq["noise_map"],
            "fft_map": freq["fft_map"],
        }