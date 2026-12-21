"""
preprocess.py - Image Preprocessing, EXIF Extraction, and Dataset Management
=============================================================================

PREPROCESSING CONCEPTS:
------------------------

1. IMAGE RESIZING TO 224×224:
   - Why 224×224? ImageNet pre-trained models (ResNet50, VGG16) were trained on
     224×224 images. Using same size means features learned on ImageNet transfer
     correctly to our forgery detection task.
   - Aspect Ratio Handling: We use LETTERBOXING (pad with black/gray borders)
     rather than squishing → preserves proportions, avoids distortion artifacts
     that could confuse the forgery detector.

2. NORMALIZATION [0,1]:
   - Raw pixel values: 0–255 (uint8)
   - Dividing by 255 → [0,1] (float32)
   - WHY? Neural networks train poorly on raw 0–255 values:
     * Large input values cause large activations
     * Gradients become unstable (exploding gradients)
     * [0,1] range keeps activations in a stable range

3. DATA AUGMENTATION:
   - Training dataset is small (~10k images)
   - Augmentation artificially MULTIPLIES the dataset by creating variations
   - Each variation teaches the model that forgeries can appear at any orientation,
     scale, or lighting condition
   - CRITICAL: augmentation only on TRAINING set, NEVER on val/test
     (we need consistent evaluation metrics)

4. EXIF METADATA:
   - Camera stores metadata in EXIF: camera model, timestamp, GPS, software used
   - Forged images often have INCONSISTENT metadata (different camera models
     for pasted region, or metadata stripped/modified)
   - "Software" field in EXIF often reveals if Photoshop was used

5. JPEG QUALITY STANDARDIZATION:
   - For ELA to work, all images should start from same compression level
   - Re-saving all images at quality=90 before ELA analysis normalizes the
     baseline, making ELA scores comparable across different sources
"""

import os
import io
import json
import shutil
import hashlib
from pathlib import Path
from typing import Optional, Dict, List, Tuple

import numpy as np
from PIL import Image, ExifTags
import cv2

try:
    import piexif
    PIEXIF_AVAILABLE = True
except ImportError:
    PIEXIF_AVAILABLE = False


# ------------------------------------------------------------------
# Image Loading and Standardization
# ------------------------------------------------------------------
class ImagePreprocessor:
    """
    Handles all image preprocessing steps.
    
    Parameters:
        target_size (tuple): Target size (width, height) — default (224, 224)
        normalize (bool): Divide pixels by 255 — default True
        letterbox (bool): Use letterbox padding — default True
        jpeg_quality (int): Standardize JPEG quality for ELA — default 90
    """

    def __init__(
        self,
        target_size: Tuple[int, int] = (224, 224),
        normalize: bool = True,
        letterbox: bool = True,
        jpeg_quality: int = 90,
    ):
        self.target_size = target_size
        self.normalize = normalize
        self.letterbox = letterbox
        self.jpeg_quality = jpeg_quality

    # ------------------------------------------------------------------
    # Core resize with letterboxing
    # ------------------------------------------------------------------
    def resize(self, img: Image.Image) -> Image.Image:
        """
        Resize image to target_size using letterboxing.
        
        Letterboxing algorithm:
        1. Compute scale = min(target_w/img_w, target_h/img_h)
        2. Scale image proportionally
        3. Center on gray (114, 114, 114) canvas
        
        Why gray (114)? It's the ImageNet mean gray — neutral background
        that doesn't bias the network toward bright or dark.
        """
        if self.letterbox:
            return self._letterbox_resize(img)
        else:
            return img.resize(self.target_size, Image.LANCZOS)

    def _letterbox_resize(self, img: Image.Image) -> Image.Image:
        """Letterbox resize preserving aspect ratio."""
        img_w, img_h = img.size
        target_w, target_h = self.target_size

        # Compute scale preserving aspect ratio
        scale = min(target_w / img_w, target_h / img_h)
        new_w = int(img_w * scale)
        new_h = int(img_h * scale)

        # Resize to new dimensions
        resized = img.resize((new_w, new_h), Image.LANCZOS)

        # Create gray canvas
        canvas = Image.new("RGB", self.target_size, (114, 114, 114))

        # Center the resized image on canvas
        offset_x = (target_w - new_w) // 2
        offset_y = (target_h - new_h) // 2
        canvas.paste(resized, (offset_x, offset_y))

        return canvas

    # ------------------------------------------------------------------
    # Full preprocessing pipeline
    # ------------------------------------------------------------------
    def preprocess(self, image_path: str) -> np.ndarray:
        """
        Full pipeline: load → resize → normalize → return numpy array.
        
        Returns:
            np.ndarray of shape (224, 224, 3), dtype float32
        """
        # Validate and load
        img = self._safe_load(image_path)
        if img is None:
            raise ValueError(f"Cannot load image: {image_path}")

        # Resize
        img = self.resize(img)

        # Convert to numpy
        arr = np.array(img, dtype=np.float32)

        # Normalize [0, 1]
        if self.normalize:
            arr /= 255.0

        return arr

    def _safe_load(self, path: str) -> Optional[Image.Image]:
        """Load image with error handling for corrupted files."""
        try:
            img = Image.open(path)
            img.verify()  # Check for corruption
            img = Image.open(path).convert("RGB")  # Re-open after verify
            return img
        except Exception as e:
            print(f"Warning: Cannot load {path}: {e}")
            return None

    # ------------------------------------------------------------------
    # JPEG Quality Standardization
    # ------------------------------------------------------------------
    def standardize_jpeg_quality(self, image_path: str, output_path: str):
        """
        Re-save image at standard JPEG quality.
        This normalizes compression history for ELA analysis.
        
        Why important: 
        - An image saved at quality=60 and quality=95 will have different
          ELA scores even if both are authentic
        - By standardizing to quality=90 before ELA, we compare apples to apples
        """
        try:
            img = Image.open(image_path).convert("RGB")
            img.save(output_path, "JPEG", quality=self.jpeg_quality, optimize=True)
        except Exception as e:
            print(f"Warning: Cannot standardize {image_path}: {e}")
            shutil.copy2(image_path, output_path)


# ------------------------------------------------------------------
# EXIF Metadata Extractor
# ------------------------------------------------------------------
class EXIFExtractor:
    """
    Extract EXIF metadata for forensic analysis.
    
    Relevant EXIF fields for forgery detection:
    - Make/Model: Camera manufacturer and model
    - Software: Processing software (Photoshop = red flag)
    - DateTime/DateTimeOriginal: When photo was taken
    - GPSInfo: Location data
    - ExifImageWidth/Height: Original dimensions
    - Flash, ISO, FocalLength: Camera settings
    """

    def extract(self, image_path: str) -> Dict:
        """Extract all EXIF metadata from image."""
        metadata = {
            "path": image_path,
            "has_exif": False,
            "fields": {},
            "forensic_flags": [],
        }

        try:
            img = Image.open(image_path)
            raw_exif = img._getexif()

            if raw_exif is None:
                metadata["forensic_flags"].append("NO_EXIF: Metadata stripped (suspicious)")
                return metadata

            metadata["has_exif"] = True

            # Decode tag numbers to human-readable names
            for tag_id, value in raw_exif.items():
                tag_name = ExifTags.TAGS.get(tag_id, str(tag_id))
                # Convert bytes to string for JSON serialization
                if isinstance(value, bytes):
                    try:
                        value = value.decode("utf-8", errors="replace")
                    except Exception:
                        value = str(value)
                metadata["fields"][tag_name] = str(value)[:200]  # Truncate long values

            # Check forensic flags
            self._analyze_forensics(metadata)

        except Exception as e:
            metadata["error"] = str(e)

        return metadata

    def _analyze_forensics(self, metadata: Dict):
        """Flag suspicious EXIF characteristics."""
        fields = metadata["fields"]
        flags = metadata["forensic_flags"]

        # Flag 1: Photoshop or editing software detected
        software = fields.get("Software", "").lower()
        editing_tools = ["photoshop", "gimp", "lightroom", "affinity", "preview", "snapseed"]
        for tool in editing_tools:
            if tool in software:
                flags.append(f"EDITING_SOFTWARE: {fields['Software']}")
                break

        # Flag 2: Date inconsistency
        orig_date = fields.get("DateTimeOriginal", "")
        mod_date = fields.get("DateTime", "")
        if orig_date and mod_date and orig_date != mod_date:
            flags.append(f"DATE_MISMATCH: Original={orig_date}, Modified={mod_date}")

        # Flag 3: No GPS on modern smartphone (suspicious for some scenarios)
        if "GPSInfo" not in fields and "Make" in fields:
            if any(phone in fields.get("Make", "") for phone in ["Apple", "Samsung", "Google"]):
                flags.append("NO_GPS: Smartphone image without GPS (may have been stripped)")

        # Flag 4: High ISO (low-light photography)
        iso = fields.get("ISOSpeedRatings", "0")
        try:
            if int(str(iso).strip("()[], ").split(",")[0]) > 3200:
                flags.append(f"HIGH_ISO: {iso} (noisy image, affects detection)")
        except Exception:
            pass

    def batch_extract(self, image_paths: List[str]) -> List[Dict]:
        """Extract EXIF from multiple images."""
        return [self.extract(path) for path in image_paths]


# ------------------------------------------------------------------
# Outlier Detection
# ------------------------------------------------------------------
class OutlierDetector:
    """
    Detect and handle outlier images in the dataset.
    
    Types of outliers in forgery detection:
    1. CORRUPT: Image cannot be opened at all
    2. TOO_SMALL: Image < 100×100 pixels (not enough detail for analysis)
    3. EXTREME_COMPRESSION: JPEG quality < 40 (too degraded for ELA)
    4. TOO_FEW_KEYPOINTS: < 10 SIFT keypoints (too smooth/blank for SIFT)
    5. MONOCHROME: Near-zero color variance (synthetic/solid color)
    6. DUPLICATE: Same image hash appears multiple times (data leakage)
    """

    def __init__(
        self,
        min_size: int = 100,
        min_jpeg_quality: int = 40,
        max_jpeg_quality: int = 95,
        min_keypoints: int = 10,
    ):
        self.min_size = min_size
        self.min_jpeg_quality = min_jpeg_quality
        self.max_jpeg_quality = max_jpeg_quality
        self.min_keypoints = min_keypoints

    def analyze_image(self, image_path: str) -> Dict:
        """Analyze single image for outlier characteristics."""
        result = {
            "path": image_path,
            "is_outlier": False,
            "reasons": [],
            "stats": {},
        }

        # Check 1: Can we open the image?
        try:
            img = Image.open(image_path).convert("RGB")
        except Exception as e:
            result["is_outlier"] = True
            result["reasons"].append(f"CORRUPT: {e}")
            return result

        # Check 2: Minimum size
        w, h = img.size
        result["stats"]["width"] = w
        result["stats"]["height"] = h
        if w < self.min_size or h < self.min_size:
            result["is_outlier"] = True
            result["reasons"].append(f"TOO_SMALL: {w}×{h}")

        # Check 3: Color variance (monochrome / solid color detection)
        arr = np.array(img)
        color_std = float(arr.std())
        result["stats"]["color_std"] = color_std
        if color_std < 5.0:
            result["is_outlier"] = True
            result["reasons"].append(f"MONOCHROME: std={color_std:.2f}")

        # Check 4: File size (very small file = over-compressed)
        file_size = os.path.getsize(image_path)
        result["stats"]["file_size_kb"] = file_size / 1024

        # Check 5: JPEG quality estimation
        jpeg_quality = self._estimate_jpeg_quality(image_path)
        result["stats"]["jpeg_quality"] = jpeg_quality
        if jpeg_quality is not None:
            if jpeg_quality < self.min_jpeg_quality:
                result["is_outlier"] = True
                result["reasons"].append(f"LOW_QUALITY: JPEG quality={jpeg_quality}")

        # Check 6: SIFT keypoint count
        try:
            img_cv = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
            sift = cv2.SIFT_create()
            kps, _ = sift.detectAndCompute(cv2.cvtColor(img_cv, cv2.COLOR_BGR2GRAY), None)
            num_kps = len(kps)
            result["stats"]["num_keypoints"] = num_kps
            if num_kps < self.min_keypoints:
                result["reasons"].append(f"FEW_KEYPOINTS: {num_kps} (SIFT may be unreliable)")
        except Exception:
            result["stats"]["num_keypoints"] = 0

        # Check 7: Hash for duplicates (computed but not flagged here)
        result["stats"]["md5_hash"] = self._compute_hash(image_path)

        return result

    def _estimate_jpeg_quality(self, path: str) -> Optional[int]:
        """Estimate JPEG compression quality using quantization tables."""
        if not path.lower().endswith((".jpg", ".jpeg")):
            return None
        try:
            img = Image.open(path)
            qtables = img.quantization
            if qtables:
                # Estimate quality from first quantization table
                q_factor = sum(qtables[0]) / len(qtables[0])
                # Approximate inversion of JPEG quality formula
                quality = max(1, min(100, int(100 - q_factor / 2.55)))
                return quality
        except Exception:
            pass
        return None

    def _compute_hash(self, path: str) -> str:
        """Compute MD5 hash of file for duplicate detection."""
        hasher = hashlib.md5()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(8192), b""):
                hasher.update(chunk)
        return hasher.hexdigest()

    def analyze_dataset(self, image_dir: str) -> Dict:
        """Analyze all images in directory for outliers."""
        image_paths = []
        for ext in ["*.jpg", "*.jpeg", "*.png", "*.bmp", "*.tiff"]:
            image_paths.extend(Path(image_dir).rglob(ext))

        results = [self.analyze_image(str(p)) for p in image_paths]

        outliers = [r for r in results if r["is_outlier"]]
        valid = [r for r in results if not r["is_outlier"]]

        # Detect duplicates
        hash_map = {}
        for r in results:
            h = r["stats"].get("md5_hash", "")
            if h:
                hash_map.setdefault(h, []).append(r["path"])

        duplicates = {h: paths for h, paths in hash_map.items() if len(paths) > 1}

        # Z-score analysis on numeric stats
        zscores = self._compute_zscores(results)

        return {
            "total": len(results),
            "outliers": outliers,
            "valid": valid,
            "duplicates": duplicates,
            "zscores": zscores,
            "summary": {
                "corrupt": sum(1 for r in outliers if any("CORRUPT" in x for x in r["reasons"])),
                "too_small": sum(1 for r in outliers if any("TOO_SMALL" in x for x in r["reasons"])),
                "low_quality": sum(1 for r in outliers if any("LOW_QUALITY" in x for x in r["reasons"])),
                "monochrome": sum(1 for r in outliers if any("MONOCHROME" in x for x in r["reasons"])),
                "duplicates": len(duplicates),
            },
        }

    def _compute_zscores(self, results: List[Dict]) -> Dict:
        """
        Compute Z-scores for numeric features to identify statistical outliers.
        Z-score = (x - mean) / std
        |Z| > 3 → statistical outlier (3 standard deviations from mean)
        """
        from scipy import stats

        features = ["width", "height", "color_std", "file_size_kb", "num_keypoints"]
        zscores = {}

        for feat in features:
            values = []
            for r in results:
                v = r["stats"].get(feat)
                if v is not None:
                    values.append(v)

            if len(values) > 3:
                z = np.abs(stats.zscore(values))
                zscores[feat] = {
                    "mean": float(np.mean(values)),
                    "std": float(np.std(values)),
                    "num_outliers": int(np.sum(z > 3)),
                    "threshold": 3.0,
                }

        return zscores


# ------------------------------------------------------------------
# Dataset Builder
# ------------------------------------------------------------------
class DatasetBuilder:
    """
    Organize dataset into train/val/test splits.
    
    Expected input structure:
        raw_dataset/
            authentic/  (JPEG images)
            forged/     (JPEG images)
    
    Output structure:
        dataset/
            train/
                authentic/
                forged/
            val/
                authentic/
                forged/
            test/
                authentic/
                forged/
    
    Split ratio: 70% train, 15% val, 15% test (STRATIFIED)
    
    Why 70/15/15?
    - 70% train: enough data to learn patterns
    - 15% val: used during training for hyperparameter tuning
    - 15% test: completely held-out, only used for final evaluation
      (using test for hyperparameter tuning = data leakage!)
    """

    def __init__(self, train_ratio=0.70, val_ratio=0.15, random_seed=42):
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.test_ratio = 1.0 - train_ratio - val_ratio
        self.random_seed = random_seed

    def build(self, source_dir: str, output_dir: str, preprocessor: ImagePreprocessor = None):
        """Build organized dataset with splits."""
        import random
        random.seed(self.random_seed)
        np.random.seed(self.random_seed)

        classes = ["authentic", "forged"]
        splits = ["train", "val", "test"]

        # Create output directories
        for split in splits:
            for cls in classes:
                os.makedirs(os.path.join(output_dir, split, cls), exist_ok=True)

        stats = {}

        for cls in classes:
            src_dir = os.path.join(source_dir, cls)
            if not os.path.exists(src_dir):
                print(f"Warning: {src_dir} not found, skipping")
                continue

            # Collect all image paths
            paths = []
            for ext in [".jpg", ".jpeg", ".png", ".bmp", ".tiff"]:
                paths.extend(Path(src_dir).glob(f"*{ext}"))
                paths.extend(Path(src_dir).glob(f"*{ext.upper()}"))

            paths = sorted(set(paths))
            random.shuffle(paths)

            n = len(paths)
            n_train = int(n * self.train_ratio)
            n_val = int(n * self.val_ratio)

            split_paths = {
                "train": paths[:n_train],
                "val": paths[n_train:n_train + n_val],
                "test": paths[n_train + n_val:],
            }

            stats[cls] = {s: len(p) for s, p in split_paths.items()}
            stats[cls]["total"] = n

            # Copy/process files
            for split, file_list in split_paths.items():
                for src_path in file_list:
                    dst_path = os.path.join(output_dir, split, cls, src_path.name)
                    if preprocessor:
                        try:
                            preprocessor.standardize_jpeg_quality(str(src_path), dst_path)
                        except Exception:
                            shutil.copy2(str(src_path), dst_path)
                    else:
                        shutil.copy2(str(src_path), dst_path)

        # Save stats
        stats_path = os.path.join(output_dir, "dataset_stats.json")
        with open(stats_path, "w") as f:
            json.dump(stats, f, indent=2)

        print("\nDataset built successfully!")
        print(json.dumps(stats, indent=2))
        return stats


if __name__ == "__main__":
    print("Preprocessor module loaded. Use DatasetBuilder to organize your dataset.")
    print("\nExample:")
    print("  builder = DatasetBuilder()")
    print("  builder.build('raw_dataset/', 'dataset/')")
