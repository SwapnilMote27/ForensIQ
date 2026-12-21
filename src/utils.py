"""
utils.py - Shared utility functions
"""
import os
import time
import base64
import hashlib
import io
import numpy as np
from PIL import Image
from functools import wraps


def timer(func):
    """Decorator to time function execution."""
    @wraps(func)
    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        result = func(*args, **kwargs)
        elapsed = (time.perf_counter() - start) * 1000
        print(f"{func.__name__} took {elapsed:.2f}ms")
        return result
    return wrapper


def image_to_base64(image_path: str) -> str:
    """Convert image file to base64 string."""
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def base64_to_image(b64: str) -> Image.Image:
    """Convert base64 string to PIL Image."""
    if "," in b64:
        b64 = b64.split(",")[1]
    return Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")


def compute_file_hash(path: str) -> str:
    """Compute MD5 hash for duplicate detection."""
    hasher = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def is_valid_image(path: str) -> bool:
    """Check if a file is a valid, readable image."""
    try:
        img = Image.open(path)
        img.verify()
        return True
    except Exception:
        return False


def collect_images(directory: str, extensions=None):
    """Recursively collect all image paths in a directory."""
    if extensions is None:
        extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}
    paths = []
    for root, _, files in os.walk(directory):
        for f in files:
            if os.path.splitext(f)[1].lower() in extensions:
                paths.append(os.path.join(root, f))
    return sorted(paths)


def overlay_heatmap(original: np.ndarray, heatmap: np.ndarray, alpha: float = 0.4) -> np.ndarray:
    """Blend heatmap over original image."""
    orig = original.astype(np.float32)
    heat = heatmap.astype(np.float32)
    if orig.shape[:2] != heat.shape[:2]:
        heat_img = Image.fromarray(heat.astype(np.uint8))
        heat_img = heat_img.resize((orig.shape[1], orig.shape[0]))
        heat = np.array(heat_img).astype(np.float32)
    blended = (1 - alpha) * orig + alpha * heat
    return blended.clip(0, 255).astype(np.uint8)


def print_metrics_table(metrics_dict: dict):
    """Pretty-print a metrics comparison table."""
    methods = list(metrics_dict.keys())
    metric_names = ["accuracy", "precision", "recall", "f1", "auc"]
    header = f"{'Method':<14}" + "".join(f"{m.capitalize():>12}" for m in metric_names)
    print("\n" + "="*len(header))
    print("PERFORMANCE METRICS")
    print("="*len(header))
    print(header)
    print("-"*len(header))
    for method in methods:
        row = f"{method:<14}"
        for m in metric_names:
            v = metrics_dict[method].get(m, 0)
            row += f"{v:>12.4f}"
        print(row)
    print("="*len(header))
