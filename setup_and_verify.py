#!/usr/bin/env python3
"""
setup_and_verify.py - Verify all dependencies and project structure
====================================================================

Run this FIRST before anything else:
    python setup_and_verify.py

This script:
1. Checks all required Python packages are installed
2. Verifies OpenCV has SIFT (needs opencv-contrib-python)
3. Checks TensorFlow/GPU availability
4. Prints the complete project structure
5. Runs a quick self-test with a synthetic image
"""

import sys
import os

BOLD  = "\033[1m"
GREEN = "\033[92m"
RED   = "\033[91m"
YELLOW= "\033[93m"
RESET = "\033[0m"

def check(name, ok, detail=""):
    status = f"{GREEN}✓{RESET}" if ok else f"{RED}✗{RESET}"
    print(f"  {status} {name:40s} {detail}")
    return ok


def run_checks():
    print(f"\n{BOLD}ForensIQ — Setup Verification{RESET}")
    print("="*60)

    all_ok = True

    # ── Python version ──
    pver = sys.version_info
    ok = pver >= (3, 8)
    all_ok &= check(f"Python {pver.major}.{pver.minor}.{pver.micro}", ok,
                    "(need 3.8+)" if not ok else "")

    # ── Core packages ──
    print(f"\n{BOLD}Core Packages:{RESET}")
    packages = [
        ("numpy",        "numpy"),
        ("pandas",       "pandas"),
        ("PIL",          "Pillow"),
        ("cv2",          "opencv-contrib-python"),
        ("sklearn",      "scikit-learn"),
        ("matplotlib",   "matplotlib"),
        ("seaborn",      "seaborn"),
        ("scipy",        "scipy"),
    ]
    for mod, pkg in packages:
        try:
            m = __import__(mod)
            ver = getattr(m, "__version__", "?")
            all_ok &= check(pkg, True, f"v{ver}")
        except ImportError:
            all_ok &= check(pkg, False, f"→ pip install {pkg}")

    # ── TensorFlow ──
    print(f"\n{BOLD}Deep Learning:{RESET}")
    try:
        import tensorflow as tf
        ver = tf.__version__
        ok = True
        all_ok &= check("tensorflow", ok, f"v{ver}")

        gpus = tf.config.list_physical_devices("GPU")
        check("GPU available", len(gpus) > 0,
              f"{len(gpus)} GPU(s)" if gpus else "(CPU only — training will be slow)")
    except ImportError:
        all_ok &= check("tensorflow", False, "→ pip install tensorflow")

    # ── OpenCV SIFT ──
    print(f"\n{BOLD}OpenCV SIFT Check:{RESET}")
    try:
        import cv2
        sift = cv2.SIFT_create()
        all_ok &= check("cv2.SIFT_create()", True, f"OpenCV {cv2.__version__}")
    except AttributeError:
        all_ok &= check("cv2.SIFT_create()", False,
                        "→ pip uninstall opencv-python && pip install opencv-contrib-python")

    # ── Flask ──
    print(f"\n{BOLD}API:{RESET}")
    try:
        import flask
        all_ok &= check("flask", True, f"v{flask.__version__}")
    except ImportError:
        all_ok &= check("flask", False, "→ pip install flask flask-cors")

    try:
        from flask_cors import CORS
        check("flask-cors", True)
    except ImportError:
        all_ok &= check("flask-cors", False, "→ pip install flask-cors")

    # ── Project files ──
    print(f"\n{BOLD}Project Files:{RESET}")
    base = os.path.dirname(__file__)
    files = [
        "src/ela.py",
        "src/sift.py",
        "src/cnn_model.py",
        "src/ensemble.py",
        "src/preprocess.py",
        "src/visualize.py",
        "src/utils.py",
        "src/__init__.py",
        "api/app.py",
        "frontend/index.html",
        "requirements.txt",
        "README.md",
    ]
    for f in files:
        path = os.path.join(base, f)
        ok = os.path.isfile(path)
        size = f"{os.path.getsize(path)//1024}KB" if ok else ""
        all_ok &= check(f, ok, size)

    # ── Quick functional test ──
    print(f"\n{BOLD}Functional Self-Test (synthetic image):{RESET}")
    try:
        import numpy as np
        from PIL import Image
        import tempfile, io

        # Create a synthetic "forged" image
        arr = np.random.randint(50, 200, (400, 400, 3), dtype=np.uint8)
        arr[100:200, 100:200] = 255  # bright patch = "tampered region"
        img = Image.fromarray(arr)

        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as f:
            tmp_path = f.name
            img.save(tmp_path, "JPEG", quality=85)

        # Test ELA
        sys.path.insert(0, base)
        from src.ela import ELADetector
        ela = ELADetector()
        result = ela.analyze(tmp_path)
        check("ELA.analyze()", "score" in result and "heatmap" in result,
              f"score={result.get('score', '?'):.4f}")

        # Test SIFT
        from src.sift import SIFTCopyMoveDetector
        sift = SIFTCopyMoveDetector()
        sift_result = sift.detect(tmp_path)
        check("SIFT.detect()", "num_keypoints" in sift_result,
              f"keypoints={sift_result.get('num_keypoints', '?')}")

        # Test Ensemble
        from src.ensemble import ForgeryEnsemble
        ens = ForgeryEnsemble()
        ens_result = ens.predict(ela_score=0.20, sift_inliers=5, cnn_prob=0.75)
        check("Ensemble.predict()", "ensemble_score" in ens_result,
              f"score={ens_result.get('ensemble_score', '?'):.4f}")

        os.unlink(tmp_path)

    except Exception as e:
        all_ok &= check("Functional test", False, str(e))

    # ── Summary ──
    print(f"\n{'='*60}")
    if all_ok:
        print(f"{GREEN}{BOLD}✓ All checks passed! You're ready to run ForensIQ.{RESET}")
        print(f"\nNext steps:")
        print(f"  1. Download CASIA v2.0 dataset → organize in raw_dataset/")
        print(f"  2. Run: python setup_and_verify.py  (this file)")
        print(f"  3. Train model: python src/cnn_model.py --train_dir dataset/train ...")
        print(f"  4. Start API:   python api/app.py")
        print(f"  5. Open frontend: cd frontend && python -m http.server 8080")
        print(f"  6. Test image:  python quick_test.py path/to/image.jpg")
    else:
        print(f"{RED}{BOLD}✗ Some checks failed. Fix the issues above and re-run.{RESET}")
        print(f"\nQuick fix:")
        print(f"  pip install -r requirements.txt")
        print(f"  pip install opencv-contrib-python  # if SIFT fails")
    print()


# ── Project tree ──
def print_tree():
    print(f"\n{BOLD}Project Structure:{RESET}")
    tree = """
image-forgery-detector/
├── README.md                    ← Full documentation + viva Q&A
├── requirements.txt             ← All dependencies
├── Dockerfile                   ← Docker deployment
├── .gitignore
├── quick_test.py                ← CLI tool: python quick_test.py image.jpg
├── setup_and_verify.py          ← This file
├── gradio_app.py                ← HuggingFace Spaces deployment
│
├── src/
│   ├── __init__.py
│   ├── ela.py                   ← Error Level Analysis
│   ├── sift.py                  ← SIFT Copy-Move Detection
│   ├── cnn_model.py             ← ResNet50+VGG16 CNN
│   ├── ensemble.py              ← Weighted Ensemble (30%+30%+40%)
│   ├── preprocess.py            ← Dataset prep, EXIF, outlier detection
│   ├── visualize.py             ← All plots and statistics
│   └── utils.py                 ← Shared helpers
│
├── api/
│   └── app.py                   ← Flask REST API (POST /detect)
│
├── frontend/
│   └── index.html               ← Dark-themed UI (all-in-one)
│
├── notebooks/
│   └── training.ipynb           ← Complete training walkthrough
│
├── postman_collection.json      ← 8 pre-written API tests
│
├── models/                      ← Saved after training
│   └── best_model.h5
│
├── dataset/                     ← Created by DatasetBuilder
│   ├── train/ val/ test/
│
└── plots/                       ← Generated by visualize.py
    ├── class_distribution.png
    ├── dimension_distributions.png
    ├── keypoint_distribution.png
    ├── correlation_heatmap.png
    ├── ela_score_distribution.png
    ├── model_comparison.png
    ├── roc_curves.png
    └── confusion_matrices.png
"""
    print(tree)


if __name__ == "__main__":
    print_tree()
    run_checks()
