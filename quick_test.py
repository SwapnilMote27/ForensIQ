#!/usr/bin/env python3
"""
quick_test.py - Command-line tool to test any image instantly
=============================================================

Usage:
    python quick_test.py path/to/image.jpg
    python quick_test.py path/to/image.jpg --methods ela sift
    python quick_test.py path/to/image.jpg --verbose
    python quick_test.py --batch path/to/folder/

This script can be run WITHOUT a trained CNN model — it will use ELA + SIFT only.
"""

import os
import sys
import argparse
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(__file__))
from src.ela import ELADetector
from src.sift import SIFTCopyMoveDetector
from src.ensemble import ForgeryEnsemble


def print_banner():
    print("""
╔══════════════════════════════════════════════════════════╗
║         ForensIQ — Image Forgery Detection               ║
║         ELA + SIFT Copy-Move + CNN Ensemble              ║
╚══════════════════════════════════════════════════════════╝
""")


def analyze_image(image_path: str, methods: list, verbose: bool = False) -> dict:
    """Run detection on a single image."""
    ela_detector  = ELADetector(quality=90, amplify=20, threshold=0.15)
    sift_detector = SIFTCopyMoveDetector(ratio_threshold=0.75, min_matches=10)
    ensemble      = ForgeryEnsemble(ela_weight=0.30, sift_weight=0.30, cnn_weight=0.40)

    ela_score   = None
    sift_inliers = None
    cnn_prob    = None
    details     = {}

    t_start = time.perf_counter()

    if "ela" in methods:
        try:
            r = ela_detector.analyze(image_path)
            ela_score = r["score"]
            details["ela"] = r
            if verbose:
                print(f"  ELA score: {ela_score:.4f}  ({'SUSPICIOUS' if r['is_forged'] else 'normal'})")
        except Exception as e:
            print(f"  ELA error: {e}")

    if "sift" in methods:
        try:
            r = sift_detector.detect(image_path)
            sift_inliers = r["num_inliers"]
            details["sift"] = r
            if verbose:
                print(f"  SIFT keypoints: {r['num_keypoints']}  inliers: {sift_inliers}  ({'copy-move' if r['is_forged'] else 'clean'})")
        except Exception as e:
            print(f"  SIFT error: {e}")

    if "cnn" in methods:
        try:
            from src.cnn_model import ForgeryDetectionCNN
            import tensorflow as tf
            model_path = os.path.join(os.path.dirname(__file__), "models", "best_model.h5")
            if os.path.exists(model_path):
                cnn_model = ForgeryDetectionCNN()
                cnn_model.load(model_path)
                r = cnn_model.predict_single(image_path)
                cnn_prob = r["forgery_probability"]
                details["cnn"] = r
                if verbose:
                    print(f"  CNN probability: {cnn_prob:.4f}")
            else:
                if verbose:
                    print(f"  CNN model not found at {model_path}, skipping")
        except Exception as e:
            if verbose:
                print(f"  CNN error: {e}")

    # Ensemble
    result = ensemble.predict(
        ela_score=ela_score,
        sift_inliers=sift_inliers,
        cnn_prob=cnn_prob,
    )

    elapsed = (time.perf_counter() - t_start) * 1000
    result["elapsed_ms"] = elapsed
    result["details"] = details
    return result


def format_result(path: str, result: dict) -> str:
    """Format result for terminal output."""
    is_forged = result["is_forged"]
    verdict   = result["verdict"]
    confidence = result["confidence"]
    score     = result["ensemble_score"]
    elapsed   = result.get("elapsed_ms", 0)

    verdict_str = f"⚠  {verdict}" if is_forged else f"✓  {verdict}"
    bar_width   = 30
    filled      = int(bar_width * confidence)
    bar         = "█" * filled + "░" * (bar_width - filled)
    bar_color   = "\033[91m" if is_forged else "\033[92m"
    reset       = "\033[0m"

    lines = [
        f"\n{'─'*60}",
        f"  File: {os.path.basename(path)}",
        f"  {'─'*56}",
        f"  {bar_color}{verdict_str}{reset}",
        f"  Ensemble Score : {score:.4f}",
        f"  Confidence     : {confidence:.2%}  {bar_color}[{bar}]{reset}",
        f"  Time           : {elapsed:.1f} ms",
        f"{'─'*60}",
        f"  {result['explanation']}",
        f"{'─'*60}",
    ]
    return "\n".join(lines)


def main():
    print_banner()
    parser = argparse.ArgumentParser(
        description="ForensIQ — Detect image forgery using ELA, SIFT, and CNN"
    )
    parser.add_argument("image", nargs="?", help="Path to image file")
    parser.add_argument("--batch", metavar="DIR", help="Analyze all images in a directory")
    parser.add_argument(
        "--methods", nargs="+", default=["ela", "sift", "cnn"],
        choices=["ela", "sift", "cnn"],
        help="Detection methods to use (default: ela sift cnn)"
    )
    parser.add_argument("--verbose", action="store_true", help="Show detailed per-method output")
    parser.add_argument("--save-heatmap", action="store_true", help="Save ELA heatmap to disk")
    parser.add_argument("--output-dir", default=".", help="Output directory for heatmaps")
    args = parser.parse_args()

    if not args.image and not args.batch:
        parser.print_help()
        sys.exit(1)

    images = []
    if args.image:
        if not os.path.isfile(args.image):
            print(f"\033[91mFile not found: {args.image}\033[0m")
            sys.exit(1)
        images = [args.image]
    elif args.batch:
        if not os.path.isdir(args.batch):
            print(f"\033[91mDirectory not found: {args.batch}\033[0m")
            sys.exit(1)
        exts = {".jpg", ".jpeg", ".png", ".bmp", ".tiff"}
        images = [str(p) for p in Path(args.batch).rglob("*") if p.suffix.lower() in exts]
        print(f"Found {len(images)} images in {args.batch}")

    if not images:
        print("No images found.")
        sys.exit(1)

    forged_count = 0
    print(f"Methods: {', '.join(args.methods).upper()}\n")

    for path in images:
        if args.verbose:
            print(f"Processing: {path}")
        result = analyze_image(path, args.methods, verbose=args.verbose)
        print(format_result(path, result))

        if result["is_forged"]:
            forged_count += 1

        if args.save_heatmap and "ela" in result["details"]:
            from PIL import Image
            import numpy as np
            heatmap = result["details"]["ela"]["heatmap"]
            hmap_img = Image.fromarray(heatmap)
            os.makedirs(args.output_dir, exist_ok=True)
            out = os.path.join(args.output_dir, f"ela_{Path(path).stem}.jpg")
            hmap_img.save(out)
            print(f"  Heatmap saved: {out}")

    if len(images) > 1:
        print(f"\n{'='*60}")
        print(f"  BATCH SUMMARY")
        print(f"  Total images : {len(images)}")
        print(f"  Forged       : \033[91m{forged_count}\033[0m ({forged_count/len(images)*100:.1f}%)")
        print(f"  Authentic    : \033[92m{len(images)-forged_count}\033[0m")
        print(f"{'='*60}")


if __name__ == "__main__":
    main()
