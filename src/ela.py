"""
ela.py - Error Level Analysis for Image Forgery Detection
==========================================================

THEORY:
-------
JPEG compression is LOSSY - it discards information during each save.
When you save a JPEG at quality=90, the encoder applies Discrete Cosine Transform
(DCT) to 8x8 pixel blocks, quantizes the DCT coefficients, and discards high-
frequency detail. Each successive save introduces MORE compression artifacts.

Key Insight for Forgery Detection:
- An AUTHENTIC image has UNIFORM compression history (all saved the same number of times)
- A FORGED image has MIXED compression history:
    * Original background: already compressed (low error on re-save)
    * Pasted region: compressed for the first time (high error on re-save)

ELA works by:
1. Taking a JPEG image (the suspect)
2. Re-saving it at a known quality (e.g., 90)
3. Computing pixel-wise difference = original - re-saved
4. Amplifying the difference (multiply by ~20)
5. Bright regions in the ELA image = tampered (higher compression artifact)
"""

import os
import io
import numpy as np
from PIL import Image, ImageChops, ImageEnhance
import matplotlib.pyplot as plt
import matplotlib.cm as cm


class ELADetector:
    """
    Error Level Analysis detector for image forgery.
    
    Parameters:
        quality (int): JPEG quality for re-compression step (default=90)
        amplify (int): Amplification factor for difference visualization (default=20)
        threshold (float): ELA score threshold to classify as forged (default=0.15)
    """

    def __init__(self, quality: int = 90, amplify: int = 20, threshold: float = 0.15):
        self.quality = quality
        self.amplify = amplify
        self.threshold = threshold

    # ------------------------------------------------------------------
    # STEP 1: Load image and ensure it's JPEG (ELA only meaningful on JPEG)
    # ------------------------------------------------------------------
    def load_image(self, image_path: str) -> Image.Image:
        """Load image and convert to RGB."""
        img = Image.open(image_path).convert("RGB")
        return img

    # ------------------------------------------------------------------
    # STEP 2: Re-save at known quality using in-memory buffer
    # ------------------------------------------------------------------
    def _resave_jpeg(self, img: Image.Image) -> Image.Image:
        """
        Re-save image as JPEG at self.quality, then reload.
        Using io.BytesIO avoids writing to disk.
        """
        buffer = io.BytesIO()
        img.save(buffer, "JPEG", quality=self.quality)
        buffer.seek(0)
        recompressed = Image.open(buffer).convert("RGB")
        return recompressed

    # ------------------------------------------------------------------
    # STEP 3: Compute pixel-wise absolute difference
    # ------------------------------------------------------------------
    def _compute_difference(self, original: Image.Image, recompressed: Image.Image) -> Image.Image:
        """
        ImageChops.difference computes |A - B| per channel per pixel.
        Tampered regions had their first compression here → larger difference.
        Authentic regions already compressed → smaller difference.
        """
        diff = ImageChops.difference(original, recompressed)
        return diff

    # ------------------------------------------------------------------
    # STEP 4: Amplify the difference for human visibility
    # ------------------------------------------------------------------
    def _amplify(self, diff_img: Image.Image) -> Image.Image:
        """
        Multiply brightness by amplify factor.
        Without this step, differences are invisible to the human eye.
        """
        enhancer = ImageEnhance.Brightness(diff_img)
        amplified = enhancer.enhance(self.amplify)
        return amplified

    # ------------------------------------------------------------------
    # STEP 5: Compute ELA score (mean brightness of amplified difference)
    # ------------------------------------------------------------------
    def _ela_score(self, diff_array: np.ndarray) -> float:
        """
        Normalize mean pixel value to [0, 1].
        Higher score → more tampering evidence.
        """
        return float(np.mean(diff_array) / 255.0)

    # ------------------------------------------------------------------
    # PUBLIC: Main analysis method
    # ------------------------------------------------------------------
    def analyze(self, image_path: str) -> dict:
        """
        Full ELA pipeline. Returns dict with:
            - ela_image: PIL Image of amplified differences
            - ela_array: numpy array of differences
            - score: float ELA score [0,1]
            - is_forged: bool prediction
            - heatmap: numpy array (colormap applied)
        """
        original = self.load_image(image_path)
        recompressed = self._resave_jpeg(original)
        diff = self._compute_difference(original, recompressed)
        amplified = self._amplify(diff)

        # Convert to numpy for scoring
        diff_array = np.array(diff).astype(np.float32)
        amplified_array = np.array(amplified)

        score = self._ela_score(diff_array)
        is_forged = score > self.threshold

        # Generate heatmap overlay using colormap
        gray_diff = np.mean(diff_array, axis=2)  # collapse channels
        normalized = gray_diff / (gray_diff.max() + 1e-8)
        heatmap = (cm.jet(normalized)[:, :, :3] * 255).astype(np.uint8)

        return {
            "original": original,
            "ela_image": amplified,
            "ela_array": amplified_array,
            "diff_array": diff_array,
            "heatmap": heatmap,
            "score": score,
            "is_forged": is_forged,
        }

    # ------------------------------------------------------------------
    # Visualization
    # ------------------------------------------------------------------
    def visualize(self, image_path: str, save_path: str = None):
        """
        4-panel visualization:
        [Original] [ELA Image] [Heatmap] [Overlay]
        """
        result = self.analyze(image_path)

        fig, axes = plt.subplots(1, 4, figsize=(20, 5))
        fig.suptitle(
            f"ELA Analysis  |  Score: {result['score']:.4f}  |  "
            f"{'⚠ FORGED' if result['is_forged'] else '✓ AUTHENTIC'}",
            fontsize=14,
            fontweight="bold",
            color="red" if result["is_forged"] else "green",
        )

        # Panel 1: Original
        axes[0].imshow(result["original"])
        axes[0].set_title("Original Image")
        axes[0].axis("off")

        # Panel 2: ELA Image (amplified differences)
        axes[1].imshow(result["ela_image"])
        axes[1].set_title(f"ELA (amplify={self.amplify})")
        axes[1].axis("off")

        # Panel 3: Heatmap
        axes[2].imshow(result["heatmap"])
        axes[2].set_title("Error Heatmap (Jet colormap)")
        axes[2].axis("off")

        # Panel 4: Overlay (blend original + heatmap)
        orig_arr = np.array(result["original"])
        overlay = (0.6 * orig_arr + 0.4 * result["heatmap"]).astype(np.uint8)
        axes[3].imshow(overlay)
        axes[3].set_title("Heatmap Overlay")
        axes[3].axis("off")

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.show()
        return result

    # ------------------------------------------------------------------
    # Batch analysis
    # ------------------------------------------------------------------
    def analyze_batch(self, image_paths: list) -> list:
        """Run ELA on a list of image paths. Returns list of result dicts."""
        results = []
        for path in image_paths:
            try:
                r = self.analyze(path)
                r["path"] = path
                results.append(r)
            except Exception as e:
                results.append({"path": path, "error": str(e)})
        return results


# ------------------------------------------------------------------
# Standalone usage
# ------------------------------------------------------------------
if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python ela.py <image_path>")
        sys.exit(1)

    detector = ELADetector(quality=90, amplify=20, threshold=0.15)
    result = detector.visualize(sys.argv[1])
    print(f"ELA Score: {result['score']:.4f}")
    print(f"Verdict:   {'FORGED' if result['is_forged'] else 'AUTHENTIC'}")
