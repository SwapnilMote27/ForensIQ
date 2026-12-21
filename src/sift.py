"""
sift.py - SIFT-Based Copy-Move Forgery Detection
==================================================

THEORY:
-------
Copy-Move forgery: A region of an image is COPIED and PASTED elsewhere in the
same image (often to hide or duplicate an object).

Detection Strategy:
- SIFT (Scale-Invariant Feature Transform) finds KEYPOINTS in an image.
  Keypoints are distinctive points (corners, edges, blobs) described by a
  128-dimensional feature vector called a DESCRIPTOR.
  
- SIFT is scale + rotation invariant: the same physical point gets the same
  descriptor regardless of zoom or rotation → copied regions produce matching
  descriptors even if slightly transformed.

Algorithm Pipeline:
  1. Convert image to grayscale
  2. Detect SIFT keypoints + descriptors
  3. Match descriptors to themselves (within same image)
  4. Apply Lowe's Ratio Test to filter bad matches
  5. Filter out same-location matches (a point shouldn't match itself)
  6. Apply RANSAC to estimate geometric transformation (homography)
  7. If sufficient inlier matches exist → copy-move detected

Lowe's Ratio Test (threshold=0.75):
- For each keypoint, SIFT finds the 2 nearest matches: best & second-best
- If best_distance / second_best_distance < 0.75 → DISTINCTIVE match (keep)
- If ratio >= 0.75 → AMBIGUOUS match (discard)
- Why 0.75? Empirically validated by Lowe to give best precision/recall tradeoff
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
from typing import Tuple, List, Optional


class SIFTCopyMoveDetector:
    """
    Detects copy-move forgery using SIFT feature matching.
    
    Parameters:
        ratio_threshold (float): Lowe's ratio test threshold (default=0.75)
        min_matches (int): Minimum matches to flag as forged (default=10)
        ransac_threshold (float): RANSAC reprojection error threshold (default=5.0)
        contrast_threshold (float): SIFT contrast threshold (default=0.04)
        edge_threshold (float): SIFT edge threshold (default=10)
        sigma (float): Gaussian blur sigma for SIFT (default=1.6)
    """

    def __init__(
        self,
        ratio_threshold: float = 0.75,
        min_matches: int = 10,
        ransac_threshold: float = 5.0,
        contrast_threshold: float = 0.04,
        edge_threshold: float = 10,
        sigma: float = 1.6,
    ):
        self.ratio_threshold = ratio_threshold
        self.min_matches = min_matches
        self.ransac_threshold = ransac_threshold

        # Initialize SIFT detector
        # contrastThreshold: higher = fewer but stronger keypoints
        # edgeThreshold: higher = more keypoints near edges
        # sigma: scale of Gaussian, controls the scale-space pyramid step
        self.sift = cv2.SIFT_create(
            contrastThreshold=contrast_threshold,
            edgeThreshold=edge_threshold,
            sigma=sigma,
        )

        # FLANN (Fast Library for Approximate Nearest Neighbors) matcher
        # Much faster than brute-force for 128-dim SIFT descriptors
        FLANN_INDEX_KDTREE = 1
        index_params = {"algorithm": FLANN_INDEX_KDTREE, "trees": 5}
        search_params = {"checks": 50}
        self.flann = cv2.FlannBasedMatcher(index_params, search_params)

    # ------------------------------------------------------------------
    # STEP 1: Extract SIFT features
    # ------------------------------------------------------------------
    def extract_features(self, image: np.ndarray) -> Tuple[list, np.ndarray]:
        """
        Extract SIFT keypoints and descriptors from grayscale image.
        
        Returns:
            keypoints: list of cv2.KeyPoint objects
            descriptors: np.ndarray of shape (N, 128) - float32
        """
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
        keypoints, descriptors = self.sift.detectAndCompute(gray, None)
        return keypoints, descriptors

    # ------------------------------------------------------------------
    # STEP 2: Match descriptors (self-matching for copy-move)
    # ------------------------------------------------------------------
    def match_descriptors(self, descriptors: np.ndarray) -> List:
        """
        Match descriptors against themselves to find copied regions.
        k=2 finds 2 nearest neighbors for Lowe's ratio test.
        """
        if descriptors is None or len(descriptors) < 2:
            return []
        matches = self.flann.knnMatch(descriptors, descriptors, k=2)
        return matches

    # ------------------------------------------------------------------
    # STEP 3: Lowe's Ratio Test
    # ------------------------------------------------------------------
    def apply_ratio_test(self, matches: List, keypoints: list) -> List:
        """
        Filter matches using Lowe's ratio test.
        
        Keep match only if:
        1. best_distance / second_best_distance < ratio_threshold (distinctive)
        2. The two matched keypoints are NOT the same (different spatial location)
           This prevents a keypoint from matching itself.
        """
        good_matches = []
        for match_pair in matches:
            if len(match_pair) < 2:
                continue
            m, n = match_pair  # m=best match, n=second best

            # Ratio test: match is good if it's clearly closer than the second
            if m.distance < self.ratio_threshold * n.distance:
                # Spatial filter: the two keypoints must be far enough apart
                pt1 = np.array(keypoints[m.queryIdx].pt)
                pt2 = np.array(keypoints[m.trainIdx].pt)
                dist = np.linalg.norm(pt1 - pt2)
                if dist > 10:  # at least 10 pixels apart
                    good_matches.append(m)

        return good_matches

    # ------------------------------------------------------------------
    # STEP 4: RANSAC for homography estimation
    # ------------------------------------------------------------------
    def apply_ransac(
        self, keypoints: list, good_matches: List
    ) -> Tuple[Optional[np.ndarray], List, List]:
        """
        RANSAC (Random Sample Consensus) estimates a geometric transformation
        (homography) between the matched regions, while filtering outliers.
        
        Why needed:
        - Some good_matches pass ratio test but are still wrong (false positives)
        - RANSAC repeatedly samples 4 random matches, fits homography, counts
          "inliers" (matches consistent with that transformation)
        - Final homography is from the sample with most inliers
        
        Returns:
            H: 3x3 homography matrix (None if failed)
            src_pts: inlier source points
            dst_pts: inlier destination points
        """
        if len(good_matches) < 4:
            return None, [], []

        src_pts = np.float32([keypoints[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
        dst_pts = np.float32([keypoints[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)

        H, mask = cv2.findHomography(
            src_pts, dst_pts, cv2.RANSAC, self.ransac_threshold
        )

        if H is None or mask is None:
            return None, [], []

        inlier_src = src_pts[mask.ravel() == 1]
        inlier_dst = dst_pts[mask.ravel() == 1]

        return H, inlier_src, inlier_dst

    # ------------------------------------------------------------------
    # PUBLIC: Main detection
    # ------------------------------------------------------------------
    def detect(self, image_path: str) -> dict:
        """
        Full copy-move detection pipeline.
        
        Returns dict with:
            - keypoints: list of keypoints
            - num_keypoints: total keypoints found
            - num_good_matches: matches after ratio test
            - num_inliers: matches after RANSAC
            - is_forged: bool
            - confidence: float [0,1]
            - homography: H matrix (or None)
            - match_image: visualization numpy array
        """
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Cannot read image: {image_path}")

        # Step 1: Extract SIFT features
        keypoints, descriptors = self.extract_features(image)

        if descriptors is None or len(keypoints) < 10:
            return {
                "num_keypoints": len(keypoints) if keypoints else 0,
                "num_good_matches": 0,
                "num_inliers": 0,
                "is_forged": False,
                "confidence": 0.0,
                "homography": None,
                "message": "Too few keypoints for analysis",
            }

        # Step 2: Match
        matches = self.match_descriptors(descriptors)

        # Step 3: Ratio test
        good_matches = self.apply_ratio_test(matches, keypoints)

        # Step 4: RANSAC
        H, src_pts, dst_pts = self.apply_ransac(keypoints, good_matches)

        num_inliers = len(src_pts)
        is_forged = num_inliers >= self.min_matches

        # Confidence: sigmoid-like mapping of inlier count
        confidence = min(1.0, num_inliers / (self.min_matches * 2))

        # Visualize matches
        match_img = self._draw_matches(image, keypoints, good_matches, src_pts, dst_pts)

        return {
            "image": image,
            "keypoints": keypoints,
            "num_keypoints": len(keypoints),
            "num_good_matches": len(good_matches),
            "num_inliers": num_inliers,
            "is_forged": is_forged,
            "confidence": confidence,
            "homography": H,
            "src_pts": src_pts,
            "dst_pts": dst_pts,
            "match_image": match_img,
        }

    # ------------------------------------------------------------------
    # Visualization
    # ------------------------------------------------------------------
    def _draw_matches(self, image, keypoints, good_matches, src_pts, dst_pts):
        """Draw matching lines between copied regions."""
        # Draw all keypoints
        kp_img = cv2.drawKeypoints(
            image.copy(),
            keypoints,
            None,
            flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS,
        )

        # Draw inlier connections as colored lines
        result = kp_img.copy()
        if len(src_pts) > 0 and len(dst_pts) > 0:
            for i in range(len(src_pts)):
                pt1 = tuple(src_pts[i][0].astype(int))
                pt2 = tuple(dst_pts[i][0].astype(int))
                color = (0, 255, 0)  # Green for inlier match
                cv2.line(result, pt1, pt2, color, 1, cv2.LINE_AA)
                cv2.circle(result, pt1, 4, (255, 0, 0), -1)  # Blue: source
                cv2.circle(result, pt2, 4, (0, 0, 255), -1)  # Red: destination

        return result

    def visualize(self, image_path: str, save_path: str = None):
        """3-panel visualization: original | keypoints | matches"""
        result = self.detect(image_path)

        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        verdict = "⚠ COPY-MOVE DETECTED" if result["is_forged"] else "✓ NO COPY-MOVE"
        color = "red" if result["is_forged"] else "green"

        fig.suptitle(
            f"SIFT Copy-Move Analysis  |  "
            f"Keypoints: {result['num_keypoints']}  |  "
            f"Inliers: {result['num_inliers']}  |  {verdict}",
            fontsize=13,
            fontweight="bold",
            color=color,
        )

        axes[0].imshow(cv2.cvtColor(result["image"], cv2.COLOR_BGR2RGB))
        axes[0].set_title("Original Image")
        axes[0].axis("off")

        axes[1].imshow(cv2.cvtColor(result["match_image"], cv2.COLOR_BGR2RGB))
        axes[1].set_title(
            f"SIFT Matches\nGreen lines = inlier pairs (copied regions)\n"
            f"Good matches: {result['num_good_matches']} → Inliers: {result['num_inliers']}"
        )
        axes[1].axis("off")

        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.show()
        return result


# ------------------------------------------------------------------
# Hyperparameter search for SIFT
# ------------------------------------------------------------------
class SIFTHyperparamSearch:
    """Grid search for optimal SIFT parameters."""

    def run(self, image_paths: list, labels: list):
        """
        Grid search over SIFT parameters.
        
        Parameters to tune:
        - ratio_threshold: controls Lowe's test strictness
        - min_matches: minimum matches to call forged
        - contrast_threshold: SIFT keypoint sensitivity
        - edge_threshold: SIFT edge stability
        """
        from itertools import product
        from sklearn.metrics import f1_score

        param_grid = {
            "ratio_threshold": [0.65, 0.70, 0.75, 0.80],
            "min_matches": [5, 10, 15, 20],
            "contrast_threshold": [0.03, 0.04, 0.05],
        }

        best_f1 = 0
        best_params = {}

        combos = list(product(*param_grid.values()))
        keys = list(param_grid.keys())

        for combo in combos:
            params = dict(zip(keys, combo))
            detector = SIFTCopyMoveDetector(**params)
            preds = []
            for path in image_paths:
                try:
                    r = detector.detect(path)
                    preds.append(int(r["is_forged"]))
                except Exception:
                    preds.append(0)

            f1 = f1_score(labels, preds, zero_division=0)
            if f1 > best_f1:
                best_f1 = f1
                best_params = params

        return best_params, best_f1


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python sift.py <image_path>")
        sys.exit(1)

    detector = SIFTCopyMoveDetector()
    result = detector.visualize(sys.argv[1])
    print(f"Keypoints:    {result['num_keypoints']}")
    print(f"Good Matches: {result['num_good_matches']}")
    print(f"Inliers:      {result['num_inliers']}")
    print(f"Verdict:      {'FORGED' if result['is_forged'] else 'AUTHENTIC'}")
    print(f"Confidence:   {result['confidence']:.2%}")
