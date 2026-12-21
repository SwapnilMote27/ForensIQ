"""
ensemble.py - Weighted Ensemble Forgery Detection
===================================================

WHY ENSEMBLE?
-------------
Each technique has strengths and weaknesses:
- ELA:  Great for JPEG splicing, poor for PNG or high-quality images
- SIFT: Great for copy-move, blind to splicing from different images
- CNN:  Best overall accuracy, but black-box and slow

Combining them (ensemble) gives:
1. Higher accuracy than any single method
2. Reduced variance (doesn't fail catastrophically on edge cases)
3. Explainability: we know which component flagged the image

Weighting Strategy:
- CNN: 70% weight (highest accuracy, robust to splicing)
- ELA: 20% weight (reliable for JPEG artifacts)
- SIFT: 10% weight (copy-move specialist, but rare in standard datasets)

SOFT vs HARD VOTING:
- Hard voting: each method votes 0/1, majority wins → coarse
- Soft voting: weighted average of probabilities → smoother, better calibrated
We use SOFT voting.

Score Normalization:
- ELA score: already [0,1] (mean error / 255)
- SIFT score: num_inliers → needs sigmoid-like mapping to [0,1]
- CNN score: already [0,1] (sigmoid output)
"""

import numpy as np
from typing import Optional


class ForgeryEnsemble:
    """
    Weighted soft-voting ensemble combining ELA, SIFT, and CNN.
    
    Parameters:
        ela_weight (float): Weight for ELA scores (default=0.20)
        sift_weight (float): Weight for SIFT scores (default=0.10)
        cnn_weight (float): Weight for CNN scores (default=0.70)
        threshold (float): Final ensemble threshold (default=0.50)
    """

    def __init__(
        self,
        ela_weight: float = 0.20,
        sift_weight: float = 0.10,
        cnn_weight: float = 0.70,
        threshold: float = 0.45,
    ):
        self.ela_weight = ela_weight
        self.sift_weight = sift_weight
        self.cnn_weight = cnn_weight
        self.threshold = threshold

        # Validate weights sum to 1
        total = ela_weight + sift_weight + cnn_weight
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"Weights must sum to 1.0, got {total}")

    # ------------------------------------------------------------------
    # Score Normalization
    # ------------------------------------------------------------------
    def _normalize_ela_score(self, ela_score: float) -> float:
        """
        ELA score is already [0, 1] but typically in range [0.05, 0.4].
        Apply sigmoid stretching to make it more decisive.
        """
        # Center at 0.15 (our forgery threshold), scale factor 20
        x = (ela_score - 0.15) * 20
        return 1.0 / (1.0 + np.exp(-x))  # sigmoid

    def _normalize_sift_score(self, num_inliers: int, max_inliers: int = 50) -> float:
        """
        Convert SIFT inlier count to probability [0,1].
        Uses log-scaled normalization: diminishing returns after many inliers.
        
        num_inliers=0  → 0.0 (definitely not copy-move)
        num_inliers=10 → ~0.5 (borderline)
        num_inliers=50 → ~0.9 (strongly forged)
        """
        if num_inliers == 0:
            return 0.0
        x = num_inliers / 10.0  # scale by min_matches threshold
        return 1.0 / (1.0 + np.exp(-(x - 1.0) * 2.0))  # sigmoid centered at 10

    def _normalize_cnn_score(self, cnn_prob: float) -> float:
        """CNN output is already sigmoid probability [0,1]."""
        return float(np.clip(cnn_prob, 0.0, 1.0))

    # ------------------------------------------------------------------
    # Ensemble Decision
    # ------------------------------------------------------------------
    def predict(
        self,
        ela_score: Optional[float] = None,
        sift_inliers: Optional[int] = None,
        cnn_prob: Optional[float] = None,
    ) -> dict:
        """
        Compute weighted ensemble score and final verdict.
        
        Any of the three scores can be None (detector unavailable).
        Weights are re-normalized to exclude missing detectors.
        
        Returns:
            ensemble_score: float [0,1]
            is_forged: bool
            confidence: float [0,1]
            component_scores: dict of individual normalized scores
            explanation: human-readable explanation
        """
        weights = []
        scores = []
        components = {}

        if ela_score is not None:
            norm_ela = self._normalize_ela_score(ela_score)
            weights.append(self.ela_weight)
            scores.append(norm_ela)
            components["ela"] = {"raw": ela_score, "normalized": norm_ela}

        if sift_inliers is not None:
            norm_sift = self._normalize_sift_score(sift_inliers)
            weights.append(self.sift_weight)
            scores.append(norm_sift)
            components["sift"] = {"raw": sift_inliers, "normalized": norm_sift}

        if cnn_prob is not None:
            norm_cnn = self._normalize_cnn_score(cnn_prob)
            weights.append(self.cnn_weight)
            scores.append(norm_cnn)
            components["cnn"] = {"raw": cnn_prob, "normalized": norm_cnn}

        if not scores:
            raise ValueError("At least one detector score must be provided")

        # Re-normalize weights for available detectors
        total_weight = sum(weights)
        normalized_weights = [w / total_weight for w in weights]

        # Weighted sum
        ensemble_score = sum(w * s for w, s in zip(normalized_weights, scores))

        is_forged = ensemble_score >= self.threshold
        confidence = ensemble_score if is_forged else (1.0 - ensemble_score)

        # Human-readable explanation
        explanation = self._explain(components, ensemble_score, is_forged)

        return {
            "ensemble_score": ensemble_score,
            "is_forged": is_forged,
            "confidence": confidence,
            "verdict": "FORGED" if is_forged else "AUTHENTIC",
            "component_scores": components,
            "explanation": explanation,
        }

    def _explain(self, components: dict, score: float, is_forged: bool) -> str:
        """Generate natural language explanation of the decision."""
        lines = []
        if "ela" in components:
            ela_n = components["ela"]["normalized"]
            lines.append(
                f"ELA: {'high' if ela_n > 0.5 else 'low'} compression inconsistency ({ela_n:.2%})"
            )
        if "sift" in components:
            sift_n = components["sift"]["normalized"]
            lines.append(
                f"SIFT: {'detected' if sift_n > 0.5 else 'no'} copy-move pattern ({components['sift']['raw']} inliers)"
            )
        if "cnn" in components:
            cnn_n = components["cnn"]["normalized"]
            lines.append(
                f"CNN: {cnn_n:.2%} forgery probability"
            )

        verdict = f"VERDICT: {'⚠ IMAGE IS LIKELY FORGED' if is_forged else '✓ IMAGE APPEARS AUTHENTIC'} (score={score:.3f})"
        return "\n".join(lines + [verdict])

    # ------------------------------------------------------------------
    # Full pipeline: run all detectors on a single image
    # ------------------------------------------------------------------
    def analyze_image(
        self,
        image_path: str,
        ela_detector=None,
        sift_detector=None,
        cnn_model=None,
    ) -> dict:
        """
        Run all available detectors on an image and combine results.
        
        Pass detector objects:
            ela_detector: ELADetector instance (from ela.py)
            sift_detector: SIFTCopyMoveDetector instance (from sift.py)
            cnn_model: ForgeryDetectionCNN instance (from cnn_model.py)
        """
        results = {"image_path": image_path, "detector_results": {}}

        ela_score = None
        sift_inliers = None
        cnn_prob = None

        # Run ELA
        if ela_detector is not None:
            try:
                ela_result = ela_detector.analyze(image_path)
                ela_score = ela_result["score"]
                results["detector_results"]["ela"] = ela_result
            except Exception as e:
                results["detector_results"]["ela_error"] = str(e)

        # Run SIFT
        if sift_detector is not None:
            try:
                sift_result = sift_detector.detect(image_path)
                sift_inliers = sift_result["num_inliers"]
                results["detector_results"]["sift"] = sift_result
            except Exception as e:
                results["detector_results"]["sift_error"] = str(e)

        # Run CNN
        if cnn_model is not None:
            try:
                cnn_result = cnn_model.predict_single(image_path)
                cnn_prob = cnn_result["forgery_probability"]
                results["detector_results"]["cnn"] = cnn_result
            except Exception as e:
                results["detector_results"]["cnn_error"] = str(e)

        # Ensemble
        ensemble = self.predict(
            ela_score=ela_score,
            sift_inliers=sift_inliers,
            cnn_prob=cnn_prob,
        )
        results["ensemble"] = ensemble

        return results


# ------------------------------------------------------------------
# Batch evaluation and comparison
# ------------------------------------------------------------------
class EnsembleEvaluator:
    """Evaluate ensemble performance on a labeled dataset."""

    def __init__(self, ensemble: ForgeryEnsemble):
        self.ensemble = ensemble

    def evaluate(self, image_paths: list, labels: list, 
                 ela_detector=None, sift_detector=None, cnn_model=None) -> dict:
        """
        Run ensemble on all images and compute metrics.
        
        labels: list of 0 (authentic) or 1 (forged)
        """
        from sklearn.metrics import (
            accuracy_score, precision_score, recall_score,
            f1_score, roc_auc_score, confusion_matrix
        )

        y_true = []
        y_pred = []
        y_scores = []

        for path, label in zip(image_paths, labels):
            try:
                result = self.ensemble.analyze_image(
                    path, ela_detector, sift_detector, cnn_model
                )
                score = result["ensemble"]["ensemble_score"]
                pred = int(result["ensemble"]["is_forged"])
                y_true.append(label)
                y_pred.append(pred)
                y_scores.append(score)
            except Exception as e:
                print(f"Error on {path}: {e}")

        y_true = np.array(y_true)
        y_pred = np.array(y_pred)
        y_scores = np.array(y_scores)

        return {
            "accuracy": accuracy_score(y_true, y_pred),
            "precision": precision_score(y_true, y_pred, zero_division=0),
            "recall": recall_score(y_true, y_pred, zero_division=0),
            "f1": f1_score(y_true, y_pred, zero_division=0),
            "auc": roc_auc_score(y_true, y_scores),
            "confusion_matrix": confusion_matrix(y_true, y_pred),
        }


if __name__ == "__main__":
    # Test ensemble with dummy scores using the NEW weights
    ensemble = ForgeryEnsemble(ela_weight=0.20, sift_weight=0.10, cnn_weight=0.70)

    # Simulate a forged image
    result = ensemble.predict(ela_score=0.25, sift_inliers=15, cnn_prob=0.82)
    print("Forged image simulation:")
    print(result["explanation"])
    print(f"Ensemble Score: {result['ensemble_score']:.4f}\n")

    # Simulate authentic image
    result2 = ensemble.predict(ela_score=0.08, sift_inliers=2, cnn_prob=0.12)
    print("Authentic image simulation:")
    print(result2["explanation"])
    print(f"Ensemble Score: {result2['ensemble_score']:.4f}")