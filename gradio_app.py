"""
gradio_app.py - Standalone Gradio Interface for HuggingFace Spaces
"""

import os
import io
import tempfile
import numpy as np
from PIL import Image
import gradio as gr
import cv2

# ============== ELA DETECTOR ==============
class ELADetector:
    def __init__(self, quality=90, amplify=20, threshold=0.15):
        self.quality = quality
        self.amplify = amplify
        self.threshold = threshold

    def analyze(self, image_path):
        original = Image.open(image_path).convert("RGB")
        buffer = io.BytesIO()
        original.save(buffer, "JPEG", quality=self.quality)
        buffer.seek(0)
        recompressed = Image.open(buffer).convert("RGB")
        
        diff_array = np.abs(np.array(original).astype(np.float32) - np.array(recompressed).astype(np.float32))
        score = float(np.mean(diff_array) / 255.0)
        
        amplified = np.clip(diff_array * self.amplify, 0, 255).astype(np.uint8)
        
        # Generate heatmap
        gray_diff = np.mean(diff_array, axis=2)
        normalized = gray_diff / (gray_diff.max() + 1e-8)
        import matplotlib.cm as cm
        heatmap = (cm.jet(normalized)[:, :, :3] * 255).astype(np.uint8)
        
        return {
            "score": score,
            "is_forged": score > self.threshold,
            "heatmap": heatmap,
            "ela_image": amplified
        }

# ============== SIFT DETECTOR ==============
class SIFTCopyMoveDetector:
    def __init__(self, ratio_threshold=0.75, min_matches=10):
        self.ratio_threshold = ratio_threshold
        self.min_matches = min_matches
        self.sift = cv2.SIFT_create()

    def detect(self, image_path):
        image = cv2.imread(image_path)
        if image is None:
            return {"num_inliers": 0, "is_forged": False, "confidence": 0.0}
        
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        keypoints, descriptors = self.sift.detectAndCompute(gray, None)
        
        if descriptors is None or len(keypoints) < 10:
            return {"num_inliers": 0, "is_forged": False, "confidence": 0.0}
        
        # FLANN Matcher
        FLANN_INDEX_KDTREE = 1
        index_params = {"algorithm": FLANN_INDEX_KDTREE, "trees": 5}
        search_params = {"checks": 50}
        flann = cv2.FlannBasedMatcher(index_params, search_params)
        
        matches = flann.knnMatch(descriptors, descriptors, k=2)
        
        good_matches = []
        for match_pair in matches:
            if len(match_pair) < 2:
                continue
            m, n = match_pair
            if m.distance < self.ratio_threshold * n.distance:
                pt1 = np.array(keypoints[m.queryIdx].pt)
                pt2 = np.array(keypoints[m.trainIdx].pt)
                if np.linalg.norm(pt1 - pt2) > 10:
                    good_matches.append(m)
        
        num_inliers = len(good_matches)
        is_forged = num_inliers >= self.min_matches
        confidence = min(1.0, num_inliers / (self.min_matches * 2))
        
        return {
            "num_inliers": num_inliers,
            "is_forged": is_forged,
            "confidence": confidence
        }

# ============== ENSEMBLE ==============
class ForgeryEnsemble:
    def __init__(self, ela_weight=0.50, sift_weight=0.50, cnn_weight=0.00, threshold=0.50):
        self.ela_weight = ela_weight
        self.sift_weight = sift_weight
        self.cnn_weight = cnn_weight
        self.threshold = threshold

    def predict(self, ela_score=None, sift_inliers=None, cnn_prob=None):
        scores = []
        weights = []
        
        if ela_score is not None:
            norm_ela = 1.0 / (1.0 + np.exp(-(ela_score - 0.15) * 20))
            scores.append(norm_ela)
            weights.append(self.ela_weight)
        
        if sift_inliers is not None:
            x = sift_inliers / 10.0
            norm_sift = 1.0 / (1.0 + np.exp(-(x - 1.0) * 2.0))
            scores.append(norm_sift)
            weights.append(self.sift_weight)
        
        if cnn_prob is not None and self.cnn_weight > 0:
            scores.append(cnn_prob)
            weights.append(self.cnn_weight)
        
        if not scores:
            return {"ensemble_score": 0.5, "is_forged": False, "confidence": 0.5}
        
        total_weight = sum(weights)
        normalized_weights = [w / total_weight for w in weights]
        ensemble_score = sum(w * s for w, s in zip(normalized_weights, scores))
        
        is_forged = ensemble_score >= self.threshold
        confidence = ensemble_score if is_forged else (1.0 - ensemble_score)
        
        return {
            "ensemble_score": ensemble_score,
            "is_forged": is_forged,
            "confidence": confidence,
            "verdict": "FORGED" if is_forged else "AUTHENTIC"
        }

# ============== INITIALIZE DETECTORS ==============
ela_detector = ELADetector(quality=90, amplify=20, threshold=0.15)
sift_detector = SIFTCopyMoveDetector(ratio_threshold=0.75, min_matches=10)
ensemble = ForgeryEnsemble(ela_weight=0.20, sift_weight=0.20, cnn_weight=0.60, threshold=0.40)

# ============== MAIN DETECTION FUNCTION ==============
def detect_forgery(image):
    if image is None:
        return "No image provided", None, "Please upload an image.", ""
    
    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as f:
        temp_path = f.name
        image.save(temp_path, "JPEG", quality=90)
    
    try:
        # ELA
        ela_result = ela_detector.analyze(temp_path)
        ela_score = ela_result["score"]
        ela_img = Image.fromarray(ela_result["heatmap"])
        
        # SIFT
        sift_result = sift_detector.detect(temp_path)
        sift_inliers = sift_result["num_inliers"]
        
        # Ensemble
        result = ensemble.predict(ela_score=ela_score, sift_inliers=sift_inliers, cnn_prob=None)
        
        verdict = f"{'⚠️ FORGED' if result['is_forged'] else '✅ AUTHENTIC'}"
        
        score_text = f"""Component Scores:
- ELA Score: {ela_score:.4f} ({'SUSPICIOUS' if ela_result['is_forged'] else 'Normal'})
- SIFT Inliers: {sift_inliers} ({'Copy-move detected' if sift_result['is_forged'] else 'No copy-move'})

Ensemble Score: {result['ensemble_score']:.4f}
Confidence: {result['confidence']:.2%}"""
        
        explanation = f"""Analysis Results:
- ELA: {'High' if ela_result['is_forged'] else 'Low'} compression inconsistency ({ela_score:.2%})
- SIFT: {'Detected' if sift_result['is_forged'] else 'No'} copy-move pattern ({sift_inliers} inliers)

VERDICT: {verdict} (score={result['ensemble_score']:.3f})"""
        
        return verdict, ela_img, score_text, explanation
        
    finally:
        os.unlink(temp_path)

# ============== GRADIO INTERFACE ==============
with gr.Blocks(title="ForensIQ - Image Forgery Detector", theme=gr.themes.Soft(primary_hue="cyan")) as demo:
    gr.Markdown("""
    # 🔬 ForensIQ — Image Forgery Detection
    
    Upload an image to analyze it for tampering using:
    - **ELA** (Error Level Analysis) — detects JPEG compression inconsistencies
    - **SIFT** (Scale-Invariant Feature Transform) — detects copy-move regions
    - **Ensemble** — weighted combination of both detectors
    """)
    
    with gr.Row():
        with gr.Column(scale=1):
            input_image = gr.Image(type="pil", label="Upload Image")
            analyze_btn = gr.Button("🔍 Analyze", variant="primary", size="lg")
        
        with gr.Column(scale=1):
            verdict_output = gr.Textbox(label="Verdict", lines=2, interactive=False)
            score_output = gr.Textbox(label="Component Scores", lines=8, interactive=False)
            explanation_output = gr.Textbox(label="Explanation", lines=6, interactive=False)
    
    with gr.Row():
        ela_output = gr.Image(label="ELA Heatmap (bright = suspicious)")
    
    analyze_btn.click(
        fn=detect_forgery,
        inputs=[input_image],
        outputs=[verdict_output, ela_output, score_output, explanation_output],
    )
    
    gr.Markdown("""
    ---
    ### How to Interpret Results:
    - **ELA Heatmap**: Bright/warm regions = different compression history = possibly tampered
    - **SIFT Inliers**: >10 matching pairs = likely copy-move forgery
    - **Ensemble Score**: Weighted average. >0.5 = FORGED
    """)

if __name__ == "__main__":
    demo.launch(share=True)