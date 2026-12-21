import cv2
import numpy as np
import os

class AIImageDetector:
    def __init__(self):
        # Load the pre-trained Haar Cascade for face detection
        # (Built into OpenCV, no extra download needed)
        cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        self.face_cascade = cv2.CascadeClassifier(cascade_path)

    def detect(self, image_path):
        img_color = cv2.imread(image_path)
        if img_color is None:
            return {"error": "Image not found"}
            
        img_gray = cv2.cvtColor(img_color, cv2.COLOR_BGR2GRAY)
        h, w = img_gray.shape
        
        # --- 1. GLOBAL NOISE & NOISE MAP GENERATION ---
        median = cv2.medianBlur(img_gray, 3)
        noise = cv2.absdiff(img_gray, median)
        global_var = np.var(noise)

        # FEATURE 1: Noise Residual Map
        # Amplify the noise so the human eye can see it
        noise_visual = cv2.normalize(noise, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
        noise_map_rgb = cv2.cvtColor(noise_visual, cv2.COLOR_GRAY2RGB)

        annotated_img = img_color.copy()
        
        # --- 2. GRID ANALYSIS (Red Boxes for Localized Inpainting) ---
        grid_size = 10
        patch_h, patch_w = h // grid_size, w // grid_size
        
        ai_patches = 0
        total_patches = grid_size * grid_size
        
        for i in range(grid_size):
            for j in range(grid_size):
                patch = img_gray[i*patch_h:(i+1)*patch_h, j*patch_w:(j+1)*patch_w]
                
                # Noise of this specific patch
                p_median = cv2.medianBlur(patch, 3)
                p_noise = cv2.absdiff(patch, p_median)
                p_var = np.var(p_noise)
                
                # Edge detection
                sobel_x = cv2.Sobel(patch, cv2.CV_64F, 1, 0, ksize=3)
                sobel_y = cv2.Sobel(patch, cv2.CV_64F, 0, 1, ksize=3)
                edge_magnitude = np.mean(np.sqrt(sobel_x**2 + sobel_y**2))
                
                # Heuristic: Suspiciously smooth compared to global, but has structure
                is_suspiciously_smooth = p_var < (global_var * 0.15) and p_var < 5.0
                has_structure = edge_magnitude > 20.0
                
                if is_suspiciously_smooth and has_structure:
                    ai_patches += 1
                    x1, y1 = j*patch_w, i*patch_h
                    x2, y2 = x1 + patch_w, y1 + patch_h
                    # Draw red box for general AI anomaly
                    cv2.rectangle(annotated_img, (x1, y1), (x2, y2), (0, 0, 255), 2)

        # --- 3. FACE-SPECIFIC ANALYSIS (Blue Boxes for AI Faces) ---
        ai_faces = 0
        faces = self.face_cascade.detectMultiScale(img_gray, scaleFactor=1.1, minNeighbors=4)
        
        for (x, y, fw, fh) in faces:
            face_roi = img_gray[y:y+fh, x:x+fw]
            
            # Calculate noise variance inside the face
            f_median = cv2.medianBlur(face_roi, 3)
            f_noise = cv2.absdiff(face_roi, f_median)
            f_var = np.var(f_noise)
            
            # AI faces are often perfectly smooth (zero noise)
            if f_var < 8.0:
                ai_faces += 1
                # Draw blue box for AI face
                cv2.rectangle(annotated_img, (x, y), (x+fw, y+fh), (255, 0, 0), 3)
                cv2.putText(annotated_img, "AI Face", (x, y-10), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)

        # --- 4. FINAL LOGIC ---
        is_ai = False
        confidence = 0.0
        reasons = []

        if global_var < 5.0:
            is_ai = True
            confidence += 0.6
            reasons.append("Global AI generation (No sensor noise)")
            
        if ai_patches >= 3:
            is_ai = True
            confidence += 0.2
            reasons.append(f"Localized inpainting in {ai_patches} grid regions")

        if ai_faces > 0:
            is_ai = True
            confidence += 0.5
            reasons.append(f"Detected {ai_faces} unnaturally smooth AI faces")

        confidence = min(1.0, confidence)

        # Convert images to RGB for frontend
        annotated_rgb = cv2.cvtColor(annotated_img, cv2.COLOR_BGR2RGB)

        # FFT Map
        f = np.fft.fft2(noise)
        fshift = np.fft.fftshift(f)
        mag = 20 * np.log(np.abs(fshift) + 1)
        mag_norm = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
        fft_map_rgb = cv2.cvtColor(cv2.applyColorMap(mag_norm, cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)

        return {
            "is_ai": is_ai,
            "ai_confidence": float(confidence),
            "noise_variance": float(global_var),
            "frequency_ratio": float(ai_patches / total_patches),
            "explanation": " | ".join(reasons) if is_ai else "Natural camera noise detected",
            "fft_map": fft_map_rgb,
            "annotated_map": annotated_rgb,
            "noise_map": noise_map_rgb  # <--- FEATURE 1: Return the noise map
        }