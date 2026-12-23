# ForensIQ

**ForensIQ** is an image forensics and AI-generated / deepfake detection platform combining classical manipulation forensics (ELA, SIFT, CNN), a hybrid AI-image detector (ViT + SCRFD face analysis + patch-based frequency scoring), SQLite scan persistence with perceptual-hash (`pHash`) near-duplicate matching, and SSRF-hardened URL fetching behind a web UI and Python API.

- **Repository:** `https://github.com/SwapnilMote27/ForensIQ`
- **Primary Author:** SwapnilMote27
- **Core Stack:** Python 3.13, PyTorch (CPU), Transformers, InsightFace (SCRFD-2.5GF / ONNX Runtime), TensorFlow/Keras, OpenCV, Pillow, NumPy, SQLite, Pytest, Docker, GitHub Actions

---

## Key Capabilities

- **Hybrid AI-Generated / Deepfake Detection (`src/ai_detector_v2.py`):** Fuses global Vision Transformer predictions with patch-based frequency analysis, face-level inspection, and false-positive guards for genuine camera photos and phone noise reduction.
- **Image Forgery Analysis (`src/`):** Combines Error Level Analysis (`src/ela.py`), SIFT copy-move analysis (`src/sift.py`), preprocessing (`src/preprocess.py`), a trained Keras CNN classifier (`src/cnn_model.py` + `models/best_model.h5`), ensemble scoring (`src/ensemble.py`), and visualizations (`src/visualize.py`).
- **Dual Web Interfaces (`Frontend/`):** Dedicated pages for general image forgery forensics (`Frontend/index.html`) and AI-generated image detection (`Frontend/ai.html`).
- **Scan History & Duplicate Matching (`src/database.py`):** Stores scan records in local SQLite (`forensiq.db`) with both exact-match lookup and `pHash` near-duplicate matching.
- **API Hardening & Tests (`api/app.py`, `tests/test_api.py`):** Input validation for missing images/URLs and invalid methods (`400`), missing scan lookups (`404`), and SSRF protections blocking loopback, link-local metadata, private LAN ranges, non-HTTP schemes, and credentialed URLs.

---

## How It Works

### High-Level Pipeline

```text
Image Upload / Public URL (SSRF-validated)
                    |
                    v
    EXIF Orientation Fix & Preprocessing
         (capped at MAX_IMAGE_DIM=2048)
                    |
        +-----------+-----------+
        |                       |
        v                       v
 Classical / CNN         Hybrid AI Detector
  Forgery Branch          (ai_detector_v2.py)
  - ELA & heatmap         - Global ViT (80%)
  - SIFT copy-move        - Patch frequency (20%)
  - CNN (best_model.h5)   - SCRFD-2.5GF face pass
  - Ensemble scoring      - Guard 1: EXIF prior
                          - Guard 2: Low-noise guard
        |                       |
        +-----------+-----------+
                    |
                    v
      SQLite Persistence (forensiq.db)
      Exact match + pHash near-duplicate
                    |
                    v
    Web UI (Frontend/index.html, ai.html)
```

### Hybrid AI Detection Workflow (`src/ai_detector_v2.py`)

`AIImageDetector` runs on CPU and processes each image through the following stages:

1. **Preprocessing:** Opens the image with Pillow, applies `ImageOps.exif_transpose(...)`, converts to RGB, and caps the longest dimension at `2048` px (`MAX_IMAGE_DIM`).
2. **Global ViT Scoring:** Evaluates the image with `Ateeqq/ai-vs-human-image-detector` (labels `{0: 'ai', 1: 'hum'}`, AI label id `[0]`).
3. **Face Detection & Person Override:** Runs `SCRFD-2.5GF` (`buffalo_m`, `ctx_id=-1`) with Haar Cascade fallback (up to `MAX_FACES = 5`). Frontal faces are screened with `MIN_EYE_RATIO_FRONTAL = 0.22`. Face scores `>= 0.50` (`UNCERTAIN_FACE_THRESHOLD`) are marked `SUSPECT`, and person-level overrides trigger at `>= 0.70` (`FACE_OVERRIDE_THRESHOLD`).
4. **Frequency Analysis:** Computes a patch-based frequency score fused with the global ViT score using `GLOBAL_FUSION_WEIGHT = 0.80` and `FREQ_FUSION_WEIGHT = 0.20`.
5. **Mutually Exclusive False-Positive Guards** (never stacked together):
   - **Guard 1 â€” Gated EXIF Camera Prior (`ENABLE_EXIF_CAMERA_PRIOR = True`):** Checks `_has_clean_camera_exif(...)` for camera hardware tags (`Make`, `Model`) plus exposure metadata (`ISOSpeedRatings`, `PhotographicSensitivity`, `ExposureTime`, `FNumber`) with no blocked editor/AI `Software` tags (`photoshop`, `gimp`, `lightroom`, `canva`, `snapseed`, `picsart`, `remini`, `faceapp`, `midjourney`, `dall-e`, `stable diffusion`, `gemini`, `firefly`, `comfyui`, `automatic1111`). When clean EXIF is present, all detected faces are `REAL`, no override fired, global ViT `< 0.80`, and frequency score `< 0.25`, global ViT is multiplied by `0.50`. Works with 0+ faces.
   - **Guard 2 â€” Low-Noise Face Guard (`ENABLE_LOW_NOISE_FACE_GUARD = True`):** Fallback (`elif`) when EXIF is stripped. Phone night-mode / aggressive noise reduction can smooth real faces below variance `8.0` (compared against `25â€“65` observed on typical real multi-face photos). When all detected faces are anomalously low-noise, no override fired, global ViT `< 0.80`, and frequency score `< 0.25`, global ViT is multiplied by `0.70`.
6. **Verdict Thresholds:**
   - `REAL`: `< 0.30`
   - `UNCERTAIN`: `0.30` to `< 0.45`
   - `AI`: `>= 0.45` (`GLOBAL_AI_THRESHOLD`)

#### Disabled Experimental Branches

Both switches remain disabled based on the 92-image `ai_eval.csv` audit documented in `src/ai_detector_v2.py`:

- **SigLIP2 override (`ENABLE_SIGLIP_OVERRIDE = False`):** Turned off for faster CPU inference and zero solo overrides in testing.
- **Sliding-window tiling (`ENABLE_TILING = False`):** Turned off because Slide ViT achieved max AUC `0.4978` on the 92-image audit; real-photo tile scores overlapped heavily with hybrid edits. Tiling scaffolding is retained for a future swap to a dedicated splice-localization model (e.g., TruFor, CAT-Net, or ManTraNet).

`src/ai_detector.py` is kept alongside `src/ai_detector_v2.py` as a fallback module.

---

## Project Structure

### Tracked Repository Files

```text
ForensIQ/
â”œâ”€â”€ .github/workflows/ci.yml   # GitHub Actions CI workflow
â”œâ”€â”€ api/
â”‚   â””â”€â”€ app.py                 # Backend API server (loads AIImageDetector + CNN model)
â”œâ”€â”€ Frontend/
â”‚   â”œâ”€â”€ index.html             # Primary image forgery & forensics dashboard
â”‚   â””â”€â”€ ai.html                # AI-generated / deepfake image analysis page
â”œâ”€â”€ src/
â”‚   â”œâ”€â”€ __init__.py
â”‚   â”œâ”€â”€ ai_detector_v2.py      # Primary hybrid AI detector (ViT + SCRFD + freq + guards)
â”‚   â”œâ”€â”€ ai_detector.py         # Fallback AI detector module
â”‚   â”œâ”€â”€ cnn_model.py           # Keras/TensorFlow CNN forgery classifier
â”‚   â”œâ”€â”€ database.py            # SQLite storage, exact match, and pHash deduplication
â”‚   â”œâ”€â”€ ela.py                 # Error Level Analysis (ELA) & heatmap generation
â”‚   â”œâ”€â”€ ensemble.py            # Multi-signal forensic ensemble
â”‚   â”œâ”€â”€ preprocess.py          # Image preprocessing pipeline
â”‚   â”œâ”€â”€ sift.py                # SIFT keypoint copy-move analysis
â”‚   â”œâ”€â”€ utils.py               # Shared utility functions
â”‚   â””â”€â”€ visualize.py           # Result visualization helpers
â”œâ”€â”€ tests/
â”‚   â””â”€â”€ test_api.py            # Pytest suite (17 API, SSRF, DB, and ELA tests)
â”œâ”€â”€ build_balanced_dataset.py  # Dataset balancing utility script
â”œâ”€â”€ build_data.py              # Dataset preparation script
â”œâ”€â”€ gradio_app.py              # Gradio demo/prototype script
â”œâ”€â”€ postman_collection.json    # Postman collection for API request testing
â”œâ”€â”€ quick_test.py              # Local quick-test script
â”œâ”€â”€ setup_and_verify.py        # Local setup verification script
â”œâ”€â”€ .dockerignore
â”œâ”€â”€ .gitignore
â”œâ”€â”€ Dockerfile                 # Container build definition (includes libgl1)
â”œâ”€â”€ README.md
â””â”€â”€ requirements.txt           # UTF-8 Python dependency lockfile
```

### Local-Only Assets (Excluded via `.gitignore`)

These items stay on your local machine and are intentionally omitted from Git:

- **Environments & Caches:** `venv/`, `.venv/`, `__pycache__/`, `*.py[cod]`, `.pytest_cache/`
- **Datasets:** `raw_dataset/`, `balanced_dataset/`, `equal_dataset/`, `dataset/`
- **Trained Weights:** `models/` (`best_model.h5` and any `*.h5`, `*.pt`, `*.pth`, `*.onnx`, `*.joblib`, `*.pkl`)
- **Runtime Data & Scratch Files:** `forensiq.db`, `*.db`, `*.sqlite*`, `plots/`, `results/`, `notebooks/`, `.gradio/`, `_archive/`, `.md`, `Theory.txt`, `.env`

---

## Configuration Reference (`AIImageDetector`)

Key constants defined in `src/ai_detector_v2.py`:

| Constant | Value | Purpose |
| --- | --- | --- |
| `ENABLE_SIGLIP_OVERRIDE` | `False` | Prevents solo SigLIP2 overrides |
| `ENABLE_PERSON_OVERRIDE` | `True` | Enables Ateeqq face+body override (`AUC 0.9333` on face subset) |
| `ENABLE_TILING` | `False` | Disables Slide ViT tiling (`AUC 0.4978` on 92-image audit) |
| `ENABLE_EXIF_CAMERA_PRIOR` | `True` | Enables Guard 1 (clean camera EXIF prior) |
| `ENABLE_LOW_NOISE_FACE_GUARD` | `True` | Enables Guard 2 (fallback when EXIF is stripped) |
| `MAX_IMAGE_DIM` | `2048` | Max image edge length (px) |
| `MAX_FACES` | `5` | Maximum faces scored per image |
| `MIN_EYE_RATIO_FRONTAL` | `0.22` | `eye_dist / max(w, h)` cutoff for frontal faces |
| `GLOBAL_FUSION_WEIGHT` | `0.80` | Weight on global ViT score |
| `FREQ_FUSION_WEIGHT` | `0.20` | Weight on frequency branch score |
| `UNCERTAIN_GLOBAL_THRESHOLD` | `0.30` | `REAL` `< 0.30`; `UNCERTAIN` `[0.30, 0.45)` |
| `GLOBAL_AI_THRESHOLD` | `0.45` | `AI` verdict cutoff |
| `UNCERTAIN_FACE_THRESHOLD` | `0.50` | Borderline face score cutoff (`SUSPECT`) |
| `FACE_OVERRIDE_THRESHOLD` | `0.70` | Ateeqq face+body override cutoff |
| `EXIF_PRIOR_GLOBAL_CAP` | `0.80` | Max global score eligible for Guard 1 |
| `EXIF_PRIOR_FREQ_CAP` | `0.25` | Max frequency score eligible for Guard 1 |
| `EXIF_PRIOR_DISCOUNT` | `0.50` | Guard 1 global ViT multiplier |
| `LOW_NOISE_FACE_THRESHOLD` | `8.0` | Face noise variance cutoff for Guard 2 |
| `LOW_NOISE_GLOBAL_CAP` | `0.80` | Max global score eligible for Guard 2 |
| `LOW_NOISE_GLOBAL_DISCOUNT` | `0.70` | Guard 2 global ViT multiplier |

---

## Local Setup

### 1. Clone the Repository

```bash
git clone [https://github.com/SwapnilMote27/ForensIQ.git](https://github.com/SwapnilMote27/ForensIQ.git)
cd ForensIQ
```

### 2. Create & Activate a Virtual Environment

**Windows (PowerShell):**

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

**Linux / macOS:**

```bash
python3 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

> **Note:** On Windows, keep the repository outside cloud-synced folders such as OneDrive when working with `venv/` and large datasets to avoid sync lag and file-lock conflicts. If you ever move or copy a `venv/`, recreate it or invoke tools with `python -m <module>` so old script shims are bypassed.

### 3. Place Model Weights

Model binaries are excluded from Git. Place your trained CNN weights at:

```text
models/best_model.h5
```

On first run, `Ateeqq/ai-vs-human-image-detector` and InsightFace `buffalo_m` weights download to their local caches. Once cached, set `HF_HUB_OFFLINE=1` to skip online Hugging Face checks during startup or testing.

---

## Running & API Testing

- Inspect `api/app.py` and `postman_collection.json` for exact endpoint URLs, HTTP methods, and sample payloads.
- Launch the API server via `api/app.py` (or build the container defined in `Dockerfile`: `docker build -t forensiq .`).
- Open `Frontend/index.html` or `Frontend/ai.html` in a browser once the backend server is running.

### Syntax Check & Automated Test Suite

```powershell
# Compile-check core modules
python -m py_compile api\app.py src\ai_detector.py src\ai_detector_v2.py src\database.py

# Optional offline mode when Hugging Face weights are already cached
$env:HF_HUB_OFFLINE = "1"

# Run the pytest suite (use -s to see model-loading logs during cold import)
python -m pytest tests\test_api.py -v -s
```

`api/app.py` imports PyTorch, Transformers, InsightFace, and TensorFlow and loads `models/best_model.h5` at module import time, so cold collection on CPU typically takes ~30â€“60+ seconds (verified locally: **17 passed in 37.35s** on Python 3.13.5 / pytest 9.2.0).

#### Covered Tests (`tests/test_api.py`)

- **Service health & stats:** `test_health_endpoint`, `test_stats_endpoint`
- **Validation & error handling:** `test_detect_missing_image_returns_400`, `test_detect_ai_missing_image_returns_400`, `test_detect_invalid_method_returns_400`, `test_results_not_found_returns_404`, `test_fetch_image_missing_url_returns_400`
- **SSRF protections (`test_fetch_image_blocks_ssrf_urls`):** blocks `http://127.0.0.1/secret.jpg`, `http://localhost:5000/health`, `http://169.254.169.254/latest/meta-data/`, `http://192.168.1.1/admin.png`, `file:///etc/passwd`, `ftp://example.com/image.jpg`, and `http://user:pass@example.com/image.jpg`
- **Database matching:** `test_database_save_and_exact_match`, `test_database_phash_near_duplicate`
- **ELA output:** `test_ela_heatmap_endpoint`

---

## CI / Docker Notes

- **CI (`.github/workflows/ci.yml`):** Runs automatically on pushes to GitHub. `requirements.txt` is stored as plain UTF-8 (without BOM) for Linux runner compatibility.
- **Docker (`Dockerfile`):** Installs `libgl1` for OpenCV support; see `Dockerfile` for the base image, exposed port, and container start command.

Upload an image to get instant results!
