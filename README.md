# Brain MRI Tumor Classifier

A Streamlit research application that runs a bundled binary CNN on brain MRI images. It supports single-scan inspection with Grad-CAM activation overlays, adjustable classification thresholds, in-memory synthetic phantom demos, and batch screening with CSV export.

> **Not for medical use.** This project is experimental software, not a medical
> device or a diagnostic service. Its output is not medical advice and must not
> guide diagnosis, treatment, or other clinical decisions. Always consult a
> qualified healthcare professional.

## Features

- **Single-scan analysis:** Upload JPEG/PNG scans (up to 10 MB), browse the 6 bundled scans under **Example MRI scans (bundled)**, or switch to **Synthetic phantom (demo)** in the sidebar.
- **Contour crop inspection:** Displays the `128 × 128` scan with the detected Otsu bounding box alongside the cropped model input and pixel intensity metadata.
- **Grad-CAM activation overlay:** Visualizes spatial gradients from the model's final `Conv2D` layer (`conv2d_1`) overlaid on the cropped input for research interpretability.
- **Interactive threshold tuning:** Adjust the decision threshold (`0.10`–`0.90`, default `0.50`) in the sidebar and immediately inspect updated classifications without re-running inference.
- **Batch screening & CSV export:** Upload multiple scans or run one-click batch evaluation on all 6 bundled example scans in the **Batch analysis** tab, then download `mri_batch_predictions.csv`.
- **Session history & model inspector:** Review recent single-scan runs in-session and inspect loaded model metadata from the sidebar.

## Run locally

Supports Python 3.11–3.14 (matching TensorFlow 2.16.1–2.22.0).

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open the local URL printed by Streamlit, then upload a JPEG or PNG image (maximum upload size: 10 MB) or select **Synthetic phantom (demo)** in the sidebar.

## Deploy on Streamlit Community Cloud

1. Ensure the repository (`Benjaminax/brain-tumor-detection-`) is pushed to GitHub on `main`, including `app.py`, `requirements.txt`, `.streamlit/config.toml`, `logo/brain.png`, `model/inference.py`, and `model/models/best_model.keras`.
2. Sign in to [Streamlit Community Cloud](https://share.streamlit.io/) with your GitHub account.
3. Click **Create app** (or **New app**) → **Deploy a public app from GitHub** (or grant repo access if private).
4. Configure the deployment settings:
   - **Repository:** `Benjaminax/brain-tumor-detection-`
   - **Branch:** `main`
   - **Main file path:** `app.py`
5. Click **Deploy!** Streamlit Community Cloud installs dependencies from `requirements.txt` (compatible with its default Python 3.14 runtime as well as Python 3.11–3.13) and launches `app.py`.

The serialized model is about 14 MB. Source training datasets are not included; the deployed app only needs the saved model.

## Image handling

- Accepts JPEG and PNG uploads and checks their dimensions (`<= 8192 px` per side, `<= 25,000,000 px` total) before decoding.
- Applies EXIF orientation, resizes to `128 × 128`, and extracts the largest Otsu-thresholded contour region (with 3 px padding), falling back to the full image when no contour is found.
- Resizes to the model's `50 × 50` input, preserves the BGR channel order used during training, and scales pixel values to `[0, 1]`.
- Loads the saved model once per Streamlit process via `@st.cache_resource`.
- Processes uploaded images strictly in memory; when hosted, uploads are sent to the server running this app for processing—do not upload identifiable or sensitive medical data.

The displayed tumor-class score is the model's raw sigmoid output. It has not been shown to be calibrated and should not be interpreted as diagnostic certainty.

## Project layout

```text
app.py                          Streamlit interface (single scan, batch, Grad-CAM, sidebar)
model/inference.py              Preprocessing, TensorFlow inference, and Grad-CAM helpers
model/models/best_model.keras   Bundled binary CNN model
samples/                        Bundled example brain MRI scans (6 JPEG samples)
tests/test_inference.py         Unit tests for preprocessing, thresholding, and Grad-CAM helpers
tests/test_integration.py       End-to-end tests against best_model.keras
tests/test_app.py               Streamlit AppTest UI and interaction tests
.streamlit/config.toml          Theme, upload limit, and server configuration
requirements.txt                Runtime dependencies
runtime.txt                     Streamlit Community Cloud Python version (python-3.11)
```

## Tests

```powershell
.\.venv311\Scripts\python.exe -m unittest discover -s tests -v
```

The suite covers input validation, contour preprocessing, threshold classification, Grad-CAM computation, real Keras model loading/inference, and Streamlit `AppTest` UI flows. These tests verify software behavior and do not measure clinical accuracy on an independent medical dataset.

## Model and data

The bundled model (`best_model.keras`) treats the `yes` training class as tumor-positive. The training data and model weights have not been retrained or independently audited as part of this work. Review applicable dataset licenses and permissions before redistribution.
