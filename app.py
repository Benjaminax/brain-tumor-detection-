from __future__ import annotations

import base64
import csv
import hashlib
from io import StringIO
from pathlib import Path
from typing import Any

import streamlit as st

from model.inference import (
    DEFAULT_THRESHOLD,
    ImagePreparationResult,
    PredictionResult,
    analyze_image,
    classify_score,
    generate_synthetic_mri,
    get_model_info,
    list_sample_images,
    load_model,
    prepare_image_detailed,
)


REPO_URL = "https://github.com/Benjaminax/brain-tumor-detection-"
LOGO_PATH = Path(__file__).resolve().parent / "logo" / "brain.png"


st.set_page_config(
    page_title="Brain Tumor Detection",
    page_icon="logo/brain.png",
    layout="wide",
    menu_items={
        "Get Help": REPO_URL,
        "Report a bug": f"{REPO_URL}/issues",
        "About": "Detecting brain tumors using *deep Convolutional Neural Networks*",
    },
    initial_sidebar_state="collapsed",
)


@st.cache_resource(show_spinner="Loading CNN model...")
def get_cached_model() -> Any:
    return load_model()


@st.cache_data
def _load_logo_data_uri() -> str:
    if not LOGO_PATH.is_file():
        return ""
    encoded = base64.b64encode(LOGO_PATH.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _format_csv(rows: list[dict[str, Any]]) -> str:
    if not rows:
        return ""
    buffer = StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue()


def _render_styles() -> None:
    st.markdown(
        """
        <style>
        .stApp { background: #203854; color: #ffffff; }
        .block-container { max-width: 1120px; padding-top: 1.5rem; padding-bottom: 2.5rem; }
        .hero-banner {
            display: flex; flex-direction: row; justify-content: center;
            align-items: center; gap: 1.5rem; margin: 0.25rem 0 0.75rem 0;
            flex-wrap: wrap;
        }
        .hero-banner img {
            width: clamp(64px, 7.5vw, 108px); height: auto;
            filter: drop-shadow(0 4px 12px rgba(0, 0, 0, 0.35));
        }
        .hero-title {
            font-family: "Times New Roman", Times, Georgia, serif;
            font-size: clamp(1.75rem, 3.6vw, 3.1rem);
            font-weight: 700; color: #ffffff; text-align: center;
            margin: 0; line-height: 1.15;
        }
        .disclaimer-banner {
            background: rgba(21, 36, 54, 0.9);
            border: 1px solid #7792E3;
            border-radius: 10px;
            color: #e6eefc;
            padding: 0.75rem 1rem;
            text-align: center;
            margin: 0.5rem auto 1.25rem auto;
            font-size: 0.92rem;
        }
        .repo-card {
            background: #152436;
            border: 1px solid #2d4b70;
            border-radius: 12px;
            padding: 1.5rem;
            max-width: 720px;
            margin: 1rem auto;
            text-align: center;
        }
        .repo-card a {
            color: #7792E3; font-weight: 600; text-decoration: none;
        }
        .repo-card a:hover { text-decoration: underline; }
        .stMarkdown h1, .stMarkdown h2, .stMarkdown h3,
        .stMarkdown h4, .stMarkdown h5, .stMarkdown h6 {
            text-align: center;
        }
        div[data-testid="stSelectbox"] label p {
            font-size: 1.15rem;
            font-weight: 700;
            text-align: center;
        }
        div[data-testid="stButton"] {
            display: flex;
            justify-content: center;
        }
        div[data-testid="stButton"] > button {
            transition: transform 0.2s ease-in-out;
        }
        div[data-testid="stButton"] > button:hover {
            transform: scale(1.04);
        }
        div[data-testid="stImage"] {
            margin: 0.5rem auto;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _render_title_banner() -> None:
    logo_uri = _load_logo_data_uri()
    logo_html = f'<img src="{logo_uri}" alt="Brain logo" />' if logo_uri else ""
    st.markdown(
        f"""
        <div class="hero-banner">
            {logo_html}
            <h1 class="hero-title">Brain Tumor Detection Using CNN</h1>
        </div>
        <div class="disclaimer-banner">
            <strong>Research demo — not for medical use.</strong>
            This experimental CNN is not a diagnostic device and must not guide clinical decisions.
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_prediction_details(
    prepared: ImagePreparationResult,
    result: PredictionResult,
    subject_label: str,
    threshold: float,
    show_gradcam: bool,
) -> None:
    positive, _ = classify_score(result.score, threshold)

    st.markdown("#### Mask Threshold")
    mask_cols = st.columns([1, 2, 1])
    mask_cols[1].image(
        prepared.mask_rgb,
        caption=f"Otsu threshold mask ({subject_label})",
        width="stretch",
    )

    st.markdown("#### Prediction")
    if show_gradcam and result.gradcam_overlay_rgb is not None:
        img_col, cam_col = st.columns(2)
        img_col.image(
            prepared.cropped_rgb,
            caption=f"Cropped image ({subject_label})",
            width="stretch",
        )
        cam_col.image(
            result.gradcam_overlay_rgb,
            caption="Grad-CAM activation overlay",
            width="stretch",
        )
    else:
        crop_cols = st.columns([1, 2, 1])
        crop_cols[1].image(
            prepared.cropped_rgb,
            caption=f"Cropped image ({subject_label})",
            width="stretch",
        )

    if positive:
        st.warning(
            f"{subject_label} is classified as **tumor-positive** "
            f"(tumor-class score: **{result.score:.2%}** at threshold {threshold:.0%})."
        )
    else:
        st.success(
            f"{subject_label} is classified as **tumor-negative** "
            f"(tumor-class score: **{result.score:.2%}**; negative complement: **{(1.0 - result.score):.2%}**)."
        )

    c1, c2, c3 = st.columns(3)
    c1.metric("Tumor-class score", f"{result.score:.2%}")
    c2.metric("Decision threshold", f"{threshold:.0%}")
    c3.metric("Inference latency", f"{result.inference_ms:.1f} ms")
    st.caption(
        "The displayed score is the model's raw sigmoid output, not a calibrated diagnostic probability."
    )


def _run_and_display_analysis(
    image_bytes: bytes,
    subject_label: str,
    button_label: str,
    button_key: str,
    state_key: str,
    threshold: float,
    show_gradcam: bool,
) -> None:
    image_hash = hashlib.sha256(image_bytes).hexdigest()
    cache_key = (image_hash, show_gradcam)
    cached = st.session_state.get(state_key)

    if st.button(button_label, type="primary", key=button_key):
        with st.spinner("Analyzing..."):
            try:
                model = get_cached_model()
                prepared, result = analyze_image(
                    model,
                    image_bytes,
                    threshold=threshold,
                    include_gradcam=show_gradcam,
                )
            except (FileNotFoundError, ImportError, OSError, ValueError) as error:
                st.error(f"Analysis could not be completed: {error}")
                return
            st.session_state[state_key] = {
                "key": cache_key,
                "prepared": prepared,
                "result": result,
            }
            cached = st.session_state[state_key]

    if cached and cached.get("key") == cache_key:
        _render_prediction_details(
            cached["prepared"],
            cached["result"],
            subject_label=subject_label,
            threshold=threshold,
            show_gradcam=show_gradcam,
        )


def _render_home_page() -> None:
    sample_paths = list_sample_images()
    st.write(
        "These are pre-cropped MRI scan samples included with the repository. "
        "Select a sample below and click **Analyze** to view its Otsu mask, cropped input, Grad-CAM overlay, and prediction."
    )

    if not sample_paths:
        st.info("No bundled samples were found in `samples/`. Switch to **Try it out** to upload an image.")
        return

    option = st.selectbox(
        "Select an image for analysis",
        options=list(range(1, len(sample_paths) + 1)),
        format_func=lambda idx: f"Sample {idx} ({sample_paths[idx - 1].name})",
        key="home_sample_select",
    )

    for row_start in range(0, len(sample_paths), 3):
        cols = st.columns(3)
        for offset, col in enumerate(cols):
            idx = row_start + offset
            if idx < len(sample_paths):
                path = sample_paths[idx]
                col.image(str(path), width="stretch")
                col.subheader(str(idx + 1))

    opt_col1, opt_col2 = st.columns(2)
    threshold = opt_col1.slider(
        "Classification threshold",
        min_value=0.10,
        max_value=0.90,
        value=DEFAULT_THRESHOLD,
        step=0.05,
        key="home_threshold",
    )
    show_gradcam = opt_col2.toggle(
        "Show Grad-CAM activation overlay",
        value=True,
        key="home_gradcam",
    )

    selected_path = sample_paths[option - 1]
    _run_and_display_analysis(
        image_bytes=selected_path.read_bytes(),
        subject_label=f"Sample {option}",
        button_label="Analyze",
        button_key="home_analyze_btn",
        state_key="home_last_analysis",
        threshold=float(threshold),
        show_gradcam=show_gradcam,
    )


def _run_batch(items: list[tuple[str, bytes]], threshold: float) -> list[dict[str, Any]] | None:
    try:
        model = get_cached_model()
    except (FileNotFoundError, ImportError, OSError, ValueError) as error:
        st.error(f"Analysis could not be completed: {error}")
        return None

    rows: list[dict[str, Any]] = []
    progress = st.progress(0.0, text="Processing batch...")
    for idx, (name, raw_bytes) in enumerate(items, start=1):
        try:
            prepared, result = analyze_image(
                model,
                raw_bytes,
                threshold=threshold,
                include_gradcam=False,
            )
            rows.append(
                {
                    "file": name,
                    "status": "ok",
                    "classification": result.label,
                    "score": round(result.score, 4),
                    "threshold": round(threshold, 2),
                    "contour_found": prepared.contour_found,
                    "latency_ms": round(result.inference_ms, 1),
                    "error": "",
                }
            )
        except (OSError, ValueError) as error:
            rows.append(
                {
                    "file": name,
                    "status": "error",
                    "classification": "Error",
                    "score": None,
                    "threshold": round(threshold, 2),
                    "contour_found": None,
                    "latency_ms": None,
                    "error": str(error),
                }
            )
        progress.progress(idx / len(items), text=f"Processed {idx}/{len(items)} images")
    return rows


def _render_try_it_page() -> None:
    st.write(
        "Here, you can upload your MRI image of choice and see the analysis results. "
        "The program automatically detects the largest brain contour, crops the image, "
        "and runs CNN inference in memory."
    )

    c_source, c_thresh, c_cam = st.columns([2, 2, 1])
    source_mode = c_source.radio(
        "Input source",
        options=["Upload MRI image", "Synthetic phantom (demo)"],
        horizontal=True,
        key="try_source_mode",
    )
    threshold = c_thresh.slider(
        "Classification threshold",
        min_value=0.10,
        max_value=0.90,
        value=DEFAULT_THRESHOLD,
        step=0.05,
        key="try_threshold",
    )
    show_gradcam = c_cam.toggle("Grad-CAM", value=True, key="try_gradcam")

    image_bytes: bytes | None = None
    subject_label = "Uploaded scan"

    if source_mode == "Synthetic phantom (demo)":
        preset = st.selectbox(
            "Phantom preset",
            options=["Lesion-like phantom", "Baseline phantom"],
            key="try_phantom_preset",
        )
        has_lesion = preset == "Lesion-like phantom"
        image_bytes = generate_synthetic_mri(has_lesion=has_lesion)
        subject_label = preset
    else:
        uploaded = st.file_uploader(
            "Upload a brain MRI scan image",
            type=["png", "jpeg", "jpg"],
            key="try_uploader",
        )
        if uploaded is not None:
            image_bytes = uploaded.getvalue()
            subject_label = uploaded.name

    if image_bytes is not None:
        try:
            prepared = prepare_image_detailed(image_bytes)
        except (OSError, ValueError) as error:
            st.error(f"Could not read this image: {error}")
        else:
            st.markdown("#### Brain MRI scan image")
            preview_cols = st.columns([1, 2, 1])
            preview_cols[1].image(
                prepared.annotated_rgb,
                caption=(
                    f"{subject_label} · Source {prepared.source_size[0]} × {prepared.source_size[1]} px · "
                    f"Crop box {prepared.crop_box}"
                ),
                width="stretch",
            )
            _run_and_display_analysis(
                image_bytes=image_bytes,
                subject_label=subject_label,
                button_label="Analyze",
                button_key="try_analyze_btn",
                state_key="try_last_analysis",
                threshold=float(threshold),
                show_gradcam=show_gradcam,
            )
    else:
        st.info("Upload a JPEG or PNG brain MRI scan above to enable analysis.")

    st.divider()
    with st.expander("Batch screening & CSV export", expanded=False):
        sample_paths = list_sample_images()
        uploads = st.file_uploader(
            "Upload multiple MRI scans for batch analysis",
            type=["png", "jpeg", "jpg"],
            accept_multiple_files=True,
            key="batch_uploader",
        )
        b_col1, b_col2 = st.columns(2)
        run_uploads = b_col1.button(
            "Run batch on uploaded files",
            disabled=not uploads,
            width="stretch",
        )
        run_samples = b_col2.button(
            f"Run batch on bundled examples ({len(sample_paths)})",
            disabled=not sample_paths,
            width="stretch",
        )

        if run_uploads and uploads:
            rows = _run_batch(
                [(f.name, f.getvalue()) for f in uploads],
                float(threshold),
            )
            if rows is not None:
                st.session_state["batch_results"] = rows
        elif run_samples and sample_paths:
            rows = _run_batch(
                [(p.name, p.read_bytes()) for p in sample_paths],
                float(threshold),
            )
            if rows is not None:
                st.session_state["batch_results"] = rows

        batch_rows = st.session_state.get("batch_results")
        if batch_rows:
            valid_rows = [r for r in batch_rows if r["status"] == "ok"]
            positives = sum(1 for r in valid_rows if (r["score"] or 0.0) >= float(threshold))
            m1, m2, m3 = st.columns(3)
            m1.metric("Images processed", len(batch_rows))
            m2.metric("Classified positive", positives)
            m3.metric("Classified negative", len(valid_rows) - positives)
            st.dataframe(batch_rows, width="stretch", hide_index=True)
            st.download_button(
                "Download results (CSV)",
                data=_format_csv(batch_rows),
                file_name="mri_batch_predictions.csv",
                mime="text/csv",
            )


def _render_about_page() -> None:
    st.markdown("#### About")
    st.write(
        "This application is built in Python with **TensorFlow / Keras**, **OpenCV**, "
        "and **Streamlit** to run a Convolutional Neural Network (CNN) for binary "
        "brain MRI classification. Input images are EXIF-corrected, resized to `128 × 128`, "
        "cropped around the largest Otsu-thresholded contour to remove dark borders, "
        "resized to `50 × 50` in BGR channel order, and scaled to `[0, 1]` before inference."
    )

    st.markdown("#### Abstract")
    st.write(
        "Early characterization of brain abnormalities on MRI is challenging and time-intensive. "
        "This research prototype demonstrates an automated CNN inference pipeline paired with "
        "**Grad-CAM** activation overlays on the final convolutional layer (`conv2d_1`), "
        "adjustable decision thresholds, and batch CSV reporting. "
        "It is strictly an educational research tool and is not intended for medical diagnosis."
    )

    if st.button("Inspect loaded model architecture"):
        try:
            info = get_model_info(get_cached_model())
        except (FileNotFoundError, ImportError, OSError, ValueError) as error:
            st.error(f"Model unavailable: {error}")
        else:
            st.json(info)


def _render_github_page() -> None:
    st.markdown("#### GitHub Repository")
    st.markdown(
        f"""
        <div class="repo-card">
            <h3 style="margin-top:0;">Benjaminax / brain-tumor-detection-</h3>
            <p style="color:#d4e1f5;">
                Streamlit + TensorFlow CNN classifier with Otsu contour preprocessing,
                Grad-CAM activation overlays, bundled sample scans, and batch CSV export.
            </p>
            <p>
                <a href="{REPO_URL}" target="_blank">View Repository on GitHub</a>
                &nbsp;·&nbsp;
                <a href="{REPO_URL}/issues" target="_blank">Report an Issue</a>
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        """
        **Project Layout**
        - `app.py` — Multi-page menu interface (`Home`, `Try it out`, `About`, `GitHub`)
        - `model/inference.py` — Otsu contour preprocessing, TensorFlow inference, and Grad-CAM
        - `model/models/best_model.keras` — Bundled CNN weights
        - `samples/` — 6 bundled example MRI scans
        - `tests/` — Unit, integration, and Streamlit `AppTest` suites
        """
    )


ROUTES = {
    "Home": _render_home_page,
    "Try it out": _render_try_it_page,
    "About": _render_about_page,
    "GitHub": _render_github_page,
}


def main() -> None:
    _render_styles()
    _render_title_banner()

    menu_cols = st.columns([1, 2, 1])
    selected_route = menu_cols[1].selectbox(
        "Menu",
        options=list(ROUTES.keys()),
        index=0,
        key="main_menu",
    )

    ROUTES[selected_route]()

    st.divider()
    st.caption(
        "For educational research only. Uploaded images are processed in memory by the "
        "server running this app; do not upload identifiable or sensitive medical data."
    )


if __name__ == "__main__":
    main()
