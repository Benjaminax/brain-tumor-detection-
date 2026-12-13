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
    page_title="Brain Tumor Detection · CNN",
    page_icon="logo/brain.png",
    layout="wide",
    menu_items={
        "Get Help": REPO_URL,
        "Report a bug": f"{REPO_URL}/issues",
        "About": "Experimental brain MRI classifier built with TensorFlow, OpenCV, and Streamlit.",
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
        .stApp {
            background:
                radial-gradient(circle at 15% 10%, rgba(119, 146, 227, 0.18), transparent 42%),
                radial-gradient(circle at 85% 15%, rgba(86, 194, 184, 0.12), transparent 38%),
                linear-gradient(180deg, #101d2e 0%, #172a40 55%, #1d344f 100%);
            color: #f3f6fc;
            font-family: system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
        }
        .block-container {
            max-width: 1180px;
            padding-top: 1.4rem;
            padding-bottom: 3rem;
        }
        .hero-card {
            background: rgba(17, 30, 46, 0.82);
            border: 1px solid rgba(119, 146, 227, 0.28);
            border-radius: 16px;
            padding: 1.15rem 1.45rem;
            box-shadow: 0 14px 36px rgba(0, 0, 0, 0.28);
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 1.25rem;
            flex-wrap: wrap;
            margin-bottom: 0.9rem;
        }
        .hero-left {
            display: flex;
            align-items: center;
            gap: 1rem;
        }
        .hero-icon {
            width: 56px;
            height: 56px;
            border-radius: 14px;
            background: rgba(119, 146, 227, 0.16);
            border: 1px solid rgba(119, 146, 227, 0.32);
            display: flex;
            align-items: center;
            justify-content: center;
            flex-shrink: 0;
        }
        .hero-icon img {
            width: 38px;
            height: 38px;
            object-fit: contain;
        }
        .hero-eyebrow {
            color: #8faeff;
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.14em;
            text-transform: uppercase;
            margin: 0 0 0.2rem 0;
        }
        .hero-title {
            font-size: clamp(1.35rem, 2.6vw, 2.05rem);
            font-weight: 750;
            color: #ffffff;
            margin: 0;
            line-height: 1.15;
            letter-spacing: -0.02em;
        }
        .hero-subtitle {
            color: #b7c8e0;
            font-size: 0.88rem;
            margin: 0.25rem 0 0 0;
        }
        .disclaimer-pill {
            background: rgba(245, 158, 11, 0.12);
            border: 1px solid rgba(245, 158, 11, 0.42);
            color: #fde68a;
            border-radius: 999px;
            padding: 0.42rem 0.9rem;
            font-size: 0.78rem;
            font-weight: 600;
            white-space: nowrap;
        }
        .verdict-card {
            border-radius: 14px;
            padding: 1rem 1.25rem;
            margin: 0.5rem 0 0.85rem 0;
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 1rem;
            flex-wrap: wrap;
        }
        .verdict-positive {
            background: rgba(245, 158, 11, 0.14);
            border: 1px solid rgba(245, 158, 11, 0.48);
        }
        .verdict-negative {
            background: rgba(34, 197, 94, 0.13);
            border: 1px solid rgba(34, 197, 94, 0.45);
        }
        .verdict-title {
            font-size: 1.1rem;
            font-weight: 700;
            margin: 0;
            color: #ffffff;
        }
        .verdict-sub {
            font-size: 0.86rem;
            color: #d6e2f2;
            margin: 0.2rem 0 0 0;
        }
        .verdict-badge {
            font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
            font-size: 0.95rem;
            font-weight: 700;
            padding: 0.35rem 0.8rem;
            border-radius: 999px;
            background: rgba(15, 23, 42, 0.6);
            color: #ffffff;
        }
        .gauge-wrap {
            background: rgba(15, 26, 40, 0.8);
            border: 1px solid rgba(119, 146, 227, 0.22);
            border-radius: 12px;
            padding: 0.9rem 1.1rem;
            margin-bottom: 0.9rem;
        }
        .gauge-header {
            display: flex;
            justify-content: space-between;
            font-size: 0.82rem;
            color: #bfd0e6;
            margin-bottom: 0.45rem;
        }
        .gauge-track {
            position: relative;
            height: 12px;
            background: rgba(255, 255, 255, 0.1);
            border-radius: 999px;
            overflow: visible;
        }
        .gauge-fill {
            height: 100%;
            border-radius: 999px;
        }
        .gauge-cutoff {
            position: absolute;
            top: -4px;
            bottom: -4px;
            width: 2.5px;
            background: #ffffff;
            box-shadow: 0 0 6px rgba(255, 255, 255, 0.75);
        }
        .gauge-ticks {
            display: flex;
            justify-content: space-between;
            font-size: 0.72rem;
            color: #8ea5c4;
            margin-top: 0.35rem;
            font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
        }
        .turbo-legend {
            display: flex;
            align-items: center;
            gap: 0.6rem;
            font-size: 0.75rem;
            color: #b7c8e0;
            margin-top: 0.35rem;
        }
        .turbo-bar {
            flex: 1;
            height: 8px;
            border-radius: 999px;
            background: linear-gradient(90deg, #30123b, #4145ab, #28bbec, #a2fc3c, #fb8022, #7a0403);
        }
        .step-card {
            background: rgba(17, 30, 46, 0.78);
            border: 1px solid rgba(119, 146, 227, 0.24);
            border-radius: 14px;
            padding: 1rem 1.1rem;
            height: 100%;
        }
        .step-num {
            display: inline-block;
            background: rgba(119, 146, 227, 0.22);
            color: #a8bfff;
            font-size: 0.72rem;
            font-weight: 700;
            padding: 0.2rem 0.55rem;
            border-radius: 999px;
            margin-bottom: 0.45rem;
        }
        .repo-card {
            background: rgba(17, 30, 46, 0.85);
            border: 1px solid rgba(119, 146, 227, 0.3);
            border-radius: 16px;
            padding: 1.5rem;
            margin: 0.5rem 0 1rem 0;
        }
        .pill-row {
            display: flex;
            gap: 0.5rem;
            flex-wrap: wrap;
            margin: 0.75rem 0 1rem 0;
        }
        .tech-pill {
            background: rgba(119, 146, 227, 0.16);
            border: 1px solid rgba(119, 146, 227, 0.3);
            color: #d7e3ff;
            border-radius: 999px;
            padding: 0.25rem 0.7rem;
            font-size: 0.76rem;
            font-weight: 600;
        }
        div[data-testid="stButton"] > button {
            border-radius: 10px;
            font-weight: 600;
            transition: transform 0.15s ease, box-shadow 0.15s ease;
        }
        div[data-testid="stButton"] > button:hover {
            transform: translateY(-1px);
            box-shadow: 0 6px 16px rgba(0, 0, 0, 0.25);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _render_header() -> None:
    logo_uri = _load_logo_data_uri()
    logo_html = f'<img src="{logo_uri}" alt="Brain MRI icon" />' if logo_uri else ""
    st.markdown(
        f"""
        <div class="hero-card">
            <div class="hero-left">
                <div class="hero-icon">{logo_html}</div>
                <div>
                    <p class="hero-eyebrow">Brain MRI · Deep Learning Workbench</p>
                    <h1 class="hero-title">Brain Tumor Detection Using CNN</h1>
                    <p class="hero-subtitle">
                        Otsu contour cropping · 50×50×3 BGR CNN inference · Grad-CAM explainability
                    </p>
                </div>
            </div>
            <div class="disclaimer-pill">
                Research demo · Not for medical diagnosis
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_score_gauge(score: float, threshold: float, positive: bool) -> None:
    score_pct = max(0.0, min(100.0, score * 100.0))
    cutoff_pct = max(0.0, min(100.0, threshold * 100.0))
    fill_gradient = (
        "linear-gradient(90deg, #f59e0b 0%, #ef4444 100%)"
        if positive
        else "linear-gradient(90deg, #10b981 0%, #34d399 100%)"
    )
    st.markdown(
        f"""
        <div class="gauge-wrap">
            <div class="gauge-header">
                <span><strong>Raw Sigmoid Output</strong> ({score_pct:.2f}%)</span>
                <span><strong>Decision Cutoff</strong> ({cutoff_pct:.0f}%)</span>
            </div>
            <div class="gauge-track">
                <div class="gauge-fill" style="width: {score_pct:.2f}%; background: {fill_gradient};"></div>
                <div class="gauge-cutoff" style="left: calc({cutoff_pct:.2f}% - 1px);"></div>
            </div>
            <div class="gauge-ticks">
                <span>0%</span><span>25%</span><span>50%</span><span>75%</span><span>100%</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_prediction_dashboard(
    prepared: ImagePreparationResult,
    result: PredictionResult,
    subject_label: str,
    threshold: float,
    show_gradcam: bool,
) -> None:
    positive, label = classify_score(result.score, threshold)
    card_cls = "verdict-positive" if positive else "verdict-negative"
    verdict_detail = (
        f"{subject_label} exceeds the {threshold:.0%} threshold and is flagged as tumor-positive."
        if positive
        else f"{subject_label} is below the {threshold:.0%} threshold and classified as tumor-negative."
    )

    st.markdown(
        f"""
        <div class="verdict-card {card_cls}">
            <div>
                <p class="verdict-title">{label}</p>
                <p class="verdict-sub">{verdict_detail}</p>
            </div>
            <div class="verdict-badge">Score: {result.score:.2%}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    _render_score_gauge(result.score, threshold, positive)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Tumor-class score", f"{result.score:.2%}", delta=f"{result.score - threshold:+.1%} vs cutoff", delta_color="inverse")
    m2.metric("Negative complement", f"{1.0 - result.score:.2%}")
    m3.metric("Decision threshold", f"{threshold:.0%}")
    m4.metric("Inference latency", f"{result.inference_ms:.1f} ms")

    st.markdown("#### Visual Pipeline Inspection")
    has_cam = show_gradcam and result.gradcam_overlay_rgb is not None
    stage_cols = st.columns(4 if has_cam else 3)

    with stage_cols[0]:
        with st.container(border=True):
            st.image(
                prepared.annotated_rgb,
                caption="1. Input + Otsu contour box",
                width="stretch",
            )
    with stage_cols[1]:
        with st.container(border=True):
            st.image(
                prepared.mask_rgb,
                caption="2. Mask Threshold (Otsu)",
                width="stretch",
            )
    with stage_cols[2]:
        with st.container(border=True):
            st.image(
                prepared.cropped_rgb,
                caption="3. Cropped model region",
                width="stretch",
            )
    if has_cam and result.gradcam_overlay_rgb is not None:
        with stage_cols[3]:
            with st.container(border=True):
                st.image(
                    result.gradcam_overlay_rgb,
                    caption="4. Grad-CAM overlay",
                    width="stretch",
                )
                st.markdown(
                    """
                    <div class="turbo-legend">
                        <span>Low</span><div class="turbo-bar"></div><span>High</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    st.caption(
        f"Source size: `{prepared.source_size[0]} × {prepared.source_size[1]} px` · "
        f"Crop box: `{prepared.crop_box}` · Contour detected: **{'Yes' if prepared.contour_found else 'Fallback'}** · "
        "Sigmoid output is uncalibrated and not for diagnostic use."
    )


def _run_and_display_analysis(
    image_bytes: bytes,
    subject_label: str,
    state_key: str,
    threshold: float,
    show_gradcam: bool,
    trigger_clicked: bool,
) -> None:
    image_hash = hashlib.sha256(image_bytes).hexdigest()
    cache_key = (image_hash, show_gradcam)
    cached = st.session_state.get(state_key)

    if trigger_clicked:
        with st.spinner(f"Analyzing {subject_label}..."):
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
        _render_prediction_dashboard(
            cached["prepared"],
            cached["result"],
            subject_label=subject_label,
            threshold=threshold,
            show_gradcam=show_gradcam,
        )


def _render_home_page() -> None:
    sample_paths = list_sample_images()
    st.markdown("### Bundled Validation MRI Samples")
    st.write(
        "Click **Analyze** on any sample card below (or pick from the controls) to inspect "
        "its Otsu mask threshold, cropped brain region, Grad-CAM heatmap, and CNN prediction."
    )

    if not sample_paths:
        st.info("No bundled samples found in `samples/`. Switch to **Try it out** to upload an image.")
        return

    selected_idx = int(st.session_state.get("home_selected_idx", 1))
    if not 1 <= selected_idx <= len(sample_paths):
        selected_idx = 1

    ctrl_col1, ctrl_col2 = st.columns([2, 1])
    threshold = ctrl_col1.slider(
        "Classification threshold",
        min_value=0.10,
        max_value=0.90,
        value=DEFAULT_THRESHOLD,
        step=0.05,
        key="home_threshold",
    )
    show_gradcam = ctrl_col2.toggle(
        "Show Grad-CAM overlay",
        value=True,
        key="home_gradcam",
    )

    card_clicked = False
    for row_start in range(0, len(sample_paths), 3):
        cols = st.columns(3)
        for offset, col in enumerate(cols):
            idx = row_start + offset
            if idx >= len(sample_paths):
                continue
            sample_num = idx + 1
            path = sample_paths[idx]
            is_selected = sample_num == selected_idx
            with col:
                with st.container(border=True):
                    badge = " · Active" if is_selected else ""
                    st.markdown(f"**Sample {sample_num}{badge}**")
                    st.image(str(path), caption=path.name, width="stretch")
                    if st.button(
                        f"Analyze Sample {sample_num}",
                        key=f"home_card_btn_{sample_num}",
                        type="primary" if is_selected else "secondary",
                        width="stretch",
                    ):
                        st.session_state["home_selected_idx"] = sample_num
                        selected_idx = sample_num
                        card_clicked = True

    selected_path = sample_paths[selected_idx - 1]
    _run_and_display_analysis(
        image_bytes=selected_path.read_bytes(),
        subject_label=f"Sample {selected_idx} ({selected_path.name})",
        state_key="home_last_analysis",
        threshold=float(threshold),
        show_gradcam=show_gradcam,
        trigger_clicked=card_clicked,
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
                    "score": float(result.score),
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
    st.markdown("### Custom Scan & Batch Workbench")
    st.write(
        "Upload a brain MRI scan (or generate an in-memory synthetic phantom) to run contour cropping, "
        "Otsu masking, Grad-CAM activation mapping, and binary CNN classification."
    )

    left_col, right_col = st.columns([1.15, 1.35], gap="large")

    image_bytes: bytes | None = None
    subject_label = "Uploaded scan"

    with left_col:
        with st.container(border=True):
            st.markdown("#### Input & Settings")
            source_mode = st.radio(
                "Input source",
                options=["Upload MRI image", "Synthetic phantom (demo)"],
                horizontal=True,
                key="try_source_mode",
            )
            threshold = st.slider(
                "Classification threshold",
                min_value=0.10,
                max_value=0.90,
                value=DEFAULT_THRESHOLD,
                step=0.05,
                key="try_threshold",
            )
            show_gradcam = st.toggle(
                "Compute Grad-CAM activation overlay",
                value=True,
                key="try_gradcam",
            )

            if source_mode == "Synthetic phantom (demo)":
                preset = st.selectbox(
                    "Phantom preset",
                    options=["Lesion-like phantom", "Baseline phantom"],
                    key="try_phantom_preset",
                )
                image_bytes = generate_synthetic_mri(has_lesion=(preset == "Lesion-like phantom"))
                subject_label = preset
            else:
                uploaded = st.file_uploader(
                    "Upload a brain MRI scan image (PNG or JPG)",
                    type=["png", "jpeg", "jpg"],
                    key="try_uploader",
                )
                if uploaded is not None:
                    image_bytes = uploaded.getvalue()
                    subject_label = uploaded.name

            analyze_clicked = st.button(
                "Analyze scan",
                type="primary",
                disabled=image_bytes is None,
                key="try_analyze_btn",
                width="stretch",
            )

    prepared_preview: ImagePreparationResult | None = None
    with right_col:
        with st.container(border=True):
            st.markdown("#### Live Scan Preview")
            if image_bytes is None:
                st.info("Upload a JPEG or PNG scan on the left (or choose Synthetic phantom) to preview.")
            else:
                try:
                    prepared_preview = prepare_image_detailed(image_bytes)
                except (OSError, ValueError) as error:
                    st.error(f"Could not read this image: {error}")
                else:
                    p1, p2 = st.columns(2)
                    p1.image(prepared_preview.annotated_rgb, caption="128×128 + Otsu box", width="stretch")
                    p2.image(prepared_preview.mask_rgb, caption="Otsu binary mask", width="stretch")
                    st.caption(
                        f"**{subject_label}** · Source `{prepared_preview.source_size[0]}×{prepared_preview.source_size[1]}` · "
                        f"Crop `{prepared_preview.crop_box}` · Mean intensity `{prepared_preview.mean_intensity:.3f}`"
                    )

    if image_bytes is not None and prepared_preview is not None:
        _run_and_display_analysis(
            image_bytes=image_bytes,
            subject_label=subject_label,
            state_key="try_last_analysis",
            threshold=float(threshold),
            show_gradcam=show_gradcam,
            trigger_clicked=analyze_clicked,
        )

    st.divider()
    with st.expander("Batch Screening & CSV Export", expanded=False):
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
            st.dataframe(
                batch_rows,
                width="stretch",
                hide_index=True,
                column_config={
                    "score": st.column_config.ProgressColumn(
                        "Tumor-class score",
                        format="percent",
                        min_value=0.0,
                        max_value=1.0,
                        color="auto-inverse",
                    ),
                    "latency_ms": st.column_config.NumberColumn(
                        "Latency (ms)",
                        format="%.1f ms",
                    ),
                },
            )
            st.download_button(
                "Download results (CSV)",
                data=_format_csv(batch_rows),
                file_name="mri_batch_predictions.csv",
                mime="text/csv",
            )


def _render_about_page() -> None:
    st.markdown("### How the Pipeline Works")
    s1, s2, s3 = st.columns(3)
    with s1:
        st.markdown(
            """
            <div class="step-card">
                <span class="step-num">STEP 1</span>
                <h4>Decode &amp; Normalize</h4>
                <p style="color:#c6d5ea; font-size:0.9rem;">
                    Validates JPEG/PNG dimensions, applies EXIF orientation correction,
                    and standardizes the scan to <code>128 × 128</code> pixels.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with s2:
        st.markdown(
            """
            <div class="step-card">
                <span class="step-num">STEP 2</span>
                <h4>Otsu Contour Cropping</h4>
                <p style="color:#c6d5ea; font-size:0.9rem;">
                    Thresholds the brain region with Otsu's method, extracts the largest
                    external contour with 3 px padding, and resizes to <code>50 × 50 × 3</code> BGR.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with s3:
        st.markdown(
            """
            <div class="step-card">
                <span class="step-num">STEP 3</span>
                <h4>CNN + Grad-CAM</h4>
                <p style="color:#c6d5ea; font-size:0.9rem;">
                    Runs the TensorFlow/Keras CNN for a binary sigmoid score and computes
                    Grad-CAM gradients on the final <code>Conv2D</code> layer (<code>conv2d_1</code>).
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("### CNN Architecture Summary")
    st.dataframe(
        [
            {"Layer": "Conv2D", "Configuration": "32 filters · 3×3 · ReLU · same", "Output Shape": "(50, 50, 32)"},
            {"Layer": "MaxPooling2D", "Configuration": "2×2 pool · stride 2", "Output Shape": "(25, 25, 32)"},
            {"Layer": "Conv2D (Grad-CAM target)", "Configuration": "64 filters · 3×3 · ReLU · same", "Output Shape": "(25, 25, 64)"},
            {"Layer": "MaxPooling2D", "Configuration": "2×2 pool · stride 2", "Output Shape": "(12, 12, 64)"},
            {"Layer": "Dropout", "Configuration": "rate = 0.60", "Output Shape": "(12, 12, 64)"},
            {"Layer": "Flatten → Dense → Dense", "Configuration": "128 ReLU → 1 Sigmoid", "Output Shape": "(1,)"},
        ],
        width="stretch",
        hide_index=True,
    )

    if st.button("Inspect loaded model architecture"):
        try:
            info = get_model_info(get_cached_model())
        except (FileNotFoundError, ImportError, OSError, ValueError) as error:
            st.error(f"Model unavailable: {error}")
        else:
            st.json(info)


def _render_github_page() -> None:
    st.markdown(
        f"""
        <div class="repo-card">
            <p class="hero-eyebrow">OPEN-SOURCE REPOSITORY</p>
            <h2 style="margin:0.15rem 0 0.4rem 0;">Benjaminax / brain-tumor-detection-</h2>
            <p style="color:#c6d5ea; max-width:680px;">
                Interactive brain MRI CNN classifier built with TensorFlow/Keras, OpenCV, and Streamlit,
                complete with bundled validation samples, Grad-CAM explainability, batch CSV export,
                and automated unit/integration/AppTest coverage.
            </p>
            <div class="pill-row">
                <span class="tech-pill">Python 3.11–3.14</span>
                <span class="tech-pill">TensorFlow 2.16–2.22</span>
                <span class="tech-pill">OpenCV Headless</span>
                <span class="tech-pill">Streamlit</span>
                <span class="tech-pill">Grad-CAM</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2 = st.columns(2)
    c1.link_button("Open GitHub Repository", REPO_URL, type="primary", width="stretch")
    c2.link_button("Report an Issue", f"{REPO_URL}/issues", width="stretch")

    st.markdown("#### Quick Local Setup")
    st.code(
        "git clone https://github.com/Benjaminax/brain-tumor-detection-.git\n"
        "cd brain-tumor-detection-\n"
        "pip install -r requirements.txt\n"
        "streamlit run app.py",
        language="bash",
    )


ROUTES = {
    "Home": _render_home_page,
    "Try it out": _render_try_it_page,
    "About": _render_about_page,
    "GitHub": _render_github_page,
}


def main() -> None:
    _render_styles()
    _render_header()

    chosen = st.segmented_control(
        "Navigation",
        options=list(ROUTES.keys()),
        default="Home",
        selection_mode="single",
        label_visibility="collapsed",
        width="stretch",
        key="main_nav",
    )
    active_route = chosen or st.session_state.get("active_route", "Home")
    st.session_state["active_route"] = active_route

    ROUTES[active_route]()

    st.divider()
    st.caption(
        "For educational research only. Uploaded images are processed in memory by the "
        "server running this app; do not upload identifiable or sensitive medical data."
    )


if __name__ == "__main__":
    main()
