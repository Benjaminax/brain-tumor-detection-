from __future__ import annotations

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


st.set_page_config(
    page_title="Brain MRI Classifier",
    page_icon="logo/brain.png",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource(show_spinner="Loading CNN model...")
def get_cached_model() -> Any:
    return load_model()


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
        .stApp { background: #101923; }
        .block-container { max-width: 1120px; padding-top: 2rem; padding-bottom: 2.5rem; }
        .eyebrow {
            color: #77d6c6; font-size: 0.78rem; font-weight: 700;
            letter-spacing: 0.14em; text-transform: uppercase; margin-bottom: 0.25rem;
        }
        .disclaimer {
            background: #302619; border: 1px solid #70582e; border-radius: 10px;
            color: #f5dfb3; padding: 0.95rem 1.1rem; margin-bottom: 1.25rem;
        }
        .metric-card {
            background: #16222f; border: 1px solid #26394d; border-radius: 10px;
            padding: 0.9rem 1rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _render_sidebar() -> dict[str, Any]:
    sample_paths = list_sample_images()
    with st.sidebar:
        st.header("Analysis controls")
        source_options = ["Upload image"]
        if sample_paths:
            source_options.append("Example MRI scans (bundled)")
        source_options.append("Synthetic phantom (demo)")

        input_source = st.radio(
            "Input source",
            options=source_options,
            index=0,
            help="Upload your own scan, pick a bundled example MRI, or use a synthetic phantom.",
        )

        selected_sample: Path | None = None
        phantom_variant = "Lesion-like phantom"
        if input_source == "Example MRI scans (bundled)" and sample_paths:
            sample_by_name = {path.name: path for path in sample_paths}
            chosen_name = st.selectbox(
                "Example MRI scan",
                options=list(sample_by_name.keys()),
                help="Bundled example MRI scans included for quick evaluation.",
            )
            selected_sample = sample_by_name[chosen_name]
        elif input_source == "Synthetic phantom (demo)":
            phantom_variant = st.selectbox(
                "Phantom preset",
                options=["Lesion-like phantom", "Baseline phantom"],
                help="Generated in memory for pipeline testing only — not a real MRI.",
            )

        threshold = st.slider(
            "Classification threshold",
            min_value=0.10,
            max_value=0.90,
            value=DEFAULT_THRESHOLD,
            step=0.05,
            help="Scores at or above this cutoff are labeled Tumor-positive.",
        )
        show_crop_box = st.toggle("Show Otsu contour box", value=True)
        show_gradcam = st.toggle(
            "Compute Grad-CAM overlay",
            value=True,
            help="Highlights convolutional feature activations on the cropped input.",
        )

        st.divider()
        with st.expander("Model & pipeline details", expanded=False):
            st.markdown(
                "- **Input size:** `50 × 50 × 3` (BGR, `[0, 1]`)\n"
                "- **Preprocessing:** EXIF fix → `128 × 128` → Otsu crop\n"
                "- **Output:** Single sigmoid unit (`yes` class)"
            )
            if st.button("Inspect loaded model", width="stretch"):
                try:
                    info = get_model_info(get_cached_model())
                except (FileNotFoundError, ImportError, OSError, ValueError) as error:
                    st.error(f"Model unavailable: {error}")
                else:
                    st.json(info)

    return {
        "input_source": input_source,
        "selected_sample": selected_sample,
        "sample_paths": sample_paths,
        "phantom_variant": phantom_variant,
        "threshold": float(threshold),
        "show_crop_box": show_crop_box,
        "show_gradcam": show_gradcam,
    }


def _resolve_single_input(settings: dict[str, Any]) -> tuple[bytes | None, str | None, str]:
    if settings["input_source"] == "Example MRI scans (bundled)":
        sample_path: Path | None = settings["selected_sample"]
        if sample_path is None:
            return None, None, "example"
        return sample_path.read_bytes(), sample_path.name, "example"

    if settings["input_source"] == "Synthetic phantom (demo)":
        has_lesion = settings["phantom_variant"] == "Lesion-like phantom"
        image_bytes = generate_synthetic_mri(has_lesion=has_lesion)
        filename = (
            "synthetic_lesion_phantom.png"
            if has_lesion
            else "synthetic_baseline_phantom.png"
        )
        return image_bytes, filename, "synthetic"

    uploaded_file = st.file_uploader(
        "Choose an MRI image (JPG or PNG)",
        type=["jpg", "jpeg", "png"],
        key="single_uploader",
    )
    if uploaded_file is None:
        return None, None, "upload"
    return uploaded_file.getvalue(), uploaded_file.name, "upload"


def _render_prediction(
    prepared: ImagePreparationResult,
    result: PredictionResult,
    threshold: float,
    show_gradcam: bool,
) -> None:
    positive, label = classify_score(result.score, threshold)
    delta_pp = result.score - threshold

    st.subheader("Model output")
    if positive:
        st.warning(f"Classification: **{label}** (threshold {threshold:.0%})")
    else:
        st.success(f"Classification: **{label}** (threshold {threshold:.0%})")

    col_score, col_thresh, col_latency = st.columns(3)
    col_score.metric(
        "Tumor-class score",
        f"{result.score:.1%}",
        delta=f"{delta_pp:+.1%} vs threshold",
        delta_color="inverse",
    )
    col_thresh.metric("Decision threshold", f"{threshold:.0%}")
    col_latency.metric("Inference latency", f"{result.inference_ms:.1f} ms")

    st.progress(min(max(result.score, 0.0), 1.0))
    st.caption(
        "This score is the model's raw sigmoid output, not a calibrated "
        "probability or a measure of diagnostic certainty."
    )

    if show_gradcam and result.gradcam_overlay_rgb is not None:
        st.markdown("#### Activation inspection (Grad-CAM)")
        crop_col, cam_col = st.columns(2)
        crop_col.image(
            prepared.cropped_rgb,
            caption="Model crop input",
            width="stretch",
        )
        cam_col.image(
            result.gradcam_overlay_rgb,
            caption="Last Conv2D Grad-CAM overlay",
            width="stretch",
        )
        st.caption(
            "Grad-CAM visualizes gradients wrt the final convolutional layer and "
            "is intended for research interpretability only, not clinical localization."
        )


def _record_history(filename: str, score: float, threshold: float, label: str) -> None:
    history: list[dict[str, Any]] = st.session_state.setdefault("scan_history", [])
    history.insert(
        0,
        {
            "file": filename,
            "score": round(score, 4),
            "threshold": round(threshold, 2),
            "classification": label,
        },
    )
    del history[25:]


def _render_single_tab(settings: dict[str, Any]) -> None:
    if settings["input_source"] == "Example MRI scans (bundled)" and settings["sample_paths"]:
        with st.expander("Bundled example MRI gallery", expanded=True):
            cols = st.columns(len(settings["sample_paths"]))
            selected_name = (
                settings["selected_sample"].name if settings["selected_sample"] else None
            )
            for col, path in zip(cols, settings["sample_paths"]):
                marker = "Selected: " if path.name == selected_name else ""
                col.image(
                    str(path),
                    caption=f"{marker}{path.name}",
                    width="stretch",
                )

    image_bytes, filename, source_kind = _resolve_single_input(settings)
    if image_bytes is None or filename is None:
        st.info(
            "Upload an image (or select Example MRI scans / Synthetic phantom in the sidebar) to enable analysis."
        )
        return

    if source_kind == "example":
        st.caption(f"Using bundled example MRI `{filename}`.")
    elif source_kind == "synthetic":
        st.caption(
            f"Using in-memory synthetic phantom `{filename}` (not a clinical MRI scan)."
        )

    try:
        prepared = prepare_image_detailed(image_bytes)
    except (OSError, ValueError) as error:
        st.error(f"Could not read this image: {error}")
        return

    original_column, prepared_column = st.columns(2)
    scan_preview = (
        prepared.annotated_rgb if settings["show_crop_box"] else prepared.original_rgb
    )
    original_caption = (
        "Preprocessed scan (with Otsu crop box)"
        if settings["show_crop_box"] and prepared.contour_found
        else "Preprocessed scan (128 × 128)"
    )
    original_column.image(scan_preview, caption=original_caption, width="stretch")
    prepared_column.image(
        prepared.cropped_rgb,
        caption=f"Model input crop (from {prepared.source_size[0]} × {prepared.source_size[1]} px)",
        width="stretch",
    )

    st.caption(
        f"Contour detected: **{'Yes' if prepared.contour_found else 'No (full-frame fallback)'}** · "
        f"Crop box: `{prepared.crop_box}` · Mean normalized intensity: `{prepared.mean_intensity:.3f}`"
    )

    image_hash = hashlib.sha256(image_bytes).hexdigest()
    cache_key = (image_hash, settings["show_gradcam"])
    cached = st.session_state.get("last_analysis")

    if st.button("Analyze image", type="primary"):
        with st.spinner("Running the model..."):
            try:
                model = get_cached_model()
                prepared_res, pred_res = analyze_image(
                    model,
                    image_bytes,
                    threshold=settings["threshold"],
                    include_gradcam=settings["show_gradcam"],
                )
            except (FileNotFoundError, ImportError, OSError, ValueError) as error:
                st.error(f"Analysis could not be completed: {error}")
                return
            st.session_state["last_analysis"] = {
                "key": cache_key,
                "prepared": prepared_res,
                "result": pred_res,
            }
            _, label = classify_score(pred_res.score, settings["threshold"])
            _record_history(filename, pred_res.score, settings["threshold"], label)
            cached = st.session_state["last_analysis"]

    if cached and cached.get("key") == cache_key:
        _render_prediction(
            cached["prepared"],
            cached["result"],
            settings["threshold"],
            settings["show_gradcam"],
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


def _render_batch_tab(settings: dict[str, Any]) -> None:
    sample_paths: list[Path] = settings["sample_paths"]
    uploads = st.file_uploader(
        "Upload multiple MRI images (JPG or PNG)",
        type=["jpg", "jpeg", "png"],
        accept_multiple_files=True,
        key="batch_uploader",
    )

    col_upload_btn, col_sample_btn = st.columns(2)
    run_uploads = col_upload_btn.button(
        "Run batch on uploaded files",
        type="primary",
        disabled=not uploads,
        width="stretch",
    )
    run_samples = col_sample_btn.button(
        f"Run batch on bundled examples ({len(sample_paths)})",
        disabled=not sample_paths,
        width="stretch",
    )

    if run_uploads and uploads:
        rows = _run_batch(
            [(file_obj.name, file_obj.getvalue()) for file_obj in uploads],
            settings["threshold"],
        )
        if rows is not None:
            st.session_state["batch_results"] = rows
    elif run_samples and sample_paths:
        rows = _run_batch(
            [(path.name, path.read_bytes()) for path in sample_paths],
            settings["threshold"],
        )
        if rows is not None:
            st.session_state["batch_results"] = rows
    elif not uploads and not st.session_state.get("batch_results"):
        st.info(
            "Upload JPEG/PNG images or click **Run batch on bundled examples** to screen multiple scans and export CSV results."
        )

    batch_rows = st.session_state.get("batch_results")
    if batch_rows:
        valid_rows = [r for r in batch_rows if r["status"] == "ok"]
        positives = sum(1 for r in valid_rows if (r["score"] or 0.0) >= settings["threshold"])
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


def main() -> None:
    _render_styles()
    settings = _render_sidebar()

    st.markdown('<p class="eyebrow">Brain MRI · Research demo</p>', unsafe_allow_html=True)
    st.title("Brain tumor image classifier")
    st.write(
        "Upload brain MRI scans to run the bundled binary CNN in memory, inspect "
        "contour-cropped inputs, explore threshold sensitivity, and visualize Grad-CAM activations."
    )
    st.markdown(
        '<div class="disclaimer"><strong>Not for medical use.</strong> '
        "This experimental classifier is not a diagnostic tool and must not be "
        "used to make clinical decisions. Results can be wrong; consult a qualified "
        "healthcare professional.</div>",
        unsafe_allow_html=True,
    )

    tab_single, tab_batch = st.tabs(["Single scan", "Batch analysis"])
    with tab_single:
        _render_single_tab(settings)
    with tab_batch:
        _render_batch_tab(settings)

    history = st.session_state.get("scan_history")
    if history:
        with st.expander(f"Session history ({len(history)} scans)", expanded=False):
            st.dataframe(history, width="stretch", hide_index=True)

    st.divider()
    st.caption(
        "For educational research only. Uploaded images are processed in memory by the "
        "server running this app; do not upload identifiable or sensitive medical data."
    )


if __name__ == "__main__":
    main()
