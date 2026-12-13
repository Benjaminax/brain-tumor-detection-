from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from time import perf_counter
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps


MODEL_PATH = Path(__file__).resolve().parent / "models" / "best_model.keras"
SAMPLES_DIR = Path(__file__).resolve().parent.parent / "samples"
MODEL_IMAGE_SIZE = 50
PREPROCESS_IMAGE_SIZE = 128
MAX_IMAGE_DIMENSION = 8192
MAX_IMAGE_PIXELS = 25_000_000
DEFAULT_THRESHOLD = 0.5


@dataclass(frozen=True)
class ImagePreparationResult:
    """Outputs and metadata produced by preprocessing a single MRI upload."""

    model_input: np.ndarray
    original_rgb: np.ndarray
    cropped_rgb: np.ndarray
    annotated_rgb: np.ndarray
    mask_rgb: np.ndarray
    source_size: tuple[int, int]
    crop_box: tuple[int, int, int, int]
    contour_found: bool
    mean_intensity: float


@dataclass(frozen=True)
class PredictionResult:
    """Validated binary classification output and optional Grad-CAM artifacts."""

    score: float
    positive: bool
    label: str
    threshold: float
    inference_ms: float
    gradcam_heatmap: np.ndarray | None = None
    gradcam_overlay_rgb: np.ndarray | None = None


def load_model() -> Any:
    """Load the bundled Keras model without requiring the training dataset."""
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Model file was not found: {MODEL_PATH}")

    try:
        import tensorflow as tf
    except ImportError as error:
        raise ImportError(
            "TensorFlow is required to run inference. Install requirements.txt."
        ) from error

    return tf.keras.models.load_model(MODEL_PATH, compile=False)


def get_model_info(model: Any) -> dict[str, Any]:
    """Return lightweight architecture metadata for a loaded Keras or mock model."""
    layers = list(getattr(model, "layers", []) or [])
    last_conv = _find_last_conv_layer_name(layers)
    total_params: int | None = None
    count_params = getattr(model, "count_params", None)
    if callable(count_params):
        try:
            total_params = int(count_params())
        except Exception:
            total_params = None

    return {
        "input_shape": getattr(model, "input_shape", (None, MODEL_IMAGE_SIZE, MODEL_IMAGE_SIZE, 3)),
        "output_shape": getattr(model, "output_shape", (None, 1)),
        "layer_count": len(layers),
        "total_params": total_params,
        "last_conv_layer": last_conv,
    }


def prepare_image_detailed(image_bytes: bytes) -> ImagePreparationResult:
    """Decode, contour-crop, and normalize one MRI image with pipeline metadata."""
    if not image_bytes:
        raise ValueError("The uploaded file is empty.")

    try:
        with Image.open(BytesIO(image_bytes)) as source:
            if source.format not in {"JPEG", "PNG"}:
                raise ValueError("Only JPEG and PNG images are supported.")
            _validate_dimensions(source.width, source.height)
            source.load()
            image = ImageOps.exif_transpose(source).convert("RGB")
    except (OSError, Image.DecompressionBombError) as error:
        raise ValueError("The file is not a valid, safely sized JPEG or PNG image.") from error

    source_size = image.size
    rgb_image = np.asarray(image, dtype=np.uint8)
    bgr_image = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)
    bgr_image = cv2.resize(
        bgr_image,
        (PREPROCESS_IMAGE_SIZE, PREPROCESS_IMAGE_SIZE),
        interpolation=cv2.INTER_AREA,
    )

    gray_image = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2GRAY)
    _, threshold = cv2.threshold(
        gray_image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    contours, _ = cv2.findContours(
        threshold, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
    )

    annotated_bgr = bgr_image.copy()
    if contours:
        x, y, width, height = cv2.boundingRect(
            max(contours, key=cv2.contourArea)
        )
        padding = 3
        left = max(0, x - padding)
        top = max(0, y - padding)
        right = min(PREPROCESS_IMAGE_SIZE, x + width + padding)
        bottom = min(PREPROCESS_IMAGE_SIZE, y + height + padding)
        cropped_bgr = bgr_image[top:bottom, left:right]
        crop_box = (left, top, right, bottom)
        contour_found = True
        cv2.rectangle(
            annotated_bgr,
            (left, top),
            (max(left, right - 1), max(top, bottom - 1)),
            (227, 146, 119),  # #7792E3 in BGR
            1,
        )
    else:
        cropped_bgr = bgr_image
        crop_box = (0, 0, PREPROCESS_IMAGE_SIZE, PREPROCESS_IMAGE_SIZE)
        contour_found = False

    if cropped_bgr.size == 0:
        raise ValueError("No usable image region could be extracted.")

    model_image = cv2.resize(
        cropped_bgr,
        (MODEL_IMAGE_SIZE, MODEL_IMAGE_SIZE),
        interpolation=cv2.INTER_AREA,
    )
    model_input = np.expand_dims(model_image.astype(np.float32) / 255.0, axis=0)

    mask_rgb = cv2.cvtColor(threshold, cv2.COLOR_GRAY2RGB)

    return ImagePreparationResult(
        model_input=model_input,
        original_rgb=cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB),
        cropped_rgb=cv2.cvtColor(cropped_bgr, cv2.COLOR_BGR2RGB),
        annotated_rgb=cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB),
        mask_rgb=mask_rgb,
        source_size=source_size,
        crop_box=crop_box,
        contour_found=contour_found,
        mean_intensity=float(model_input.mean()),
    )


def prepare_image(image_bytes: bytes) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Decode and preprocess one MRI image using the model's training pipeline."""
    prepared = prepare_image_detailed(image_bytes)
    return prepared.model_input, prepared.original_rgb, prepared.cropped_rgb


def validate_threshold(threshold: float) -> float:
    """Validate that a classification threshold is a finite value within [0, 1]."""
    value = float(threshold)
    if not np.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError("Decision threshold must be between 0.0 and 1.0.")
    return value


def classify_score(score: float, threshold: float = DEFAULT_THRESHOLD) -> tuple[bool, str]:
    """Map a validated sigmoid score to a binary label using the given threshold."""
    cutoff = validate_threshold(threshold)
    positive = score >= cutoff
    return positive, "Tumor-positive" if positive else "Tumor-negative"


def predict_score(model: Any, model_input: np.ndarray) -> float:
    """Return a validated tumor-class score from the model's binary output."""
    predictions = np.asarray(model.predict(model_input, verbose=0))
    if predictions.shape != (1, 1):
        raise ValueError(
            f"Expected one binary prediction, received shape {predictions.shape}."
        )

    score = float(predictions[0, 0])
    if not np.isfinite(score) or not 0.0 <= score <= 1.0:
        raise ValueError("The model returned an invalid tumor-class score.")
    return score


def compute_gradcam(
    model: Any,
    model_input: np.ndarray,
    layer_name: str | None = None,
) -> np.ndarray | None:
    """Compute a normalized Grad-CAM heatmap for the last Conv2D layer, if available."""
    layers = list(getattr(model, "layers", []) or [])
    if not layers:
        return None

    target_name = layer_name or _find_last_conv_layer_name(layers)
    if target_name is None:
        return None

    target_idx = next(
        (idx for idx, layer in enumerate(layers) if getattr(layer, "name", None) == target_name),
        None,
    )
    if target_idx is None:
        return None

    try:
        import tensorflow as tf
    except ImportError:
        return None

    input_tensor = tf.convert_to_tensor(model_input, dtype=tf.float32)
    with tf.GradientTape() as tape:
        hidden = input_tensor
        conv_output = None
        for idx, layer in enumerate(layers):
            hidden = layer(hidden, training=False)
            if idx == target_idx:
                conv_output = hidden
                tape.watch(conv_output)
        if conv_output is None or hidden.shape[-1] != 1:
            return None
        target_score = hidden[:, 0]

    gradients = tape.gradient(target_score, conv_output)
    if gradients is None:
        return None

    pooled_grads = tf.reduce_mean(gradients, axis=(0, 1, 2))
    activations = conv_output[0]
    heatmap = tf.reduce_sum(activations * pooled_grads, axis=-1)
    heatmap = tf.nn.relu(heatmap).numpy().astype(np.float32)

    max_value = float(heatmap.max()) if heatmap.size else 0.0
    if max_value > 0.0 and np.isfinite(max_value):
        heatmap = heatmap / max_value
    else:
        heatmap = np.zeros_like(heatmap, dtype=np.float32)
    return np.clip(heatmap, 0.0, 1.0)


def overlay_gradcam(
    rgb_image: np.ndarray,
    heatmap: np.ndarray,
    alpha: float = 0.42,
) -> np.ndarray:
    """Blend a normalized Grad-CAM heatmap onto an RGB image."""
    if rgb_image.ndim != 3 or rgb_image.shape[2] != 3:
        raise ValueError("rgb_image must have shape (height, width, 3).")
    if heatmap.ndim != 2 or heatmap.size == 0:
        raise ValueError("heatmap must be a non-empty 2D array.")

    height, width = rgb_image.shape[:2]
    resized_heatmap = cv2.resize(
        np.clip(heatmap.astype(np.float32), 0.0, 1.0),
        (width, height),
        interpolation=cv2.INTER_CUBIC,
    )
    heatmap_uint8 = np.uint8(np.clip(resized_heatmap, 0.0, 1.0) * 255)
    colormap = getattr(cv2, "COLORMAP_TURBO", cv2.COLORMAP_JET)
    colored_bgr = cv2.applyColorMap(heatmap_uint8, colormap)
    colored_rgb = cv2.cvtColor(colored_bgr, cv2.COLOR_BGR2RGB)

    blend = (1.0 - alpha) * rgb_image.astype(np.float32) + alpha * colored_rgb.astype(np.float32)
    return np.clip(blend, 0, 255).astype(np.uint8)


def analyze_image(
    model: Any,
    image_bytes: bytes,
    threshold: float = DEFAULT_THRESHOLD,
    include_gradcam: bool = True,
) -> tuple[ImagePreparationResult, PredictionResult]:
    """Run full preprocessing, prediction, and optional Grad-CAM on one MRI upload."""
    cutoff = validate_threshold(threshold)
    prepared = prepare_image_detailed(image_bytes)

    start = perf_counter()
    score = predict_score(model, prepared.model_input)
    heatmap = compute_gradcam(model, prepared.model_input) if include_gradcam else None
    inference_ms = (perf_counter() - start) * 1000.0

    overlay = (
        overlay_gradcam(prepared.cropped_rgb, heatmap)
        if heatmap is not None
        else None
    )
    positive, label = classify_score(score, cutoff)
    return prepared, PredictionResult(
        score=score,
        positive=positive,
        label=label,
        threshold=cutoff,
        inference_ms=inference_ms,
        gradcam_heatmap=heatmap,
        gradcam_overlay_rgb=overlay,
    )


def generate_synthetic_mri(
    has_lesion: bool = True,
    size: int = 256,
    seed: int = 42,
) -> bytes:
    """Create a synthetic brain-phantom PNG in memory for non-clinical demo testing."""
    rng = np.random.default_rng(seed)
    canvas = np.zeros((size, size), dtype=np.float32)
    center = (size // 2, size // 2)

    # Outer skull ring and brain parenchyma phantom
    cv2.ellipse(canvas, center, (int(size * 0.34), int(size * 0.41)), 0, 0, 360, 0.85, -1)
    cv2.ellipse(canvas, center, (int(size * 0.30), int(size * 0.37)), 0, 0, 360, 0.42, -1)

    # Symmetric dark ventricles
    cv2.ellipse(
        canvas,
        (int(size * 0.45), int(size * 0.48)),
        (int(size * 0.045), int(size * 0.095)),
        -15,
        0,
        360,
        0.12,
        -1,
    )
    cv2.ellipse(
        canvas,
        (int(size * 0.55), int(size * 0.48)),
        (int(size * 0.045), int(size * 0.095)),
        15,
        0,
        360,
        0.12,
        -1,
    )

    if has_lesion:
        cv2.circle(canvas, (int(size * 0.61), int(size * 0.38)), int(size * 0.08), 0.92, -1)
        cv2.circle(canvas, (int(size * 0.61), int(size * 0.38)), int(size * 0.05), 0.98, -1)

    canvas = cv2.GaussianBlur(canvas, (0, 0), sigmaX=max(1.2, size / 96.0))
    noise = rng.normal(0.0, 0.025, size=canvas.shape).astype(np.float32)
    phantom = np.clip((canvas + noise) * 255.0, 0, 255).astype(np.uint8)
    rgb = np.stack([phantom, phantom, phantom], axis=-1)

    output = BytesIO()
    Image.fromarray(rgb).save(output, format="PNG")
    return output.getvalue()


def list_sample_images(samples_dir: Path | None = None) -> list[Path]:
    """Return sorted paths to bundled example MRI scan files."""
    directory = samples_dir or SAMPLES_DIR
    if not directory.is_dir():
        return []
    allowed_suffixes = {".jpg", ".jpeg", ".png"}
    return sorted(
        (
            path
            for path in directory.iterdir()
            if path.is_file() and path.suffix.lower() in allowed_suffixes
        ),
        key=lambda p: p.name.lower(),
    )


def _find_last_conv_layer_name(layers: list[Any]) -> str | None:
    for layer in reversed(layers):
        class_name = layer.__class__.__name__.lower()
        name = getattr(layer, "name", "")
        if "conv2d" in class_name or "conv" in name.lower():
            return name or None
    return None


def _validate_dimensions(width: int, height: int) -> None:
    if width < 1 or height < 1:
        raise ValueError("The uploaded image has invalid dimensions.")
    if (
        width > MAX_IMAGE_DIMENSION
        or height > MAX_IMAGE_DIMENSION
        or width * height > MAX_IMAGE_PIXELS
    ):
        raise ValueError(
            f"Images must be at most {MAX_IMAGE_DIMENSION} pixels per side "
            f"and {MAX_IMAGE_PIXELS:,} pixels total."
        )
