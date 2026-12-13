from __future__ import annotations

from io import BytesIO
import unittest

import numpy as np
from PIL import Image

from model.inference import (
    MAX_IMAGE_DIMENSION,
    _validate_dimensions,
    analyze_image,
    classify_score,
    generate_synthetic_mri,
    get_model_info,
    overlay_gradcam,
    predict_score,
    prepare_image,
    prepare_image_detailed,
    validate_threshold,
)


class FakeModel:
    input_shape = (None, 50, 50, 3)
    output_shape = (None, 1)
    layers: list[object] = []

    def __init__(self, predictions: np.ndarray) -> None:
        self.predictions = predictions

    def predict(self, model_input: np.ndarray, verbose: int = 0) -> np.ndarray:
        return self.predictions


class PrepareImageTests(unittest.TestCase):
    def make_image(self, mode: str = "RGB", fmt: str = "PNG", blank: bool = False) -> bytes:
        image = Image.new(mode, (64, 48), (0, 0, 0) if mode == "RGB" else (0, 0, 0, 255))
        if not blank:
            color = (180, 120, 80) if mode == "RGB" else (180, 120, 80, 255)
            for x in range(12, 52):
                for y in range(8, 40):
                    image.putpixel((x, y), color)
        output = BytesIO()
        image.save(output, format=fmt)
        return output.getvalue()

    def test_preprocessing_matches_model_shape_range_and_display(self) -> None:
        model_input, original, cropped = prepare_image(self.make_image())

        self.assertEqual(model_input.shape, (1, 50, 50, 3))
        self.assertEqual(model_input.dtype, np.float32)
        self.assertGreaterEqual(float(model_input.min()), 0.0)
        self.assertLessEqual(float(model_input.max()), 1.0)
        self.assertEqual(original.shape, (128, 128, 3))
        self.assertEqual(cropped.ndim, 3)

    def test_detailed_preprocessing_reports_contour_and_metadata(self) -> None:
        prepared = prepare_image_detailed(self.make_image(mode="RGBA", fmt="PNG"))
        self.assertTrue(prepared.contour_found)
        self.assertEqual(prepared.source_size, (64, 48))
        self.assertEqual(prepared.annotated_rgb.shape, (128, 128, 3))
        self.assertEqual(prepared.mask_rgb.shape, (128, 128, 3))
        self.assertGreater(prepared.mean_intensity, 0.0)

    def test_blank_image_falls_back_to_full_frame(self) -> None:
        prepared = prepare_image_detailed(self.make_image(fmt="JPEG", blank=True))
        self.assertFalse(prepared.contour_found)
        self.assertEqual(prepared.crop_box, (0, 0, 128, 128))
        self.assertEqual(prepared.cropped_rgb.shape, (128, 128, 3))

    def test_rejects_unsupported_format(self) -> None:
        image = Image.new("RGB", (32, 32), "black")
        output = BytesIO()
        image.save(output, format="GIF")
        with self.assertRaisesRegex(ValueError, "JPEG and PNG"):
            prepare_image(output.getvalue())

    def test_rejects_empty_or_non_image_uploads(self) -> None:
        with self.assertRaisesRegex(ValueError, "empty"):
            prepare_image(b"")
        with self.assertRaises(ValueError):
            prepare_image(b"not an image")

    def test_rejects_oversized_dimensions(self) -> None:
        with self.assertRaisesRegex(ValueError, "at most"):
            _validate_dimensions(MAX_IMAGE_DIMENSION + 1, 1)


class PredictAndGradCamTests(unittest.TestCase):
    def test_returns_single_sigmoid_score(self) -> None:
        score = predict_score(FakeModel(np.array([[0.72]])), np.zeros((1, 50, 50, 3)))
        self.assertEqual(score, 0.72)

    def test_rejects_invalid_model_output(self) -> None:
        with self.assertRaisesRegex(ValueError, "shape"):
            predict_score(FakeModel(np.array([[0.2, 0.8]])), np.zeros((1, 50, 50, 3)))
        with self.assertRaisesRegex(ValueError, "invalid"):
            predict_score(FakeModel(np.array([[np.nan]])), np.zeros((1, 50, 50, 3)))
        with self.assertRaisesRegex(ValueError, "invalid"):
            predict_score(FakeModel(np.array([[1.25]])), np.zeros((1, 50, 50, 3)))

    def test_classify_score_and_threshold_validation(self) -> None:
        self.assertEqual(classify_score(0.5, 0.5), (True, "Tumor-positive"))
        self.assertEqual(classify_score(0.49, 0.5), (False, "Tumor-negative"))
        self.assertEqual(classify_score(0.49, 0.4), (True, "Tumor-positive"))
        self.assertEqual(validate_threshold(0.75), 0.75)
        with self.assertRaisesRegex(ValueError, "threshold"):
            validate_threshold(1.5)
        with self.assertRaisesRegex(ValueError, "threshold"):
            validate_threshold(float("nan"))

    def test_overlay_gradcam_matches_image_dimensions(self) -> None:
        rgb = np.full((64, 48, 3), 100, dtype=np.uint8)
        heatmap = np.linspace(0.0, 1.0, 25, dtype=np.float32).reshape(5, 5)
        blended = overlay_gradcam(rgb, heatmap, alpha=0.4)
        self.assertEqual(blended.shape, (64, 48, 3))
        self.assertEqual(blended.dtype, np.uint8)

    def test_synthetic_mri_and_analyze_with_fake_model(self) -> None:
        phantom_bytes = generate_synthetic_mri(has_lesion=True, size=128)
        fake_model = FakeModel(np.array([[0.81]]))
        info = get_model_info(fake_model)
        self.assertEqual(info["layer_count"], 0)

        prepared, result = analyze_image(fake_model, phantom_bytes, threshold=0.6)
        self.assertEqual(prepared.model_input.shape, (1, 50, 50, 3))
        self.assertEqual(result.score, 0.81)
        self.assertTrue(result.positive)
        self.assertEqual(result.label, "Tumor-positive")
        self.assertGreaterEqual(result.inference_ms, 0.0)


if __name__ == "__main__":
    unittest.main()
