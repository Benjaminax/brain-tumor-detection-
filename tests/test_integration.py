from __future__ import annotations

import unittest

import numpy as np

from model.inference import (
    analyze_image,
    generate_synthetic_mri,
    get_model_info,
    list_sample_images,
    load_model,
)


class ModelIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.model = load_model()

    def test_bundled_model_metadata(self) -> None:
        info = get_model_info(self.model)
        self.assertEqual(tuple(info["input_shape"]), (None, 50, 50, 3))
        self.assertEqual(tuple(info["output_shape"]), (None, 1))
        self.assertGreater(info["layer_count"], 0)
        self.assertGreater(info["total_params"] or 0, 0)
        self.assertIsNotNone(info["last_conv_layer"])

    def test_bundled_example_scans_classify_and_produce_gradcam(self) -> None:
        sample_paths = list_sample_images()
        self.assertEqual(len(sample_paths), 6)

        for path in sample_paths:
            prepared, result = analyze_image(
                self.model,
                path.read_bytes(),
                threshold=0.5,
                include_gradcam=True,
            )
            self.assertEqual(prepared.model_input.shape, (1, 50, 50, 3))
            self.assertTrue(np.isfinite(result.score))
            self.assertIsNotNone(result.gradcam_overlay_rgb)
            if "_no" in path.name.lower():
                self.assertFalse(result.positive, f"Expected negative for {path.name}")
            else:
                self.assertTrue(result.positive, f"Expected positive for {path.name}")

    def test_end_to_end_inference_and_gradcam_on_synthetic_scans(self) -> None:
        for has_lesion in (True, False):
            image_bytes = generate_synthetic_mri(has_lesion=has_lesion, size=192)
            prepared, result = analyze_image(
                self.model,
                image_bytes,
                threshold=0.5,
                include_gradcam=True,
            )

            self.assertEqual(prepared.model_input.shape, (1, 50, 50, 3))
            self.assertTrue(np.isfinite(result.score))
            self.assertGreaterEqual(result.score, 0.0)
            self.assertLessEqual(result.score, 1.0)
            self.assertIsNotNone(result.gradcam_heatmap)
            assert result.gradcam_heatmap is not None
            self.assertEqual(result.gradcam_heatmap.ndim, 2)
            self.assertGreaterEqual(float(result.gradcam_heatmap.min()), 0.0)
            self.assertLessEqual(float(result.gradcam_heatmap.max()), 1.0)
            assert result.gradcam_overlay_rgb is not None
            self.assertEqual(result.gradcam_overlay_rgb.shape, prepared.cropped_rgb.shape)


if __name__ == "__main__":
    unittest.main()
