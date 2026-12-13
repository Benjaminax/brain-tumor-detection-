from __future__ import annotations

from pathlib import Path
import unittest

from streamlit.testing.v1 import AppTest

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


class StreamlitAppTests(unittest.TestCase):
    def test_initial_render_shows_disclaimer_and_prompt(self) -> None:
        at = AppTest.from_file(APP_PATH, default_timeout=30)
        at.run()

        self.assertFalse(at.exception)
        self.assertEqual(at.title[0].value, "Brain tumor image classifier")
        self.assertTrue(any("Not for medical use" in md.value for md in at.markdown))
        self.assertTrue(any("Upload an image" in info.value for info in at.info))

    def test_synthetic_phantom_inference_and_threshold_update(self) -> None:
        at = AppTest.from_file(APP_PATH, default_timeout=60)
        at.run()

        at.sidebar.radio[0].set_value("Synthetic phantom (demo)").run()
        self.assertFalse(at.exception)

        analyze_buttons = [b for b in at.button if b.label == "Analyze image"]
        self.assertEqual(len(analyze_buttons), 1)
        analyze_buttons[0].click().run()

        self.assertFalse(at.exception)
        metric_labels = [m.label for m in at.metric]
        self.assertIn("Tumor-class score", metric_labels)
        self.assertIn("Decision threshold", metric_labels)
        self.assertIn("Inference latency", metric_labels)

        # Adjusting threshold updates the displayed threshold metric without errors
        at.sidebar.slider[0].set_value(0.85).run()
        self.assertFalse(at.exception)
        threshold_metric = next(m for m in at.metric if m.label == "Decision threshold")
        self.assertEqual(threshold_metric.value, "85%")

    def test_sidebar_model_inspection(self) -> None:
        at = AppTest.from_file(APP_PATH, default_timeout=60)
        at.run()

        inspect_buttons = [b for b in at.sidebar.button if b.label == "Inspect loaded model"]
        self.assertEqual(len(inspect_buttons), 1)
        inspect_buttons[0].click().run()

        self.assertFalse(at.exception)
        self.assertTrue(len(at.sidebar.json) >= 1)

    def test_bundled_example_scan_and_batch_mode(self) -> None:
        at = AppTest.from_file(APP_PATH, default_timeout=60)
        at.run()

        at.sidebar.radio[0].set_value("Example MRI scans (bundled)").run()
        self.assertFalse(at.exception)
        self.assertGreaterEqual(len(at.sidebar.selectbox), 1)

        analyze_buttons = [b for b in at.button if b.label == "Analyze image"]
        self.assertEqual(len(analyze_buttons), 1)
        analyze_buttons[0].click().run()
        self.assertFalse(at.exception)
        self.assertIn("Tumor-class score", [m.label for m in at.metric])

        batch_sample_buttons = [
            b for b in at.button if b.label.startswith("Run batch on bundled examples")
        ]
        self.assertEqual(len(batch_sample_buttons), 1)
        batch_sample_buttons[0].click().run()
        self.assertFalse(at.exception)
        self.assertIn("Images processed", [m.label for m in at.metric])
        processed = next(m for m in at.metric if m.label == "Images processed")
        self.assertEqual(processed.value, "6")


if __name__ == "__main__":
    unittest.main()
