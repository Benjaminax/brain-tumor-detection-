from __future__ import annotations

from pathlib import Path
import unittest

from streamlit.testing.v1 import AppTest

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


class StreamlitAppTests(unittest.TestCase):
    def test_home_route_renders_samples_and_runs_analysis(self) -> None:
        at = AppTest.from_file(APP_PATH, default_timeout=60)
        at.run()

        self.assertFalse(at.exception)
        self.assertTrue(any("Brain Tumor Detection Using CNN" in md.value for md in at.markdown))
        self.assertEqual(at.segmented_control[0].value, "Home")

        analyze_buttons = [b for b in at.button if b.label == "Analyze Sample 1"]
        self.assertEqual(len(analyze_buttons), 1)
        analyze_buttons[0].click().run()

        self.assertFalse(at.exception)
        metric_labels = [m.label for m in at.metric]
        self.assertIn("Tumor-class score", metric_labels)
        self.assertIn("Negative complement", metric_labels)
        self.assertIn("Decision threshold", metric_labels)
        self.assertIn("Inference latency", metric_labels)

    def test_try_it_out_phantom_threshold_and_batch_mode(self) -> None:
        at = AppTest.from_file(APP_PATH, default_timeout=60)
        at.run()

        at.segmented_control[0].set_value("Try it out").run()
        self.assertFalse(at.exception)
        self.assertTrue(any("Upload a JPEG or PNG" in info.value for info in at.info))

        at.radio[0].set_value("Synthetic phantom (demo)").run()
        self.assertFalse(at.exception)

        analyze_buttons = [b for b in at.button if b.label == "Analyze scan"]
        self.assertEqual(len(analyze_buttons), 1)
        analyze_buttons[0].click().run()
        self.assertFalse(at.exception)
        self.assertIn("Tumor-class score", [m.label for m in at.metric])

        at.slider[0].set_value(0.85).run()
        self.assertFalse(at.exception)
        threshold_metric = next(m for m in at.metric if m.label == "Decision threshold")
        self.assertEqual(threshold_metric.value, "85%")

        batch_buttons = [
            b for b in at.button if b.label.startswith("Run batch on bundled examples")
        ]
        self.assertEqual(len(batch_buttons), 1)
        batch_buttons[0].click().run()
        self.assertFalse(at.exception)
        processed = next(m for m in at.metric if m.label == "Images processed")
        self.assertEqual(processed.value, "6")

    def test_about_and_github_routes(self) -> None:
        at = AppTest.from_file(APP_PATH, default_timeout=60)
        at.run()

        at.segmented_control[0].set_value("About").run()
        self.assertFalse(at.exception)
        inspect_buttons = [
            b for b in at.button if b.label == "Inspect loaded model architecture"
        ]
        self.assertEqual(len(inspect_buttons), 1)
        inspect_buttons[0].click().run()
        self.assertFalse(at.exception)
        self.assertTrue(len(at.json) >= 1)

        at.segmented_control[0].set_value("GitHub").run()
        self.assertFalse(at.exception)
        self.assertTrue(any("Benjaminax / brain-tumor-detection-" in md.value for md in at.markdown))


if __name__ == "__main__":
    unittest.main()
