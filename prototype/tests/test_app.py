import json
from pathlib import Path
import sys
import tempfile
import tkinter as tk
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import CourseworkApp, validate_values


class InputTests(unittest.TestCase):
    def test_decimal_comma_and_order(self):
        values = validate_values(["4,5", "20", "5", "1", "1500", "3", "34", "-118"])
        self.assertEqual(values.shape, (1, 8))
        self.assertEqual(values[0, 0], 4.5)

    def test_missing_nonfinite_negative_and_geographic_inputs(self):
        base = ["4", "20", "5", "1", "1500", "3", "34", "-118"]
        for index, invalid in [(0, ""), (0, "nan"), (0, "inf"), (0, "-1"), (3, "0"), (6, "100"), (7, "-200")]:
            values = base.copy()
            values[index] = invalid
            with self.subTest(index=index, invalid=invalid), self.assertRaises(ValueError):
                validate_values(values)
        with self.assertRaises(ValueError):
            validate_values(base[:7])


class DesktopWorkflowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            cls.root = tk.Tk()
        except tk.TclError as exc:
            raise unittest.SkipTest(f"Desktop display unavailable: {exc}")
        cls.root.withdraw()
        cls.app = CourseworkApp(cls.root)

    @classmethod
    def tearDownClass(cls):
        cls.root.destroy()

    def setUp(self):
        self.app.fill_example()
        self.app.predict()

    def test_real_checkpoint_example(self):
        self.assertAlmostEqual(self.app.last_result["prediction_usd"], self.app.example["predicted_mlp_usd"], places=6)
        self.assertFalse(self.app.last_result["out_of_training_range"])

    def test_all_dale_features_show_curve_or_missing_state(self):
        for feature, data in self.app.dale["features"].items():
            with self.subTest(feature=feature):
                self.app.selected_feature.set(feature)
                self.app.plot_dale()
                lines = self.app.canvas.figure.axes[0].lines
                if data["status"] == "ok":
                    self.assertGreaterEqual(len(lines), 1)
                    np.testing.assert_allclose(lines[0].get_ydata(), data["centered_effect_edges_usd"])
                    self.assertEqual(self.app.dale_message.cget("text"), "")
                else:
                    self.assertEqual(len(lines), 0)
                    self.assertTrue(self.app.dale_message.cget("text"))

    def test_training_range_warning(self):
        self.app.fields[1].set("1000")
        self.app.predict()
        self.assertIn("HouseAge", self.app.last_result["out_of_training_range"])
        self.assertIn("HouseAge", self.app.warning_label.cget("text"))

    def test_invalid_input_clears_previous_prediction(self):
        self.app.fields[0].set("nan")
        self.app.predict()
        self.assertIsNone(self.app.last_result)

    def test_export_recomputes_edited_fields(self):
        self.app.fields[1].set("30")
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "prediction.json"
            with patch("app.filedialog.asksaveasfilename", return_value=str(path)), patch("app.messagebox.showinfo"):
                self.app.export()
            saved = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(saved["features"]["HouseAge"], 30)
            expected = self.app.predictor.predict([[saved["features"][key] for key in self.app.example["features"]]])[0]
            self.assertAlmostEqual(saved["prediction_usd"], expected)
            self.assertIsNone(saved["prediction_interval"])

    def test_language_switch_preserves_inputs(self):
        self.app.fields[1].set("31")
        self.app.language.set("ru")
        self.app.build()
        self.assertEqual(self.app.fields[1].get(), "31")
        self.app.predict()
        self.assertIn("Прогноз", self.root.title())
        self.assertIsNotNone(self.app.last_result)
        self.app.language.set("kk")
        self.app.build()


if __name__ == "__main__":
    unittest.main()
