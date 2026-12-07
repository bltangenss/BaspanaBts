import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from ml.deep_models import build_deep_model
from ml.deep_predictor import DeepPredictor, deep_fingerprint, load_deep_model, save_deep_model
from ml.predictor import CATEGORICAL, InputError, fit_preprocessor, load_model


class DeepInferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.records = [dict(area_m2=40+i*10, rooms=2+i%2, current_floor=3+i,
                            total_floors=10, year_of_construction=2000+i,
                            district="A" if i%2 else "B", building_type="brick", apartment_condition="unknown")
                       for i in range(4)]

    def make_predictor(self):
        torch.manual_seed(19)
        pre = fit_preprocessor(self.records, [20e6, 25e6, 31e6, 36e6])
        model = build_deep_model({"kind": "ft_transformer"}, pre.input_dim, [len(pre.categories[n]) for n in CATEGORICAL])
        predictor = DeepPredictor(model, pre, {}, 2e6, model_config=model.model_config)
        predictor.metadata = {"inference_fingerprint": deep_fingerprint(predictor), "model_id": "test-deep"}
        return predictor

    def test_safe_roundtrip_and_legacy_rejection(self):
        predictor = self.make_predictor()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"model.pt"
            save_deep_model(path, predictor)
            restored = load_deep_model(path)
            np.testing.assert_allclose(restored.predict_many(self.records), predictor.predict_many(self.records), rtol=0, atol=0)
            self.assertEqual(restored.metadata, predictor.metadata)
            with self.assertRaises(ValueError):
                load_model(path)

    def test_configuration_tamper_is_detected_even_when_tensor_shapes_match(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"model.pt"
            save_deep_model(path, self.make_predictor())
            checkpoint = torch.load(path, weights_only=True)
            checkpoint["model_config"]["dropout"] = .25
            torch.save(checkpoint, path)
            with self.assertRaisesRegex(ValueError, "fingerprint"):
                load_deep_model(path)

    def test_raw_kzt_gradient_matches_finite_difference(self):
        predictor = self.make_predictor()
        row = self.records[1]
        gradient = predictor.gradients(row)["area_m2"]
        for step in (.001, .0001):
            upper, lower = dict(row, area_m2=row["area_m2"]+step), dict(row, area_m2=row["area_m2"]-step)
            numeric = (predictor.predict_many([upper])[0]-predictor.predict_many([lower])[0])/(2*step)
            self.assertLess(abs(numeric-gradient)/max(1, abs(gradient)), 1e-5)

    def test_batch_chunks_preserve_gradients_and_outputs(self):
        predictor = self.make_predictor()
        records = self.records*66
        output = predictor.predict_many(records)
        gradient = predictor.gradient_rows(records)
        np.testing.assert_allclose(output, np.tile(predictor.predict_many(self.records), 66), rtol=1e-12)
        np.testing.assert_allclose(gradient, np.tile(predictor.gradient_rows(self.records), (66,1)), rtol=1e-10, atol=1e-7)
        with self.assertRaises(InputError):
            predictor.predict_many([])

    def test_nonfinite_preprocessor_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"model.pt"
            save_deep_model(path, self.make_predictor())
            checkpoint = torch.load(path, weights_only=True)
            checkpoint["preprocessor"]["x_scale"][0] = float("nan")
            torch.save(checkpoint, path)
            with self.assertRaisesRegex(ValueError, "scales"):
                load_deep_model(path)


if __name__ == "__main__":
    unittest.main()
