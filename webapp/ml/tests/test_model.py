from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from ml.dale import dale_feature
from ml.predictor import CATEGORICAL, NUMERIC, InputError, Predictor, PriceMLP, conformal_radius, fit_preprocessor, load_model, predictor_fingerprint, save_model
from ml.train import split_groups


def record(index: int = 0) -> dict:
    return {"area_m2": 40. + index, "rooms": 2, "current_floor": 3, "total_floors": 9,
            "year_of_construction": 2010 + index % 10, "district": "Астана, Есильский р-н",
            "building_type": "кирпичный", "apartment_condition": "Не указано"}


class AffineLogNetwork(torch.nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.coefficients = torch.nn.Parameter(torch.linspace(.01, .05, input_dim, dtype=torch.float64))

    def forward(self, x):
        return (x * self.coefficients).sum(dim=1) + .1


class ModelMathematicsTests(unittest.TestCase):
    def make_predictor(self):
        records = [record(i) for i in range(10)]
        preprocessing = fit_preprocessor(records, np.linspace(20e6, 40e6, 10))
        network = AffineLogNetwork(preprocessing.input_dim)
        metadata = {"model_id": "test", "train_ranges": {name: {"min": min(r[name] for r in records), "max": max(r[name] for r in records)} for name in NUMERIC}}
        return Predictor(network, preprocessing, metadata, 5e6)

    def test_inverse_log_and_scaler_chain_rule_exact(self):
        predictor = self.make_predictor()
        row = record(5)
        encoded = predictor.transform_rows([row])[0]
        coefficients = predictor.model.coefficients.detach().numpy()
        expected = np.expm1((np.dot(encoded, coefficients) + .1) * predictor.preprocessor.log_y_scale + predictor.preprocessor.log_y_mean)
        actual = predictor.predict_many([row])[0]
        self.assertAlmostEqual(actual, expected, places=6)
        gradient = predictor.gradient_rows([row])[0]
        expected_gradient = (expected + 1) * predictor.preprocessor.log_y_scale * coefficients[:len(NUMERIC)] / predictor.preprocessor.x_scale
        np.testing.assert_allclose(gradient, expected_gradient, rtol=1e-12)

    def test_original_area_derivative_matches_finite_difference(self):
        predictor = self.make_predictor()
        row = record(4)
        plus, minus = dict(row), dict(row)
        plus["area_m2"] += .001
        minus["area_m2"] -= .001
        numerical = (predictor.predict_many([plus])[0] - predictor.predict_many([minus])[0]) / .002
        self.assertAlmostEqual(predictor.gradients(row)["area_m2"] / numerical, 1., places=7)

    def test_training_only_scalers_and_vocabulary(self):
        rows = [record(i) for i in range(10)]
        prices = np.linspace(20e6, 40e6, 10)
        preprocessing = fit_preprocessor(rows, prices)
        self.assertAlmostEqual(preprocessing.x_mean[0], 44.5)
        self.assertAlmostEqual(preprocessing.log_y_mean, np.log1p(prices).mean())
        heldout = dict(record(), district="Unseen district")
        with self.assertRaises(InputError):
            preprocessing.transform_rows([heldout])
        encoded = preprocessing.transform_rows([heldout], allow_unknown=True)
        self.assertEqual(encoded[0, len(NUMERIC)], 0.)
        self.assertNotIn("Unseen district", preprocessing.categories["district"])

    def test_group_split_keeps_duplicate_rows_together(self):
        groups = np.repeat(np.arange(100), 2)
        first, second = split_groups(groups), split_groups(groups)
        combined = np.concatenate(list(first.values()))
        np.testing.assert_array_equal(np.sort(combined), np.arange(len(groups)))
        seen = set()
        for name, indices in first.items():
            np.testing.assert_array_equal(indices, second[name])
            group_set = set(groups[indices])
            self.assertFalse(seen & group_set)
            seen |= group_set

    def test_conformal_uses_finite_sample_order_statistic(self):
        radius, rank = conformal_radius(np.arange(1., 11.), np.zeros(10), .8)
        self.assertEqual(rank, 9)
        self.assertEqual(radius, 9.)
        with self.assertRaises(ValueError):
            conformal_radius([1., 2.], [0., 0.], .8)
        with self.assertRaises(ValueError):
            conformal_radius([1., np.nan], [0., 0.], .5)

    def test_unsupported_range_does_not_claim_calibrated_interval(self):
        predictor = self.make_predictor()
        row = dict(record(), area_m2=100.)
        result = predictor.predict_one(row)
        self.assertFalse(result["supported"])
        self.assertIsNone(result["interval80_low_kzt"])
        self.assertIn("outside_training_range:area_m2", result["warnings"])
        valid = predictor.predict_one(record(5))
        self.assertTrue(valid["supported"])
        self.assertAlmostEqual(valid["interval80_high_kzt"] - valid["price_kzt"], 5e6)

    def test_invalid_physical_and_categorical_inputs_rejected(self):
        predictor = self.make_predictor()
        for update in ({"current_floor": 12, "total_floors": 10}, {"rooms": 2.5}, {"area_m2": float("inf")},
                       {"year_of_construction": 2027}, {"area_m2": True}, {"district": "invented"}):
            with self.subTest(update=update), self.assertRaises(InputError):
                predictor.predict_one(dict(record(), **update))

    def test_dale_unequal_bin_linear_effect_and_centering(self):
        values = np.array([0., .1, .2, .4, 1., 2., 3., 6.])
        slopes = np.full(len(values), 1000000.)
        edges = [0., .5, 2.5, 6.]
        result = dale_feature(values, slopes, edges=edges)
        self.assertEqual(result["status"], "ok")
        np.testing.assert_allclose(result["effects"], (np.asarray(edges) - values.mean()) * 1e6, atol=1e-8)
        self.assertAlmostEqual(result["sample_effect_mean_kzt"], 0., places=7)
        self.assertEqual(result["counts"], [4, 2, 2])

    def test_dale_empty_bin_is_not_a_zero_effect(self):
        result = dale_feature([0., 1., 9., 10.], [1., 1., 1., 1.], bins=5)
        self.assertEqual(result["status"], "empty_bins")
        self.assertIsNone(result["effects"])
        self.assertIsNone(result["mean_derivative"][2])

    def test_safe_checkpoint_roundtrip(self):
        rows = [record(i) for i in range(10)]
        preprocessor = fit_preprocessor(rows, np.linspace(20e6, 40e6, 10))
        torch.manual_seed(42)
        predictor = Predictor(PriceMLP(preprocessor.input_dim), preprocessor, {"model_id": "test"}, 5e6)
        predictor.metadata["inference_fingerprint"] = predictor_fingerprint(predictor)
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "model.pt"
            save_model(file, predictor)
            reloaded = load_model(file)
            np.testing.assert_array_equal(predictor.predict_many(rows), reloaded.predict_many(rows))
            np.testing.assert_array_equal(predictor.gradient_rows(rows), reloaded.gradient_rows(rows))

    def test_model_version_binds_weights_preprocessing_and_calibration(self):
        predictor = self.make_predictor()
        original = predictor_fingerprint(predictor)
        predictor.radius_kzt += 1
        self.assertNotEqual(original, predictor_fingerprint(predictor))
        predictor.radius_kzt -= 1
        predictor.preprocessor.x_mean[0] += 1
        self.assertNotEqual(original, predictor_fingerprint(predictor))
        predictor.preprocessor.x_mean[0] -= 1
        with torch.no_grad():
            predictor.model.coefficients[0] += .1
        self.assertNotEqual(original, predictor_fingerprint(predictor))

    def test_checkpoint_with_stale_version_is_rejected(self):
        rows = [record(i) for i in range(10)]
        preprocessor = fit_preprocessor(rows, np.linspace(20e6, 40e6, 10))
        predictor = Predictor(PriceMLP(preprocessor.input_dim), preprocessor, {"model_id": "test"}, 5e6)
        predictor.metadata["inference_fingerprint"] = "not-the-recorded-inference"
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "wrong-version.pt"
            save_model(path, predictor)
            with self.assertRaisesRegex(ValueError, "inference fingerprint"):
                load_model(path)


if __name__ == "__main__":
    unittest.main(verbosity=2)
