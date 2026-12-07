from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model import FEATURES, HousingMLP, Predictor, Scalers, dale_feature, fit_scalers, load_model, save_model, split_indices


class ModelTests(unittest.TestCase):
    def test_fixed_split_disjoint_and_reproducible(self):
        first, second = split_indices(20640), split_indices(20640)
        self.assertEqual([len(first[k]) for k in ("train", "validation", "test")], [12384, 4128, 4128])
        combined = np.concatenate(list(first.values()))
        self.assertEqual(len(np.unique(combined)), 20640)
        self.assertEqual(set(combined), set(range(20640)))
        for key in first:
            np.testing.assert_array_equal(first[key], second[key])

    def test_scalers_only_depend_on_supplied_training_rows(self):
        x_train = np.arange(24, dtype=float).reshape(3, 8)
        y_train = np.array([100000., 200000., 300000.])
        heldout = np.full((2, 8), 1e9)
        scalers = fit_scalers(x_train, y_train)
        np.testing.assert_allclose(scalers.x_mean, x_train.mean(axis=0))
        np.testing.assert_allclose(scalers.x_scale, x_train.std(axis=0))
        self.assertEqual(scalers.y_mean, 200000.)
        self.assertGreater(scalers.transform_x(heldout).min(), 1e6)
        self.assertFalse(np.allclose(scalers.x_mean, np.concatenate([x_train, heldout]).mean(axis=0)))

    def predictor(self):
        torch.manual_seed(7)
        network = HousingMLP().double()
        # Positive hidden biases keep this numerical check away from ReLU kinks.
        for module in network.modules():
            if isinstance(module, torch.nn.Linear):
                torch.nn.init.uniform_(module.weight, .01, .03)
                torch.nn.init.constant_(module.bias, .5)
        return Predictor(network, Scalers([1.] * 8, [2., 3., 4., 5., 6., 7., 8., 9.], 200000., 90000.))

    def test_autograd_matches_central_difference_in_original_units(self):
        predictor = self.predictor()
        x = np.arange(16, dtype=float).reshape(2, 8) / 10 + 1
        gradient = predictor.gradients(x)
        numerical = np.empty_like(gradient)
        for j in range(8):
            plus, minus = x.copy(), x.copy()
            plus[:, j] += 1e-4
            minus[:, j] -= 1e-4
            numerical[:, j] = (predictor.predict(plus) - predictor.predict(minus)) / 2e-4
        np.testing.assert_allclose(gradient, numerical, rtol=1e-7, atol=1e-6)

    def test_dale_affine_effect_with_unequal_bins_and_sample_centering(self):
        x = np.array([0., .1, .2, .4, 1., 2., 3., 6.])
        result = dale_feature(x, np.full_like(x, 7.), edges=[0., .5, 2.5, 6.])
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["counts"], [4, 2, 2])
        np.testing.assert_allclose(result["centered_effect_edges_usd"], 7 * (np.array([0., .5, 2.5, 6.]) - x.mean()), atol=1e-12)
        self.assertAlmostEqual(result["sample_effect_mean_usd"], 0., places=12)
        self.assertNotAlmostEqual(np.mean(result["centered_effect_edges_usd"]), 0., places=3)

    def test_dale_zero_derivative_produces_zero_effect(self):
        x = np.arange(100.)
        result = dale_feature(x, np.zeros(100), bins=10)
        np.testing.assert_array_equal(result["centered_effect_edges_usd"], np.zeros(11))

    def test_dale_empty_bins_are_explicit_and_not_zero_filled(self):
        result = dale_feature([0., 1., 9., 10.], [2., 2., 2., 2.], bins=5)
        self.assertEqual(result["status"], "empty_bins")
        self.assertEqual(result["counts"], [2, 0, 0, 0, 2])
        self.assertIsNone(result["mean_derivative"][2])
        self.assertIsNone(result["centered_effect_edges_usd"])

    def test_dale_rightmost_boundary_included_once(self):
        result = dale_feature([0., 1., 2.], [1., 2., 3.], edges=[0., 1., 2.])
        self.assertEqual(result["counts"], [1, 2])
        self.assertEqual(result["mean_derivative"], [1., 2.5])
        self.assertIsNone(result["derivative_std"][0])

    def test_dale_constant_feature_cannot_claim_effect(self):
        result = dale_feature([3., 3., 3.], [1., 2., 3.])
        self.assertEqual(result["status"], "constant_feature")
        self.assertIsNone(result["centered_effect_edges_usd"])

    def test_checkpoint_roundtrip_preserves_predictions_and_gradients(self):
        predictor = self.predictor()
        x = np.ones((3, 8))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.pt"
            save_model(path, predictor)
            loaded = load_model(path)
            np.testing.assert_array_equal(predictor.predict(x), loaded.predict(x))
            np.testing.assert_array_equal(predictor.gradients(x), loaded.gradients(x))

    def test_invalid_inputs_are_rejected(self):
        predictor = self.predictor()
        for invalid in ([], [1., 2.], np.ones((2, 9)), np.full((1, 8), np.nan), np.full((1, 8), np.inf), ["missing"] * 8):
            with self.subTest(invalid=str(invalid)):
                with self.assertRaises(ValueError):
                    predictor.predict(invalid)
        with self.assertRaises(ValueError):
            dale_feature([1., 2.], [1., np.nan])
        with self.assertRaises(ValueError):
            dale_feature([1., 2.], [1., 1.], edges=[0., 0., 3.])
        with self.assertRaises(ValueError):
            dale_feature([1., 4.], [1., 1.], edges=[0., 3.])
        with self.assertRaises(ValueError):
            fit_scalers(np.ones((3, 8)), [1., 2.])


if __name__ == "__main__":
    unittest.main(verbosity=2)
