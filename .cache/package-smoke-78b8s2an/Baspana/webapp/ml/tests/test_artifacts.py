from __future__ import annotations

import hashlib
import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from ml.predictor import CATEGORICAL, NUMERIC, load_model
from ml.train import ALIASES

ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = ROOT / "artifacts"


@unittest.skipUnless((ARTIFACTS / "results.json").exists(), "Run python -m ml.train first")
class ExecutedArtifactTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.results = json.loads((ARTIFACTS / "results.json").read_text(encoding="utf-8"))
        cls.split = json.loads((ARTIFACTS / "split_indices.json").read_text(encoding="utf-8"))
        cls.frame = pd.read_csv(ROOT / "data" / "data.csv").rename(columns=ALIASES)

    def test_no_group_or_index_leakage(self):
        seen_groups, seen_ids = set(), set()
        all_indices = []
        for name, split in self.split.items():
            self.assertFalse(seen_groups & set(split["group_ids"]))
            self.assertFalse(seen_ids & set(split["ids"]))
            seen_groups |= set(split["group_ids"])
            seen_ids |= set(split["ids"])
            all_indices += split["indices"]
            digest = hashlib.sha256(np.asarray(split["indices"], dtype="<i8").tobytes()).hexdigest()
            self.assertEqual(digest, self.results["split"][name]["index_sha256"])
        self.assertEqual(sorted(all_indices), list(range(len(self.frame))))

    def test_preprocessor_is_fit_to_train_only(self):
        model = load_model(ARTIFACTS / "model.pt")
        train = self.frame.iloc[self.split["train"]["indices"]]
        np.testing.assert_allclose(model.preprocessor.x_mean, train[NUMERIC].mean().to_numpy(), rtol=1e-14)
        np.testing.assert_allclose(model.preprocessor.x_scale, train[NUMERIC].std(ddof=0).to_numpy(), rtol=1e-14)
        self.assertAlmostEqual(model.preprocessor.log_y_mean, np.log1p(train["price_kzt"].to_numpy()).mean(), places=12)
        for name in CATEGORICAL:
            self.assertEqual(model.preprocessor.categories[name], sorted(set(train[name])))

    def test_metrics_and_empirical_interval_coverage(self):
        predictions = pd.read_csv(ARTIFACTS / "predictions.csv")
        actual = predictions["actual_kzt"].to_numpy()
        self.assertEqual(predictions["id"].tolist(), self.split["test"]["ids"])
        for name in ("median", "ridge", "hgb", "mlp"):
            error = actual - predictions[name + "_kzt"].to_numpy()
            expected = {"mae_kzt": np.abs(error).mean(), "rmse_kzt": np.sqrt(np.mean(error ** 2)),
                        "r2": 1 - np.sum(error ** 2) / np.sum((actual - actual.mean()) ** 2)}
            for metric, value in expected.items():
                self.assertAlmostEqual(value, self.results["metrics"][name][metric], places=5)
        covered = (actual >= predictions["interval80_low_kzt"]) & (actual <= predictions["interval80_high_kzt"])
        self.assertAlmostEqual(covered.mean(), self.results["interval"]["test_coverage"], places=12)

    def test_conformal_radius_uses_only_calibration_residuals(self):
        calibration = pd.read_csv(ARTIFACTS / "calibration_predictions.csv")
        self.assertEqual(calibration["id"].tolist(), self.split["calibration"]["ids"])
        residuals = np.abs(calibration["actual_kzt"] - calibration["prediction_kzt"])
        rank = int(np.ceil((len(calibration) + 1) * .8))
        self.assertEqual(rank, self.results["interval"]["quantile_rank_one_based"])
        self.assertAlmostEqual(sorted(residuals)[rank - 1], self.results["interval"]["radius_kzt"], places=5)

    def test_source_and_artifact_hashes(self):
        for name, expected in self.results["source_sha256"].items():
            self.assertEqual(hashlib.sha256((ROOT / "ml" / name).read_bytes()).hexdigest(), expected)
        for name, expected in self.results["artifact_sha256"].items():
            self.assertEqual(hashlib.sha256((ARTIFACTS / name).read_bytes()).hexdigest(), expected)
        self.assertEqual(hashlib.sha256((ROOT / "data" / "data.csv").read_bytes()).hexdigest(), self.results["data_sha256"])

    def test_dale_training_counts_and_centering(self):
        dale = json.loads((ARTIFACTS / "dale.json").read_text(encoding="utf-8"))
        for item in dale["features"].values():
            self.assertEqual(sum(item["counts"]), self.results["split"]["train"]["n"])
            if item["status"] == "ok":
                self.assertTrue(all(n > 0 for n in item["counts"]))
                self.assertAlmostEqual(item["sample_effect_mean_kzt"], 0., places=6)
            else:
                self.assertIsNone(item["effects"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
