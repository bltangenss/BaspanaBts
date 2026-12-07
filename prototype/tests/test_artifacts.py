"""Independent checks against the saved, actually executed experiment."""
from __future__ import annotations

import csv
import hashlib
import json
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from model import FEATURES, load_model


@unittest.skipUnless((ROOT / "artifacts" / "results.json").exists(), "Run train.py before artifact integration checks")
class ExecutedArtifactTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.output = ROOT / "artifacts"
        cls.results = json.loads((cls.output / "results.json").read_text(encoding="utf-8"))

    def test_metrics_recomputed_from_independent_csv_reader(self):
        rows = np.genfromtxt(self.output / "predictions.csv", delimiter=",", names=True)
        actual = rows["actual_usd"]
        self.assertEqual(len(actual), 4128)
        for name in ("mean", "ridge", "hgb", "mlp"):
            errors = actual - rows[name + "_usd"]
            expected = {"mae_usd": np.mean(np.abs(errors)), "rmse_usd": np.sqrt(np.mean(errors ** 2)),
                        "r2": 1 - np.sum(errors ** 2) / np.sum((actual - actual.mean()) ** 2)}
            for metric, value in expected.items():
                self.assertAlmostEqual(value, self.results["metrics"][name][metric], places=8)

    def test_saved_hashes_match_final_source_and_artifacts(self):
        for name, digest in self.results["source_sha256"].items():
            self.assertEqual(hashlib.sha256((ROOT / name).read_bytes()).hexdigest(), digest)
        for name, digest in self.results["artifact_sha256"].items():
            self.assertEqual(hashlib.sha256((self.output / name).read_bytes()).hexdigest(), digest)
        for name, digest in self.results.get("figure_sha256", {}).items():
            self.assertEqual(hashlib.sha256((self.output / name).read_bytes()).hexdigest(), digest)
        postprocessing = self.results.get("postprocessing")
        if postprocessing:
            self.assertEqual(hashlib.sha256((self.output / postprocessing["executed_training_source_snapshot"]).read_bytes()).hexdigest(),
                             self.results["training_source_sha256"]["train.py"])

    def test_saved_split_is_disjoint_complete_and_matches_predictions(self):
        split = json.loads((self.output / "split_indices.json").read_text(encoding="utf-8"))
        all_rows = [i for indices in split.values() for i in indices]
        self.assertEqual(len(set(all_rows)), 20640)
        self.assertEqual(set(all_rows), set(range(20640)))
        for name, indices in split.items():
            digest = hashlib.sha256(np.asarray(indices, dtype="<i8").tobytes()).hexdigest()
            self.assertEqual(digest, self.results["split"][name]["index_sha256"])
        with (self.output / "predictions.csv").open(encoding="utf-8", newline="") as file:
            predicted_indices = [int(row["source_index"]) for row in csv.DictReader(file)]
        self.assertEqual(predicted_indices, split["test"])

    def test_model_reload_reproduces_saved_heldout_example(self):
        example = json.loads((self.output / "example_input.json").read_text(encoding="utf-8"))
        model = load_model(self.output / "model.pt")
        prediction = model.predict([example["features"][name] for name in FEATURES])[0]
        self.assertAlmostEqual(prediction, example["predicted_mlp_usd"], places=7)

    def test_best_epoch_and_patience_match_validation_history(self):
        with (self.output / "training_history.csv").open(encoding="utf-8", newline="") as file:
            history = list(csv.DictReader(file))
        best_loss, best_epoch = float("inf"), None
        for row in history:
            loss = float(row["validation_mse_standardized"])
            if loss < best_loss - self.results["model_parameters"]["mlp"]["min_delta"]:
                best_loss, best_epoch = loss, int(row["epoch"])
        self.assertEqual(best_epoch, self.results["training"]["best_epoch"])
        self.assertEqual(len(history), self.results["training"]["epochs_executed"])
        self.assertEqual(len(history) - best_epoch, self.results["model_parameters"]["mlp"]["patience"])

    def test_dale_counts_and_empty_support_are_honest(self):
        dale = json.loads((self.output / "dale.json").read_text(encoding="utf-8"))["features"]
        self.assertEqual(set(dale), set(FEATURES))
        for name, item in dale.items():
            self.assertEqual(sum(item["counts"]), 12384)
            if item["status"] == "ok":
                self.assertTrue(all(n > 0 for n in item["counts"]))
                self.assertTrue(np.isfinite(item["centered_effect_edges_usd"]).all())
                self.assertAlmostEqual(item["sample_effect_mean_usd"], 0.0, places=7)
            else:
                self.assertIn(0, item["counts"])
                self.assertIsNone(item["centered_effect_edges_usd"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
