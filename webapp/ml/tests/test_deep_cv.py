"""Focused leakage, grouping, resume and aggregation tests for nested CV."""
from copy import deepcopy
from dataclasses import asdict
import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import joblib
import numpy as np
import torch

from ml.deep_cv import (HGB_CONFIG, calculate_metrics, evaluate_outer, load_pool, make_folds,
                        make_inner_data, run_hgb, run_neural, summarize, validate_folds)
from ml.deep_train import digest_file, family_specs
from ml.predictor import NUMERIC, Preprocessor

torch.set_num_threads(2)


def fixture(directory):
    rows, splits = [], {}
    for i in range(100):
        row = {"id": f"row-{i}", "group_id": f"group-{i//2}", "area_m2": 40 + i,
               "rooms": 2 + i % 3, "floor": 2, "total_floors": 8, "year_built": 1990 + i % 30,
               "district": f"district-{i%3}", "building_type": "кирпичный", "condition": "свежий ремонт",
               "price_kzt": 20000000 + i * i * 10000}
        if i >= 80:
            for key in ("area_m2", "rooms", "floor", "total_floors", "year_built", "price_kzt"):
                row[key] = "FORBIDDEN_ORIGINAL_HOLDOUT"
        rows.append(row)
    for name, indices in (("train", range(60)), ("validation", range(60, 80)),
                          ("calibration", range(80, 90)), ("test", range(90, 100))):
        splits[name] = {"indices": list(indices), "ids": [rows[i]["id"] for i in indices],
                        "group_ids": [rows[i]["group_id"] for i in indices]}
    data = directory / "data.csv"
    with data.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    (directory / "metadata.json").write_text(json.dumps({"sanitized_sha256": digest_file(data),
        "filters_frozen_before_split": True, "retained_rows": 100}), encoding="utf-8")
    split = directory / "splits.json"; split.write_text(json.dumps(splits), encoding="utf-8")
    return data, split


class NestedCVTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.directory = Path(self.temporary.name)
        self.data_path, self.split_path = fixture(self.directory)
        self.pool = load_pool(self.data_path, self.split_path)
        self.folds = make_folds(self.pool)

    def tearDown(self):
        self.temporary.cleanup()

    def test_original_calibration_test_numeric_sentinels_are_never_parsed(self):
        self.assertEqual(len(self.pool["records"]), 80)
        self.assertEqual(self.pool["source_indices"], list(range(80)))
        self.assertEqual(self.pool["excluded_original_parts"], {"calibration": 10, "test": 10})
        self.assertTrue(np.isfinite(self.pool["prices"]).all())
        self.assertFalse({f"row-{i}" for i in range(80, 100)} & set(self.pool["ids"]))

    def test_group_folds_are_deterministic_disjoint_complete_and_target_independent(self):
        self.assertEqual(self.folds, make_folds(self.pool))
        changed = deepcopy(self.pool); changed["prices"] *= 100
        self.assertEqual(self.folds, make_folds(changed))
        observed = []
        for fold in self.folds:
            parts = fold["parts"]
            groups = [set(parts[key]["group_ids"]) for key in ("inner_train", "inner_validation", "outer_evaluation")]
            self.assertFalse(groups[0] & groups[1]); self.assertFalse(groups[0] & groups[2]); self.assertFalse(groups[1] & groups[2])
            self.assertEqual(fold["inner_seed"], 100 + fold["outer_fold"])
            observed += parts["outer_evaluation"]["pool_indices"]
        self.assertEqual(sorted(observed), list(range(80)))

    def test_fold_mutation_and_original_group_leak_rejected(self):
        changed = deepcopy(self.folds)
        changed[0]["parts"]["outer_evaluation"]["pool_indices"][0] = changed[0]["parts"]["inner_train"]["pool_indices"][0]
        with self.assertRaises(ValueError):
            validate_folds(self.pool, changed)
        splits = json.loads(self.split_path.read_text())
        splits["test"]["group_ids"][0] = splits["train"]["group_ids"][0]
        self.split_path.write_text(json.dumps(splits), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "groups cross"):
            load_pool(self.data_path, self.split_path)

    def test_inner_preprocessor_excludes_inner_validation_and_outer_values(self):
        fold = self.folds[0]
        reference = make_inner_data(self.pool, fold)
        changed = deepcopy(self.pool)
        held_out = fold["parts"]["inner_validation"]["pool_indices"] + fold["parts"]["outer_evaluation"]["pool_indices"]
        for i in held_out:
            changed["records"][i]["area_m2"] = 499
            changed["records"][i]["district"] = "UNSEEN_ONLY_OUTSIDE_INNER_TRAIN"
            changed["prices"][i] = 999000000
        altered = make_inner_data(changed, fold)
        self.assertEqual(asdict(reference["preprocessor"]), asdict(altered["preprocessor"]))
        torch.testing.assert_close(reference["subsets"]["train"]["x"], altered["subsets"]["train"]["x"], rtol=0, atol=0)
        torch.testing.assert_close(reference["subsets"]["train"]["y"], altered["subsets"]["train"]["y"], rtol=0, atol=0)
        selected = fold["parts"]["inner_train"]["pool_indices"]
        matrix = np.array([[self.pool["records"][i][key] for key in NUMERIC] for i in selected])
        np.testing.assert_array_equal(reference["preprocessor"].x_mean, matrix.mean(0))
        self.assertNotIn("UNSEEN_ONLY_OUTSIDE_INNER_TRAIN", altered["preprocessor"].categories["district"])

    def test_neural_outer_scoring_after_checkpoint_and_resume_csv_integrity(self):
        fold = self.folds[0]; inner = make_inner_data(self.pool, fold)
        spec = deepcopy(family_specs()["original_mlp"])
        spec["training_config"].update(max_epochs=1, patience=2)
        output = self.directory / "neural"
        def verified_evaluation(*args, **kwargs):
            self.assertTrue((output / "best.pt").is_file())
            self.assertTrue((output / "summary.json").is_file())
            return evaluate_outer(*args, **kwargs)
        with patch("ml.deep_cv.evaluate_outer", side_effect=verified_evaluation):
            result = run_neural(self.pool, fold, inner, "original_mlp", spec, 42, output, "test-cv")
        self.assertFalse(result["outer_results_used_for_selection"])
        self.assertEqual(result["outer_rows"], fold["parts"]["outer_evaluation"]["rows"])
        repeated = run_neural(self.pool, fold, inner, "original_mlp", spec, 42, output, "test-cv", resume=True)
        self.assertEqual(result, repeated)
        (output / "outer_predictions.csv").write_text("corruption", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "CSV corrupted"):
            run_neural(self.pool, fold, inner, "original_mlp", spec, 42, output, "test-cv", resume=True)

    def test_hgb_uses_shared_inner_preprocessor_saved_model_and_checked_resume(self):
        fold = self.folds[1]; inner = make_inner_data(self.pool, fold)
        config = HGB_CONFIG | {"max_iter": 2, "max_leaf_nodes": 3, "min_samples_leaf": 2}
        output = self.directory / "hgb"
        result = run_hgb(self.pool, fold, inner, config, output, "test-cv")
        checkpoint = joblib.load(output / "model.joblib")
        self.assertEqual(checkpoint["preprocessor"], asdict(inner["preprocessor"]))
        pre = Preprocessor(**checkpoint["preprocessor"])
        records = [self.pool["records"][i] for i in fold["parts"]["outer_evaluation"]["pool_indices"]]
        prediction = np.expm1(checkpoint["model"].predict(pre.transform_rows(records, allow_unknown=True)) * pre.log_y_scale + pre.log_y_mean)
        with (output / "outer_predictions.csv").open(encoding="utf-8") as stream:
            stored = list(csv.DictReader(stream))
        np.testing.assert_allclose([float(row["prediction_kzt"]) for row in stored], prediction, rtol=0, atol=0)
        self.assertEqual(result, run_hgb(self.pool, fold, inner, config, output, "test-cv", resume=True))
        with (output / "model.joblib").open("ab") as stream:
            stream.write(b"corruption")
        with self.assertRaisesRegex(ValueError, "corruption"):
            run_hgb(self.pool, fold, inner, config, output, "test-cv", resume=True)

    def test_summary_sd_uses_outer_fold_means_and_oof_exact_coverage(self):
        protocol = {"families": {"original_mlp": {}}, "neural_seeds": [42, 43, 44], "outer_folds": 3, "limitations": []}
        runs = []
        for fold in self.folds:
            indices = fold["parts"]["outer_evaluation"]["pool_indices"]
            for family, seeds in (("original_mlp", [42, 43, 44]), ("hgb", [42])):
                for seed in seeds:
                    delta = (1 + fold["outer_fold"] * 10 + seed - 42) * 100000
                    prediction = self.pool["prices"][indices] + delta
                    directory = self.directory / "runs" / f"fold_{fold['outer_fold']}" / family / f"seed_{seed}"
                    directory.mkdir(parents=True)
                    measured = evaluate_outer(self.pool, fold, prediction, directory / "outer_predictions.csv")
                    runs.append({"family": family, "seed": seed, "outer_fold": fold["outer_fold"], "metrics": measured})
        result = summarize(self.pool, protocol, runs, self.directory, "test-cv")
        summary = result["summary"][0]
        self.assertEqual(summary["runs"], 9)
        self.assertAlmostEqual(summary["mae_mean_kzt"], 1200000)
        self.assertAlmostEqual(summary["mae_sd_kzt"], 1000000)
        self.assertNotAlmostEqual(summary["mae_sd_kzt"], np.std([row["metrics"]["mae_kzt"] for row in runs if row["family"] == "original_mlp"], ddof=1))
        self.assertEqual(len(result["pooled_oof"]), 4)
        self.assertTrue(all(row["rows"] == 80 for row in result["pooled_oof"]))

    def test_undefined_r2_is_null_and_nonfinite_predictions_rejected(self):
        self.assertIsNone(calculate_metrics([2], [3])["r2"])
        self.assertIsNone(calculate_metrics([2, 2], [2, 3])["r2"])
        with self.assertRaises(ValueError):
            calculate_metrics([2], [float("nan")])


if __name__ == "__main__":
    unittest.main()
