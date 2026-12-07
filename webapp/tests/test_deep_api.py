"""Acceptance for the activated, measured deep-learning bundle.

Run only after all training, separate finalization and activation have finished.
These checks inspect saved measurements; they never retrain or evaluate holdout
predictions again. HTTP requests use a temporary SQLite database.
"""
import csv
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import shutil
import statistics
import sys
import tempfile
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import server
from server import ROOT, Runtime, create_app


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def digest(value):
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode()).hexdigest()


class ActiveDeepApplicationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runtime = Runtime()
        # Absence is a failed acceptance prerequisite, never a skipped "PASS".
        cls.active = read(ROOT / "active_model.json")
        cls.experiment = cls.runtime.artifact_dir.parent
        cls.protocol = read(cls.experiment / "protocol.json")
        cls.training = read(cls.experiment / "training_results.json")
        cls.selection = read(cls.experiment / "selection.json")
        cls.evaluated = read(cls.experiment / "evaluation/run_metrics.json")
        cls.cv_directory = cls.experiment / "cross_validation"
        cls.cv_protocol = read(cls.cv_directory / "protocol.json")
        cls.cv_results = read(cls.cv_directory / "results.json")

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.client = TestClient(create_app(Path(self.temp.name) / "deep.sqlite", lambda: self.runtime))
        self.client.__enter__()

    def tearDown(self):
        self.client.__exit__(None, None, None)
        self.temp.cleanup()

    def test_active_bundle_and_finalization_are_identical(self):
        rt = self.runtime
        self.assertEqual(rt.artifact_dir, (ROOT / self.active["artifact_dir"]).resolve())
        self.assertTrue(rt.artifact_dir.is_relative_to(ROOT.resolve()))
        self.assertEqual(self.active["results_sha256"], sha(rt.artifact_dir / "results.json"))
        self.assertEqual(rt.metadata["checkpoint_format"], 2)
        self.assertEqual(rt.metadata["model_name"], "FT-Transformer-inspired")
        self.assertEqual(rt.results["primary_metric_key"], "ft_transformer")
        self.assertEqual(rt.metadata, rt.predictor.metadata)
        completed = read(self.experiment / "evaluation/finalization_complete.json")
        self.assertEqual(completed["results_sha256"], self.active["results_sha256"])
        self.assertEqual(completed["selection_sha256"], sha(self.experiment / "selection.json"))
        self.assertEqual(completed["model_id"], rt.metadata["model_id"])
        for name, expected in rt.results["artifact_sha256"].items():
            with self.subTest(artifact=name):
                self.assertEqual(sha(rt.artifact_dir / name), expected)

    def test_all_thirty_actual_runs_follow_the_frozen_protocol(self):
        protocol_hash = digest(self.protocol)
        self.assertEqual(self.protocol["mode"], "main")
        self.assertEqual(self.protocol["seeds"], [42, 43, 44, 45, 46])
        self.assertEqual(len(self.protocol["families"]), 6)
        expected = {(family, seed) for family in self.protocol["families"] for seed in self.protocol["seeds"]}
        self.assertEqual(len(expected), 30)
        for manifest, key in ((self.training, "all_runs"), (self.evaluated, "runs")):
            self.assertEqual(manifest["protocol_hash"], protocol_hash)
            self.assertEqual(len(manifest[key]), 30)
            self.assertEqual({(row["family"], row["seed"]) for row in manifest[key]}, expected)
        self.assertFalse(self.training["test_evaluated"])
        self.assertFalse(self.selection["test_evaluated"])
        for name, expected_hash in self.protocol["source_sha256"].items():
            self.assertEqual(sha(ROOT / "ml" / name), expected_hash)
        self.assertEqual(sha(ROOT / "data/data.csv"), self.protocol["data_sha256"])
        self.assertEqual(sha(self.runtime.artifact_dir / "split_indices.json"), self.protocol["split_sha256"])
        for row in self.training["all_runs"]:
            with self.subTest(family=row["family"], seed=row["seed"]):
                location = self.experiment / "runs" / row["family"] / f'seed_{row["seed"]}'
                self.assertEqual(row, read(location / "summary.json"))
                self.assertFalse(row["test_evaluated"])
                self.assertEqual(row["protocol_hash"], protocol_hash)
                self.assertEqual(row["model_config"], self.protocol["families"][row["family"]]["model_config"])
                self.assertEqual(row["training_config"], self.protocol["families"][row["family"]]["training_config"])
                self.assertEqual(sha(location / "best.pt"), row["best_checkpoint_sha256"])
                self.assertEqual(sha(location / "history.csv"), row["history_sha256"])
                self.assertGreater(row["epochs_executed"], 0)
                self.assertGreater(row["parameter_count"], 0)
                self.assertGreater(row["elapsed_seconds"], 0)

    def test_deployment_seed_is_the_validation_winner_in_predeclared_family(self):
        self.assertEqual(self.protocol["primary_family"], "transformer3_cls")
        self.assertFalse(self.protocol["selection"]["test_used_for_selection"])
        cohort = [row for row in self.training["all_runs"] if row["family"] == self.protocol["primary_family"]]
        chosen = min(cohort, key=lambda row: (row["best_validation_mse_standardized_log"], row["seed"]))
        self.assertEqual((self.selection["family"], self.selection["seed"]), (chosen["family"], chosen["seed"]))
        self.assertEqual(self.selection["best_checkpoint_sha256"], chosen["best_checkpoint_sha256"])
        self.assertEqual(self.runtime.results["training"], chosen)
        deep = self.runtime.results["deep_learning"]
        self.assertEqual(deep["selected_seed"], chosen["seed"])
        self.assertEqual(deep["selected_family"], chosen["family"])
        self.assertEqual(deep["architecture"], chosen["model_config"])
        self.assertTrue(deep["protocol"]["data_split_reused"])

    def test_api_architecture_and_curves_are_actual_selected_training_history(self):
        response = self.client.get("/api/research")
        self.assertEqual(response.status_code, 200, response.text)
        data = response.json()
        self.assertEqual(data["deep_learning"], self.runtime.results["deep_learning"])
        deep = data["deep_learning"]
        for key, value in {"d_token": 32, "heads": 4, "blocks": 3, "pooling": "cls", "attention": True}.items():
            self.assertEqual(deep["architecture"][key], value)
        selected = self.runtime.results["training"]
        history_path = self.experiment / "runs" / selected["family"] / f'seed_{selected["seed"]}' / "history.csv"
        with history_path.open(newline="", encoding="utf-8") as file:
            history = list(csv.DictReader(file))
        self.assertEqual(len(history), selected["epochs_executed"])
        self.assertEqual(len(deep["training_history"]), len(history))
        for actual, encoded in zip(history, deep["training_history"]):
            self.assertEqual(int(actual["epoch"]), encoded["epoch"])
            for key in ("train_mse_standardized_log", "validation_mse_standardized_log", "gradient_norm_mean", "gradient_norm_max"):
                self.assertTrue(math.isfinite(encoded[key]))
                self.assertAlmostEqual(float(actual[key]), encoded[key], places=12)
        best = deep["training_history"][selected["best_epoch"] - 1]
        self.assertAlmostEqual(best["validation_mse_standardized_log"], selected["best_validation_mse_standardized_log"], places=12)

    def test_six_seed_summary_rows_aggregate_all_saved_measurements(self):
        deep = self.client.get("/api/research").json()["deep_learning"]
        self.assertEqual(len(deep["seed_summary"]), 6)
        self.assertEqual({row["family"] for row in deep["seed_summary"]}, set(self.protocol["families"]))
        for summary in deep["seed_summary"]:
            with self.subTest(family=summary["family"]):
                rows = [row for row in self.evaluated["runs"] if row["family"] == summary["family"]]
                self.assertEqual(summary["runs"], len(rows))
                self.assertEqual(summary["runs"], 5)
                for metric, prefix, suffix in (("mae_kzt", "mae", "_kzt"), ("rmse_kzt", "rmse", "_kzt"), ("r2", "r2", "")):
                    values = [row["test_metrics"][metric] for row in rows]
                    self.assertTrue(all(math.isfinite(value) for value in values))
                    self.assertTrue(math.isclose(summary[prefix + "_mean" + suffix], statistics.mean(values), rel_tol=1e-12, abs_tol=1e-9))
                    self.assertTrue(math.isclose(summary[prefix + "_sd" + suffix], statistics.stdev(values), rel_tol=1e-12, abs_tol=1e-9))

    def test_research_metrics_and_dale_share_the_active_checkpoint(self):
        rt = self.runtime
        data = self.client.get("/api/research").json()
        self.assertEqual(data["model"]["version"], rt.dale["model_id"])
        self.assertEqual(data["model"]["version"], rt.metadata["model_id"])
        self.assertEqual(data["model"]["metric_key"], rt.results["primary_metric_key"])
        self.assertEqual(data["model"]["name"], "FT-Transformer-inspired")
        self.assertEqual(len(data["metrics"]), 9)
        for row in data["metrics"]:
            for key in ("mae_kzt", "rmse_kzt", "r2"):
                self.assertEqual(row[key], rt.results["metrics"][row["model"]][key])
        self.assertEqual(len(data["dale"]), 5)
        for curve in data["dale"]:
            actual = rt.dale["features"][curve["feature"]]
            self.assertEqual(curve["edges"], actual["edges"])
            self.assertEqual(curve["effects"], actual["effects"])
            self.assertEqual(curve["counts"], actual["counts"])
            self.assertEqual(sum(curve["counts"]), self.protocol["split_counts"]["train"]["rows"])
            self.assertEqual(curve["status"], "ok")
        self.assertFalse(rt.dale["metadata"]["causal"])

    def test_new_saved_prediction_captures_active_version_and_dynamic_interval(self):
        token = self.client.get("/api/session").json()["csrf_token"]
        headers = {"Origin": "http://127.0.0.1:8765", "X-CSRF-Token": token}
        features = self.runtime.comparable_records[0]["features"]
        response = self.client.post("/api/predict", json={"features": features}, headers=headers)
        self.assertEqual(response.status_code, 200, response.text)
        result = response.json()
        self.assertEqual(result["model_version"], self.runtime.metadata["model_id"])
        self.assertEqual(result["provenance"]["inference_fingerprint"], self.runtime.metadata["inference_fingerprint"])
        self.assertEqual(result["prediction"]["empirical_coverage"], self.runtime.results["interval"]["test_coverage"])
        self.assertEqual(result["prediction"]["price_kzt"], self.runtime.predictor.predict_one(features)["price_kzt"])
        saved = self.client.post("/api/valuations", json={"prediction_id": result["id"], "title": "Терең оқыту тексерісі"}, headers=headers)
        self.assertEqual(saved.status_code, 200, saved.text)
        with patch.object(self.client.app.state, "runtime", object()):
            exported = self.client.get(f'/api/valuations/{result["id"]}/export').json()
        self.assertEqual(exported, saved.json())
        self.assertEqual(exported["provenance"], result["provenance"])

    def test_active_manifest_rejects_escape_and_changed_research_before_loading(self):
        root = Path(self.temp.name) / "isolated_bundle"
        root.mkdir()
        for relative in ("../outside", str(ROOT / "artifacts")):
            with self.subTest(artifact_dir=relative):
                (root / "active_model.json").write_text(json.dumps({"artifact_dir": relative}), encoding="utf-8")
                with patch.object(server, "ROOT", root), self.assertRaisesRegex(RuntimeError, "inside the application"):
                    Runtime()
        (root / "selected").mkdir()
        (root / "selected/results.json").write_text("{}", encoding="utf-8")
        (root / "active_model.json").write_text(json.dumps({"artifact_dir": "selected", "results_sha256": "0" * 64}), encoding="utf-8")
        with patch.object(server, "ROOT", root), self.assertRaisesRegex(RuntimeError, "research checksum"):
            Runtime()

    def test_cross_validation_api_aggregates_seeds_within_folds_before_sd(self):
        actual = self.client.get("/api/research").json()["cross_validation"]
        expected = {key: self.cv_results[key] for key in ("protocol_hash", "pool_rows", "outer_folds", "neural_seeds", "summary", "used_for_deployment_selection")}
        self.assertEqual(actual, expected)
        self.assertFalse(actual["used_for_deployment_selection"])
        self.assertEqual(actual["outer_folds"], 3)
        self.assertEqual(actual["neural_seeds"], [42, 43, 44])
        self.assertEqual(len(self.cv_results["runs"]), 30)
        self.assertEqual(len(actual["summary"]), 4)
        status = read(self.cv_directory / "status.json")
        self.assertEqual(status["state"], "complete")
        self.assertEqual(status["results_sha256"], sha(self.cv_directory / "results.json"))
        self.assertEqual(self.active["cross_validation"]["results_sha256"], status["results_sha256"])
        self.assertEqual(actual["protocol_hash"], digest(self.cv_protocol))
        self.assertEqual(self.cv_protocol["parent_protocol_hash"], self.runtime.results["protocol_hash"])
        for summary in actual["summary"]:
            with self.subTest(family=summary["family"]):
                cohort = [row for row in self.cv_results["runs"] if row["family"] == summary["family"]]
                self.assertEqual(summary["runs"], len(cohort))
                self.assertEqual(summary["runs"], 3 if summary["family"] == "hgb" else 9)
                self.assertEqual(summary["folds"], 3)
                for metric, prefix, suffix in (("mae_kzt", "mae", "_kzt"), ("rmse_kzt", "rmse", "_kzt"), ("r2", "r2", "")):
                    fold_means = []
                    for fold in range(3):
                        values = [row["metrics"][metric] for row in cohort if row["outer_fold"] == fold]
                        self.assertEqual(len(values), 1 if summary["family"] == "hgb" else 3)
                        fold_means.append(statistics.mean(values))
                    self.assertTrue(math.isclose(summary[prefix + "_mean" + suffix], statistics.mean(fold_means), rel_tol=1e-12))
                    self.assertTrue(math.isclose(summary[prefix + "_sd" + suffix], statistics.stdev(fold_means), rel_tol=1e-12, abs_tol=1e-9))

    def test_cross_validation_uses_only_old_training_validation_and_disjoint_groups(self):
        splits = read(self.runtime.artifact_dir / "split_indices.json")
        permitted = set(splits["train"]["ids"]) | set(splits["validation"]["ids"])
        excluded = set(splits["calibration"]["ids"]) | set(splits["test"]["ids"])
        self.assertEqual(set(self.cv_protocol["pool_ids"]), permitted)
        self.assertFalse(set(self.cv_protocol["pool_ids"]) & excluded)
        self.assertEqual(self.cv_results["pool_rows"], len(permitted))
        self.assertEqual(self.cv_results["pool_rows"], 2678)
        self.assertFalse(self.cv_results["original_calibration_test_numeric_fields_parsed"])
        outside = []
        for fold in self.cv_protocol["folds"]:
            parts = fold["parts"]
            group_sets = [set(parts[name]["group_ids"]) for name in ("inner_train", "inner_validation", "outer_evaluation")]
            self.assertFalse(group_sets[0] & group_sets[1])
            self.assertFalse(group_sets[0] & group_sets[2])
            self.assertFalse(group_sets[1] & group_sets[2])
            self.assertEqual(set().union(*(set(part["ids"]) for part in parts.values())), permitted)
            outside.extend(parts["outer_evaluation"]["ids"])
        self.assertEqual(len(outside), len(set(outside)))
        self.assertEqual(set(outside), permitted)

    def test_cross_validation_manifest_rejects_path_corruption_and_wrong_parent(self):
        # Real saved model/data copied to a temporary fixture; never the live bundle.
        root = Path(self.temp.name) / "cv_bundle"
        artifact_dir = root / "selected"
        artifact_dir.mkdir(parents=True)
        (root / "data").mkdir()
        cv = root / "cv"
        cv.mkdir()
        for name in ("data.csv", "metadata.json"):
            shutil.copyfile(ROOT / "data" / name, root / "data" / name)
        for name in ("results.json", *self.runtime.results["artifact_sha256"]):
            shutil.copyfile(self.runtime.artifact_dir / name, artifact_dir / name)

        def reset(results=None, protocol=None, relative="cv/results.json", corrupt_hash=False):
            (cv / "results.json").write_text(json.dumps(results if results is not None else self.cv_results, ensure_ascii=False), encoding="utf-8")
            (cv / "protocol.json").write_text(json.dumps(protocol if protocol is not None else self.cv_protocol, ensure_ascii=False), encoding="utf-8")
            active = {"artifact_dir": "selected", "results_sha256": sha(artifact_dir / "results.json"),
                      "cross_validation": {"results_file": relative, "results_sha256": "0" * 64 if corrupt_hash else sha(cv / "results.json")}}
            (root / "active_model.json").write_text(json.dumps(active), encoding="utf-8")

        reset()
        with patch.object(server, "ROOT", root):
            self.assertEqual(Runtime().cross_validation, self.runtime.cross_validation)
        for relative in ("../outside.json", str(self.cv_directory / "results.json")):
            with self.subTest(path=relative):
                reset(relative=relative)
                with patch.object(server, "ROOT", root), self.assertRaisesRegex(RuntimeError, "CV results must be inside"):
                    Runtime()
        reset(corrupt_hash=True)
        with patch.object(server, "ROOT", root), self.assertRaisesRegex(RuntimeError, "CV research checksum"):
            Runtime()
        protocol = deepcopy(self.cv_protocol)
        protocol["parent_protocol_hash"] = "0" * 64
        results = deepcopy(self.cv_results)
        results["protocol_hash"] = digest(protocol)
        reset(results, protocol)
        with patch.object(server, "ROOT", root), self.assertRaisesRegex(RuntimeError, "CV evidence does not match"):
            Runtime()
        for change in ("selection", "missing_run"):
            with self.subTest(change=change):
                results = deepcopy(self.cv_results)
                if change == "selection":
                    results["used_for_deployment_selection"] = True
                else:
                    results["runs"].pop()
                reset(results)
                with patch.object(server, "ROOT", root), self.assertRaisesRegex(RuntimeError, "CV evidence is incomplete"):
                    Runtime()

    def test_price_quartile_errors_recompute_from_saved_predictions_and_train_cuts(self):
        rt = self.runtime
        analysis = self.client.get("/api/research").json()["error_analysis"]
        self.assertEqual(analysis, read(rt.artifact_dir / "error_analysis.json"))
        self.assertFalse(analysis["used_for_selection"])
        split = read(rt.artifact_dir / "split_indices.json")
        with (ROOT / "data/data.csv").open(encoding="utf-8-sig", newline="") as stream:
            data = list(csv.DictReader(stream))
        train_prices = sorted(float(data[index]["price_kzt"]) for index in split["train"]["indices"])
        cuts = []
        for quantile in (.25, .5, .75):
            position = (len(train_prices) - 1) * quantile
            left, right = math.floor(position), math.ceil(position)
            cuts.append(train_prices[left] + (position - left) * (train_prices[right] - train_prices[left]))
        self.assertEqual(analysis["train_price_cuts_kzt"], cuts)
        with (rt.artifact_dir / "predictions.csv").open(encoding="utf-8", newline="") as stream:
            predictions = list(csv.DictReader(stream))
        groups = analysis["groups"]["train_price_quartile"]
        self.assertEqual({row["group"] for row in groups}, {"0", "1", "2", "3"})
        self.assertEqual(sum(row["n"] for row in groups), len(split["test"]["ids"]))
        covered_count = 0
        for group in groups:
            rows = [row for row in predictions if sum(float(row["actual_kzt"]) >= cut for cut in cuts) == int(group["group"])]
            self.assertEqual(group["n"], len(rows))
            errors = [abs(float(row["actual_kzt"]) - float(row[rt.results["primary_metric_key"] + "_kzt"])) for row in rows]
            covered = sum(float(row["interval80_low_kzt"]) <= float(row["actual_kzt"]) <= float(row["interval80_high_kzt"]) for row in rows)
            covered_count += covered
            self.assertTrue(math.isclose(group["mae_kzt"], statistics.mean(errors), rel_tol=1e-12, abs_tol=1e-7))
            self.assertAlmostEqual(group["coverage"], covered / len(rows), places=14)
        weighted = sum(row["n"] * row["coverage"] for row in groups) / len(predictions)
        self.assertAlmostEqual(weighted, covered_count / len(predictions), places=14)
        self.assertAlmostEqual(weighted, rt.results["interval"]["test_coverage"], places=14)


if __name__ == "__main__":
    unittest.main()
