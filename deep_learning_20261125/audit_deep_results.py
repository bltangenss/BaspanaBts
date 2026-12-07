"""Independent read-only audit of a completed Baspana deep-learning experiment.

Run only after the parent confirms that final results are ready. This script never
trains, changes checkpoints/data, or updates the application. It writes one audit
report beside this script. Inference is reconstructed from raw CSV plus saved
train preprocessing; metric calculations do not call the training metric helper.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(variable, "2")

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
WEBAPP = HERE.parent / "webapp"
sys.path.insert(0, str(WEBAPP))
from ml.deep_models import build_deep_model
from ml.deep_predictor import load_deep_model

NUMERIC = ["area_m2", "rooms", "current_floor", "total_floors", "year_of_construction"]
CATEGORICAL = ["district", "building_type", "apartment_condition"]
ALIASES = {"floor": "current_floor", "year_built": "year_of_construction", "condition": "apartment_condition"}
EXPECTED_ROWS = {"train": 2143, "validation": 535, "calibration": 359, "test": 537}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def json_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def metrics(actual, prediction):
    actual, prediction = np.asarray(actual, float), np.asarray(prediction, float)
    residual = actual - prediction
    denominator = np.sum((actual - actual.mean()) ** 2)
    return {"mae_kzt": float(np.mean(np.abs(residual))),
            "rmse_kzt": float(np.sqrt(np.mean(residual ** 2))),
            "r2": float(1 - np.sum(residual ** 2) / denominator) if denominator else None}


def close(a, b, *, rtol=1e-9, atol=1e-6):
    if a is None or b is None:
        return a is None and b is None
    return bool(np.allclose(np.asarray(a, float), np.asarray(b, float), rtol=rtol, atol=atol))


class Audit:
    def __init__(self):
        self.report = {"audited_at_utc": datetime.now(timezone.utc).isoformat(),
                       "scope": "Read-only saved experiment audit; no retraining or retuning",
                       "checks": [], "recomputed": {}, "not_tested": ["New prospective market data", "Causal effects"]}

    def check(self, name, condition, detail=None, *, fatal=False):
        entry = {"name": name, "status": "PASS" if bool(condition) else "FAIL"}
        if detail is not None:
            entry["detail"] = detail
        self.report["checks"].append(entry)
        if not condition and fatal:
            raise ValueError(name)


def encoded_rows(frame, pre):
    numeric = (frame[NUMERIC].to_numpy(float) - pre["x_mean"]) / pre["x_scale"]
    categoricals = []
    for name in CATEGORICAL:
        vocabulary = pre["categories"][name]
        categoricals.append(np.asarray([[float(value == level) for level in vocabulary]
                                        for value in frame[name].astype(str)], float))
    return np.concatenate([numeric, *categoricals], axis=1)


def predict_raw(model, frame, pre, batch=128):
    result = []
    x = encoded_rows(frame, pre)
    model = model.double().eval()
    with torch.no_grad():
        for start in range(0, len(frame), batch):
            a = model(torch.tensor(x[start:start + batch], dtype=torch.float64))
            result.append(torch.expm1(a * pre["log_y_scale"] + pre["log_y_mean"]).numpy())
    return np.concatenate(result)


def gradients_raw(model, frame, pre, batch=128):
    result = []
    numeric = frame[NUMERIC].to_numpy(float)
    categories = encoded_rows(frame, pre)[:, len(NUMERIC):]
    model = model.double().eval()
    mu, scale = torch.tensor(pre["x_mean"], dtype=torch.float64), torch.tensor(pre["x_scale"], dtype=torch.float64)
    for start in range(0, len(frame), batch):
        raw = torch.tensor(numeric[start:start + batch], dtype=torch.float64, requires_grad=True)
        cat = torch.tensor(categories[start:start + batch], dtype=torch.float64)
        encoded = torch.cat([(raw - mu) / scale, cat], dim=1)
        a = model(encoded)
        price = torch.expm1(a * pre["log_y_scale"] + pre["log_y_mean"])
        result.append(torch.autograd.grad(price.sum(), raw)[0].detach().numpy())
    return np.concatenate(result)


def reconstruct_dale(values, gradients, edges):
    edges = np.asarray(edges, float)
    index = np.clip(np.searchsorted(edges, values, side="right") - 1, 0, len(edges) - 2)
    counts = np.bincount(index, minlength=len(edges) - 1)
    if np.any(counts == 0):
        return {"counts": counts.tolist(), "unsupported": True}
    slopes = np.asarray([gradients[index == k].mean() for k in range(len(counts))])
    cumulative = np.r_[0.0, np.cumsum(np.diff(edges) * slopes)]
    samples = cumulative[index] + (values - edges[index]) * slopes[index]
    center = samples.mean()
    return {"counts": counts.tolist(), "mean_derivative": slopes.tolist(), "effects": (cumulative - center).tolist(),
            "center_kzt": float(center), "sample_mean_kzt": float(np.mean(samples - center)), "unsupported": False}


def check_metric_dict(audit, label, expected, actual):
    for name in ("mae_kzt", "rmse_kzt", "r2"):
        audit.check(f"{label}:{name}", name in expected and close(expected[name], actual[name]),
                    {"saved": expected.get(name), "recomputed": actual[name]})


def run_audit(cohort: Path, audit: Audit):
    deploy = cohort / "deploy"
    required = [cohort / name for name in ("protocol.json", "training_results.json", "selection.json", "evaluation/run_metrics.json", "evaluation/finalization_complete.json")]
    required += [deploy / name for name in ("results.json", "metadata.json", "model.pt", "predictions.csv", "calibration_predictions.csv", "dale.json")]
    audit.check("Final artifact set exists", all(path.is_file() for path in required),
                [str(path) for path in required if not path.is_file()], fatal=True)
    protocol, training, selection = [read_json(cohort / name) for name in ("protocol.json", "training_results.json", "selection.json")]
    results, metadata = read_json(deploy / "results.json"), read_json(deploy / "metadata.json")
    source = read_json(WEBAPP / "data/metadata.json")
    split_path = WEBAPP / "artifacts/split_indices.json"
    splits = read_json(split_path)
    frame = pd.read_csv(WEBAPP / "data/data.csv", dtype={"id": str, "group_id": str}).rename(columns=ALIASES)
    protocol_hash = json_hash(protocol)
    audit.report["protocol_hash"] = protocol_hash
    audit.report["model_id"] = results["model_id"]
    audit.check("Main protocol mode", protocol["mode"] == "main", fatal=True)
    audit.check("Protocol link in training and selection", training["protocol_hash"] == selection["protocol_hash"] == protocol_hash, fatal=True)
    audit.check("Protocol frozen before selection", protocol["frozen_at_utc"] <= selection["frozen_at_utc"])
    data_hash = file_hash(WEBAPP / "data/data.csv")
    audit.check("Unchanged source dataset", data_hash == protocol["data_sha256"] == source["sanitized_sha256"] == results["data_sha256"], fatal=True)
    audit.check("Unchanged frozen split file", file_hash(split_path) == protocol["split_sha256"], fatal=True)
    for name, expected in protocol["source_sha256"].items():
        audit.check(f"Frozen training source hash:{name}", file_hash(WEBAPP / "ml" / name) == expected, fatal=True)
    indices, groups, subsets = {}, {}, {}
    for name, part in splits.items():
        indices[name] = set(part["indices"])
        subsets[name] = frame.iloc[part["indices"]]
        groups[name] = set(subsets[name].group_id)
        audit.check(f"Split identity and size:{name}", len(part["indices"]) == EXPECTED_ROWS[name]
                    and subsets[name].id.tolist() == part["ids"] and subsets[name].group_id.tolist() == part["group_ids"], fatal=True)
    for a, b in itertools.combinations(splits, 2):
        audit.check(f"Disjoint rows/groups:{a}/{b}", not (indices[a] & indices[b]) and not (groups[a] & groups[b]), fatal=True)
    audit.check("All3574 rows covered once", len(set.union(*indices.values())) == len(frame) == 3574, fatal=True)
    loaded = load_deep_model(deploy / "model.pt")
    pre = loaded.preprocessor.__dict__
    audit.check("Saved train preprocessor hash", json_hash(pre) == protocol["preprocessor_sha256"], fatal=True)
    train_frame, validation, calibration, test = [subsets[k] for k in ("train", "validation", "calibration", "test")]
    numeric_train = train_frame[NUMERIC].to_numpy(float)
    audit.check("Train-only numeric mean", close(pre["x_mean"], numeric_train.mean(0), rtol=0, atol=1e-10))
    audit.check("Train-only numeric std", close(pre["x_scale"], numeric_train.std(0), rtol=0, atol=1e-10))
    log_y = np.log1p(train_frame.price_kzt.to_numpy(float))
    audit.check("Train-only log-target scale", close([pre["log_y_mean"], pre["log_y_scale"]], [log_y.mean(), log_y.std()], rtol=0, atol=1e-12))
    for key in CATEGORICAL:
        audit.check(f"Train-only categorical vocabulary:{key}", pre["categories"][key] == sorted(train_frame[key].astype(str).unique().tolist()))

    recomputed_runs, primary_effects, primary_models = [], {}, {}
    saved_run_metrics = read_json(cohort / "evaluation/run_metrics.json")
    if isinstance(saved_run_metrics, dict):
        audit.check("Evaluation protocol link", saved_run_metrics.get("protocol_hash") == protocol_hash, fatal=True)
    if isinstance(saved_run_metrics, dict):
        saved_run_metrics = saved_run_metrics.get("runs", saved_run_metrics.get("all_runs", saved_run_metrics.get("run_metrics")))
    audit.check("Final evaluation has30 run records", isinstance(saved_run_metrics, list) and len(saved_run_metrics) == 30, fatal=True)
    metric_lookup = {(row["family"], int(row["seed"])): row for row in saved_run_metrics}
    audit.check("Unique final run metric keys", len(metric_lookup) == 30, fatal=True)
    for family, spec in protocol["families"].items():
        for seed in protocol["seeds"]:
            directory = cohort / "runs" / family / f"seed_{seed}"
            summary = read_json(directory / "summary.json")
            checkpoint = torch.load(directory / "best.pt", map_location="cpu", weights_only=True)
            with (directory / "history.csv").open(encoding="utf-8", newline="") as stream:
                history = list(csv.DictReader(stream))
            tag = f"{family}/seed{seed}"
            audit.check(f"Run hashes:{tag}", file_hash(directory / "best.pt") == summary["best_checkpoint_sha256"]
                        and file_hash(directory / "history.csv") == summary["history_sha256"], fatal=True)
            audit.check(f"Run identity/configuration:{tag}", summary["protocol_hash"] == checkpoint["protocol_hash"] == protocol_hash
                        and checkpoint["family"] == summary["family"] == family and checkpoint["seed"] == summary["seed"] == seed
                        and checkpoint["model_config"] == summary["model_config"] == spec["model_config"]
                        and checkpoint["training_config"] == summary["training_config"] == spec["training_config"]
                        and checkpoint["preprocessor"] == pre, fatal=True)
            audit.check(f"Continuous epoch log:{tag}", [int(row["epoch"]) for row in history] == list(range(1, len(history) + 1))
                        and len(history) == summary["epochs_executed"] <= spec["training_config"]["max_epochs"])
            best, epoch, waiting = float("inf"), 0, 0
            for row in history:
                value = float(row["validation_mse_standardized_log"])
                if value < best - spec["training_config"]["min_delta"]:
                    best, epoch, waiting = value, int(row["epoch"]), 0
                else:
                    waiting += 1
            audit.check(f"Validation checkpoint selection:{tag}", epoch == summary["best_epoch"] == checkpoint["best_epoch"]
                        and close(best, summary["best_validation_mse_standardized_log"], rtol=0, atol=1e-12))
            audit.check(f"Stopping rule:{tag}", summary["early_stopped"] == (waiting >= spec["training_config"]["patience"]))
            model = build_deep_model(checkpoint["model_config"], checkpoint["input_dim"], checkpoint["category_sizes"])
            model.load_state_dict(checkpoint["state_dict"])
            audit.check(f"Parameter count:{tag}", sum(p.numel() for p in model.parameters()) == summary["parameter_count"])
            # The epoch selector used float32; reconstruct in that precision first.
            model.float().eval()
            with torch.no_grad():
                xv = torch.tensor(encoded_rows(validation, pre), dtype=torch.float32)
                target = torch.tensor((np.log1p(validation.price_kzt.to_numpy(float)) - pre["log_y_mean"]) / pre["log_y_scale"], dtype=torch.float32)
                val_loss = float(torch.mean((model(xv) - target) ** 2))
            audit.check(f"Loaded validation loss:{tag}", close(val_loss, best, rtol=0, atol=1e-7))
            prediction = predict_raw(model, test, pre)
            audit.check(f"Finite positive test predictions:{tag}", np.isfinite(prediction).all() and np.all(prediction > 0), fatal=True)
            calculated = metrics(test.price_kzt.to_numpy(float), prediction)
            row = metric_lookup[(family, seed)]
            saved = row.get("test_metrics", row.get("metrics", row.get("test")))
            if not isinstance(saved, dict):
                raise ValueError(f"Unknown run_metrics schema for {tag}")
            check_metric_dict(audit, f"Run test metrics:{tag}", saved, calculated)
            run_csv = pd.read_csv(cohort / "evaluation" / f"{family}_seed_{seed}_predictions.csv", dtype={"id": str, "group_id": str})
            audit.check(f"Run CSV identities/targets:{tag}", run_csv.id.tolist() == test.id.tolist()
                        and run_csv.group_id.tolist() == test.group_id.tolist() and close(run_csv.actual_kzt, test.price_kzt, rtol=0, atol=0))
            audit.check(f"Run CSV predictions:{tag}", close(run_csv.prediction_kzt, prediction))
            recomputed_runs.append({"family": family, "seed": seed, "validation_mse": best, "loaded_validation_mse": val_loss, "metrics": calculated,
                                    "best_epoch": epoch, "parameter_count": summary["parameter_count"]})
            if family == protocol["primary_family"]:
                primary_models[seed] = model
                gradients = gradients_raw(model, train_frame, pre)
                primary_effects[seed] = {}
                for j, feature in enumerate(NUMERIC):
                    values = numeric_train[:, j]
                    edges = np.unique(np.quantile(values, np.linspace(0, 1, 21)))
                    primary_effects[seed][feature] = reconstruct_dale(values, gradients[:, j], edges)
            print(f"AUDIT {tag} done", flush=True)
    audit.report["recomputed"]["runs"] = recomputed_runs
    candidates = [row for row in recomputed_runs if row["family"] == protocol["primary_family"]]
    winner = min(candidates, key=lambda row: (row["validation_mse"], row["seed"]))
    audit.check("Predeclared family and validation-selected seed", selection["family"] == protocol["primary_family"] == "transformer3_cls"
                and selection["seed"] == winner["seed"] and selection["rule"]["ensemble"] is False)
    audit.check("Selected research checkpoint hash", file_hash(cohort / selection["best_checkpoint"]) == selection["best_checkpoint_sha256"])
    chosen = primary_models[selection["seed"]]
    audit.check("Deployment tensors equal selected checkpoint", all(torch.equal(value.double(), loaded.model.state_dict()[key].double())
                for key, value in chosen.state_dict().items()), fatal=True)
    aggregate_lookup = {row["family"]: row for row in results["deep_learning"]["seed_summary"]}
    for family in protocol["families"]:
        rows = [row for row in recomputed_runs if row["family"] == family]
        audit.report["recomputed"].setdefault("family_mean_sample_sd", {})[family] = {
            name: {"mean": float(np.mean([row["metrics"][name] for row in rows])),
                   "sd_ddof1": float(np.std([row["metrics"][name] for row in rows], ddof=1))}
            for name in ("mae_kzt", "rmse_kzt", "r2")}
        aggregate = audit.report["recomputed"]["family_mean_sample_sd"][family]
        saved = aggregate_lookup[family]
        audit.check(f"Family aggregate run count:{family}", saved["runs"] == len(rows) == 5)
        for metric, short in (("mae_kzt", "mae"), ("rmse_kzt", "rmse"), ("r2", "r2")):
            suffix = "_kzt" if short != "r2" else ""
            for operation, field in (("mean", "mean"), ("sd_ddof1", "sd")):
                audit.check(f"Family {operation}:{family}/{metric}", close(saved[short + "_" + field + suffix], aggregate[metric][operation]))
        representative = min(rows, key=lambda row: (row["validation_mse"], row["seed"]))
        metric_key = {"original_mlp": "mlp", "transformer3_cls": "ft_transformer"}.get(family, family)
        audit.check(f"Representative seed chosen by validation:{family}", results["deep_learning"]["representative_seeds"][metric_key] == representative["seed"])
        check_metric_dict(audit, f"Representative metrics:{family}", results["metrics"][metric_key], representative["metrics"])

    selected_test = predict_raw(chosen, test, pre)
    selected_cal = predict_raw(chosen, calibration, pre)
    public_test = loaded.predict_many(test.to_dict("records"), allow_unknown=True)
    audit.check("Independent inference versus deployment wrapper", close(selected_test, public_test))
    saved_test = pd.read_csv(deploy / "predictions.csv", dtype={"id": str, "group_id": str})
    saved_cal = pd.read_csv(deploy / "calibration_predictions.csv", dtype={"id": str})
    audit.check("Saved test row order and actual prices", saved_test.id.tolist() == test.id.tolist()
                and close(saved_test.actual_kzt, test.price_kzt, rtol=0, atol=0))
    audit.check("Saved calibration row order and actual prices", saved_cal.id.tolist() == calibration.id.tolist()
                and close(saved_cal.actual_kzt, calibration.price_kzt, rtol=0, atol=0))
    selected_column = "ft_transformer_kzt"
    audit.check("Saved selected test predictions", selected_column in saved_test and close(saved_test[selected_column], selected_test))
    audit.check("Saved calibration predictions", close(saved_cal.prediction_kzt, selected_cal))
    residual = np.abs(calibration.price_kzt.to_numpy(float) - selected_cal)
    rank = math.ceil((len(residual) + 1) * .8)
    radius = float(np.sort(residual)[rank - 1])
    lower, upper = np.maximum(0, selected_test - radius), selected_test + radius
    y = test.price_kzt.to_numpy(float)
    covered = (y >= lower) & (y <= upper)
    interval = {"calibration_n": len(residual), "quantile_rank_one_based": rank, "radius_kzt": radius,
                "nominal_coverage": .8, "test_n": len(y), "covered_rows": int(covered.sum()),
                "test_coverage": float(covered.mean()), "test_mean_width_kzt": float(np.mean(upper - lower))}
    audit.report["recomputed"]["selected_interval"] = interval
    for key in ("calibration_n", "quantile_rank_one_based", "radius_kzt", "nominal_coverage", "test_n", "test_coverage", "test_mean_width_kzt"):
        audit.check(f"Selected interval:{key}", key in results["interval"] and close(results["interval"][key], interval[key]))
    audit.check("Checkpoint calibration radius", close(loaded.radius_kzt, radius))
    audit.check("Saved test interval bounds", close(saved_test.interval80_low_kzt, lower) and close(saved_test.interval80_high_kzt, upper))
    audit.report["recomputed"]["selected_test_metrics"] = metrics(y, selected_test)
    audit.check("Primary metric label", results["primary_metric_key"] == "ft_transformer")
    check_metric_dict(audit, "Primary deployed metric", results["metrics"]["ft_transformer"], audit.report["recomputed"]["selected_test_metrics"])
    legacy_csv = pd.read_csv(WEBAPP / "artifacts/predictions.csv", dtype={"id": str, "group_id": str})
    audit.check("Historical baseline rows unchanged", legacy_csv.id.tolist() == test.id.tolist()
                and close(legacy_csv.actual_kzt, y, rtol=0, atol=0))
    for baseline in ("median", "ridge", "hgb"):
        baseline_prediction = legacy_csv[baseline + "_kzt"].to_numpy(float)
        check_metric_dict(audit, f"Historical baseline:{baseline}", results["metrics"][baseline], metrics(y, baseline_prediction))
        audit.check(f"Historical baseline CSV:{baseline}", close(saved_test[baseline + "_kzt"], baseline_prediction))

    dale = read_json(deploy / "dale.json")
    for feature, expected in primary_effects[selection["seed"]].items():
        saved = dale["features"][feature]
        edges = np.unique(np.quantile(train_frame[feature].to_numpy(float), np.linspace(0, 1, 21)))
        audit.check(f"Selected DALE bins/counts:{feature}", close(saved["edges"], edges) and saved["counts"] == expected["counts"])
        audit.check(f"Selected DALE derivatives:{feature}", close(saved["mean_derivative"], expected["mean_derivative"], rtol=1e-8, atol=1e-5))
        audit.check(f"Selected DALE integration/centering:{feature}", close(saved["effects"], expected["effects"], rtol=1e-8, atol=1e-4)
                    and abs(expected["sample_mean_kzt"]) < 1e-5)
    audit.report["recomputed"]["dale_stability"] = {}
    saved_stability = read_json(deploy / "dale_stability.json")
    for feature in NUMERIC:
        curves = np.asarray([primary_effects[seed][feature]["effects"] for seed in protocol["seeds"]])
        audit.report["recomputed"]["dale_stability"][feature] = {
            "mean_effect_edges_kzt": curves.mean(0).tolist(), "between_seed_sd_kzt_ddof1": curves.std(0, ddof=1).tolist(),
            "meaning": "Five independently centered fitted functions on identical train quantile edges; descriptive initialization variation, not a confidence band."}
        saved = saved_stability[feature]
        audit.check(f"DALE stability mean/SD:{feature}", close(saved["mean"], curves.mean(0), rtol=1e-8, atol=1e-4)
                    and close(saved["sd"], curves.std(0, ddof=1), rtol=1e-8, atol=1e-4))
        for row in saved["runs"]:
            audit.check(f"DALE stability individual curve:{feature}/seed{row['seed']}",
                        close(row["effects"], primary_effects[row["seed"]][feature]["effects"], rtol=1e-8, atol=1e-4))

    probe = train_frame.iloc[np.linspace(0, len(train_frame) - 1, 7, dtype=int)].copy()
    gradients = gradients_raw(chosen, probe, pre)
    audit.check("Trained numeric gradients finite", np.isfinite(gradients).all(), fatal=True)
    finite_difference = []
    for factor in (1e-4, 5e-5):
        estimate = np.empty_like(gradients)
        for j, feature in enumerate(NUMERIC):
            h = factor * pre["x_scale"][j]
            plus, minus = probe.copy(), probe.copy()
            plus[feature] = plus[feature].astype(float) + h
            minus[feature] = minus[feature].astype(float) - h
            estimate[:, j] = (predict_raw(chosen, plus, pre) - predict_raw(chosen, minus, pre)) / (2 * h)
        error = np.abs(estimate - gradients)
        finite_difference.append({"step_scale": factor, "max_abs_kzt_per_unit": float(error.max()),
                                  "max_scaled_error": float(np.max(error / (1 + np.abs(gradients))))})
    audit.report["recomputed"]["trained_checkpoint_finite_differences"] = finite_difference
    audit.check("Trained KZT autograd versus two-step finite difference", np.isfinite(gradients).all()
                and finite_difference[-1]["max_scaled_error"] < 1e-3, finite_difference)
    audit.check("Selected batch-independent predictions", close(predict_raw(chosen, probe, pre, batch=1), predict_raw(chosen, probe, pre, batch=7), rtol=1e-11, atol=1e-5))

    diagnostic = {"district": [], "train_price_quartiles": []}
    def subgroup(label, mask):
        count = int(np.sum(mask))
        return {"label": label, "n": count, **metrics(y[mask], selected_test[mask]),
                "coverage": float(np.mean(covered[mask])), "mean_width_kzt": float(np.mean((upper - lower)[mask]))} if count else {"label": label, "n": 0}
    for district in sorted(test.district.unique()):
        diagnostic["district"].append(subgroup(str(district), test.district.to_numpy() == district))
    cutpoints = np.quantile(train_frame.price_kzt.to_numpy(float), [.25, .5, .75])
    labels = np.searchsorted(cutpoints, y, side="right")
    for number in range(4):
        diagnostic["train_price_quartiles"].append(subgroup(f"Q{number + 1}", labels == number))
    diagnostic["quartile_cutpoints_train_kzt"] = cutpoints.tolist()
    diagnostic["meaning"] = "Post-freeze diagnostics only; small subgroup counts and dependent listings preclude blanket subgroup guarantees."
    audit.report["recomputed"]["subgroups"] = diagnostic
    saved_diagnostic = read_json(deploy / "error_analysis.json")
    audit.check("Train-price quartile boundaries and diagnostic-only flag", close(saved_diagnostic["train_price_cuts_kzt"], cutpoints)
                and saved_diagnostic["used_for_selection"] is False)
    for dimension, items in diagnostic.items():
        if dimension not in ("district", "train_price_quartiles"):
            continue
        saved_dimension = "train_price_quartile" if dimension == "train_price_quartiles" else dimension
        lookup = {row["group"]: row for row in saved_diagnostic["groups"][saved_dimension]}
        for row in items:
            label = str(int(row["label"][1:]) - 1) if dimension == "train_price_quartiles" else row["label"]
            if row["n"] == 0:
                audit.check(f"Empty subgroup:{dimension}/{label}", label not in lookup or lookup[label]["n"] == 0)
                continue
            saved = lookup[label]
            audit.check(f"Subgroup size:{dimension}/{label}", saved["n"] == row["n"])
            check_metric_dict(audit, f"Subgroup metrics:{dimension}/{label}", saved, row)
            audit.check(f"Subgroup coverage:{dimension}/{label}", close(saved["coverage"], row["coverage"]))
    for filename, expected in results.get("artifact_sha256", {}).items():
        audit.check(f"Final artifact hash:{filename}", file_hash(deploy / filename) == expected)
    audit.check("Results/metadata identity", metadata["model_id"] == results["model_id"] == loaded.metadata["model_id"])
    for name, expected in results.get("source_sha256", {}).items():
        audit.check(f"Final scientific source hash:{name}", file_hash(WEBAPP / "ml" / name) == expected)
    completion = read_json(cohort / "evaluation/finalization_complete.json")
    audit.check("Finalization seal", completion["results_sha256"] == file_hash(deploy / "results.json")
                and completion["selection_sha256"] == file_hash(cohort / "selection.json") and completion["protocol_hash"] == protocol_hash)
    audit.report["audited_file_hashes"] = {str(path.relative_to(WEBAPP)): file_hash(path) for path in required}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, default=WEBAPP / "artifacts_deep_20261125")
    parser.add_argument("--report", type=Path, default=HERE / "independent_audit.json")
    args = parser.parse_args()
    report_path = args.report.resolve()
    if report_path.parent != HERE:
        raise ValueError("The audit writes only beside its own script")
    audit = Audit()
    started = time.perf_counter()
    torch.set_num_threads(2)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    try:
        run_audit(args.cohort.resolve(), audit)
    except Exception as error:
        audit.report["fatal_error"] = {"type": type(error).__name__, "message": str(error), "traceback": traceback.format_exc()}
        audit.check("Audit completed without fatal error", False)
    audit.report["status"] = "PASS" if all(row["status"] == "PASS" for row in audit.report["checks"]) else "FAIL"
    audit.report["elapsed_seconds"] = time.perf_counter() - started
    report_path.write_text(json.dumps(audit.report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"status": audit.report["status"], "checks": len(audit.report["checks"]), "report": str(report_path)}, ensure_ascii=False))
    raise SystemExit(0 if audit.report["status"] == "PASS" else 1)


if __name__ == "__main__":
    main()
