"""Audit completed nested CV independently, without fitting or changing models.

Only original train+validation numeric fields are parsed. Locally produced HGB
joblib files are loaded after checking their saved hashes. Run only after the
parent confirms CV completion. The sole output is a report beside this script.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import itertools
import json
import os
from pathlib import Path
import sys
import time
import traceback

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(variable, "2")

import joblib
import numpy as np
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from threadpoolctl import threadpool_limits
import torch

HERE = Path(__file__).resolve().parent
WEBAPP = HERE.parent / "webapp"
sys.path.insert(0, str(WEBAPP))
from ml.deep_models import build_deep_model

NUMERIC = ["area_m2", "rooms", "current_floor", "total_floors", "year_of_construction"]
CATEGORICAL = ["district", "building_type", "apartment_condition"]
ALIASES = {"current_floor": "floor", "year_of_construction": "year_built", "apartment_condition": "condition"}
METRICS = ("mae_kzt", "rmse_kzt", "r2")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def json_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def close(a, b, *, rtol=1e-9, atol=1e-6):
    if a is None or b is None:
        return a is None and b is None
    return bool(np.allclose(np.asarray(a, float), np.asarray(b, float), rtol=rtol, atol=atol))


def calculate(actual, predicted):
    y, p = np.asarray(actual, float), np.asarray(predicted, float)
    error = y - p
    denominator = np.sum((y - y.mean()) ** 2)
    return {"mae_kzt": float(np.abs(error).mean()), "rmse_kzt": float(np.sqrt(np.mean(error ** 2))),
            "r2": float(1 - np.sum(error ** 2) / denominator) if len(y) > 1 and denominator > 0 else None}


class Audit:
    def __init__(self):
        self.report = {"audited_at_utc": datetime.now(timezone.utc).isoformat(),
                       "scope": "Independent saved CV model inference, grouping, metrics and aggregation; no fitting or retuning",
                       "checks": [], "recomputed": {}, "not_tested": ["Prospective market performance", "Causal attribution", "Deployment selection from CV"]}

    def check(self, name, condition, detail=None, *, fatal=False):
        item = {"name": name, "status": "PASS" if bool(condition) else "FAIL"}
        if detail is not None:
            item["detail"] = detail
        self.report["checks"].append(item)
        if not condition and fatal:
            raise ValueError(name)


def check_metrics(audit, label, stored, computed):
    for key in METRICS:
        audit.check(f"{label}:{key}", key in stored and close(stored[key], computed[key]),
                    {"stored": stored.get(key), "recomputed": computed[key]})


def pool_from_source(data_path, splits, audit):
    assignments, group_owner = {}, {}
    for part, spec in splits.items():
        audit.check(f"Original split vector lengths:{part}", len(spec["indices"]) == len(spec["ids"]) == len(spec["group_ids"]), fatal=True)
        for i, identity, group in zip(spec["indices"], spec["ids"], spec["group_ids"]):
            if i in assignments or not isinstance(i, int) or i < 0:
                audit.check("Original disjoint indices", False, fatal=True)
            if group in group_owner and group_owner[group] != part:
                audit.check("Original groups stay within one part", False, fatal=True)
            assignments[i] = (part, identity, group); group_owner[group] = part
    audit.check("Original indices and groups are disjoint across parts", True)
    pool = {"records": [], "prices": [], "ids": [], "groups": [], "source_indices": []}
    seen, row_count = set(), 0
    with data_path.open(encoding="utf-8-sig", newline="") as stream:
        for index, row in enumerate(csv.DictReader(stream)):
            row_count += 1
            if not (index in assignments and row["id"] == assignments[index][1]
                    and row["group_id"] == assignments[index][2] and row["id"] not in seen):
                audit.check("Raw source identities match original split", False, {"source_index": index}, fatal=True)
            seen.add(row["id"])
            if assignments[index][0] not in ("train", "validation"):
                continue
            record = {key: float(row[ALIASES.get(key, key)]) for key in NUMERIC}
            record.update({key: row[ALIASES.get(key, key)] for key in CATEGORICAL})
            pool["records"].append(record); pool["prices"].append(float(row["price_kzt"]))
            pool["ids"].append(row["id"]); pool["groups"].append(row["group_id"]); pool["source_indices"].append(index)
    pool["prices"] = np.asarray(pool["prices"], float)
    audit.check("All raw source identities match original split", True)
    audit.check("Original3574 identities covered", row_count == len(assignments) == 3574)
    audit.check("CV pool2678 rows and2675 groups", len(pool["ids"]) == 2678 and len(set(pool["groups"])) == 2675, fatal=True)
    for part in ("calibration", "test"):
        audit.check(f"Original {part} excluded from CV identities/groups", not set(pool["ids"]) & set(splits[part]["ids"])
                    and not set(pool["groups"]) & set(splits[part]["group_ids"]), fatal=True)
    return pool


def expected_preprocessing(pool, train_indices):
    records = [pool["records"][i] for i in train_indices]
    numeric = np.asarray([[row[key] for key in NUMERIC] for row in records], float)
    mean, scale = numeric.mean(0), numeric.std(0)
    scale[scale == 0] = 1
    log_y = np.log1p(pool["prices"][train_indices])
    return {"x_mean": mean.tolist(), "x_scale": scale.tolist(),
            "categories": {key: sorted({row[key] for row in records}) for key in CATEGORICAL},
            "log_y_mean": float(log_y.mean()), "log_y_scale": float(log_y.std()) or 1.0}


def encode(pool, indices, pre):
    records = [pool["records"][i] for i in indices]
    numeric = np.asarray([[row[key] for key in NUMERIC] for row in records], float)
    blocks = [(numeric - pre["x_mean"]) / pre["x_scale"]]
    for key in CATEGORICAL:
        blocks.append(np.asarray([[float(row[key] == value) for value in pre["categories"][key]] for row in records]))
    return np.concatenate(blocks, axis=1)


def check_preprocessing(audit, label, saved, expected):
    audit.check(f"Inner-only vocabulary:{label}", saved["categories"] == expected["categories"], fatal=True)
    for key in ("x_mean", "x_scale", "log_y_mean", "log_y_scale"):
        audit.check(f"Inner-only {key}:{label}", close(saved[key], expected[key], rtol=0, atol=1e-10), fatal=True)


def neural_predictions(model, encoded, pre):
    values = []
    model.double().eval()
    with torch.no_grad():
        for start in range(0, len(encoded), 128):
            latent = model(torch.tensor(encoded[start:start + 128], dtype=torch.float64))
            values.append(torch.expm1(latent * pre["log_y_scale"] + pre["log_y_mean"]).numpy())
    return np.concatenate(values)


def check_prediction_csv(audit, label, path, pool, indices, fold, predictions):
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    audit.check(f"CSV row order/IDs/groups:{label}", [int(row["pool_index"]) for row in rows] == indices
                and [row["id"] for row in rows] == [pool["ids"][i] for i in indices]
                and [row["group_id"] for row in rows] == [pool["groups"][i] for i in indices]
                and [int(row["source_index"]) for row in rows] == [pool["source_indices"][i] for i in indices], fatal=True)
    if fold is not None:
        audit.check(f"CSV outer-fold labels:{label}", all(int(row["outer_fold"]) == fold for row in rows))
    audit.check(f"CSV actual prices:{label}", close([float(row["actual_kzt"]) for row in rows], pool["prices"][indices], rtol=0, atol=0))
    audit.check(f"CSV predictions:{label}", close([float(row["prediction_kzt"]) for row in rows], predictions))


def run_audit(cohort, audit):
    cv = cohort / "cross_validation"
    protocol, results, status = [read(cv / name) for name in ("protocol.json", "results.json", "status.json")]
    parent, splits = read(cohort / "protocol.json"), read(WEBAPP / "artifacts/split_indices.json")
    protocol_hash = json_hash(protocol)
    audit.report["protocol_hash"] = protocol_hash
    audit.check("CV completion seal", status["state"] == "complete" and status["results_sha256"] == sha(cv / "results.json")
                and status["protocol_hash"] == results["protocol_hash"] == protocol_hash, fatal=True)
    audit.check("Frozen parent link", protocol["parent_protocol_hash"] == json_hash(parent), fatal=True)
    data_path = WEBAPP / "data/data.csv"
    source = read(data_path.with_name("metadata.json"))
    audit.check("Source data hash", sha(data_path) == protocol["data_sha256"] == parent["data_sha256"] == source["sanitized_sha256"], fatal=True)
    audit.check("Original split hash", sha(WEBAPP / "artifacts/split_indices.json") == protocol["original_split_sha256"] == parent["split_sha256"], fatal=True)
    for name, expected in protocol["source_sha256"].items():
        audit.check(f"Frozen code hash:{name}", sha(WEBAPP / "ml" / name) == expected, fatal=True)
    test_start = cohort / "evaluation/finalization_started.json"
    if test_start.exists():
        audit.check("CV plan predates main final test evaluation", datetime.fromisoformat(protocol["frozen_at_utc"])
                    <= datetime.fromisoformat(read(test_start)["started_at_utc"]))
    pool = pool_from_source(data_path, splits, audit)
    audit.check("Frozen pool order", protocol["pool_ids"] == pool["ids"] and protocol["pool_group_ids"] == pool["groups"]
                and protocol["pool_source_indices"] == pool["source_indices"], fatal=True)
    audit.check("Original holdout exclusion declaration", protocol["excluded_original_parts"] == {"calibration": 359, "test": 537}
                and results["original_calibration_test_numeric_fields_parsed"] is False)
    audit.check("Declared dimensions and seeds", protocol["outer_folds"] == results["outer_folds"] == 3
                and protocol["neural_seeds"] == results["neural_seeds"] == [42, 43, 44]
                and set(protocol["families"]) == {"original_mlp", "residual_mlp", "transformer3_cls"}
                and protocol["pool_rows"] == results["pool_rows"] == 2678
                and protocol["pool_groups"] == results["pool_groups"] == 2675, fatal=True)
    group_array = np.asarray(pool["groups"])
    expected_folds = list(GroupKFold(n_splits=3, shuffle=True, random_state=2026).split(np.arange(len(group_array)), groups=group_array))
    outer_coverage = np.zeros(len(group_array), int)
    for fold in protocol["folds"]:
        number, parts = fold["outer_fold"], fold["parts"]
        outer_train, outer_eval = expected_folds[number]
        a, b = next(GroupShuffleSplit(n_splits=1, test_size=.2, random_state=100 + number).split(outer_train, groups=group_array[outer_train]))
        expected_parts = {"inner_train": outer_train[a].tolist(), "inner_validation": outer_train[b].tolist(), "outer_evaluation": outer_eval.tolist()}
        row_sets, group_sets = [], []
        for name, part in parts.items():
            indices = part["pool_indices"]
            audit.check(f"Deterministic fold assignment:{number}/{name}", indices == expected_parts[name], fatal=True)
            audit.check(f"Fold identities/counts:{number}/{name}", part["ids"] == [pool["ids"][i] for i in indices]
                        and part["group_ids"] == [pool["groups"][i] for i in indices]
                        and part["rows"] == len(indices) and part["groups"] == len({pool["groups"][i] for i in indices}), fatal=True)
            row_sets.append(set(indices)); group_sets.append({pool["groups"][i] for i in indices})
        audit.check(f"All fold partitions disjoint:{number}", all(not row_sets[a] & row_sets[b] and not group_sets[a] & group_sets[b]
                    for a, b in itertools.combinations(range(3), 2)), fatal=True)
        audit.check(f"Fold covers pool:{number}", set.union(*row_sets) == set(range(len(pool["ids"]))), fatal=True)
        outer_coverage[parts["outer_evaluation"]["pool_indices"]] += 1
    audit.check("Every pool row evaluated in exactly one outer fold", np.all(outer_coverage == 1), fatal=True)

    expected_keys = {(fold, family, seed) for fold in range(3) for family in protocol["families"] for seed in [42, 43, 44]}
    expected_keys |= {(fold, "hgb", 42) for fold in range(3)}
    run_lookup = {(row["outer_fold"], row["family"], row["seed"]): row for row in results["runs"]}
    audit.check("Exactly27 neural and3 HGB evaluations", set(run_lookup) == expected_keys and len(results["runs"]) == 30
                and status["completed_runs"] == status["total_runs"] == 30, fatal=True)
    calculated_runs, oof = [], {}
    for fold in protocol["folds"]:
        number, parts = fold["outer_fold"], fold["parts"]
        train_ix, val_ix, outer_ix = [parts[name]["pool_indices"] for name in ("inner_train", "inner_validation", "outer_evaluation")]
        expected_pre = expected_preprocessing(pool, train_ix)
        fold_hash = json_hash({"cv_protocol_hash": protocol_hash, "outer_fold": number})
        for family in [*protocol["families"], "hgb"]:
            for seed in ([42] if family == "hgb" else protocol["neural_seeds"]):
                tag = f"fold{number}/{family}/seed{seed}"
                directory = cv / "runs" / f"fold_{number}" / family / f"seed_{seed}"
                summary = read(directory / "evaluation.json")
                saved_run = run_lookup[(number, family, seed)]
                audit.check(f"Run summary identity:{tag}", summary == saved_run and summary["protocol_hash"] == protocol_hash
                            and summary["outer_rows"] == len(outer_ix) and summary["outer_results_used_for_selection"] is False, fatal=True)
                audit.check(f"Outer CSV hash:{tag}", sha(directory / "outer_predictions.csv") == summary["predictions_sha256"], fatal=True)
                if family == "hgb":
                    path = directory / "model.joblib"
                    audit.check(f"Trusted local HGB hash:{tag}", sha(path) == summary["checkpoint_sha256"], fatal=True)
                    checkpoint = joblib.load(path)
                    pre = checkpoint["preprocessor"]
                    audit.check(f"HGB configuration:{tag}", checkpoint["config"] == protocol["hgb"] == summary["config"]
                                and checkpoint["protocol_hash"] == protocol_hash and checkpoint["outer_fold"] == number, fatal=True)
                    audit.check(f"Actual HGB estimator parameters:{tag}", all(checkpoint["model"].get_params()[key] == value
                                for key, value in protocol["hgb"].items()))
                    prediction = np.expm1(checkpoint["model"].predict(encode(pool, outer_ix, pre)) * pre["log_y_scale"] + pre["log_y_mean"])
                else:
                    path = directory / "best.pt"
                    training = read(directory / "summary.json")
                    audit.check(f"Neural checkpoint/history hashes:{tag}", sha(path) == summary["checkpoint_sha256"] == training["best_checkpoint_sha256"]
                                and sha(directory / "history.csv") == training["history_sha256"], fatal=True)
                    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
                    pre = checkpoint["preprocessor"]
                    spec = protocol["families"][family]
                    audit.check(f"Neural configuration and fold binding:{tag}", checkpoint["protocol_hash"] == fold_hash == training["protocol_hash"]
                                and checkpoint["family"] == family and checkpoint["seed"] == seed
                                and checkpoint["model_config"] == spec["model_config"] and checkpoint["training_config"] == spec["training_config"], fatal=True)
                    with (directory / "history.csv").open(encoding="utf-8", newline="") as stream:
                        history = list(csv.DictReader(stream))
                    best, best_epoch = float("inf"), 0
                    for row in history:
                        value = float(row["validation_mse_standardized_log"])
                        if value < best - spec["training_config"]["min_delta"]:
                            best, best_epoch = value, int(row["epoch"])
                    audit.check(f"Inner-only checkpoint epoch selection:{tag}", best_epoch == training["best_epoch"] == checkpoint["best_epoch"]
                                and close(best, training["best_validation_mse_standardized_log"], rtol=0, atol=1e-12))
                    model = build_deep_model(checkpoint["model_config"], checkpoint["input_dim"], checkpoint["category_sizes"])
                    model.load_state_dict(checkpoint["state_dict"]); model.float().eval()
                    audit.check(f"Neural parameter count:{tag}", sum(parameter.numel() for parameter in model.parameters()) == training["parameter_count"])
                    with torch.no_grad():
                        latent = model(torch.tensor(encode(pool, val_ix, pre), dtype=torch.float32))
                        target = torch.tensor((np.log1p(pool["prices"][val_ix]) - pre["log_y_mean"]) / pre["log_y_scale"], dtype=torch.float32)
                        val_loss = float(torch.mean((latent - target) ** 2))
                    audit.check(f"Loaded inner validation loss:{tag}", close(val_loss, best, rtol=0, atol=1e-7))
                    prediction = neural_predictions(model, encode(pool, outer_ix, pre), pre)
                check_preprocessing(audit, tag, pre, expected_pre)
                audit.check(f"Shared inner preprocessing fingerprint:{tag}", json_hash(pre) == summary["preprocessor_sha256"])
                audit.check(f"Finite positive outer predictions:{tag}", np.isfinite(prediction).all() and np.all(prediction > 0), fatal=True)
                measured = calculate(pool["prices"][outer_ix], prediction)
                check_metrics(audit, f"Outer metrics:{tag}", summary["metrics"], measured)
                check_prediction_csv(audit, tag, directory / "outer_predictions.csv", pool, outer_ix, number, prediction)
                calculated_runs.append({"outer_fold": number, "family": family, "seed": seed, "metrics": measured})
                pair = (family, seed)
                if pair not in oof:
                    oof[pair] = {"values": np.empty(len(pool["ids"])), "counts": np.zeros(len(pool["ids"]), int)}
                oof[pair]["values"][outer_ix] = prediction; oof[pair]["counts"][outer_ix] += 1
                print(f"CV AUDIT {tag} done", flush=True)
    audit.report["recomputed"]["runs"] = calculated_runs
    aggregate = []
    saved_summary = {row["family"]: row for row in results["summary"]}
    for family in [*protocol["families"], "hgb"]:
        rows = [row for row in calculated_runs if row["family"] == family]
        fold_means = [{key: float(np.mean([row["metrics"][key] for row in rows if row["outer_fold"] == fold])) for key in METRICS} for fold in range(3)]
        computed = {"family": family, "folds": 3, "runs": len(rows), "fold_averages": fold_means}
        saved = saved_summary[family]
        audit.check(f"Aggregate independent units:{family}", saved["folds"] == 3 and saved["runs"] == len(rows))
        for key, short in (("mae_kzt", "mae"), ("rmse_kzt", "rmse"), ("r2", "r2")):
            values = [row[key] for row in fold_means]; suffix = "_kzt" if short != "r2" else ""
            computed[short + "_mean" + suffix] = float(np.mean(values))
            computed[short + "_sd" + suffix] = float(np.std(values, ddof=1))
            for field in (short + "_mean" + suffix, short + "_sd" + suffix):
                audit.check(f"Three-fold aggregation:{family}/{field}", close(saved[field], computed[field]),
                            {"stored": saved[field], "recomputed": computed[field]})
        for index, mean in enumerate(fold_means):
            check_metrics(audit, f"Within-fold seed average:{family}/fold{index}", saved["fold_averages"][index], mean)
        aggregate.append(computed)
    audit.report["recomputed"]["summary"] = aggregate
    stored_oof = {(row["family"], row["seed"]): row for row in results["pooled_oof"]}
    audit.check("Ten OOF prediction sets", len(stored_oof) == len(oof) == 10)
    recomputed_oof = []
    for (family, seed), item in oof.items():
        tag = f"{family}/seed{seed}"; path = cv / "oof" / f"{family}_seed_{seed}.csv"
        audit.check(f"OOF exact-once coverage:{tag}", np.all(item["counts"] == 1), fatal=True)
        saved = stored_oof[(family, seed)]
        audit.check(f"OOF file hash and row count:{tag}", sha(path) == saved["predictions_sha256"] and saved["rows"] == len(pool["ids"]))
        check_prediction_csv(audit, f"OOF/{tag}", path, pool, list(range(len(pool["ids"]))), None, item["values"])
        measured = calculate(pool["prices"], item["values"])
        check_metrics(audit, f"OOF metrics:{tag}", saved["metrics"], measured)
        recomputed_oof.append({"family": family, "seed": seed, "rows": len(pool["ids"]), "metrics": measured})
    audit.report["recomputed"]["pooled_oof"] = recomputed_oof
    audit.check("CV does not select deployed model", results["used_for_deployment_selection"] is False
                and protocol["policy"]["deployment_selection"] is False)
    audit.report["interpretation"] = "Fold-level SD is descriptive; overlapping training folds and one historical source do not establish a confidence interval or prospective validity."
    audit.report["audited_file_hashes"] = {name: sha(cv / name) for name in ("protocol.json", "results.json", "status.json")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, default=WEBAPP / "artifacts_deep_20261125")
    parser.add_argument("--report", type=Path, default=HERE / "independent_cv_audit.json")
    args = parser.parse_args()
    report = args.report.resolve()
    if report.parent != HERE:
        raise ValueError("Audit output must remain beside this script")
    audit = Audit(); started = time.perf_counter()
    torch.set_num_threads(2)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    try:
        with threadpool_limits(limits=2):
            run_audit(args.cohort.resolve(), audit)
    except Exception as error:
        audit.report["fatal_error"] = {"type": type(error).__name__, "message": str(error), "traceback": traceback.format_exc()}
        audit.check("Audit finished without fatal error", False)
    audit.report["status"] = "PASS" if all(row["status"] == "PASS" for row in audit.report["checks"]) else "FAIL"
    audit.report["elapsed_seconds"] = time.perf_counter() - started
    report.write_text(json.dumps(audit.report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"status": audit.report["status"], "checks": len(audit.report["checks"]), "report": str(report)}, ensure_ascii=False))
    raise SystemExit(0 if audit.report["status"] == "PASS" else 1)


if __name__ == "__main__":
    main()
