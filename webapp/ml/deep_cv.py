"""Frozen nested grouped CV on the original train+validation pool only.

Three outer folds measure split sensitivity; an inner group holdout selects
neural epochs. This is not a new external test or a deployment-selection stage.
Original calibration/test numeric fields are never parsed here.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import csv
import json
import os
from pathlib import Path
import time

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(variable, "2")

import joblib
import numpy as np
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from threadpoolctl import threadpool_limits
import torch

from .deep_models import build_deep_model
from .deep_predictor import DeepPredictor
from .deep_train import atomic_json, digest_file, digest_json, fit_one, freeze_protocol, runtime_versions, setup_runtime
from .predictor import CATEGORICAL, FEATURES, NUMERIC, Preprocessor, fit_preprocessor

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_COHORT = ROOT / "artifacts_deep_20261125"
FAMILIES = ("original_mlp", "residual_mlp", "transformer3_cls")
LABELS = {"original_mlp": "MLP 128–64–32", "residual_mlp": "Residual MLP 3 blocks",
          "transformer3_cls": "Transformer 3 · CLS", "hgb": "Histogram gradient boosting"}
ALIASES = {"current_floor": "floor", "year_of_construction": "year_built", "apartment_condition": "condition"}
NEURAL_SEEDS = [42, 43, 44]
HGB_CONFIG = {"max_iter": 200, "max_leaf_nodes": 31, "learning_rate": .1,
              "min_samples_leaf": 20, "early_stopping": False, "random_state": 42}


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_pool(data_path: Path, split_path: Path) -> dict:
    """Read identities everywhere; cast only original train/validation records."""
    source, splits = read(data_path.with_name("metadata.json")), read(split_path)
    if digest_file(data_path) != source["sanitized_sha256"] or source.get("filters_frozen_before_split") is not True:
        raise ValueError("Data hash/provenance mismatch")
    if set(splits) != {"train", "validation", "calibration", "test"}:
        raise ValueError("Original four-way split required")
    assignment, owners = {}, {}
    for name, part in splits.items():
        if not len(part["indices"]) == len(part["ids"]) == len(part["group_ids"]):
            raise ValueError("Malformed split")
        for index, row_id, group in zip(part["indices"], part["ids"], part["group_ids"]):
            if type(index) is not int or index < 0 or index in assignment:
                raise ValueError("Duplicate or invalid original row index")
            if group in owners and owners[group] != name:
                raise ValueError("Original groups cross split boundaries")
            owners[group] = name
            assignment[index] = (name, row_id, group)
    pool = {"records": [], "prices": [], "ids": [], "group_ids": [], "source_indices": []}
    seen, count = set(), 0
    with data_path.open(encoding="utf-8-sig", newline="") as stream:
        for index, row in enumerate(csv.DictReader(stream)):
            count += 1
            if index not in assignment:
                raise ValueError("Source row missing from original split")
            name, row_id, group = assignment[index]
            if row["id"] != row_id or row["group_id"] != group or row_id in seen:
                raise ValueError("Original identity mismatch")
            seen.add(row_id)
            if name not in ("train", "validation"):
                continue
            record = {key: float(row[ALIASES.get(key, key)]) for key in NUMERIC}
            record.update({key: row[ALIASES.get(key, key)] for key in CATEGORICAL})
            pool["records"].append(record)
            pool["prices"].append(float(row["price_kzt"]))
            pool["ids"].append(row_id)
            pool["group_ids"].append(group)
            pool["source_indices"].append(index)
    if count != len(assignment) or count != source["retained_rows"]:
        raise ValueError("Original split coverage mismatch")
    pool["prices"] = np.asarray(pool["prices"], dtype=np.float64)
    pool["excluded_original_parts"] = {name: len(splits[name]["indices"]) for name in ("calibration", "test")}
    return pool


def make_folds(pool: dict) -> list[dict]:
    groups = np.asarray(pool["group_ids"])
    indices = np.arange(len(groups))
    outer = GroupKFold(n_splits=3, shuffle=True, random_state=2026)
    folds = []
    for fold, (outer_train, outer_eval) in enumerate(outer.split(indices, groups=groups)):
        inner = GroupShuffleSplit(n_splits=1, test_size=.2, random_state=100 + fold)
        train_local, validation_local = next(inner.split(outer_train, groups=groups[outer_train]))
        parts = {"inner_train": outer_train[train_local], "inner_validation": outer_train[validation_local], "outer_evaluation": outer_eval}
        item = {"outer_fold": fold, "inner_seed": 100 + fold, "parts": {}}
        for name, selected in parts.items():
            selected = selected.tolist()
            item["parts"][name] = {"pool_indices": selected, "source_indices": [pool["source_indices"][i] for i in selected],
                                   "ids": [pool["ids"][i] for i in selected], "group_ids": [pool["group_ids"][i] for i in selected],
                                   "rows": len(selected), "groups": len({pool["group_ids"][i] for i in selected})}
        folds.append(item)
    validate_folds(pool, folds)
    return folds


def validate_folds(pool: dict, folds: list[dict]) -> None:
    expected, evaluated = set(range(len(pool["ids"]))), []
    outer_group_owners = {}
    for fold in folds:
        rows, groups = [], []
        for name in ("inner_train", "inner_validation", "outer_evaluation"):
            part = fold["parts"][name]
            selected = part["pool_indices"]
            if not selected or len(set(selected)) != len(selected) or not set(selected) <= expected:
                raise ValueError("Malformed CV subset")
            if part["ids"] != [pool["ids"][i] for i in selected] or part["group_ids"] != [pool["group_ids"][i] for i in selected]:
                raise ValueError("CV identity mismatch")
            rows.append(set(selected)); groups.append(set(part["group_ids"]))
        if set.union(*rows) != expected or any(rows[a] & rows[b] or groups[a] & groups[b] for a, b in ((0, 1), (0, 2), (1, 2))):
            raise ValueError("CV fold leaks rows/groups or misses coverage")
        evaluated += fold["parts"]["outer_evaluation"]["pool_indices"]
        for group in groups[2]:
            if group in outer_group_owners:
                raise ValueError("Group occurs in multiple outer evaluation folds")
            outer_group_owners[group] = fold["outer_fold"]
    if len(evaluated) != len(expected) or set(evaluated) != expected:
        raise ValueError("Outer evaluation must cover every pool row exactly once")


def make_inner_data(pool: dict, fold: dict) -> dict:
    subsets = {}
    for target, part_name in (("train", "inner_train"), ("validation", "inner_validation")):
        indices = fold["parts"][part_name]["pool_indices"]
        subsets[target] = {"records": [pool["records"][i] for i in indices], "prices": pool["prices"][indices]}
    pre = fit_preprocessor(subsets["train"]["records"], subsets["train"]["prices"])
    for name, subset in subsets.items():
        subset["x"] = torch.tensor(pre.transform_rows(subset["records"], allow_unknown=name != "train"), dtype=torch.float32)
        subset["y"] = torch.tensor(pre.transform_target(subset["prices"]), dtype=torch.float32)
    return {"subsets": subsets, "preprocessor": pre, "input_dim": pre.input_dim,
            "category_sizes": [len(pre.categories[name]) for name in CATEGORICAL]}


def make_protocol(pool, folds, main_protocol, data_path, split_path):
    if main_protocol["mode"] != "main":
        raise ValueError("Main frozen parent protocol required")
    for name, expected in main_protocol["source_sha256"].items():
        if digest_file(ROOT / "ml" / name) != expected:
            raise ValueError("Frozen main training source changed")
    if digest_file(data_path) != main_protocol["data_sha256"] or digest_file(split_path) != main_protocol["split_sha256"]:
        raise ValueError("Data/split differ from parent experiment")
    return {"schema_version": 1, "experiment": "Nested grouped CV within original train+validation only",
            "parent_protocol_hash": digest_json(main_protocol), "data_sha256": digest_file(data_path),
            "original_split_sha256": digest_file(split_path), "source_sha256": {**main_protocol["source_sha256"],
                "deep_cv.py": digest_file(Path(__file__)), "deep_predictor.py": digest_file(ROOT / "ml/deep_predictor.py")},
            "runtime": runtime_versions() | {"sklearn": sklearn.__version__, "joblib": joblib.__version__},
            "pool_rows": len(pool["ids"]), "pool_groups": len(set(pool["group_ids"])),
            "pool_ids": pool["ids"], "pool_group_ids": pool["group_ids"], "pool_source_indices": pool["source_indices"],
            "excluded_original_parts": pool["excluded_original_parts"], "outer_folds": 3,
            "outer_splitter": {"class": "GroupKFold", "shuffle": True, "random_state": 2026},
            "inner_splitter": {"class": "GroupShuffleSplit", "test_size_groups": .2, "seed_rule": "100+zero_based_outer_fold"},
            "folds": folds, "neural_seeds": NEURAL_SEEDS,
            "families": {name: main_protocol["families"][name] for name in FAMILIES}, "hgb": HGB_CONFIG,
            "neural_runs": 27, "hgb_runs": 3,
            "policy": {"preprocessing": "Fit separately on inner_train only, shared by all four families in that fold",
                       "outer_evaluation": "After inner-selected checkpoint is saved; no model/seed/hyperparameter selection from outer results",
                       "hgb": "Fixed parameters; fits the same inner_train subset, no refit on inner validation",
                       "deployment_selection": False, "calibration_or_original_test_numeric_fields_parsed": False,
                       "summary": "First average neural seeds within each outer fold; mean and sample SD across three fold averages, not across nine independent trials"},
            "sources": ["https://scikit-learn.org/1.8/modules/generated/sklearn.model_selection.GroupKFold.html",
                        "https://scikit-learn.org/1.8/modules/generated/sklearn.model_selection.GroupShuffleSplit.html"],
            "limitations": ["Nested inner holdout selects epochs only; no nested hyperparameter search is claimed.",
                            "All folds come from the same historical source; no new prospective, temporal or external sample.",
                            "Outer training sets overlap; three-fold SD is descriptive and not a confidence interval.",
                            "Duplicate-proxy groups do not establish physical apartment identity.",
                            "This supplemental robustness analysis was designed after earlier main holdout results had been observed; it does not erase that research history."]}


def calculate_metrics(actual, prediction):
    actual, prediction = np.asarray(actual, float), np.asarray(prediction, float)
    if not len(actual) or actual.shape != prediction.shape or not np.isfinite(prediction).all():
        raise ValueError("Invalid outer prediction vector")
    error = actual - prediction
    denominator = np.sum((actual - actual.mean()) ** 2)
    return {"mae_kzt": float(np.abs(error).mean()), "rmse_kzt": float(np.sqrt(np.mean(error ** 2))),
            "r2": float(1 - np.sum(error ** 2) / denominator) if len(actual) > 1 and denominator > 0 else None}


def atomic_csv(path, rows):
    temporary = path.with_suffix(".csv.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
        stream.flush(); os.fsync(stream.fileno())
    os.replace(temporary, path)


def evaluate_outer(pool, fold, prediction, path):
    indices = fold["parts"]["outer_evaluation"]["pool_indices"]
    actual = pool["prices"][indices]
    rows = [{"pool_index": i, "source_index": pool["source_indices"][i], "id": pool["ids"][i],
             "group_id": pool["group_ids"][i], "outer_fold": fold["outer_fold"],
             "actual_kzt": float(actual[j]), "prediction_kzt": float(prediction[j])} for j, i in enumerate(indices)]
    measured = calculate_metrics(actual, prediction)
    atomic_csv(path, rows)
    return measured


def unknown_counts(records, pre):
    return {name: sum(row[name] not in pre.categories[name] for row in records) for name in CATEGORICAL}


def run_neural(pool, fold, inner, family, spec, seed, directory, protocol_hash, resume=False):
    fold_hash = digest_json({"cv_protocol_hash": protocol_hash, "outer_fold": fold["outer_fold"]})
    training = fit_one(inner, family, spec, seed, directory, fold_hash, resume=resume)
    evaluation_path = directory / "evaluation.json"
    if evaluation_path.exists():
        old = read(evaluation_path)
        if not resume or old["protocol_hash"] != protocol_hash or old["checkpoint_sha256"] != training["best_checkpoint_sha256"]:
            raise ValueError("Existing outer evaluation identity mismatch; use resume for unchanged results")
        if digest_file(directory / "outer_predictions.csv") != old["predictions_sha256"]:
            raise ValueError("Outer prediction CSV corrupted")
        return old
    checkpoint = torch.load(directory / "best.pt", map_location="cpu", weights_only=True)
    model = build_deep_model(checkpoint["model_config"], inner["input_dim"], inner["category_sizes"])
    model.load_state_dict(checkpoint["state_dict"])
    predictor = DeepPredictor(model, inner["preprocessor"], {}, model_config=checkpoint["model_config"])
    # Checkpoint is complete and validation-selected before outer records enter inference.
    indices = fold["parts"]["outer_evaluation"]["pool_indices"]
    records = [pool["records"][i] for i in indices]
    prediction = predictor.predict_many(records, allow_unknown=True)
    measured = evaluate_outer(pool, fold, prediction, directory / "outer_predictions.csv")
    result = {"family": family, "seed": seed, "outer_fold": fold["outer_fold"], "protocol_hash": protocol_hash,
              "fold_protocol_hash": fold_hash, "metrics": measured, "outer_rows": len(indices),
              "training": training, "checkpoint_sha256": training["best_checkpoint_sha256"],
              "preprocessor_sha256": digest_json(asdict(inner["preprocessor"])),
              "unseen_outer_category_counts": unknown_counts(records, inner["preprocessor"]),
              "predictions_sha256": digest_file(directory / "outer_predictions.csv"),
              "outer_results_used_for_selection": False}
    atomic_json(evaluation_path, result)
    return result


def run_hgb(pool, fold, inner, config, directory, protocol_hash, resume=False):
    directory.mkdir(parents=True, exist_ok=True)
    summary_path, model_path = directory / "evaluation.json", directory / "model.joblib"
    if summary_path.exists():
        old = read(summary_path)
        if not resume or old["protocol_hash"] != protocol_hash:
            raise ValueError("Existing HGB evaluation; use matching resume")
        if digest_file(model_path) != old["checkpoint_sha256"] or digest_file(directory / "outer_predictions.csv") != old["predictions_sha256"]:
            raise ValueError("HGB artifact corruption")
        return old
    pre, training = inner["preprocessor"], inner["subsets"]["train"]
    model = HistGradientBoostingRegressor(**config)
    started = time.perf_counter()
    model.fit(pre.transform_rows(training["records"]), pre.transform_target(training["prices"]))
    temporary = model_path.with_suffix(".joblib.tmp")
    joblib.dump({"model": model, "preprocessor": asdict(pre), "config": config,
                 "protocol_hash": protocol_hash, "outer_fold": fold["outer_fold"]}, temporary)
    os.replace(temporary, model_path)
    # A persisted fitted model exists before outer inference/metric computation.
    indices = fold["parts"]["outer_evaluation"]["pool_indices"]
    records = [pool["records"][i] for i in indices]
    prediction = np.expm1(model.predict(pre.transform_rows(records, allow_unknown=True)) * pre.log_y_scale + pre.log_y_mean)
    if not np.isfinite(prediction).all() or np.any(prediction <= 0):
        raise ValueError("HGB outer predictions invalid")
    result = {"family": "hgb", "seed": config["random_state"], "outer_fold": fold["outer_fold"], "protocol_hash": protocol_hash,
              "metrics": evaluate_outer(pool, fold, prediction, directory / "outer_predictions.csv"), "outer_rows": len(indices),
              "config": config, "iterations": int(model.n_iter_), "elapsed_seconds": time.perf_counter() - started,
              "checkpoint_sha256": digest_file(model_path), "preprocessor_sha256": digest_json(asdict(pre)),
              "unseen_outer_category_counts": unknown_counts(records, pre),
              "predictions_sha256": digest_file(directory / "outer_predictions.csv"), "outer_results_used_for_selection": False}
    atomic_json(summary_path, result)
    return result


def summarize(pool, protocol, runs, output, protocol_hash):
    summary, pooled = [], []
    for family in [*protocol["families"], "hgb"]:
        selected = [row for row in runs if row["family"] == family]
        fold_averages = []
        for fold in range(protocol["outer_folds"]):
            rows = [row for row in selected if row["outer_fold"] == fold]
            expected = 1 if family == "hgb" else len(protocol["neural_seeds"])
            if len(rows) != expected:
                raise ValueError("Incomplete CV family/fold")
            fold_averages.append({"outer_fold": fold, **{metric: float(np.mean([row["metrics"][metric] for row in rows]))
                                                       for metric in ("mae_kzt", "rmse_kzt", "r2")}})
        item = {"family": family, "label": LABELS[family], "folds": protocol["outer_folds"], "runs": len(selected), "fold_averages": fold_averages}
        for metric, short in (("mae_kzt", "mae"), ("rmse_kzt", "rmse"), ("r2", "r2")):
            values = np.asarray([row[metric] for row in fold_averages]); suffix = "_kzt" if short != "r2" else ""
            item[short + "_mean" + suffix], item[short + "_sd" + suffix] = float(values.mean()), float(values.std(ddof=1))
        summary.append(item)
        for seed in sorted({row["seed"] for row in selected}):
            records = []
            for row in selected:
                if row["seed"] == seed:
                    path = output / "runs" / f"fold_{row['outer_fold']}" / family / f"seed_{seed}" / "outer_predictions.csv"
                    with path.open(encoding="utf-8", newline="") as stream:
                        records.extend(csv.DictReader(stream))
            records.sort(key=lambda row: int(row["pool_index"]))
            if [int(row["pool_index"]) for row in records] != list(range(len(pool["ids"]))) or [row["id"] for row in records] != pool["ids"]:
                raise ValueError("OOF rows must cover the pool exactly once for each family/seed")
            directory = output / "oof"; directory.mkdir(exist_ok=True)
            path = directory / f"{family}_seed_{seed}.csv"; atomic_csv(path, records)
            pooled.append({"family": family, "seed": seed, "rows": len(records), "metrics": calculate_metrics(
                [float(row["actual_kzt"]) for row in records], [float(row["prediction_kzt"]) for row in records]),
                "predictions_sha256": digest_file(path)})
    return {"protocol_hash": protocol_hash, "pool_rows": len(pool["ids"]), "pool_groups": len(set(pool["group_ids"])),
            "outer_folds": protocol["outer_folds"], "neural_seeds": protocol["neural_seeds"], "summary": summary, "runs": runs,
            "pooled_oof": pooled, "aggregation": "Mean/sampleSD across3 outer-fold means; first average neural seeds within each fold; no confidence interval",
            "used_for_deployment_selection": False, "original_calibration_test_numeric_fields_parsed": False,
            "completed_at_utc": datetime.now(timezone.utc).isoformat(), "limitations": protocol["limitations"]}


def run_cv(pool, protocol, output, protocol_hash, *, resume=False):
    runs = []
    total = protocol["outer_folds"] * (len(protocol["families"]) * len(protocol["neural_seeds"]) + 1)
    for fold in protocol["folds"]:
        inner = make_inner_data(pool, fold)
        for family, spec in protocol["families"].items():
            for seed in protocol["neural_seeds"]:
                directory = output / "runs" / f"fold_{fold['outer_fold']}" / family / f"seed_{seed}"
                runs.append(run_neural(pool, fold, inner, family, spec, seed, directory, protocol_hash, resume))
                atomic_json(output / "status.json", {"state": "running", "completed_runs": len(runs), "total_runs": total, "protocol_hash": protocol_hash})
        directory = output / "runs" / f"fold_{fold['outer_fold']}" / "hgb" / f"seed_{protocol['hgb']['random_state']}"
        runs.append(run_hgb(pool, fold, inner, protocol["hgb"], directory, protocol_hash, resume))
        atomic_json(output / "status.json", {"state": "running", "completed_runs": len(runs), "total_runs": total, "protocol_hash": protocol_hash})
    result = summarize(pool, protocol, runs, output, protocol_hash)
    atomic_json(output / "results.json", result)
    atomic_json(output / "status.json", {"state": "complete", "completed_runs": len(runs), "total_runs": total,
                "protocol_hash": protocol_hash, "results_sha256": digest_file(output / "results.json")})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--plan", action="store_true"); action.add_argument("--train", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--cohort", type=Path, default=DEFAULT_COHORT)
    args = parser.parse_args()
    if args.plan and args.resume:
        parser.error("--resume applies only to --train")
    cohort = args.cohort.resolve(); output = cohort / "cross_validation"
    if args.train:
        status = read(cohort / "run_status.json")
        if status["state"] != "training_complete_awaiting_separate_finalizer":
            raise ValueError("Wait for the main neural training to finish before CV")
        if not (output / "protocol.json").is_file():
            raise ValueError("Freeze/review the CV plan before training")
    setup_runtime()
    with threadpool_limits(limits=2):
        data_path, split_path = ROOT / "data/data.csv", ROOT / "artifacts/split_indices.json"
        pool = load_pool(data_path, split_path)
        if len(pool["ids"]) != 2678:
            raise ValueError("Expected exactly2678 original train+validation rows")
        folds = make_folds(pool)
        candidate = make_protocol(pool, folds, read(cohort / "protocol.json"), data_path, split_path)
        protocol, fingerprint = freeze_protocol(output, candidate)
        print(json.dumps({"output": str(output), "protocol_hash": fingerprint, "pool_rows": len(pool["ids"]),
                          "fold_counts": [{"fold": f["outer_fold"], **{k: {"rows": v["rows"], "groups": v["groups"]} for k, v in f["parts"].items()}} for f in folds],
                          "training_started": args.train}, ensure_ascii=False), flush=True)
        if args.train:
            run_cv(pool, protocol, output, fingerprint, resume=args.resume)


if __name__ == "__main__":
    main()
