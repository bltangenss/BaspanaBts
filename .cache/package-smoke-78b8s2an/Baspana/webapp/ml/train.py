"""Train the standalone Astana apartment asking-price experiment.

From webapp: python -m ml.train
Uses only the local sanitized source CSV; never scrapes listings or changes data.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(variable, "2")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
import torch
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit
from threadpoolctl import threadpool_limits
from torch.utils.data import DataLoader, TensorDataset

from .dale import dale_feature
from .predictor import CATEGORICAL, FEATURES, HARD_BOUNDS, INTEGER_FEATURES, NUMERIC, Predictor, PriceMLP, conformal_radius, fit_preprocessor, predictor_fingerprint, save_model

ROOT = Path(__file__).resolve().parents[1]
ALIASES = {"floor": "current_floor", "year_built": "year_of_construction", "condition": "apartment_condition"}
LABELS = {
    "area_m2": ("Жалпы аудан", "Общая площадь", "m²"),
    "rooms": ("Бөлме саны", "Количество комнат", "rooms"),
    "current_floor": ("Пәтер қабаты", "Этаж квартиры", "floor"),
    "total_floors": ("Үйдегі қабат саны", "Этажей в доме", "floors"),
    "year_of_construction": ("Салынған жыл", "Год постройки", "year"),
    "district": ("Аудан", "Район", "category"),
    "building_type": ("Үй құрылысының түрі", "Тип дома", "category"),
    "apartment_condition": ("Пәтер жағдайы", "Состояние квартиры", "category"),
}


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def split_groups(groups: np.ndarray, seed: int = 42) -> dict[str, np.ndarray]:
    """Group-disjoint approximate row proportions 60/15/10/15, no target use."""
    groups = np.asarray(groups)
    if len(groups) < 50 or len(np.unique(groups)) < 20:
        raise ValueError("Too few independent groups for four-way splitting")
    indices = np.arange(len(groups))
    remaining, test = next(GroupShuffleSplit(n_splits=1, test_size=.15, random_state=seed).split(indices, groups=groups))
    keep, cal_local = next(GroupShuffleSplit(n_splits=1, test_size=.10 / .85, random_state=seed + 1).split(remaining, groups=groups[remaining]))
    calibration = remaining[cal_local]
    train_val = remaining[keep]
    train_local, val_local = next(GroupShuffleSplit(n_splits=1, test_size=.15 / .75, random_state=seed + 2).split(train_val, groups=groups[train_val]))
    return {"train": train_val[train_local], "validation": train_val[val_local], "calibration": calibration, "test": test}


def metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    return {"mae_kzt": float(mean_absolute_error(actual, predicted)), "rmse_kzt": float(np.sqrt(mean_squared_error(actual, predicted))),
            "r2": float(r2_score(actual, predicted))}


def build_metadata(frame: pd.DataFrame, train: np.ndarray, preprocessor, source: dict, model_id: str) -> dict:
    training = frame.iloc[train]
    schema, ranges = [], {}
    for name in FEATURES:
        kk, ru, unit = LABELS[name]
        item = {"name": name, "label_kk": kk, "label_ru": ru, "unit": unit}
        if name in NUMERIC:
            low, high = float(training[name].min()), float(training[name].max())
            ranges[name] = {"min": low, "max": high, "median": float(training[name].median()),
                            "q01": float(training[name].quantile(.01)), "q99": float(training[name].quantile(.99))}
            default = ranges[name]["median"]
            if name in INTEGER_FEATURES:
                default = int(round(default))
            item.update(type="number", integer=name in INTEGER_FEATURES, min=HARD_BOUNDS[name][0], max=HARD_BOUNDS[name][1],
                        step=1 if name in INTEGER_FEATURES else .1, default=default, train_min=low, train_max=high)
        else:
            item.update(type="category", options=preprocessor.categories[name], default=str(training[name].mode().iloc[0]))
        schema.append(item)
    return {"model_id": model_id, "city": "Astana", "city_kk": "Астана", "currency": "KZT", "target": "asking_price",
            "snapshot": "March 2026", "features": schema, "numeric_features": NUMERIC, "categorical_features": CATEGORICAL,
            "train_ranges": ranges, "training_ids": training["id"].astype(str).tolist(), "source": source,
            "prediction_scope": "Archived seller asking amounts for apartments in Astana; not verified transactions or current appraisals",
            "interval_note": "Nominal 80% split-conformal interval under row exchangeability; group sampling and residual dependence can violate this assumption; no individual guarantee; hidden outside training marginal ranges",
            "point_prediction_note": "Inverse of a squared-error log1p model; no lognormal mean-bias correction is applied",
            "unknown_category_policy": "User inputs outside training vocabulary rejected; held-out unseen levels encoded all-zero and counted",
            "area_unit": "m2", "maximum_supported_construction_year": 2026}


def fit_network(train_records, y_train, validation_records, y_validation, seed: int, max_epochs: int, patience: int):
    preprocessing = fit_preprocessor(train_records, y_train)
    model = PriceMLP(preprocessing.input_dim)
    x = torch.tensor(preprocessing.transform_rows(train_records), dtype=torch.float32)
    y = torch.tensor(preprocessing.transform_target(y_train), dtype=torch.float32)
    xv = torch.tensor(preprocessing.transform_rows(validation_records, allow_unknown=True), dtype=torch.float32)
    yv = torch.tensor(preprocessing.transform_target(y_validation), dtype=torch.float32)
    loader = DataLoader(TensorDataset(x, y), batch_size=128, shuffle=True,
                        generator=torch.Generator().manual_seed(seed), num_workers=0)
    optimizer = torch.optim.Adam(model.parameters(), lr=.001, weight_decay=1e-4)
    best, best_epoch, waiting, state = float("inf"), 0, 0, None
    history = []
    started = time.perf_counter()
    for epoch in range(1, max_epochs + 1):
        model.train()
        for xb, yb in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.mse_loss(model(xb), yb)
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            train_loss = float(torch.nn.functional.mse_loss(model(x), y))
            val_loss = float(torch.nn.functional.mse_loss(model(xv), yv))
        if not np.isfinite([train_loss, val_loss]).all():
            raise RuntimeError("Nonfinite training loss")
        history.append({"epoch": epoch, "train_mse_standardized_log": train_loss, "validation_mse_standardized_log": val_loss})
        if val_loss < best - 1e-6:
            best, best_epoch, waiting = val_loss, epoch, 0
            state = {name: parameter.detach().clone() for name, parameter in model.state_dict().items()}
        else:
            waiting += 1
        if epoch == 1 or epoch % 25 == 0:
            print(f"epoch={epoch} train_log_mse={train_loss:.6f} validation_log_mse={val_loss:.6f}", flush=True)
        if waiting >= patience:
            break
    if state is None:
        raise RuntimeError("No finite validation checkpoint")
    model.load_state_dict(state)
    training = {"best_epoch": best_epoch, "epochs_executed": len(history), "early_stopped": len(history) < max_epochs,
                "best_validation_mse_standardized_log": best, "parameter_count": sum(p.numel() for p in model.parameters()),
                "elapsed_seconds": time.perf_counter() - started, "selection_metric": "validation MSE of standardized log1p asking price"}
    return Predictor(model, preprocessing, {}), history, training


def create_plots(output: Path, history: list[dict], measured: dict, actual: np.ndarray, predictions: np.ndarray, dale: dict) -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "figure.dpi": 150, "axes.spines.top": False, "axes.spines.right": False})
    fig, axis = plt.subplots(figsize=(7, 4), layout="constrained")
    axis.plot([r["epoch"] for r in history], [r["train_mse_standardized_log"] for r in history], label="Оқыту")
    axis.plot([r["epoch"] for r in history], [r["validation_mse_standardized_log"] for r in history], label="Валидация")
    axis.set(xlabel="Эпоха", ylabel="Стандартталған log MSE", title="Астана бағалары моделін оқыту")
    axis.legend()
    fig.savefig(output / "learning_curve.png")
    plt.close(fig)
    fig, axis = plt.subplots(figsize=(6, 4), layout="constrained")
    values = [measured[name]["rmse_kzt"] / 1e6 for name in ("median", "ridge", "hgb", "mlp")]
    bars = axis.bar(["Медиана", "Ridge", "HGB", "MLP"], values, color=["#94A3B8", "#64748B", "#0D9488", "#2563EB"])
    axis.bar_label(bars, fmt="%.2f", padding=3)
    axis.set(ylabel="Тест RMSE, млн ₸", title="Бірдей тәуелсіз тест")
    axis.set_ylim(0, max(values) * 1.18)
    fig.savefig(output / "model_comparison.png")
    plt.close(fig)
    fig, axis = plt.subplots(figsize=(6, 4.5), layout="constrained")
    axis.scatter(actual / 1e6, predictions / 1e6, s=11, alpha=.45, color="#2563EB")
    maximum = max(actual.max(), predictions.max()) / 1e6
    axis.plot([0, maximum], [0, maximum], linestyle="--", color="#64748B")
    axis.set(xlabel="Хабарландыру бағасы, млн ₸", ylabel="MLP болжамы, млн ₸", title="Тесттегі пәтер бағалары")
    fig.savefig(output / "prediction_scatter.png")
    plt.close(fig)
    for name, item in dale.items():
        fig, axes = plt.subplots(2, 1, figsize=(7, 4.5), sharex=True, gridspec_kw={"height_ratios": [3, 1]}, layout="constrained")
        if item["status"] == "ok":
            axes[0].plot(item["edges"], np.asarray(item["effects"]) / 1e6, color="#2563EB", marker=".")
            axes[0].axhline(0, color="#94A3B8", linewidth=.8)
        else:
            axes[0].text(.5, .5, "Бос интервалдар: толық қисық жоқ", transform=axes[0].transAxes, ha="center")
        axes[0].set(ylabel="DALE әсері, млн ₸", title=LABELS[name][0])
        edges = np.asarray(item["edges"])
        axes[1].bar(edges[:-1], item["counts"], width=np.diff(edges), align="edge", color="#A5B4FC", edgecolor="white")
        axes[1].set(xlabel=LABELS[name][0], ylabel="n")
        fig.savefig(output / f"dale_{name}.png")
        plt.close(fig)


def run(data_path: Path, output: Path, seed: int = 42, max_epochs: int = 300, patience: int = 25) -> dict:
    started = time.perf_counter()
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    np.random.seed(seed)
    torch.manual_seed(seed)
    source = json.loads(data_path.with_name("metadata.json").read_text(encoding="utf-8"))
    data_hash = file_hash(data_path)
    if source.get("sanitized_sha256") != data_hash or source.get("filters_frozen_before_split") is not True:
        raise ValueError("Input hash or frozen filtering evidence does not match")
    frame = pd.read_csv(data_path).rename(columns=ALIASES)
    if frame[FEATURES + ["price_kzt", "group_id", "id"]].isna().any().any() or frame["id"].duplicated().any():
        raise ValueError("Unexpected missing values or duplicate row IDs in sanitized data")
    records = frame[FEATURES].to_dict(orient="records")
    target = frame["price_kzt"].to_numpy(dtype=float)
    groups = frame["group_id"].to_numpy()
    splits = split_groups(groups, seed)
    train, validation, calibration, test = (splits[name] for name in ("train", "validation", "calibration", "test"))
    subsets = {name: [records[i] for i in indices] for name, indices in splits.items()}
    predictor, history, training = fit_network(subsets["train"], target[train], subsets["validation"], target[validation], seed, max_epochs, patience)
    parameters = {"mlp": {"architecture": [predictor.preprocessor.input_dim, 128, 64, 32, 1], "activation": "ReLU", "optimizer": "Adam",
                           "learning_rate": .001, "weight_decay": .0001, "adam_betas": [.9, .999], "adam_eps": 1e-8, "batch_size": 128,
                           "max_epochs": max_epochs, "patience": patience, "min_delta": 1e-6, "target_transform": "train-standardized log1p(KZT)",
                           "input_transform": "train-standardized numeric + train-vocabulary one-hot categorical", "prediction_clipping": False},
                  "median": {"constant": "training median asking price"},
                  "ridge": {"alpha": 1., "target_transform": "same train-standardized log1p target", "fit_intercept": True},
                  "hgb": {"max_iter": 200, "max_leaf_nodes": 31, "learning_rate": .1, "early_stopping": False,
                          "min_samples_leaf": 20, "random_state": seed, "target_transform": "same train-standardized log1p target"}}
    recipe_id = "astana-recipe-" + hashlib.sha256((data_hash + json.dumps(parameters, sort_keys=True) + str(seed)).encode()).hexdigest()[:12]
    model_id = recipe_id
    metadata = build_metadata(frame, train, predictor.preprocessor, source, model_id)
    predictor.metadata = metadata
    x_train = predictor.transform_rows(subsets["train"])
    x_test = predictor.transform_rows(subsets["test"], allow_unknown=True)
    scaled_y = predictor.preprocessor.transform_target(target[train])
    ridge = Ridge(alpha=1.).fit(x_train, scaled_y)
    hgb = HistGradientBoostingRegressor(max_iter=200, max_leaf_nodes=31, learning_rate=.1, min_samples_leaf=20,
                                       early_stopping=False, random_state=seed).fit(x_train, scaled_y)
    def inverse(y):
        return np.expm1(y * predictor.preprocessor.log_y_scale + predictor.preprocessor.log_y_mean)
    predictions = {"median": np.full(len(test), np.median(target[train])), "ridge": inverse(ridge.predict(x_test)),
                   "hgb": inverse(hgb.predict(x_test)), "mlp": predictor.predict_many(subsets["test"], allow_unknown=True)}
    calibration_prediction = predictor.predict_many(subsets["calibration"], allow_unknown=True)
    radius, quantile_rank = conformal_radius(target[calibration], calibration_prediction, .8)
    predictor.radius_kzt = radius
    fingerprint = predictor_fingerprint(predictor)
    model_id = "astana-mlp-" + fingerprint[:16]
    metadata.update(model_id=model_id, recipe_id=recipe_id, inference_fingerprint=fingerprint,
                    architecture=parameters["mlp"]["architecture"], parameters=parameters)
    lower, upper = np.maximum(0., predictions["mlp"] - radius), predictions["mlp"] + radius
    intervals = {"method": "split conformal absolute residual in KZT", "nominal_coverage": .8, "calibration_n": len(calibration),
                 "quantile_rank_one_based": quantile_rank, "quantile_formula": "ceil((n_cal+1)*0.8)-th ordered absolute calibration residual",
                 "radius_kzt": radius, "test_n": len(test), "test_coverage": float(np.mean((target[test] >= lower) & (target[test] <= upper))),
                 "test_mean_width_kzt": float(np.mean(upper - lower)), "lower_bound_clipped_at_zero": True,
                 "calibration_not_used_for_training_or_selection": True,
                 "validity": "Requires row exchangeability in the retained listing population; group sampling and within-group residual dependence can violate this assumption; nominal/empirical coverage only, no individual or present-market guarantee"}
    measured = {name: metrics(target[test], values) for name, values in predictions.items()}
    gradient = predictor.gradient_rows(subsets["train"])
    dale, sensitivity = {}, {}
    for j, name in enumerate(NUMERIC):
        values = frame.iloc[train][name].to_numpy(dtype=float)
        edges = np.unique(np.quantile(values, np.linspace(0, 1, 21)))
        result = dale_feature(values, gradient[:, j], edges=edges)
        result.update(feature=name, label_kk=LABELS[name][0], label_ru=LABELS[name][1], unit=LABELS[name][2],
                      binning="20 training quantiles with duplicate edges removed", effective_bins=len(result["counts"]),
                      derivative_unit=f"KZT per {LABELS[name][2]}")
        dale[name] = result
        equal = dale_feature(values, gradient[:, j], bins=20)
        sensitivity[name] = {"binning": "20 equal-width bins over full training range", "status": equal["status"],
                             "edges": equal["edges"], "counts": equal["counts"], "effects": equal["effects"]}
    split_metadata = {name: {"n": len(indices), "groups": len(np.unique(groups[indices])),
                             "index_sha256": hashlib.sha256(np.asarray(indices, dtype="<i8").tobytes()).hexdigest()}
                      for name, indices in splits.items()}
    unknowns = {name: {column: int(sum(record[column] not in predictor.preprocessor.categories[column] for record in subsets[name]))
                       for column in CATEGORICAL} for name in ("validation", "calibration", "test")}
    results = {"model_id": model_id, "executed_at_utc": datetime.now(timezone.utc).isoformat(), "seed": seed,
               "data_sha256": data_hash, "source": source, "row_count": len(frame), "group_count": len(np.unique(groups)),
               "features": FEATURES, "target": "archived exact seller asking price in KZT", "parameters": parameters,
               "split": {"method": "GroupShuffleSplit by provided duplicate-proxy group_id; target never used", "target_group_fractions": [.60, .15, .10, .15],
                         "seeds": [seed, seed + 1, seed + 2], "temporal": False, "geographic_holdout": False, **split_metadata},
               "training": training, "metrics": measured, "interval": intervals, "unseen_category_counts": unknowns,
               "dale": {"reference": "training rows only", "method": "first-order original-KZT input gradients",
                        "binning": "training quantiles, duplicate edges removed", "equal_width_sensitivity": "saved separately",
                        "feature_status": {name: value["status"] for name, value in dale.items()}, "causal": False},
               "runtime": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__, "sklearn": sklearn.__version__,
                           "torch": str(torch.__version__), "matplotlib": matplotlib.__version__, "platform": platform.platform(), "device": "CPU", "threads": 2,
                           "deterministic_algorithms": True},
               "limitations": ["March 2026 archived Astana listing asks, not verified sale prices and not a live market feed.",
                               "Filtering defines a supported population and excludes lower-bound asking prices, missing required numeric fields and declared out-of-scope extremes.",
                               "Groups are conservative observable duplicate proxies, not verified real-property identities.",
                               "A single group-random split and single seed do not validate future periods or other cities.",
                               "Conformal coverage is marginal under exchangeability, not a guarantee for an individual apartment.",
                               "Group-based splitting and remaining within-group dependence may invalidate row exchangeability; the measured test coverage must be inspected.",
                               "Inverse log-target point prediction uses no smearing correction and is not claimed to be an unbiased mean in KZT.",
                               "DALE describes this fitted model, does not establish causation, and does not improve predictive accuracy.",
                               "Numeric ordinal-feature gradients reflect the network interpolation; they are not causal year/floor/room effects.",
                               "Unknown condition/building fields remain an explicit Не указано category.",
                               "Marginal training ranges do not ensure joint feature combinations are well supported."]}
    metadata.update(metrics=measured, interval=intervals, split=results["split"], training=training,
                    validation_rmse_kzt=metrics(target[validation], predictor.predict_many(subsets["validation"], allow_unknown=True))["rmse_kzt"])
    predictor.metadata = metadata
    save_model(output / "model.pt", predictor)
    write_json(output / "metadata.json", metadata)
    write_json(output / "metrics.json", {"model_id": model_id, "metrics": measured,
                                        "models": [{"id": name, "name": name.upper() if name != "median" else "Train median", **values} for name, values in measured.items()],
                                        "interval": intervals, "split": results["split"], "training": training})
    write_json(output / "dale.json", {"model_id": model_id, "metadata": results["dale"], "features": dale, "equal_width_sensitivity": sensitivity})
    write_json(output / "split_indices.json", {name: {"indices": values.tolist(), "ids": frame.iloc[values]["id"].tolist(), "group_ids": groups[values].tolist()}
                                              for name, values in splits.items()})
    write_json(output / "example_input.json", {"source": "first held-out test row; not chosen by error", "id": str(frame.iloc[test[0]]["id"]),
                                               "features": subsets["test"][0], "observed_price_kzt": float(target[test[0]]),
                                               "prediction": predictor.predict_one(subsets["test"][0])})
    with (output / "predictions.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["id", "group_id", "actual_kzt", "median_kzt", "ridge_kzt", "hgb_kzt", "mlp_kzt", "interval80_low_kzt", "interval80_high_kzt"])
        writer.writerows([str(frame.iloc[index]["id"]), str(groups[index]), float(target[index]),
                          *(float(predictions[name][j]) for name in ("median", "ridge", "hgb", "mlp")), float(lower[j]), float(upper[j])]
                         for j, index in enumerate(test))
    with (output / "calibration_predictions.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["id", "actual_kzt", "prediction_kzt", "absolute_residual_kzt"])
        writer.writerows([str(frame.iloc[index]["id"]), float(target[index]), float(calibration_prediction[j]), float(abs(target[index] - calibration_prediction[j]))]
                         for j, index in enumerate(calibration))
    with (output / "training_history.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    create_plots(output, history, measured, target[test], predictions["mlp"], dale)
    results["runtime"]["elapsed_seconds"] = time.perf_counter() - started
    results["source_sha256"] = {name: file_hash(Path(__file__).parent / name) for name in ("predictor.py", "dale.py", "train.py")}
    results["artifact_sha256"] = {name: file_hash(output / name) for name in ("model.pt", "metadata.json", "predictions.csv", "calibration_predictions.csv", "split_indices.json", "dale.json")}
    write_json(output / "results.json", results)
    print(json.dumps({"model_id": model_id, "split": split_metadata, "metrics": measured, "interval": intervals,
                      "training": training, "dale_status": results["dale"]["feature_status"], "seconds": results["runtime"]["elapsed_seconds"]}, ensure_ascii=False, indent=2), flush=True)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "data.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-epochs", type=int, default=300)
    parser.add_argument("--patience", type=int, default=25)
    args = parser.parse_args()
    if args.max_epochs < 1 or args.patience < 1:
        parser.error("max-epochs and patience must be positive")
    with threadpool_limits(limits=2):
        run(args.data, args.output, args.seed, args.max_epochs, args.patience)
