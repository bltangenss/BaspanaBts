"""Run the fixed California Housing coursework experiment on CPU.

Run from any directory: python path/to/prototype/train.py
The first run downloads the public benchmark to prototype/.cache/california.
Use --data-home PATH to select an existing or alternative dataset cache.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(variable, "2")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import sklearn
import torch
from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from threadpoolctl import threadpool_limits
from torch.utils.data import DataLoader, TensorDataset

from model import ARCHITECTURE, FEATURES, HousingMLP, Predictor, dale_feature, fit_scalers, save_model, split_indices

ROOT = Path(__file__).resolve().parent
DEFAULT_DATA_HOME = ROOT / ".cache" / "california"

FEATURE_DESCRIPTIONS = {
    "MedInc": {"kk": "Топтағы үй шаруашылықтарының медианалық табысы", "ru": "Медианный доход домохозяйств в группе", "unit": "10,000 USD/year (dataset units)"},
    "HouseAge": {"kk": "Тұрғын үйлердің медианалық жасы", "ru": "Медианный возраст домов", "unit": "years"},
    "AveRooms": {"kk": "Бір үй шаруашылығына шаққандағы орташа бөлме саны", "ru": "Среднее число комнат на домохозяйство", "unit": "rooms/household"},
    "AveBedrms": {"kk": "Бір үй шаруашылығына шаққандағы орташа жатын бөлме саны", "ru": "Среднее число спален на домохозяйство", "unit": "bedrooms/household"},
    "Population": {"kk": "Санақ тобының халқы", "ru": "Население группы переписи", "unit": "persons"},
    "AveOccup": {"kk": "Бір үй шаруашылығына шаққандағы орташа тұрғын саны", "ru": "Среднее число жителей на домохозяйство", "unit": "persons/household"},
    "Latitude": {"kk": "Географиялық ендік", "ru": "Географическая широта", "unit": "degrees"},
    "Longitude": {"kk": "Географиялық бойлық", "ru": "Географическая долгота", "unit": "degrees"},
}


def digest_array(array: np.ndarray, kind: str = "<f8") -> str:
    return hashlib.sha256(np.ascontiguousarray(array, dtype=kind).tobytes()).hexdigest()


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    return {"mae_usd": float(mean_absolute_error(actual, predicted)),
            "rmse_usd": float(np.sqrt(mean_squared_error(actual, predicted))),
            "r2": float(r2_score(actual, predicted))}


def fit_network(x_train: np.ndarray, y_train: np.ndarray, x_validation: np.ndarray,
                y_validation: np.ndarray, *, seed: int, max_epochs: int, patience: int):
    scalers = fit_scalers(x_train, y_train)
    network = HousingMLP()
    x = torch.tensor(scalers.transform_x(x_train), dtype=torch.float32)
    y = torch.tensor(scalers.transform_y(y_train), dtype=torch.float32)
    xv = torch.tensor(scalers.transform_x(x_validation), dtype=torch.float32)
    yv = torch.tensor(scalers.transform_y(y_validation), dtype=torch.float32)
    loader = DataLoader(TensorDataset(x, y), batch_size=256, shuffle=True,
                        generator=torch.Generator().manual_seed(seed), num_workers=0)
    optimizer = torch.optim.Adam(network.parameters(), lr=0.001)
    best_loss = float("inf")
    best_state = None
    best_epoch = 0
    waiting = 0
    history = []
    start = time.perf_counter()
    for epoch in range(1, max_epochs + 1):
        network.train()
        batch_losses = 0.0
        for xb, yb in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.mse_loss(network(xb), yb)
            loss.backward()
            optimizer.step()
            batch_losses += float(loss.detach()) * len(xb)
        network.eval()
        with torch.no_grad():
            validation_loss = float(torch.nn.functional.mse_loss(network(xv), yv))
            training_loss = float(torch.nn.functional.mse_loss(network(x), y))
        if not np.isfinite([validation_loss, training_loss]).all():
            raise RuntimeError("Training produced nonfinite loss")
        history.append({"epoch": epoch, "train_mse_standardized": training_loss,
                        "validation_mse_standardized": validation_loss,
                        "train_rmse_usd": float(np.sqrt(training_loss) * scalers.y_scale),
                        "validation_rmse_usd": float(np.sqrt(validation_loss) * scalers.y_scale)})
        if validation_loss < best_loss - 1e-6:
            best_loss = validation_loss
            best_epoch = epoch
            best_state = {key: value.detach().clone() for key, value in network.state_dict().items()}
            waiting = 0
        else:
            waiting += 1
        if epoch == 1 or epoch % 25 == 0:
            print(f"epoch={epoch} train_rmse_usd={history[-1]['train_rmse_usd']:.2f} validation_rmse_usd={history[-1]['validation_rmse_usd']:.2f}", flush=True)
        if waiting >= patience:
            break
    if best_state is None:
        raise RuntimeError("No finite validation checkpoint was produced")
    network.load_state_dict(best_state)
    predictor = Predictor(network, scalers)
    return predictor, history, {"best_epoch": best_epoch, "epochs_executed": len(history),
                               "early_stopped": len(history) < max_epochs, "best_validation_mse_standardized": best_loss,
                               "elapsed_seconds": time.perf_counter() - start,
                               "checkpoint_selection": "minimum validation MSE with min_delta=1e-6; test never used",
                               "validation_metrics": metrics(y_validation, predictor.predict(x_validation)),
                               "parameter_count": sum(p.numel() for p in network.parameters())}


def create_plots(output: Path, history: list[dict], results: dict, y_test: np.ndarray,
                 prediction: np.ndarray, explanations: dict) -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "figure.dpi": 150, "savefig.facecolor": "white"})
    fig, axis = plt.subplots(figsize=(7.4, 4.2), layout="constrained")
    axis.plot([r["epoch"] for r in history], [r["train_rmse_usd"] / 1000 for r in history], label="Оқыту")
    axis.plot([r["epoch"] for r in history], [r["validation_rmse_usd"] / 1000 for r in history], label="Валидация")
    axis.axvline(results["training"]["best_epoch"], color="#555555", linestyle="--", label="Таңдалған модель")
    axis.set(xlabel="Эпоха", ylabel="RMSE (мың USD)", title="MLP оқыту қисықтары")
    axis.legend()
    fig.savefig(output / "learning_curve.png")
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(6.4, 4.1), layout="constrained")
    names = ["Орташа", "Ridge", "HGB", "MLP"]
    values = [results["metrics"][name]["rmse_usd"] / 1000 for name in ("mean", "ridge", "hgb", "mlp")]
    bars = axis.bar(names, values, color=["#A7AFBC", "#7C94B0", "#2D786C", "#305BB7"], width=0.65)
    axis.bar_label(bars, fmt="%.1f", padding=4)
    axis.set(ylabel="Тест RMSE (мың USD)", title="Бірдей тәуелсіз тест жиыны")
    axis.set_ylim(0, max(values) * 1.15)
    fig.savefig(output / "model_comparison.png")
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(5.6, 4.8), layout="constrained")
    axis.scatter(y_test / 1000, prediction / 1000, alpha=0.2, s=7, color="#305BB7", rasterized=True)
    bounds = [min(float(y_test.min()), float(prediction.min())) / 1000, max(float(y_test.max()), float(prediction.max())) / 1000]
    axis.plot(bounds, bounds, color="#333333", linestyle="--")
    axis.set(xlabel="Тіркелген құн (мың USD)", ylabel="MLP болжамы (мың USD)", title="Тест болжамдары және нысаналы мәннің шектелуі")
    fig.savefig(output / "prediction_scatter.png")
    plt.close(fig)

    selected = [name for name in ("MedInc", "HouseAge", "Latitude", "Longitude") if explanations[name]["status"] == "ok"]
    fig, axes = plt.subplots(2, 2, figsize=(9.4, 6.5), layout="constrained")
    for axis, name in zip(axes.flat, selected):
        explanation = explanations[name]
        axis.plot(explanation["edges"], np.array(explanation["centered_effect_edges_usd"]) / 1000, color="#305BB7", marker=".")
        axis.axhline(0, color="#999999", linewidth=0.7)
        axis.set(xlabel=name, ylabel="DALE әсері (мың USD)", title=f"{name}: оқыту жиыны")
    for axis in list(axes.flat)[len(selected):]:
        axis.set_visible(False)
    fig.savefig(output / "dale_effects.png")
    plt.close(fig)


def run(output: Path, max_epochs: int = 300, patience: int = 25, seed: int = 42,
        data_home: Path | None = None) -> dict:
    started = time.perf_counter()
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    np.random.seed(seed)
    torch.manual_seed(seed)
    data = fetch_california_housing(data_home=DEFAULT_DATA_HOME if data_home is None else Path(data_home))
    x = np.asarray(data.data, dtype=np.float64)
    y = np.asarray(data.target, dtype=np.float64) * 100000.0
    if list(data.feature_names) != FEATURES or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise RuntimeError("Unexpected benchmark schema or nonfinite data")
    splits = split_indices(len(x), seed)
    train, validation, test = (splits[name] for name in ("train", "validation", "test"))
    predictor, history, training = fit_network(x[train], y[train], x[validation], y[validation],
                                             seed=seed, max_epochs=max_epochs, patience=patience)
    # The comparator hyperparameters are fixed before any test predictions.
    ridge = Ridge(alpha=1.0).fit(predictor.scalers.transform_x(x[train]), y[train])
    hgb = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.1, max_leaf_nodes=31,
                                       l2_regularization=0.0, early_stopping=False, random_state=seed).fit(x[train], y[train])
    predictions = {"mean": np.full(len(test), y[train].mean()),
                   "ridge": ridge.predict(predictor.scalers.transform_x(x[test])),
                   "hgb": hgb.predict(x[test]), "mlp": predictor.predict(x[test])}
    gradients = predictor.gradients(x[train])
    explanations = {name: dale_feature(x[train, j], gradients[:, j], bins=20) for j, name in enumerate(FEATURES)}
    full_data_hash = digest_array(np.column_stack((x, y)))
    feature_ranges = {name: {"min": float(x[train, j].min()), "max": float(x[train, j].max()),
                              "q01": float(np.quantile(x[train, j], .01)), "q99": float(np.quantile(x[train, j], .99)),
                              "median": float(np.median(x[train, j])), **FEATURE_DESCRIPTIONS[name]} for j, name in enumerate(FEATURES)}
    dataset = {"name": "California Housing", "origin": "public_observational_benchmark",
               "geography": "California, United States", "source_year": 1990,
               "unit_of_observation": "census block group; not an individual property transaction",
               "rows": len(x), "features": FEATURES, "feature_ranges_train": feature_ranges,
               "target": "median house value of census block group", "target_unit": "USD",
               "target_conversion": "sklearn target multiplied by 100000",
               "target_max_usd": float(y.max()), "target_at_max_count": int(np.sum(y == y.max())),
               "target_at_max_share": float(np.mean(y == y.max())),
               "missing_values": int(np.sum(~np.isfinite(x))),
               "duplicate_feature_rows": int(len(x) - len(np.unique(x, axis=0))),
               "sha256": full_data_hash,
               "hash_definition": "SHA256 of C-order little-endian float64 [8 feature columns, target_USD] in original sklearn row order",
               "source_url": "https://www.dcc.fc.up.pt/~ltorgo/Regression/cal_housing.html",
               "download_url": "https://ndownloader.figshare.com/files/5976036",
               "loader_documentation": "https://scikit-learn.org/stable/datasets/real_world.html#california-housing-dataset"}
    results = {
        "experiment": "fixed California Housing MLP + first-order DALE coursework experiment",
        "executed_at_utc": datetime.now(timezone.utc).isoformat(), "seed": seed, "dataset": dataset,
        "split": {"method": "IID random 60/20/20; sklearn train_test_split(test_size=.2, seed), then test_size=.25 on remaining rows with same seed",
                  "temporal_validation": False, "spatial_holdout": False,
                  **{name: {"n": len(indices), "index_sha256": digest_array(indices, "<i8")} for name, indices in splits.items()}},
        "model_parameters": {"mlp": {"architecture": ARCHITECTURE, "hidden_activation": "ReLU", "output_activation": "linear",
                                        "optimizer": "Adam", "learning_rate": .001, "weight_decay": 0.0, "adam_betas": [.9, .999], "adam_eps": 1e-8, "batch_size": 256,
                                        "max_epochs": max_epochs, "patience": patience, "min_delta": 1e-6, "loss": "MSE on standardized target",
                                        "train_dtype": "float32", "inference_dtype": "float64", "standardization_fit": "training subset only", "prediction_clipping": False},
                             "mean": {"constant": "training target mean"}, "ridge": {"alpha": 1.0, "fit_intercept": True, "solver": "auto", "standardization_fit": "training subset only"},
                             "hgb": {"max_iter": 200, "learning_rate": .1, "max_leaf_nodes": 31, "l2_regularization": 0.0,
                                     "max_depth": None, "max_bins": 255, "min_samples_leaf": 20, "early_stopping": False, "random_state": seed}},
        "training": training,
        "metrics": {name: metrics(y[test], prediction) for name, prediction in predictions.items()},
        "dale": {"reference": "training subset only", "bins": 20, "binning": "equal width on training min/max",
                 "integration": "piecewise linear integral of within-bin average derivatives",
                 "centering": "mean integrated effect at actual training observations",
                 "derivative_units": "USD per original feature unit", "empty_bin_policy": "full centered effect unavailable; no interpolation across empty bins",
                 "feature_status": {name: item["status"] for name, item in explanations.items()},
                 "source": "https://proceedings.mlr.press/v189/gkolemis23a.html",
                 "prediction_interval": None},
        "runtime": {"python": platform.python_version(), "numpy": np.__version__, "sklearn": sklearn.__version__, "torch": torch.__version__,
                    "matplotlib": matplotlib.__version__, "platform": platform.platform(), "device": "CPU", "torch_threads": 2,
                    "deterministic_algorithms": True},
        "limitations": ["1990 California census block group values are not current Kazakhstan individual-property prices.",
                        "The target is capped at 500001 USD; target censoring limits interpretation at the upper end.",
                        "A single IID random split does not establish performance on future dates or unseen geographic regions.",
                        "A single training seed does not quantify initialization variability.",
                        "DALE explains the fitted model globally; it does not prove causation or improve forecast accuracy by itself.",
                        "No prediction interval or individual confidence level is estimated.",
                        "Empty bins prevent a complete DALE curve for some sparse features; extreme ratios are retained, not silently removed.",
                        "In-range marginal features can still form unsupported joint combinations."]}
    save_model(output / "model.pt", predictor)
    write_json(output / "scalers.json", asdict(predictor.scalers))
    write_json(output / "split_indices.json", {key: value.tolist() for key, value in splits.items()})
    write_json(output / "dale.json", {"metadata": results["dale"], "features": explanations})
    write_json(ROOT / "data_metadata.json", dataset)
    write_json(output / "example_input.json", {"source": "first row in fixed held-out test index order; not selected by error",
                                               "source_index": int(test[0]), "features": {name: float(x[test[0], j]) for j, name in enumerate(FEATURES)},
                                               "observed_target_usd": float(y[test[0]]), "predicted_mlp_usd": float(predictions["mlp"][0]),
                                               "unit_of_observation": dataset["unit_of_observation"]})
    with (output / "predictions.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["source_index", "actual_usd", "mean_usd", "ridge_usd", "hgb_usd", "mlp_usd"])
        writer.writerows([int(index), float(y[index]), *(float(predictions[name][i]) for name in ("mean", "ridge", "hgb", "mlp"))] for i, index in enumerate(test))
    with (output / "training_history.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    create_plots(output, history, results, y[test], predictions["mlp"], explanations)
    results["runtime"]["elapsed_seconds"] = time.perf_counter() - started
    results["source_sha256"] = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in ("model.py", "train.py")}
    results["artifact_sha256"] = {name: hashlib.sha256((output / name).read_bytes()).hexdigest() for name in ("model.pt", "predictions.csv", "dale.json", "split_indices.json")}
    write_json(output / "results.json", results)
    print(json.dumps({"metrics": results["metrics"], "training": training, "dale": results["dale"]["feature_status"],
                      "elapsed_seconds": results["runtime"]["elapsed_seconds"]}, ensure_ascii=False, indent=2), flush=True)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts")
    parser.add_argument("--data-home", type=Path, default=DEFAULT_DATA_HOME,
                        help="Benchmark cache directory (default: prototype/.cache/california)")
    parser.add_argument("--max-epochs", type=int, default=300)
    parser.add_argument("--patience", type=int, default=25)
    parser.add_argument("--seed", type=int, default=42)
    options = parser.parse_args()
    if options.max_epochs < 1 or options.patience < 1:
        parser.error("max-epochs and patience must be positive")
    with threadpool_limits(limits=2):
        run(options.output, options.max_epochs, options.patience, options.seed, data_home=options.data_home)
