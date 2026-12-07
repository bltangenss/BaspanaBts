"""Small reproducible neural regressor and first-order DALE explanation.

DALE is a global model explanation, not a second forecasting model.
All public prediction/gradient values use original feature units and US dollars.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch import nn

FEATURES = ["MedInc", "HouseAge", "AveRooms", "AveBedrms", "Population", "AveOccup", "Latitude", "Longitude"]
ARCHITECTURE = [8, 64, 32, 16, 1]


def validate_features(values: Any) -> np.ndarray:
    try:
        array = np.asarray(values, dtype=np.float64)
    except (ValueError, TypeError) as exc:
        raise ValueError("Features must be numeric") from exc
    if array.ndim == 1:
        array = array.reshape(1, -1)
    if array.ndim != 2 or array.shape[1] != len(FEATURES) or len(array) == 0:
        raise ValueError("Expected a nonempty array with exactly eight feature columns")
    if not np.isfinite(array).all():
        raise ValueError("Features must be finite; missing values are not imputed")
    return array


def split_indices(n: int, seed: int = 42) -> dict[str, np.ndarray]:
    if n < 10:
        raise ValueError("At least ten observations are required")
    train_val, test = train_test_split(np.arange(n), test_size=0.2, random_state=seed)
    train, validation = train_test_split(train_val, test_size=0.25, random_state=seed)
    return {"train": train, "validation": validation, "test": test}


@dataclass
class Scalers:
    x_mean: list[float]
    x_scale: list[float]
    y_mean: float
    y_scale: float

    def transform_x(self, x: Any) -> np.ndarray:
        return (validate_features(x) - self.x_mean) / self.x_scale

    def transform_y(self, y: Any) -> np.ndarray:
        return (np.asarray(y, dtype=np.float64) - self.y_mean) / self.y_scale


def fit_scalers(x_train: Any, y_train: Any) -> Scalers:
    x = validate_features(x_train)
    y = np.asarray(y_train, dtype=np.float64)
    if y.ndim != 1 or len(y) != len(x) or not np.isfinite(y).all():
        raise ValueError("Target must be a finite vector matching training rows")
    scale = x.std(axis=0, ddof=0)
    scale[scale == 0] = 1.0
    return Scalers(x.mean(axis=0).tolist(), scale.tolist(), float(y.mean()), float(y.std(ddof=0)) or 1.0)


class HousingMLP(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        for i, (left, right) in enumerate(zip(ARCHITECTURE[:-1], ARCHITECTURE[1:])):
            layers.append(nn.Linear(left, right))
            if i < len(ARCHITECTURE) - 2:
                layers.append(nn.ReLU())
        self.layers = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x).squeeze(-1)


class Predictor:
    def __init__(self, model: HousingMLP, scalers: Scalers) -> None:
        # Double precision makes derivative verification numerically reliable.
        self.model = model.cpu().double().eval()
        self.scalers = scalers

    def _forward_raw(self, x: torch.Tensor) -> torch.Tensor:
        mean = torch.tensor(self.scalers.x_mean, dtype=x.dtype)
        scale = torch.tensor(self.scalers.x_scale, dtype=x.dtype)
        return self.model((x - mean) / scale) * self.scalers.y_scale + self.scalers.y_mean

    def predict(self, x: Any) -> np.ndarray:
        features = validate_features(x)
        with torch.no_grad():
            return self._forward_raw(torch.tensor(features, dtype=torch.float64)).numpy()

    def gradients(self, x: Any, batch_size: int = 1024) -> np.ndarray:
        features = validate_features(x)
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        batches = []
        for start in range(0, len(features), batch_size):
            raw = torch.tensor(features[start:start + batch_size], dtype=torch.float64, requires_grad=True)
            gradient = torch.autograd.grad(self._forward_raw(raw).sum(), raw)[0]
            batches.append(gradient.detach().numpy())
        return np.concatenate(batches, axis=0)


def save_model(path: str | Path, predictor: Predictor) -> None:
    torch.save({
        "format_version": 1,
        "features": FEATURES,
        "architecture": ARCHITECTURE,
        "scalers": asdict(predictor.scalers),
        "state_dict": predictor.model.state_dict(),
    }, path)


def load_model(path: str | Path) -> Predictor:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("format_version") != 1 or checkpoint.get("features") != FEATURES or checkpoint.get("architecture") != ARCHITECTURE:
        raise ValueError("Unsupported checkpoint schema")
    scalers = Scalers(**checkpoint["scalers"])
    if len(scalers.x_mean) != 8 or len(scalers.x_scale) != 8:
        raise ValueError("Invalid scaler dimensions")
    if not np.isfinite([*scalers.x_mean, *scalers.x_scale, scalers.y_mean, scalers.y_scale]).all():
        raise ValueError("Scaler values must be finite")
    if min(scalers.x_scale) <= 0 or scalers.y_scale <= 0:
        raise ValueError("Scaler scales must be positive")
    network = HousingMLP().double()
    network.load_state_dict(checkpoint["state_dict"], strict=True)
    if not all(torch.isfinite(parameter).all() for parameter in network.parameters()):
        raise ValueError("Checkpoint contains nonfinite weights")
    return Predictor(network, scalers)


def dale_feature(values: Any, gradients: Any, bins: int = 20, edges: Any | None = None) -> dict[str, Any]:
    """Integrate within-bin mean derivatives and center at observed samples.

    This implementation linearly integrates the constant derivative inside each
    bin. It therefore reproduces affine effects exactly, including at observed
    values inside bins. Empty bins are NOT silently filled or bridged: the full
    centered effect is unavailable, while observed local derivatives remain.
    The local derivative standard deviation describes heterogeneity, not a
    predictive confidence interval or the standard error of a DALE curve.
    """
    x = np.asarray(values, dtype=np.float64)
    gradient = np.asarray(gradients, dtype=np.float64)
    if x.ndim != 1 or gradient.shape != x.shape or len(x) == 0:
        raise ValueError("Values and gradients must be matching nonempty vectors")
    if not np.isfinite(x).all() or not np.isfinite(gradient).all():
        raise ValueError("Values and gradients must be finite")
    if edges is None:
        if not isinstance(bins, int) or bins < 1:
            raise ValueError("bins must be a positive integer")
        if x.min() == x.max():
            return {"status": "constant_feature", "edges": [float(x[0]), float(x[0])], "counts": [len(x)],
                    "mean_derivative": [float(gradient.mean())], "derivative_std": [float(gradient.std(ddof=1)) if len(x) > 1 else None],
                    "centered_effect_edges_usd": None, "center_usd": None, "sample_effect_mean_usd": None}
        boundaries = np.linspace(x.min(), x.max(), bins + 1)
    else:
        boundaries = np.asarray(edges, dtype=np.float64)
        if boundaries.ndim != 1 or len(boundaries) < 2 or not np.isfinite(boundaries).all() or not np.all(np.diff(boundaries) > 0):
            raise ValueError("Edges must be a finite strictly increasing vector")
        if x.min() < boundaries[0] or x.max() > boundaries[-1]:
            raise ValueError("All observations must fall inside the supplied edges")
    assignments = np.clip(np.searchsorted(boundaries, x, side="right") - 1, 0, len(boundaries) - 2)
    counts = np.bincount(assignments, minlength=len(boundaries) - 1)
    means: list[float | None] = []
    stds: list[float | None] = []
    for i, count in enumerate(counts):
        local = gradient[assignments == i]
        means.append(float(local.mean()) if count else None)
        stds.append(float(local.std(ddof=1)) if count > 1 else None)
    result: dict[str, Any] = {
        "status": "empty_bins" if np.any(counts == 0) else "ok", "edges": boundaries.tolist(),
        "counts": counts.tolist(), "mean_derivative": means, "derivative_std": stds,
        "centered_effect_edges_usd": None, "center_usd": None, "sample_effect_mean_usd": None,
        "bin_convention": "left_closed_right_open_except_last_closed",
        "integration": "piecewise_linear_from_bin_mean_derivatives",
        "centering": "arithmetic_mean_of_integrated_effect_at_actual_training_rows",
        "derivative_std_meaning": "within_bin_gradient_heterogeneity_not_prediction_interval_or_curve_standard_error",
    }
    if result["status"] != "ok":
        return result
    slopes = np.asarray(means)
    uncentered_edges = np.r_[0.0, np.cumsum(np.diff(boundaries) * slopes)]
    sample_effects = uncentered_edges[assignments] + (x - boundaries[assignments]) * slopes[assignments]
    center = float(sample_effects.mean())
    result.update(centered_effect_edges_usd=(uncentered_edges - center).tolist(), center_usd=center,
                  sample_effect_mean_usd=float((sample_effects - center).mean()))
    return result
