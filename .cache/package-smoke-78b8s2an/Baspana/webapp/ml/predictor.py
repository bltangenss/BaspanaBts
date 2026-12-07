"""Safe checkpoint inference in original KZT and apartment feature units."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

NUMERIC = ["area_m2", "rooms", "current_floor", "total_floors", "year_of_construction"]
CATEGORICAL = ["district", "building_type", "apartment_condition"]
FEATURES = NUMERIC + CATEGORICAL
INTEGER_FEATURES = set(NUMERIC) - {"area_m2"}
HARD_BOUNDS = {"area_m2": (10, 500), "rooms": (1, 10), "current_floor": (1, 60),
               "total_floors": (1, 70), "year_of_construction": (1900, 2026)}


class InputError(ValueError):
    """Invalid or unsupported input; the HTTP layer may turn this into 422."""


def numeric_matrix(records: list[dict[str, Any]], *, validate: bool = True) -> np.ndarray:
    if not records:
        raise InputError("At least one apartment is required")
    values = []
    for record in records:
        if not isinstance(record, dict):
            raise InputError("Apartment features must be an object")
        if set(FEATURES) - record.keys():
            raise InputError("Missing required apartment features")
        row = []
        for name in NUMERIC:
            raw = record[name]
            if isinstance(raw, (bool, np.bool_)):
                raise InputError(f"{name} must be numeric")
            try:
                value = float(raw)
            except (TypeError, ValueError) as exc:
                raise InputError(f"{name} must be numeric") from exc
            if not np.isfinite(value):
                raise InputError(f"{name} must be finite")
            if validate:
                low, high = HARD_BOUNDS[name]
                if not low <= value <= high:
                    raise InputError(f"{name} must be between {low} and {high}")
                if name in INTEGER_FEATURES and value != round(value):
                    raise InputError(f"{name} must be a whole number")
            row.append(value)
        if validate and row[2] > row[3]:
            raise InputError("current_floor cannot exceed total_floors")
        values.append(row)
    return np.asarray(values, dtype=np.float64)


@dataclass
class Preprocessor:
    x_mean: list[float]
    x_scale: list[float]
    categories: dict[str, list[str]]
    log_y_mean: float
    log_y_scale: float

    @property
    def input_dim(self) -> int:
        return len(NUMERIC) + sum(len(self.categories[name]) for name in CATEGORICAL)

    def categorical_matrix(self, records: list[dict[str, Any]], *, allow_unknown: bool = False) -> np.ndarray:
        matrix = np.zeros((len(records), self.input_dim - len(NUMERIC)), dtype=np.float64)
        offset = 0
        for name in CATEGORICAL:
            vocabulary = self.categories[name]
            index = {value: i for i, value in enumerate(vocabulary)}
            for i, record in enumerate(records):
                value = record.get(name)
                if not isinstance(value, str) or value not in index:
                    if allow_unknown and isinstance(value, str):
                        # All-zero encoding is explicit for unseen held-out levels.
                        continue
                    raise InputError(f"Unsupported category for {name}")
                matrix[i, offset + index[value]] = 1.0
            offset += len(vocabulary)
        return matrix

    def transform_rows(self, records: list[dict[str, Any]], *, allow_unknown: bool = False) -> np.ndarray:
        numeric = (numeric_matrix(records) - self.x_mean) / self.x_scale
        return np.concatenate((numeric, self.categorical_matrix(records, allow_unknown=allow_unknown)), axis=1)

    def transform_target(self, target: Any) -> np.ndarray:
        y = np.asarray(target, dtype=np.float64)
        if y.ndim != 1 or not np.isfinite(y).all() or np.any(y <= 0):
            raise ValueError("Price targets must be a positive finite vector")
        return (np.log1p(y) - self.log_y_mean) / self.log_y_scale


def fit_preprocessor(records: list[dict[str, Any]], prices: Any) -> Preprocessor:
    """This function must receive the training subset only."""
    x = numeric_matrix(records)
    y = np.asarray(prices, dtype=np.float64)
    if y.ndim != 1 or len(y) != len(x) or not np.isfinite(y).all() or np.any(y <= 0):
        raise ValueError("Training prices must match rows and be positive finite")
    means, scales = x.mean(axis=0), x.std(axis=0)
    scales[scales == 0] = 1.0
    categories = {}
    for name in CATEGORICAL:
        values = [record[name] for record in records]
        if not all(isinstance(value, str) and value for value in values):
            raise ValueError("Categorical values must be nonempty strings, with unknowns explicitly labelled")
        categories[name] = sorted(set(values))
    log_y = np.log1p(y)
    return Preprocessor(means.tolist(), scales.tolist(), categories, float(log_y.mean()), float(log_y.std()) or 1.0)


class PriceMLP(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(input_dim, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU(),
                                    nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x).squeeze(-1)


def conformal_radius(actual: Any, predicted: Any, coverage: float = 0.8) -> tuple[float, int]:
    y, prediction = np.asarray(actual, dtype=np.float64), np.asarray(predicted, dtype=np.float64)
    if y.ndim != 1 or prediction.shape != y.shape or not len(y) or not np.isfinite(y).all() or not np.isfinite(prediction).all():
        raise ValueError("Calibration arrays must be finite matching nonempty vectors")
    if not 0 < coverage < 1:
        raise ValueError("Coverage must be strictly between zero and one")
    rank = int(np.ceil((len(y) + 1) * coverage))
    if rank > len(y):
        raise ValueError("Calibration sample is too small for a finite conformal radius")
    radius = float(np.sort(np.abs(y - prediction))[rank - 1])
    return radius, rank


class Predictor:
    def __init__(self, model: PriceMLP, preprocessor: Preprocessor, metadata: dict[str, Any], radius_kzt: float | None = None):
        self.model = model.cpu().double().eval()
        self.preprocessor = preprocessor
        self.metadata = metadata
        self.radius_kzt = radius_kzt

    @classmethod
    def load(cls, path: str | Path) -> "Predictor":
        return load_model(path)

    def transform_rows(self, records: list[dict[str, Any]], *, allow_unknown: bool = False) -> np.ndarray:
        return self.preprocessor.transform_rows(records, allow_unknown=allow_unknown)

    def _inverse_target(self, scaled_output: torch.Tensor) -> torch.Tensor:
        return torch.expm1(scaled_output * self.preprocessor.log_y_scale + self.preprocessor.log_y_mean)

    def predict_many(self, records: list[dict[str, Any]], *, allow_unknown: bool = False) -> np.ndarray:
        transformed = self.transform_rows(records, allow_unknown=allow_unknown)
        with torch.no_grad():
            prediction = self._inverse_target(self.model(torch.tensor(transformed, dtype=torch.float64))).numpy()
        if not np.isfinite(prediction).all() or np.any(prediction <= 0):
            raise InputError("Model output is outside its valid positive finite range")
        return prediction

    def gradient_rows(self, records: list[dict[str, Any]], *, allow_unknown: bool = False) -> np.ndarray:
        values = numeric_matrix(records)
        categories = self.preprocessor.categorical_matrix(records, allow_unknown=allow_unknown)
        raw = torch.tensor(values, dtype=torch.float64, requires_grad=True)
        mean = torch.tensor(self.preprocessor.x_mean, dtype=torch.float64)
        scale = torch.tensor(self.preprocessor.x_scale, dtype=torch.float64)
        encoded = torch.cat(((raw - mean) / scale, torch.tensor(categories, dtype=torch.float64)), dim=1)
        predictions = self._inverse_target(self.model(encoded))
        gradients = torch.autograd.grad(predictions.sum(), raw)[0].detach().numpy()
        if not np.isfinite(gradients).all():
            raise InputError("Model gradients are nonfinite")
        return gradients

    def gradients(self, record: dict[str, Any]) -> dict[str, float]:
        return dict(zip(NUMERIC, self.gradient_rows([record])[0].tolist()))

    def predict_one(self, record: dict[str, Any]) -> dict[str, Any]:
        prediction = float(self.predict_many([record])[0])
        warnings = []
        for name in NUMERIC:
            bounds = self.metadata.get("train_ranges", {}).get(name)
            if bounds and not bounds["min"] <= float(record[name]) <= bounds["max"]:
                warnings.append(f"outside_training_range:{name}")
        if not 1_000_000 <= prediction <= 1_000_000_000:
            warnings.append("outside_target_scope")
        supported = not warnings
        # A calibrated interval is not extrapolated to unsupported marginal ranges.
        radius = self.radius_kzt if supported else None
        return {"price_kzt": prediction, "interval80_low_kzt": max(0.0, prediction - radius) if radius is not None else None,
                "interval80_high_kzt": prediction + radius if radius is not None else None,
                "interval_level": .8 if radius is not None else None, "warnings": warnings, "supported": supported,
                "model_id": self.metadata.get("model_id"), "currency": "KZT", "target": "asking_price"}


def save_model(path: str | Path, predictor: Predictor) -> None:
    torch.save({"format_version": 1, "numeric_features": NUMERIC, "categorical_features": CATEGORICAL,
                "preprocessor": asdict(predictor.preprocessor), "metadata": predictor.metadata,
                "radius_kzt": predictor.radius_kzt, "state_dict": predictor.model.state_dict()}, path)


def predictor_fingerprint(predictor: Predictor) -> str:
    """Bind the public model version to actual weights, preprocessing and radius."""
    digest = hashlib.sha256()
    digest.update(json.dumps({"numeric": NUMERIC, "categorical": CATEGORICAL,
                              "preprocessor": asdict(predictor.preprocessor), "radius_kzt": predictor.radius_kzt},
                             sort_keys=True, ensure_ascii=False, allow_nan=False).encode("utf-8"))
    for name, tensor in sorted(predictor.model.state_dict().items()):
        array = tensor.detach().cpu().contiguous().numpy()
        digest.update(json.dumps([name, str(array.dtype), list(array.shape)]).encode("utf-8"))
        digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


def load_model(path: str | Path) -> Predictor:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("format_version") != 1 or checkpoint.get("numeric_features") != NUMERIC or checkpoint.get("categorical_features") != CATEGORICAL:
        raise ValueError("Unsupported Astana model checkpoint")
    preprocessing = Preprocessor(**checkpoint["preprocessor"])
    if len(preprocessing.x_mean) != len(NUMERIC) or len(preprocessing.x_scale) != len(NUMERIC):
        raise ValueError("Invalid numeric preprocessing dimensions")
    numbers = [*preprocessing.x_mean, *preprocessing.x_scale, preprocessing.log_y_mean, preprocessing.log_y_scale]
    if not np.isfinite(numbers).all() or min(preprocessing.x_scale) <= 0 or preprocessing.log_y_scale <= 0:
        raise ValueError("Invalid preprocessing parameters")
    for name in CATEGORICAL:
        vocabulary = preprocessing.categories.get(name, [])
        if not vocabulary or len(vocabulary) != len(set(vocabulary)) or not all(isinstance(x, str) for x in vocabulary):
            raise ValueError("Invalid category vocabulary")
    radius = checkpoint["radius_kzt"]
    if radius is not None and (not np.isfinite(radius) or radius < 0):
        raise ValueError("Invalid conformal radius")
    model = PriceMLP(preprocessing.input_dim).double()
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    if not all(torch.isfinite(parameter).all() for parameter in model.parameters()):
        raise ValueError("Nonfinite model weights")
    predictor = Predictor(model, preprocessing, checkpoint["metadata"], radius)
    recorded = predictor.metadata.get("inference_fingerprint")
    if recorded is not None and recorded != predictor_fingerprint(predictor):
        raise ValueError("Model version does not match the inference fingerprint")
    return predictor
