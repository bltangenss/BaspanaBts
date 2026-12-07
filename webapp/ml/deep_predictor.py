"""Versioned deep-model inference; legacy MLP checkpoints remain untouched."""
from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .deep_models import build_deep_model, canonical_model_config
from .predictor import (CATEGORICAL, NUMERIC, InputError, Preprocessor, Predictor,
                        predictor_fingerprint)


class DeepPredictor(Predictor):
    def __init__(self, model, preprocessor, metadata, radius_kzt=None, *, model_config):
        super().__init__(model, preprocessor, metadata, radius_kzt)
        self.model_config = canonical_model_config(model_config)
        if getattr(model, "model_config", None) != self.model_config:
            raise ValueError("Model and checkpoint configuration differ")

    @classmethod
    def load(cls, path):
        return load_deep_model(path)

    def predict_many(self, records, *, allow_unknown=False):
        if not records:
            raise InputError("At least one apartment is required")
        return np.concatenate([super(DeepPredictor, self).predict_many(records[i:i+256], allow_unknown=allow_unknown)
                               for i in range(0, len(records), 256)])

    def gradient_rows(self, records, *, allow_unknown=False):
        if not records:
            raise InputError("At least one apartment is required")
        return np.concatenate([super(DeepPredictor, self).gradient_rows(records[i:i+128], allow_unknown=allow_unknown)
                               for i in range(0, len(records), 128)], axis=0)


def deep_fingerprint(predictor):
    """Bind computation-changing configuration as well as tensors/scales/radius."""
    value = {"format_version": 2, "base_fingerprint": predictor_fingerprint(predictor),
             "model_config": predictor.model_config}
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def save_deep_model(path, predictor):
    torch.save({"format_version": 2, "numeric_features": NUMERIC, "categorical_features": CATEGORICAL,
                "model_config": predictor.model_config, "preprocessor": asdict(predictor.preprocessor),
                "metadata": predictor.metadata, "radius_kzt": predictor.radius_kzt,
                "state_dict": predictor.model.state_dict()}, path)


def load_deep_model(path: str | Path) -> DeepPredictor:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("format_version") != 2 or checkpoint.get("numeric_features") != NUMERIC or checkpoint.get("categorical_features") != CATEGORICAL:
        raise ValueError("Unsupported deep-model checkpoint")
    preprocessor = Preprocessor(**checkpoint["preprocessor"])
    if len(preprocessor.x_mean) != len(NUMERIC) or len(preprocessor.x_scale) != len(NUMERIC):
        raise ValueError("Invalid preprocessing dimensions")
    numbers = [*preprocessor.x_mean, *preprocessor.x_scale, preprocessor.log_y_mean, preprocessor.log_y_scale]
    if not np.isfinite(numbers).all() or min(preprocessor.x_scale) <= 0 or preprocessor.log_y_scale <= 0:
        raise ValueError("Invalid preprocessing scales")
    if set(preprocessor.categories) != set(CATEGORICAL):
        raise ValueError("Invalid category names")
    for name in CATEGORICAL:
        vocabulary = preprocessor.categories[name]
        if not vocabulary or len(vocabulary) != len(set(vocabulary)) or not all(isinstance(v, str) for v in vocabulary):
            raise ValueError("Invalid category vocabulary")
    config = checkpoint["model_config"]
    model = build_deep_model(config, preprocessor.input_dim, [len(preprocessor.categories[key]) for key in CATEGORICAL]).double()
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    if not all(torch.isfinite(parameter).all() for parameter in model.parameters()):
        raise ValueError("Nonfinite deep-model weights")
    radius = checkpoint["radius_kzt"]
    if radius is not None and (not np.isfinite(radius) or radius < 0):
        raise ValueError("Invalid calibration radius")
    predictor = DeepPredictor(model, preprocessor, checkpoint["metadata"], radius, model_config=config)
    recorded = predictor.metadata.get("inference_fingerprint")
    if not recorded or recorded != deep_fingerprint(predictor):
        raise ValueError("Deep-model fingerprint mismatch")
    return predictor
