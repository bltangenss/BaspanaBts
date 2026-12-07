"""First-order DALE, adapted from the coursework prototype/model.py.

Scientific method: Gkolemis, Dalamagas, Diou (2023),
https://proceedings.mlr.press/v189/gkolemis23a.html .
The same original-unit integral and observed-sample centering are used here.
This module uses KZT and explicit arbitrary bin edges for uneven feature support.
"""
from __future__ import annotations

from typing import Any
import numpy as np


def dale_feature(values: Any, gradients: Any, bins: int = 20, edges: Any | None = None) -> dict[str, Any]:
    x, gradient = np.asarray(values, dtype=np.float64), np.asarray(gradients, dtype=np.float64)
    if x.ndim != 1 or gradient.shape != x.shape or not len(x) or not np.isfinite(x).all() or not np.isfinite(gradient).all():
        raise ValueError("DALE requires matching finite nonempty values and gradients")
    if edges is None:
        if not isinstance(bins, int) or bins < 1:
            raise ValueError("bins must be a positive integer")
        boundaries = np.linspace(x.min(), x.max(), bins + 1)
    else:
        boundaries = np.asarray(edges, dtype=np.float64)
    if x.min() == x.max():
        return {"status": "constant_feature", "edges": [float(x[0]), float(x[0])], "counts": [len(x)], "effects": None,
                "centered_effect_edges_kzt": None, "mean_derivative": [float(gradient.mean())], "derivative_std": None,
                "center_kzt": None, "sample_effect_mean_kzt": None}
    if boundaries.ndim != 1 or len(boundaries) < 2 or not np.isfinite(boundaries).all() or not np.all(np.diff(boundaries) > 0):
        raise ValueError("Edges must be finite and strictly increasing")
    if x.min() < boundaries[0] or x.max() > boundaries[-1]:
        raise ValueError("Edges must cover all reference observations")
    assignment = np.clip(np.searchsorted(boundaries, x, side="right") - 1, 0, len(boundaries) - 2)
    counts = np.bincount(assignment, minlength=len(boundaries) - 1)
    means, deviations = [], []
    for j, n in enumerate(counts):
        local = gradient[assignment == j]
        means.append(float(local.mean()) if n else None)
        deviations.append(float(local.std(ddof=1)) if n > 1 else None)
    result = {"status": "empty_bins" if np.any(counts == 0) else "ok", "edges": boundaries.tolist(), "counts": counts.tolist(),
              "mean_derivative": means, "derivative_std": deviations, "effects": None, "centered_effect_edges_kzt": None,
              "center_kzt": None, "sample_effect_mean_kzt": None,
              "derivative_std_meaning": "within_bin_gradient_heterogeneity_not_prediction_uncertainty",
              "integration": "piecewise_linear_bin_mean_derivatives", "centering": "mean_at_actual_training_samples",
              "bin_boundary_convention": "left_closed_right_open_except_last_closed"}
    if result["status"] != "ok":
        return result
    slopes = np.asarray(means)
    uncentered = np.r_[0.0, np.cumsum(np.diff(boundaries) * slopes)]
    sample = uncentered[assignment] + (x - boundaries[assignment]) * slopes[assignment]
    center = float(sample.mean())
    result.update(effects=(uncentered - center).tolist(), centered_effect_edges_kzt=(uncentered - center).tolist(),
                  center_kzt=center, sample_effect_mean_kzt=float((sample - center).mean()))
    return result
