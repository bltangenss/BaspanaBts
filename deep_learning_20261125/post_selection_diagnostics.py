"""Descriptive diagnostics from saved outputs; no refitting or model selection."""
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DEPLOY = HERE.parent / "webapp/artifacts_deep_20261125/deploy"


def main():
    results = json.loads((DEPLOY / "results.json").read_text(encoding="utf-8"))
    inputs = ("predictions.csv", "attention_example.json")
    hashes = {name: hashlib.sha256((DEPLOY / name).read_bytes()).hexdigest() for name in inputs}
    if any(value != results["artifact_sha256"][name] for name, value in hashes.items()):
        raise ValueError("Frozen diagnostic source mismatch")
    frame = pd.read_csv(DEPLOY / "predictions.csv", dtype={"id": str, "group_id": str})
    actual = frame.actual_kzt.to_numpy()
    diagnostics = {}
    for key in ("mlp", "ft_transformer", "ridge", "hgb"):
        prediction = frame[key + "_kzt"].to_numpy()
        error = prediction - actual
        order = np.argsort(-np.abs(error), kind="stable")
        square_sum = np.square(error).sum()
        diagnostics[key] = {
            "median_absolute_error_kzt": float(np.median(np.abs(error))),
            "p90_absolute_error_kzt": float(np.quantile(np.abs(error), .9)),
            "top_one_squared_error_share": float(error[order[0]]**2 / square_sum),
            "top_five_squared_error_share": float(np.square(error[order[:5]]).sum() / square_sum),
            "largest_absolute_errors": [{"id": str(frame.iloc[i].id), "actual_kzt": float(actual[i]),
                                         "prediction_kzt": float(prediction[i]), "error_kzt": float(error[i])} for i in order[:5]],
        }
    attention = json.loads((DEPLOY / "attention_example.json").read_text(encoding="utf-8"))
    weights = np.asarray(attention["matrix"], dtype=float)
    np.testing.assert_allclose(weights.sum(axis=1), 1., rtol=1e-12, atol=1e-12)
    entropy = -np.sum(weights * np.log(np.maximum(weights, np.finfo(float).tiny)), axis=1)
    value = {"model_id": results["model_id"], "source_sha256": hashes, "used_for_selection": False,
             "error_concentration": diagnostics,
             "attention_single_example": {"training_reference_id": attention["reference_id"], "block": attention["block"], "head": attention["head"],
                 "min_weight": float(weights.min()), "max_weight": float(weights.max()),
                 "uniform_weight": 1. / weights.shape[1], "row_entropy_divided_by_uniform_entropy": (entropy / np.log(weights.shape[1])).tolist(),
                 "interpretation": "One preselected head/object; near-uniform weights do not identify feature importance or describe all heads"},
             "limitations": ["Largest-error rows were not removed and no metric was recomputed on a cleaned test.",
                             "No architecture, hyperparameter, checkpoint or interval was changed after these diagnostics."]}
    (HERE / "error_diagnostics.json").write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print(json.dumps({"ft_transformer": diagnostics["ft_transformer"], "attention": value["attention_single_example"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
