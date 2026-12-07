"""Create the report example and inspect the frozen model without a database."""
from pathlib import Path
import hashlib
import json
import sys

import torch

HERE = Path(__file__).resolve().parent
WEB = HERE.parent / "webapp"
sys.path.insert(0, str(WEB))
from ml.deep_predictor import load_deep_model


def write(name, value):
    (HERE / name).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main():
    torch.set_num_threads(2)
    output = WEB / "artifacts_deep_20261125/deploy"
    result = json.loads((output / "results.json").read_text(encoding="utf-8"))
    path = output / "model.pt"
    if hashlib.sha256(path.read_bytes()).hexdigest() != result["artifact_sha256"]["model.pt"]:
        raise ValueError("Frozen model hash mismatch")
    predictor = load_deep_model(path)
    features = {"area_m2": 64.5, "rooms": 2, "current_floor": 6, "total_floors": 10,
                "year_of_construction": 2021, "district": "Астана, Нура р-н",
                "building_type": "монолитный", "apartment_condition": "Не указано"}
    prediction = predictor.predict_one(features)
    prediction["nominal_coverage"] = prediction.pop("interval_level")
    prediction["empirical_coverage"] = result["interval"]["test_coverage"] if prediction["supported"] else None
    example = {"features": features, "prediction": prediction, "model_version": predictor.metadata["model_id"],
               "computation": "Direct inference from verified checkpoint; illustrative input, not a saved valuation or transaction",
               "checkpoint_sha256": result["artifact_sha256"]["model.pt"]}
    write("example_prediction.json", example)
    model = predictor.model
    count = lambda module: sum(parameter.numel() for parameter in module.parameters())
    encoded = torch.tensor(predictor.transform_rows([features]), dtype=torch.float64)
    with torch.no_grad():
        tokens = model.encode_tokens(encoded)
        shapes = [{"stage": "encoded_input", "shape": list(encoded.shape)}, {"stage": "feature_tokens_with_cls", "shape": list(tokens.shape)}]
        for index, block in enumerate(model.blocks):
            tokens = block(tokens)
            shapes.append({"stage": f"transformer_block_{index+1}", "shape": list(tokens.shape)})
        output_value = model._readout(tokens)
        torch.testing.assert_close(output_value, model(encoded), rtol=1e-12, atol=1e-12)
        shapes.append({"stage": "standardized_log_price", "shape": list(output_value.shape)})
    components = [{"component": "feature_tokenizer", "parameters": count(model.tokenizer)},
                  {"component": "cls_token", "parameters": model.cls_token.numel()},
                  *[{"component": f"transformer_block_{i+1}", "parameters": count(block)} for i, block in enumerate(model.blocks)],
                  {"component": "final_layer_norm", "parameters": count(model.final_norm)},
                  {"component": "linear_readout", "parameters": count(model.head)}]
    total = sum(item["parameters"] for item in components)
    assert total == count(model) == result["training"]["parameter_count"]
    structure = {"model_id": predictor.metadata["model_id"], "components": components,
                 "total_parameters": total, "forward_shapes": shapes,
                 "example_gradient_kzt_per_original_unit": predictor.gradients(features),
                 "integer_derivatives": "Continuous extension of the neural function, not causal unit changes",
                 "checkpoint_sha256": result["artifact_sha256"]["model.pt"]}
    write("architecture_analysis.json", structure)
    print(json.dumps({"example": example, "architecture": structure}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
