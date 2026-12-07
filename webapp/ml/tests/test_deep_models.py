"""Numerical and protocol checks, with no held-out benchmark evaluation."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ml.deep_models import FeatureTokenizer, build_deep_model, canonical_model_config
from ml.deep_train import family_specs, fit_one, freeze_protocol, load_training_data, setup_runtime
from ml.predictor import CATEGORICAL, NUMERIC, Predictor, Preprocessor, PriceMLP

setup_runtime()
SIZES = [7, 5, 6]
INPUT_DIM = 23


def encoded_example(rows=4):
    generator = torch.Generator().manual_seed(211)
    encoded = torch.randn(rows, INPUT_DIM, generator=generator)
    offset = 5
    for size in SIZES:
        encoded[:, offset:offset + size] = 0
        for row in range(rows):
            encoded[row, offset + row % size] = 1
        offset += size
    return encoded


def toy_training_data():
    """Small analytical fixture only, never an empirical apartment benchmark."""
    x = encoded_example(24)
    y = .2 * x[:, 0] - .1 * x[:, 1] + .05 * x[:, 2].square()
    p = Preprocessor([0.] * 5, [1.] * 5, {k: [str(i) for i in range(s)] for k, s in zip(CATEGORICAL, SIZES)}, 0., 1.)
    return {"input_dim": INPUT_DIM, "category_sizes": SIZES, "preprocessor": p,
            "subsets": {"train": {"x": x[:16], "y": y[:16]}, "validation": {"x": x[16:], "y": y[16:]}}}


class DeepModelTests(unittest.TestCase):
    def test_tokenizer_uses_eight_feature_groups_and_exact_affine_values(self):
        tokenizer = FeatureTokenizer(INPUT_DIM, SIZES, 4).double()
        with torch.no_grad():
            tokenizer.numeric_weight.fill_(2.)
            tokenizer.numeric_bias.fill_(3.)
            tokenizer.category_bias.fill_(5.)
            for weight in tokenizer.category_weights:
                weight.copy_(torch.arange(weight.numel(), dtype=torch.float64).reshape_as(weight))
        x = encoded_example(4).double()
        tokens = tokenizer(x)
        self.assertEqual(tokens.shape, (4, 8, 4))
        torch.testing.assert_close(tokens[:, :5], (2 * x[:, :5, None] + 3).expand(-1, -1, 4))
        for feature, weight in enumerate(tokenizer.category_weights):
            for row in range(4):
                torch.testing.assert_close(tokens[row, 5 + feature], weight[row % len(weight)] + 5)

    def test_unknown_zero_onehot_is_explicit_category_bias(self):
        tokenizer = FeatureTokenizer(INPUT_DIM, SIZES, 8)
        x = encoded_example(2)
        x[:, 5:12] = 0
        torch.testing.assert_close(tokenizer(x)[:, 5], tokenizer.category_bias[0].expand(2, -1))

    def test_all_families_forward_backward_finite_and_tokenizer_trainable(self):
        for name, spec in family_specs().items():
            with self.subTest(family=name):
                torch.manual_seed(42)
                model = build_deep_model(spec["model_config"], INPUT_DIM, SIZES)
                out = model(encoded_example())
                self.assertEqual(tuple(out.shape), (4,))
                out.square().mean().backward()
                for parameter in model.parameters():
                    self.assertIsNotNone(parameter.grad)
                    self.assertTrue(torch.isfinite(parameter.grad).all())
                if hasattr(model, "tokenizer"):
                    self.assertGreater(float(model.tokenizer.numeric_weight.grad.abs().sum()), 0.)
                    self.assertTrue(all(float(weight.grad.abs().sum()) > 0 for weight in model.tokenizer.category_weights))

    def test_attention_is_within_record_and_rows_can_be_permuted(self):
        torch.manual_seed(19)
        model = build_deep_model({"kind": "ft_transformer"}, INPUT_DIM, SIZES).double().eval()
        x = encoded_example().double()
        batch = model(x)
        individual = torch.cat([model(row[None]) for row in x])
        torch.testing.assert_close(batch, individual, rtol=1e-10, atol=1e-10)
        permutation = torch.tensor([3, 1, 0, 2])
        torch.testing.assert_close(model(x[permutation]), batch[permutation], rtol=1e-10, atol=1e-10)
        changed = x.clone()
        changed[1:] += 10
        torch.testing.assert_close(model(changed)[0], batch[0], rtol=1e-10, atol=1e-10)

    def test_cls_and_mean_token_shapes_attention_normalization(self):
        for pooling, count in (("cls", 9), ("mean", 8)):
            model = build_deep_model({"kind": "ft_transformer", "pooling": pooling}, INPUT_DIM, SIZES).double().eval()
            x = encoded_example().double()
            self.assertEqual(tuple(model.encode_tokens(x).shape), (4, count, 32))
            prediction, attention = model.forward_with_attention(x)
            torch.testing.assert_close(prediction, model(x), rtol=1e-10, atol=1e-10)
            self.assertEqual(len(attention), 3)
            for weights in attention:
                self.assertEqual(tuple(weights.shape), (4, 4, count, count))
                torch.testing.assert_close(weights.sum(dim=-1), torch.ones_like(weights.sum(dim=-1)), rtol=1e-10, atol=1e-10)

    def test_noattention_still_reads_every_numeric_feature(self):
        torch.manual_seed(42)
        model = build_deep_model({"kind": "ft_transformer", "attention": False, "pooling": "mean"}, INPUT_DIM, SIZES).double().eval()
        x = encoded_example(1).double().requires_grad_(True)
        prediction, weights = model.forward_with_attention(x)
        gradient = torch.autograd.grad(prediction.sum(), x)[0][0, :5]
        self.assertTrue(torch.isfinite(gradient).all())
        self.assertTrue(torch.all(gradient.abs() > 1e-8))
        self.assertEqual(weights, [None, None, None])
        self.assertIsNone(model.cls_token)

    def test_float64_raw_kzt_chain_rule_by_two_step_finite_differences(self):
        torch.manual_seed(42)
        preprocessor = Preprocessor([60, 2, 6, 10, 2020], [25, 1, 4, 6, 12],
                                    {k: [str(i) for i in range(s)] for k, s in zip(CATEGORICAL, SIZES)}, 17.4, .6)
        record = dict(zip(NUMERIC, [64.5, 2, 6, 10, 2021])) | {key: "0" for key in CATEGORICAL}
        model = build_deep_model({"kind": "ft_transformer"}, INPUT_DIM, SIZES)
        predictor = Predictor(model, preprocessor, {})
        gradient = predictor.gradient_rows([record])[0]
        x = preprocessor.transform_rows([record])
        for step_scale in (1e-3, 3e-4):
            numerical = []
            for index, scale in enumerate(preprocessor.x_scale):
                plus, minus = x.copy(), x.copy()
                plus[0, index] += step_scale
                minus[0, index] -= step_scale
                with torch.no_grad():
                    upper = predictor._inverse_target(predictor.model(torch.tensor(plus, dtype=torch.float64))).item()
                    lower = predictor._inverse_target(predictor.model(torch.tensor(minus, dtype=torch.float64))).item()
                numerical.append((upper - lower) / (2 * step_scale * scale))
            np.testing.assert_allclose(gradient, numerical, rtol=2e-5, atol=.01)

    def test_original_architecture_preserves_old_initialization_and_forward(self):
        torch.manual_seed(42)
        original = PriceMLP(INPUT_DIM)
        torch.manual_seed(42)
        recreated = build_deep_model({"kind": "original_mlp"}, INPUT_DIM, SIZES)
        self.assertEqual(list(original.state_dict()), list(recreated.state_dict()))
        torch.testing.assert_close(original(encoded_example()), recreated(encoded_example()), rtol=0, atol=0)

    def test_safe_state_roundtrip_all_families(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "weights.pt"
            for family, spec in family_specs().items():
                with self.subTest(family=family):
                    model = build_deep_model(spec["model_config"], INPUT_DIM, SIZES).eval()
                    torch.save({"state_dict": model.state_dict(), "config": model.model_config}, path)
                    checkpoint = torch.load(path, weights_only=True, map_location="cpu")
                    loaded = build_deep_model(checkpoint["config"], INPUT_DIM, SIZES).eval()
                    loaded.load_state_dict(checkpoint["state_dict"])
                    torch.testing.assert_close(model(encoded_example()), loaded(encoded_example()), rtol=0, atol=0)

    def test_invalid_configuration_and_dimensions(self):
        bad = [{"kind": "missing"}, {"kind": "original_mlp", "dropout": .1},
               {"kind": "ft_transformer", "d_token": 31}, {"kind": "ft_transformer", "attention": False},
               {"kind": "residual_mlp", "dropout": 1}, {"kind": "residual_mlp", "blocks": True}]
        for config in bad:
            with self.subTest(config=config), self.assertRaises(ValueError):
                canonical_model_config(config)
        for dimension, categories in ((22, SIZES), (23, [7, 11]), (23, [7, 5, -6])):
            with self.assertRaises(ValueError):
                build_deep_model({"kind": "ft_transformer"}, dimension, categories)
        model = build_deep_model({"kind": "ft_transformer"}, INPUT_DIM, SIZES)
        for x in (torch.ones(23), torch.ones(2, 24), torch.ones(2, 1, 23)):
            with self.assertRaises(ValueError):
                model(x)


class TrainingProtocolTests(unittest.TestCase):
    def test_terminal_epoch_resume_restores_csv_from_committed_checkpoint(self):
        data = toy_training_data()
        spec = deepcopy(family_specs()["original_mlp"])
        spec["training_config"].update(max_epochs=2, patience=25)
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp)
            def interrupt(epoch):
                if epoch == 2:
                    raise InterruptedError("terminal epoch committed before summary")
            with self.assertRaises(InterruptedError):
                fit_one(data, "original_mlp", spec, 42, output, "unit-terminal", on_epoch=interrupt)
            (output / "history.csv").write_text("stale history", encoding="utf-8")
            result = fit_one(data, "original_mlp", spec, 42, output, "unit-terminal", resume=True)
            self.assertEqual(result["epochs_executed"], 2)
            self.assertEqual(len((output / "history.csv").read_text(encoding="utf-8").splitlines()), 3)
            (output / "history.csv").write_text("corruption", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "history"):
                fit_one(data, "original_mlp", spec, 42, output, "unit-terminal", resume=True)

    def test_epoch_boundary_resume_is_exact_with_dropout_and_adamw(self):
        data = toy_training_data()
        spec = deepcopy(family_specs()["transformer1_cls"])
        spec["training_config"].update(max_epochs=4, patience=35, batch_size=8)
        with tempfile.TemporaryDirectory() as temp:
            uninterrupted, interrupted = Path(temp) / "full", Path(temp) / "resumed"
            full = fit_one(data, "transformer1_cls", spec, 42, uninterrupted, "unit-fixture")
            def interrupt(epoch):
                if epoch == 2:
                    raise InterruptedError("simulated process interruption after durable checkpoint")
            with self.assertRaises(InterruptedError):
                fit_one(data, "transformer1_cls", spec, 42, interrupted, "unit-fixture", on_epoch=interrupt)
            # Simulate best.pt surviving an interrupted write sequence while
            # last.pt remains the committed, complete resume state.
            (interrupted / "best.pt").write_bytes(b"interrupted partial checkpoint")
            resumed = fit_one(data, "transformer1_cls", spec, 42, interrupted, "unit-fixture", resume=True)
            self.assertEqual(full["best_validation_mse_standardized_log"], resumed["best_validation_mse_standardized_log"])
            self.assertEqual(full["best_epoch"], resumed["best_epoch"])
            selected = torch.load(interrupted / "best.pt", weights_only=True)
            self.assertEqual(selected["best_epoch"], resumed["best_epoch"])
            a = torch.load(uninterrupted / "last.pt", weights_only=True)
            b = torch.load(interrupted / "last.pt", weights_only=True)
            for key in a["state_dict"]:
                torch.testing.assert_close(a["state_dict"][key], b["state_dict"][key], rtol=0, atol=0)
            for left, right in zip(a["history"], b["history"]):
                for key in ("train_mse_standardized_log", "validation_mse_standardized_log", "gradient_norm_mean", "gradient_norm_max"):
                    self.assertEqual(left[key], right[key])

    def test_resume_rejects_wrong_protocol_and_checkpoint_corruption(self):
        data = toy_training_data()
        spec = deepcopy(family_specs()["original_mlp"])
        spec["training_config"].update(max_epochs=1, patience=1)
        with tempfile.TemporaryDirectory() as temp:
            run = Path(temp)
            fit_one(data, "original_mlp", spec, 42, run, "correct")
            with self.assertRaises(ValueError):
                fit_one(data, "original_mlp", spec, 42, run, "different", resume=True)
            with (run / "best.pt").open("ab") as file:
                file.write(b"corruption")
            with self.assertRaises(ValueError):
                fit_one(data, "original_mlp", spec, 42, run, "correct", resume=True)

    def test_frozen_protocol_rejects_parameter_or_source_mutation(self):
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp)
            candidate = {"seed": 42, "source_sha256": {"train": "version-one"}}
            first, fingerprint = freeze_protocol(output, candidate)
            second, repeated = freeze_protocol(output, candidate)
            self.assertEqual(first, second)
            self.assertEqual(fingerprint, repeated)
            with self.assertRaises(ValueError):
                freeze_protocol(output, candidate | {"seed": 43})
            with self.assertRaises(ValueError):
                freeze_protocol(output, candidate | {"source_sha256": {"train": "changed"}})

    def test_real_preprocessor_uses_only_frozen_training_rows(self):
        root = Path(__file__).resolve().parents[2]
        data = load_training_data(root / "data/data.csv", root / "artifacts/split_indices.json")
        training = data["subsets"]["train"]
        self.assertEqual(len(training["records"]), 2143)
        self.assertEqual(len(data["subsets"]["validation"]["records"]), 535)
        self.assertEqual(set(data["subsets"]), {"train", "validation"})
        values = np.array([[row[key] for key in NUMERIC] for row in training["records"]])
        np.testing.assert_array_equal(data["preprocessor"].x_mean, values.mean(axis=0))
        np.testing.assert_array_equal(data["preprocessor"].x_scale, values.std(axis=0))
        for key in CATEGORICAL:
            self.assertEqual(data["preprocessor"].categories[key], sorted({row[key] for row in training["records"]}))


if __name__ == "__main__":
    unittest.main()
