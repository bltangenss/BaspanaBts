"""Frozen, resumable train/validation-only neural experiment.

The final test was inspected in the earlier coursework. It is a reused grouped
holdout, not a newly untouched benchmark. This module does not evaluate or parse
calibration/test targets; a separate finalizer may do so after selection is frozen.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import time

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(variable, "2")

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from threadpoolctl import threadpool_limits

from .deep_models import build_deep_model, canonical_model_config
from .predictor import CATEGORICAL, FEATURES, NUMERIC, fit_preprocessor

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "artifacts_deep_20261125"
ALIASES = {"current_floor": "floor", "year_of_construction": "year_built", "apartment_condition": "condition"}
SEEDS = [42, 43, 44, 45, 46]
PRIMARY_FAMILY = "transformer3_cls"


def family_specs() -> dict:
    common = {"batch_size": 128, "max_epochs": 300, "patience": 35, "min_delta": 1e-6,
              "optimizer": "AdamW", "lr": 3e-4, "weight_decay": 1e-3, "betas": [.9, .999], "eps": 1e-8,
              "decay_parameter_groups": "all parameters including biases, normalization and embeddings",
              "scheduler": None, "gradient_clipping": None, "loss": "MSE train-standardized log1p KZT"}
    configs = {
        "original_mlp": ({"kind": "original_mlp"}, {"optimizer": "Adam", "lr": 1e-3, "weight_decay": 1e-4, "patience": 25}),
        "residual_mlp": ({"kind": "residual_mlp", "width": 96, "blocks": 3, "dropout": .1}, {"lr": 1e-3}),
        "transformer3_cls": ({"kind": "ft_transformer", "blocks": 3, "pooling": "cls"}, {}),
        "transformer1_cls": ({"kind": "ft_transformer", "blocks": 1, "pooling": "cls"}, {}),
        "transformer3_mean_attention": ({"kind": "ft_transformer", "blocks": 3, "pooling": "mean", "attention": True}, {}),
        "transformer3_mean_noattention": ({"kind": "ft_transformer", "blocks": 3, "pooling": "mean", "attention": False}, {}),
    }
    return {name: {"model_config": canonical_model_config(model), "training_config": common | settings}
            for name, (model, settings) in configs.items()}


def digest_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def digest_json(value) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def atomic_json(path: Path, value) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as file:
        json.dump(value, file, ensure_ascii=False, indent=2, allow_nan=False)
        file.write("\n")
        file.flush()
        os.fsync(file.fileno())
    os.replace(temporary, path)


def atomic_torch(path: Path, value) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)


def runtime_versions() -> dict:
    return {"python": platform.python_version(), "torch": str(torch.__version__), "numpy": np.__version__,
            "platform": platform.platform(), "device": "CPU", "threads": 2, "interop_threads": 1,
            "deterministic_algorithms": True}


def setup_runtime() -> None:
    torch.set_num_threads(2)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)


def load_training_data(data_path: Path, split_path: Path) -> dict:
    """Parse numeric inputs/targets only for train and validation rows.

    ID/group columns in all rows are checked against the frozen split file.
    This is integrity validation, not inspection of held-out targets.
    """
    source = json.loads(data_path.with_name("metadata.json").read_text(encoding="utf-8"))
    if digest_file(data_path) != source["sanitized_sha256"] or source.get("filters_frozen_before_split") is not True:
        raise ValueError("Dataset provenance/hash mismatch")
    splits = json.loads(split_path.read_text(encoding="utf-8"))
    if set(splits) != {"train", "validation", "calibration", "test"}:
        raise ValueError("Four frozen split parts are required")
    assignment, group_owner = {}, {}
    for name, part in splits.items():
        indices, ids, groups = part["indices"], part["ids"], part["group_ids"]
        if not indices or not len(indices) == len(ids) == len(groups):
            raise ValueError("Malformed split records")
        for index, row_id, group in zip(indices, ids, groups):
            if type(index) is not int or index < 0 or index in assignment:
                raise ValueError("Split indices must be disjoint nonnegative integers")
            if group in group_owner and group_owner[group] != name:
                raise ValueError("Duplicate-proxy groups cross split boundaries")
            group_owner[group] = name
            assignment[index] = (name, row_id, group)
    parsed = {}
    seen_ids = set()
    row_count = 0
    with data_path.open(encoding="utf-8-sig", newline="") as file:
        for index, row in enumerate(csv.DictReader(file)):
            row_count += 1
            if index not in assignment:
                raise ValueError("Dataset row absent from frozen split")
            name, row_id, group = assignment[index]
            if row["id"] != row_id or row["group_id"] != group or row_id in seen_ids:
                raise ValueError("Frozen row/group identity mismatch")
            seen_ids.add(row_id)
            if name not in ("train", "validation"):
                continue  # Never cast, retain or evaluate their prices/features.
            record = {key: float(row[ALIASES.get(key, key)]) for key in NUMERIC}
            record.update({key: row[ALIASES.get(key, key)] for key in CATEGORICAL})
            parsed[index] = (record, float(row["price_kzt"]))
    if row_count != len(assignment) or row_count != source["retained_rows"]:
        raise ValueError("Frozen split does not cover the dataset")
    subsets = {}
    for name in ("train", "validation"):
        rows = [parsed[index] for index in splits[name]["indices"]]
        subsets[name] = {"records": [row[0] for row in rows], "prices": np.asarray([row[1] for row in rows], dtype=np.float64)}
    preprocessing = fit_preprocessor(subsets["train"]["records"], subsets["train"]["prices"])
    for name, subset in subsets.items():
        subset["x"] = torch.tensor(preprocessing.transform_rows(subset["records"], allow_unknown=name != "train"), dtype=torch.float32)
        subset["y"] = torch.tensor(preprocessing.transform_target(subset["prices"]), dtype=torch.float32)
    return {"subsets": subsets, "preprocessor": preprocessing, "source": source,
            "input_dim": preprocessing.input_dim, "category_sizes": [len(preprocessing.categories[key]) for key in CATEGORICAL],
            "split_counts": {name: {"rows": len(part["indices"]), "groups": len(set(part["group_ids"]))} for name, part in splits.items()}}


def make_protocol(data_path: Path, split_path: Path, data: dict, *, mode: str = "main") -> dict:
    specs = family_specs()
    if mode == "smoke":
        for spec in specs.values():
            spec["training_config"].update(max_epochs=2, patience=2)
    elif mode != "main":
        raise ValueError("Unknown experiment mode")
    return {"schema_version": 1, "experiment": "Astana deep learning 20261125", "mode": mode,
            "data_sha256": digest_file(data_path), "split_sha256": digest_file(split_path),
            "source_sha256": {name: digest_file(ROOT / "ml" / name) for name in ("deep_models.py", "deep_train.py", "predictor.py")},
            "runtime": runtime_versions(), "features": FEATURES,
            "input_dim": data["input_dim"], "category_sizes": data["category_sizes"],
            "preprocessor_sha256": digest_json(asdict(data["preprocessor"])),
            "split_counts": data["split_counts"], "seeds": SEEDS if mode == "main" else [42],
            "families": specs, "primary_family": PRIMARY_FAMILY,
            "selection": {"family": "predeclared transformer3_cls only", "epoch_metric": "validation MSE of train-standardized log1p KZT",
                          "seed_rule": "lowest best validation MSE in primary family; exact ties choose lower seed",
                          "test_used_for_selection": False, "ensemble": False},
            "data_policy": "Exact original group-disjoint split; preprocessing train only; calibration/test numeric fields not parsed by trainer",
            "limitations": ["The original holdout was examined in earlier coursework; this is a reused holdout, not a fresh prospective test.",
                            "Five seeds quantify initialization/training variability on one fixed split, not a confidence interval for future data.",
                            "Original MLP preserves Adam/patience25; other families use AdamW/patience35. Family comparison includes this recipe difference.",
                            "Depth/attention ablations are not parameter-count matched. Matched mean pooling isolates removal of self-attention, not all interactions.",
                            "FT-Transformer-inspired architecture; not an exact paper reproduction or a claim of state-of-the-art accuracy."]}


def freeze_protocol(output: Path, candidate: dict) -> tuple[dict, str]:
    output.mkdir(parents=True, exist_ok=True)
    path = output / "protocol.json"
    if path.exists():
        protocol = json.loads(path.read_text(encoding="utf-8"))
        comparable = {key: value for key, value in protocol.items() if key != "frozen_at_utc"}
        if comparable != candidate:
            raise ValueError("Frozen protocol/source/runtime mismatch; use a new output cohort instead of overwriting")
    else:
        protocol = candidate | {"frozen_at_utc": datetime.now(timezone.utc).isoformat()}
        atomic_json(path, protocol)
    return protocol, digest_json(protocol)


def write_history(path: Path, history: list[dict]) -> None:
    if not history:
        return
    temporary = path.with_suffix(".csv.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
        file.flush()
        os.fsync(file.fileno())
    os.replace(temporary, path)


def state_copy(model) -> dict:
    return {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}


def fit_one(data: dict, family: str, spec: dict, seed: int, output: Path, protocol_hash: str,
            *, resume: bool = False, on_epoch=None) -> dict:
    """Train one run; save enough RNG/optimizer state for exact epoch-boundary resume."""
    output.mkdir(parents=True, exist_ok=True)
    summary_path, last_path = output / "summary.json", output / "last.pt"
    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if summary.get("protocol_hash") != protocol_hash:
            raise ValueError("Completed run belongs to another protocol")
        if not resume:
            raise FileExistsError("Completed run exists; use --resume to verify and skip it")
        if digest_file(output / "best.pt") != summary["best_checkpoint_sha256"]:
            raise ValueError("Completed checkpoint checksum mismatch")
        if digest_file(output / "history.csv") != summary["history_sha256"]:
            raise ValueError("Completed history checksum mismatch")
        return summary
    if last_path.exists() and not resume:
        raise FileExistsError("Incomplete run exists; use --resume")
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = build_deep_model(spec["model_config"], data["input_dim"], data["category_sizes"])
    cfg = spec["training_config"]
    optimizer_class = {"Adam": torch.optim.Adam, "AdamW": torch.optim.AdamW}[cfg["optimizer"]]
    optimizer = optimizer_class(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"], betas=tuple(cfg["betas"]), eps=cfg["eps"])
    loader_generator = torch.Generator().manual_seed(seed)
    train, validation = data["subsets"]["train"], data["subsets"]["validation"]
    loader = DataLoader(TensorDataset(train["x"], train["y"]), batch_size=cfg["batch_size"], shuffle=True,
                        generator=loader_generator, num_workers=0)
    best, best_epoch, waiting, start_epoch, elapsed = float("inf"), 0, 0, 1, 0.0
    best_state, history = None, []
    checkpoint_base = {"format_version": "baspana_training_v1", "artifact_role": "research_training_not_deployment",
                       "protocol_hash": protocol_hash, "family": family, "seed": seed, "model_config": model.model_config,
                       "input_dim": data["input_dim"], "category_sizes": data["category_sizes"],
                       "preprocessor": asdict(data["preprocessor"]), "training_config": cfg}
    if last_path.exists():
        checkpoint = torch.load(last_path, map_location="cpu", weights_only=True)
        if any(checkpoint.get(key) != value for key, value in checkpoint_base.items()):
            raise ValueError("Resume checkpoint/protocol mismatch")
        model.load_state_dict(checkpoint["state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        torch.set_rng_state(checkpoint["torch_rng_state"])
        loader_generator.set_state(checkpoint["loader_rng_state"])
        best, best_epoch, waiting = checkpoint["best_validation"], checkpoint["best_epoch"], checkpoint["waiting"]
        history, best_state = checkpoint["history"], checkpoint["best_state_dict"]
        start_epoch, elapsed = checkpoint["epoch"] + 1, checkpoint["elapsed_seconds"]
    started = time.perf_counter()
    for epoch in range(start_epoch, cfg["max_epochs"] + 1):
        if waiting >= cfg["patience"]:
            break
        epoch_started = time.perf_counter()
        model.train()
        norms = []
        for xb, yb in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.mse_loss(model(xb), yb)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Nonfinite loss in {family} seed {seed}")
            loss.backward()
            squared = torch.stack([parameter.grad.detach().double().square().sum() for parameter in model.parameters() if parameter.grad is not None]).sum()
            norm = float(squared.sqrt())
            if not np.isfinite(norm):
                raise RuntimeError(f"Nonfinite gradient in {family} seed {seed}")
            norms.append(norm)
            optimizer.step()
        model.eval()
        with torch.no_grad():
            train_loss = float(torch.nn.functional.mse_loss(model(train["x"]), train["y"]))
            val_loss = float(torch.nn.functional.mse_loss(model(validation["x"]), validation["y"]))
        if not np.isfinite([train_loss, val_loss]).all():
            raise RuntimeError("Nonfinite evaluation loss")
        improved = val_loss < best - cfg["min_delta"]
        if improved:
            best, best_epoch, waiting, best_state = val_loss, epoch, 0, state_copy(model)
        else:
            waiting += 1
        total_elapsed = elapsed + time.perf_counter() - started
        history.append({"epoch": epoch, "train_mse_standardized_log": train_loss,
                        "validation_mse_standardized_log": val_loss,
                        "gradient_norm_mean": float(np.mean(norms)), "gradient_norm_max": float(max(norms)),
                        "epoch_seconds": time.perf_counter() - epoch_started, "elapsed_seconds": total_elapsed,
                        "learning_rate": float(optimizer.param_groups[0]["lr"]), "selected_improvement": improved})
        if improved:
            atomic_torch(output / "best.pt", checkpoint_base | {"state_dict": best_state, "best_epoch": best_epoch,
                                                               "best_validation_mse_standardized_log": best})
        atomic_torch(last_path, checkpoint_base | {"state_dict": state_copy(model), "optimizer_state": optimizer.state_dict(),
                     "torch_rng_state": torch.get_rng_state(), "loader_rng_state": loader_generator.get_state(),
                     "epoch": epoch, "best_validation": best, "best_epoch": best_epoch, "waiting": waiting,
                     "best_state_dict": best_state, "history": history, "elapsed_seconds": total_elapsed})
        write_history(output / "history.csv", history)
        atomic_json(output / "progress.json", {"family": family, "seed": seed, "epoch": epoch,
                    "best_epoch": best_epoch, "best_validation_mse_standardized_log": best,
                    "waiting": waiting, "elapsed_seconds": total_elapsed, "state": "training"})
        if epoch == 1 or epoch % 10 == 0 or waiting >= cfg["patience"]:
            print(f"{family} seed={seed} epoch={epoch} train={train_loss:.6f} val={val_loss:.6f} best={best:.6f} wait={waiting}", flush=True)
        if on_epoch is not None:
            on_epoch(epoch)
    if best_state is None:
        raise RuntimeError("No validation-selected checkpoint")
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        restored_val = float(torch.nn.functional.mse_loss(model(validation["x"]), validation["y"]))
    if abs(restored_val - best) > 1e-7:
        raise RuntimeError("Best checkpoint restoration changed validation loss")
    # last.pt is the epoch commit point. A crash between best.pt and last.pt
    # replacement must not leave a later/uncommitted best file in a resumed run.
    atomic_torch(output / "best.pt", checkpoint_base | {"state_dict": best_state, "best_epoch": best_epoch,
                                                        "best_validation_mse_standardized_log": best})
    write_history(output / "history.csv", history)
    summary = {"family": family, "seed": seed, "protocol_hash": protocol_hash, "model_config": model.model_config,
               "training_config": cfg, "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
               "best_epoch": best_epoch, "epochs_executed": len(history), "early_stopped": waiting >= cfg["patience"],
               "best_validation_mse_standardized_log": best, "restored_validation_mse_standardized_log": restored_val,
               "train_mse_at_best_epoch": history[best_epoch - 1]["train_mse_standardized_log"],
               "elapsed_seconds": elapsed + time.perf_counter() - started, "test_evaluated": False,
               "best_checkpoint_sha256": digest_file(output / "best.pt"), "history_sha256": digest_file(output / "history.csv")}
    atomic_json(summary_path, summary)
    atomic_json(output / "progress.json", summary | {"state": "complete"})
    return summary


def plot_histories(output: Path, summaries: list[dict]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "figure.dpi": 140})
    directory = output / "figures"
    directory.mkdir(exist_ok=True)
    for summary in summaries:
        run = output / "runs" / summary["family"] / f'seed_{summary["seed"]}'
        with (run / "history.csv").open(encoding="utf-8", newline="") as file:
            history = list(csv.DictReader(file))
        epochs = [int(row["epoch"]) for row in history]
        figure, axes = plt.subplots(1, 2, figsize=(9, 3), layout="constrained")
        for key, label in (("train_mse_standardized_log", "Оқыту"), ("validation_mse_standardized_log", "Валидация")):
            axes[0].plot(epochs, [float(row[key]) for row in history], label=label)
        axes[0].axvline(summary["best_epoch"], color="gray", linestyle="--", linewidth=.8)
        axes[0].set(xlabel="Эпоха", ylabel="Стандартталған log MSE")
        axes[0].legend()
        axes[1].plot(epochs, [float(row["gradient_norm_mean"]) for row in history])
        axes[1].set(xlabel="Эпоха", ylabel="Градиенттің орташа L2 нормасы")
        figure.suptitle(f'{summary["family"]} · seed {summary["seed"]}')
        figure.savefig(directory / f'{summary["family"]}_seed_{summary["seed"]}.png')
        plt.close(figure)


def run_all(output: Path, protocol: dict, protocol_hash: str, data: dict, *, resume: bool = False) -> dict:
    summaries = []
    total = len(protocol["families"]) * len(protocol["seeds"])
    atomic_json(output / "run_status.json", {"state": "training", "total_runs": total, "protocol_hash": protocol_hash})
    for family, spec in protocol["families"].items():
        for seed in protocol["seeds"]:
            summary = fit_one(data, family, spec, seed, output / "runs" / family / f"seed_{seed}", protocol_hash, resume=resume)
            summaries.append(summary)
            atomic_json(output / "run_status.json", {"state": "training", "completed_runs": len(summaries), "total_runs": total,
                        "protocol_hash": protocol_hash, "last_run": {"family": family, "seed": seed}})
    selected = min((row for row in summaries if row["family"] == PRIMARY_FAMILY),
                   key=lambda row: (row["best_validation_mse_standardized_log"], row["seed"]))
    selection = {"protocol_hash": protocol_hash, "state": "selection_frozen_before_finalization", "mode": protocol["mode"],
                 "family": selected["family"], "seed": selected["seed"],
                 "best_checkpoint": f'runs/{selected["family"]}/seed_{selected["seed"]}/best.pt',
                 "best_checkpoint_sha256": selected["best_checkpoint_sha256"],
                 "best_validation_mse_standardized_log": selected["best_validation_mse_standardized_log"],
                 "rule": protocol["selection"], "frozen_at_utc": datetime.now(timezone.utc).isoformat(), "test_evaluated": False}
    if (output / "selection.json").exists():
        previous = json.loads((output / "selection.json").read_text(encoding="utf-8"))
        if any(previous[key] != value for key, value in selection.items() if key != "frozen_at_utc"):
            raise ValueError("Selection changed on resume")
        selection = previous
    else:
        atomic_json(output / "selection.json", selection)
    result = {"protocol_hash": protocol_hash, "mode": protocol["mode"], "test_evaluated": False,
              "all_runs": summaries, "selection": selection, "runtime": runtime_versions()}
    atomic_json(output / "training_results.json", result)
    plot_histories(output, summaries)
    atomic_json(output / "run_status.json", {"state": "training_complete_awaiting_separate_finalizer", "completed_runs": total,
                "total_runs": total, "protocol_hash": protocol_hash, "test_evaluated": False})
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["plan", "smoke", "train"])
    parser.add_argument("--data", type=Path, default=ROOT / "data/data.csv")
    parser.add_argument("--splits", type=Path, default=ROOT / "artifacts/split_indices.json")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    setup_runtime()
    output = args.output.resolve()
    if output == (ROOT / "artifacts").resolve() or output == (ROOT / "data").resolve():
        raise ValueError("Original scientific artifacts/data cannot be an output directory")
    if args.command == "smoke":
        output = output / "smoke"
    if args.command == "train" and not (output / "protocol.json").exists():
        raise ValueError("Run plan and review the frozen protocol before full training")
    with threadpool_limits(limits=2):
        data = load_training_data(args.data.resolve(), args.splits.resolve())
        candidate = make_protocol(args.data.resolve(), args.splits.resolve(), data, mode="smoke" if args.command == "smoke" else "main")
        protocol, protocol_hash = freeze_protocol(output, candidate)
        print(json.dumps({"output": str(output), "protocol_hash": protocol_hash, "runs": len(protocol["families"]) * len(protocol["seeds"]),
                          "mode": protocol["mode"], "test_evaluated": False}, ensure_ascii=False), flush=True)
        if args.command != "plan":
            run_all(output, protocol, protocol_hash, data, resume=args.resume)


if __name__ == "__main__":
    main()
