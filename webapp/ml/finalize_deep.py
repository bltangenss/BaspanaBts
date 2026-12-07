"""Evaluate the frozen 30-run experiment and export its preselected model.

This stage reads the reused test only after every train/validation run and the
deployment selection have been frozen. Diagnostics never modify selection.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd
import sklearn
import torch
from threadpoolctl import threadpool_limits

from .dale import dale_feature
from .deep_models import build_deep_model
from .deep_predictor import DeepPredictor, deep_fingerprint, save_deep_model, load_deep_model
from .deep_train import digest_json, setup_runtime
from .predictor import CATEGORICAL, NUMERIC, FEATURES, Preprocessor, conformal_radius
from .train import ALIASES, LABELS, build_metadata, metrics

ROOT = Path(__file__).resolve().parents[1]
LABEL_NAMES = {"original_mlp": "MLP 128–64–32", "residual_mlp": "Residual MLP 3 blocks",
               "transformer3_cls": "Transformer 3 · CLS", "transformer1_cls": "Transformer 1 · CLS",
               "transformer3_mean_attention": "Transformer 3 · mean",
               "transformer3_mean_noattention": "No attention 3 · mean"}
METRIC_KEYS = {"original_mlp": "mlp", "transformer3_cls": "ft_transformer"}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_run(root, row, protocol_hash):
    path = root / "runs" / row["family"] / f'seed_{row["seed"]}' / "best.pt"
    if sha(path) != row["best_checkpoint_sha256"]:
        raise ValueError("Training checkpoint hash mismatch")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("format_version") != "baspana_training_v1" or checkpoint["protocol_hash"] != protocol_hash or checkpoint["family"] != row["family"] or checkpoint["seed"] != row["seed"]:
        raise ValueError("Training checkpoint identity mismatch")
    for key in ("model_config", "training_config", "best_epoch", "best_validation_mse_standardized_log"):
        if checkpoint[key] != row[key]:
            raise ValueError(f"Checkpoint and training summary differ: {key}")
    model = build_deep_model(checkpoint["model_config"], checkpoint["input_dim"], checkpoint["category_sizes"])
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    return DeepPredictor(model, Preprocessor(**checkpoint["preprocessor"]), {}, model_config=checkpoint["model_config"])


def curve_features(predictor, frame, train, records):
    gradients = predictor.gradient_rows(records)
    curves, sensitivity = {}, {}
    for j, name in enumerate(NUMERIC):
        values = frame.iloc[train][name].to_numpy(float)
        edges = np.unique(np.quantile(values, np.linspace(0, 1, 21)))
        curve = dale_feature(values, gradients[:, j], edges=edges)
        curve.update(feature=name, label_kk=LABELS[name][0], label_ru=LABELS[name][1], unit=LABELS[name][2],
                     binning="20 training quantiles; duplicate edges removed", effective_bins=len(curve["counts"]))
        curves[name] = curve
        sensitivity[name] = dale_feature(values, gradients[:, j], bins=20)
    return curves, sensitivity


def gradient_diagnostic(predictor, records):
    sample = records[:8]
    automatic = predictor.gradient_rows(sample)
    original = np.asarray([[r[name] for name in NUMERIC] for r in sample], dtype=float)
    categories = predictor.preprocessor.categorical_matrix(sample)
    scale = np.asarray(predictor.preprocessor.x_scale)
    mean = np.asarray(predictor.preprocessor.x_mean)

    def evaluate(raw):
        # Mathematical continuous extension for integer features, not UI inputs.
        encoded = np.concatenate(((raw-mean)/scale, categories), axis=1)
        with torch.no_grad():
            return predictor._inverse_target(predictor.model(torch.tensor(encoded, dtype=torch.float64))).numpy()

    checks = []
    for multiplier in (1e-3, 1e-4):
        for j, name in enumerate(NUMERIC):
            step = multiplier * scale[j]
            above, below = original.copy(), original.copy()
            above[:, j] += step
            below[:, j] -= step
            numerical = (evaluate(above)-evaluate(below))/(2*step)
            error = np.abs(numerical-automatic[:, j])/np.maximum(1., np.maximum(np.abs(numerical), np.abs(automatic[:, j])))
            checks.append({"feature": name, "step": float(step), "max_scaled_error": float(error.max()),
                           "max_absolute_error_kzt_per_unit": float(np.abs(numerical-automatic[:, j]).max())})
    finest = checks[len(NUMERIC):]
    maximum = max(item["max_scaled_error"] for item in finest)
    if maximum > 1e-3:
        raise ValueError(f"Trained-model gradient finite difference mismatch: {maximum}")
    return {"rows": len(sample), "reference": "first eight training records", "checks": checks,
            "max_scaled_error": maximum, "integer_features": "continuous network extension only"}


def make_plots(out, result, selected_predictions, actual, history, curves, stability, attention):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch
    plt.rcParams.update({"font.family": "DejaVu Sans", "figure.dpi": 160, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
    for key, label in (("train_mse_standardized_log", "Оқыту"), ("validation_mse_standardized_log", "Валидация")):
        axes[0].plot(history.epoch, history[key], label=label)
    axes[0].axvline(result["training"]["best_epoch"], color="gray", linestyle="--")
    axes[0].set(xlabel="Эпоха", ylabel="Стандартталған log MSE")
    axes[0].legend()
    axes[1].plot(history.epoch, history.gradient_norm_mean, color="#0d9488")
    axes[1].set(xlabel="Эпоха", ylabel="Градиенттің орташа L2 нормасы")
    fig.savefig(out/"learning_curve.png"); plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 4.7), layout="constrained")
    summaries = result["deep_learning"]["seed_summary"]
    ax.barh([r["label"] for r in summaries], [r["mae_mean_kzt"]/1e6 for r in summaries],
            xerr=[r["mae_sd_kzt"]/1e6 for r in summaries], capsize=4, color="#3b82f6")
    ax.invert_yaxis(); ax.set(xlabel="Тест MAE, млн ₸ · орташа ± SD (5 seed)")
    fig.savefig(out/"seed_comparison.png"); plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    names = list(result["metrics"])
    ax.barh(names, [result["metrics"][n]["rmse_kzt"]/1e6 for n in names], color=["#2563eb" if n=="ft_transformer" else "#94a3b8" for n in names])
    ax.invert_yaxis(); ax.set(xlabel="Тест RMSE, млн ₸ · validation бойынша таңдалған модельдер")
    fig.savefig(out/"model_comparison.png"); plt.close(fig)
    fig, ax = plt.subplots(figsize=(6, 4.5), layout="constrained")
    ax.scatter(actual/1e6, selected_predictions/1e6, s=12, alpha=.5)
    limit = max(actual.max(), selected_predictions.max())/1e6
    ax.plot([0, limit], [0, limit], "--", color="gray")
    ax.set(xlabel="Ұсыныс бағасы, млн ₸", ylabel="Transformer болжамы, млн ₸")
    fig.savefig(out/"prediction_scatter.png"); plt.close(fig)
    for name, curve in curves.items():
        fig, axes = plt.subplots(2, 1, figsize=(7, 4.6), sharex=True, gridspec_kw={"height_ratios": [3, 1]}, layout="constrained")
        axes[0].plot(curve["edges"], np.asarray(curve["effects"])/1e6, marker=".")
        axes[0].axhline(0, color="gray", linewidth=.7)
        axes[0].set(ylabel="DALE, млн ₸", title=LABELS[name][0])
        axes[1].bar(curve["edges"][:-1], curve["counts"], width=np.diff(curve["edges"]), align="edge", color="#a5b4fc", edgecolor="white")
        axes[1].set(xlabel=LABELS[name][0], ylabel="n")
        fig.savefig(out/f"dale_{name}.png"); plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for ax, name in zip(axes, ("area_m2", "year_of_construction")):
        item = stability[name]
        for row in item["runs"]:
            ax.plot(item["edges"], np.asarray(row["effects"])/1e6, alpha=.7, label=f'seed {row["seed"]}')
        ax.set(xlabel=LABELS[name][0], ylabel="DALE, млн ₸")
        ax.legend(fontsize=8)
    fig.savefig(out/"dale_stability.png"); plt.close(fig)
    fig, ax = plt.subplots(figsize=(6, 5), layout="constrained")
    image = ax.imshow(attention, cmap="Blues", vmin=0, vmax=1)
    ticks = ["CLS", "area", "rooms", "floor", "floors", "year", "district", "building", "condition"]
    ax.set_xticks(range(9), ticks, rotation=45, ha="right"); ax.set_yticks(range(9), ticks)
    ax.set(title="Attention · соңғы блок, 1-бас, 1-оқыту жазбасы", xlabel="Key", ylabel="Query")
    fig.colorbar(image, ax=ax, label="Softmax салмағы")
    fig.savefig(out/"attention_example.png"); plt.close(fig)
    fig, ax = plt.subplots(figsize=(10, 3), layout="constrained")
    ax.axis("off")
    labels = ["5 сандық\n3 санаттық", "Feature tokenizer\n8 × 32 + CLS", "3 Transformer\n4 heads · FFN64", "CLS → LayerNorm\nLinear → expm1"]
    for i, label in enumerate(labels):
        xx = .01+i*.25
        ax.add_patch(FancyBboxPatch((xx,.35), .21,.4, boxstyle="round,pad=0.01", facecolor="#eff6ff", edgecolor="#2563eb", transform=ax.transAxes))
        ax.text(xx+.105,.55,label,ha="center",va="center",fontsize=11,transform=ax.transAxes)
        if i<3: ax.annotate("", xy=(xx+.245,.55), xytext=(xx+.215,.55), xycoords="axes fraction", arrowprops={"arrowstyle":"->"})
    ax.text(.5,.12,"Блок: LayerNorm → attention + residual → LayerNorm → GELU FFN + residual",ha="center",fontsize=10,transform=ax.transAxes)
    fig.savefig(out/"deep_architecture.png"); plt.close(fig)


def finalize(root):
    protocol, training, selection = (read(root/name) for name in ("protocol.json", "training_results.json", "selection.json"))
    protocol_hash = digest_json(protocol)
    if protocol["mode"] != "main" or training["protocol_hash"] != protocol_hash or selection["protocol_hash"] != protocol_hash:
        raise ValueError("Main frozen protocol and selection required")
    completed = root/"evaluation/finalization_complete.json"
    if completed.exists():
        previous = read(completed)
        if previous["protocol_hash"] != protocol_hash or previous["selection_sha256"] != sha(root/"selection.json") or previous["results_sha256"] != sha(root/"deploy/results.json"):
            raise ValueError("Completed finalization checksum mismatch")
        for name, expected_hash in read(root/"deploy/results.json")["artifact_sha256"].items():
            if sha(root/"deploy"/name) != expected_hash:
                raise ValueError(f"Completed artifact checksum mismatch: {name}")
        print("Finalization already complete; verified saved hashes without re-evaluating test.")
        return
    expected = {(family, seed) for family in protocol["families"] for seed in protocol["seeds"]}
    rows = training["all_runs"]
    if {(r["family"], r["seed"]) for r in rows} != expected or len(rows) != len(expected):
        raise ValueError("Incomplete neural experiment")
    for name, expected_hash in protocol["source_sha256"].items():
        if sha(ROOT/"ml"/name) != expected_hash:
            raise ValueError(f"Training source changed after freezing: {name}")
    for row in rows:
        specification = protocol["families"][row["family"]]
        if row["model_config"] != specification["model_config"] or row["training_config"] != specification["training_config"] or row["protocol_hash"] != protocol_hash:
            raise ValueError("Run configuration differs from frozen protocol")
        history = root/"runs"/row["family"]/f'seed_{row["seed"]}'/"history.csv"
        if sha(history) != row["history_sha256"]:
            raise ValueError("History differs from completed run")
    primary_rows = [r for r in rows if r["family"] == protocol["primary_family"]]
    chosen = min(primary_rows, key=lambda r: (r["best_validation_mse_standardized_log"], r["seed"]))
    if (selection["family"], selection["seed"], selection["best_checkpoint_sha256"]) != (chosen["family"], chosen["seed"], chosen["best_checkpoint_sha256"]):
        raise ValueError("Deployment selection differs from validation rule")
    if sha(ROOT/"data/data.csv") != protocol["data_sha256"] or sha(ROOT/"artifacts/split_indices.json") != protocol["split_sha256"]:
        raise ValueError("Data/split changed")
    output, evaluation = root/"deploy", root/"evaluation"
    output.mkdir(exist_ok=True); evaluation.mkdir(exist_ok=True)
    lock = {"protocol_hash": protocol_hash, "selection_sha256": sha(root/"selection.json"), "selected_family": chosen["family"], "selected_seed": chosen["seed"]}
    started_file = evaluation/"finalization_started.json"
    if started_file.exists():
        old = read(started_file)
        if any(old[k] != v for k, v in lock.items()):
            raise ValueError("Selection changed after test evaluation began")
    else:
        write(started_file, lock | {"started_at_utc": datetime.now(timezone.utc).isoformat()})
    # Test/calibration prices enter the pipeline for the first time below.
    frame = pd.read_csv(ROOT/"data/data.csv", dtype={"id": str, "group_id": str}).rename(columns=ALIASES)
    source = read(ROOT/"data/metadata.json")
    split = read(ROOT/"artifacts/split_indices.json")
    indices = {name: np.asarray(part["indices"], dtype=int) for name, part in split.items()}
    records = {name: frame.iloc[ix][FEATURES].to_dict("records") for name, ix in indices.items()}
    targets = {name: frame.iloc[ix].price_kzt.to_numpy(float) for name, ix in indices.items()}
    primary = load_run(root, chosen, protocol_hash)
    calibration_predictions = primary.predict_many(records["calibration"], allow_unknown=True)
    radius, rank = conformal_radius(targets["calibration"], calibration_predictions, .8)
    primary.radius_kzt = radius
    fingerprint = deep_fingerprint(primary)
    model_id = "astana-ft-"+fingerprint[:16]
    all_metrics, all_predictions, primary_curves = [], {}, []
    for row in rows:
        predictor = load_run(root, row, protocol_hash)
        prediction = predictor.predict_many(records["test"], allow_unknown=True)
        item = {**row, "test_metrics": metrics(targets["test"], prediction)}
        all_metrics.append(item)
        all_predictions[(row["family"], row["seed"])] = prediction
        pd.DataFrame({"id": frame.iloc[indices["test"]].id.to_numpy(), "group_id": frame.iloc[indices["test"]].group_id.to_numpy(),
                      "actual_kzt": targets["test"], "prediction_kzt": prediction}).to_csv(evaluation/f'{row["family"]}_seed_{row["seed"]}_predictions.csv',index=False)
        if row["family"] == protocol["primary_family"]:
            curves, _ = curve_features(predictor, frame, indices["train"], records["train"])
            primary_curves.append({"seed": row["seed"], "curves": curves})
        print(f'evaluated {row["family"]} seed={row["seed"]}', flush=True)
    write(evaluation/"run_metrics.json", {"protocol_hash": protocol_hash, "runs": all_metrics})
    summary = []
    for family in protocol["families"]:
        cohort = [r for r in all_metrics if r["family"] == family]
        item = {"family": family, "label": LABEL_NAMES[family], "runs": len(cohort), "parameter_count": cohort[0]["parameter_count"]}
        for key, short in (("mae_kzt", "mae"), ("rmse_kzt", "rmse"), ("r2", "r2")):
            values = np.asarray([r["test_metrics"][key] for r in cohort])
            suffix = "_kzt" if short != "r2" else ""
            item[short+"_mean"+suffix], item[short+"_sd"+suffix] = float(values.mean()), float(values.std(ddof=1))
        summary.append(item)
    old_results = read(ROOT/"artifacts/results.json")
    if sha(ROOT/"artifacts/predictions.csv") != old_results["artifact_sha256"]["predictions.csv"] or old_results["data_sha256"] != protocol["data_sha256"]:
        raise ValueError("Historical baseline provenance mismatch")
    if sha(ROOT/"artifacts/split_indices.json") != old_results["artifact_sha256"]["split_indices.json"]:
        raise ValueError("Historical baseline split mismatch")
    legacy = pd.read_csv(ROOT/"artifacts/predictions.csv", dtype={"id": str, "group_id": str})
    if legacy.id.tolist() != frame.iloc[indices["test"]].id.tolist() or not np.allclose(legacy.actual_kzt, targets["test"], rtol=0, atol=1e-8):
        raise ValueError("Historical baseline test rows differ")
    measured = {name: metrics(targets["test"], legacy[name+"_kzt"].to_numpy()) for name in ("median", "ridge", "hgb")}
    prediction_columns = {name+"_kzt": legacy[name+"_kzt"].to_numpy() for name in measured}
    representative_seeds = {}
    for family in protocol["families"]:
        representative = min([r for r in all_metrics if r["family"]==family], key=lambda r:(r["best_validation_mse_standardized_log"],r["seed"]))
        key = METRIC_KEYS.get(family, family)
        measured[key] = representative["test_metrics"]
        prediction_columns[key+"_kzt"] = all_predictions[(family, representative["seed"])]
        representative_seeds[key] = representative["seed"]
    selected_predictions = all_predictions[(chosen["family"], chosen["seed"])]
    lower, upper = np.maximum(0, selected_predictions-radius), selected_predictions+radius
    covered = (targets["test"] >= lower) & (targets["test"] <= upper)
    interval = {"method":"split conformal absolute residual in KZT", "nominal_coverage":.8,"calibration_n":len(calibration_predictions),
                "quantile_rank_one_based":rank,"radius_kzt":radius,"test_n":len(lower),"test_coverage":float(covered.mean()),
                "test_mean_width_kzt":float((upper-lower).mean()),"lower_bound_clipped_at_zero":True,
                "calibration_not_used_for_training_or_selection":True,
                "validity":"Requires exchangeability; grouped residual dependence and future shift can invalidate row-level guarantees"}
    curves, sensitivity = curve_features(primary, frame, indices["train"], records["train"])
    stability = {}
    for name in NUMERIC:
        runs = [{"seed": r["seed"], "effects": r["curves"][name]["effects"]} for r in primary_curves]
        matrix = np.asarray([r["effects"] for r in runs])
        stability[name] = {"edges":curves[name]["edges"],"runs":runs,"mean":matrix.mean(axis=0).tolist(),
                           "sd":matrix.std(axis=0,ddof=1).tolist(),"meaning":"between-fit variability on fixed training support, not confidence interval"}
    diagnostic = gradient_diagnostic(primary, records["train"])
    write(output/"gradient_verification.json", diagnostic)
    write(output/"dale_stability.json", stability)
    write(output/"dale.json", {"model_id":model_id,"features":curves,"equal_width_sensitivity":sensitivity,
                              "metadata":{"reference":"training rows only","causal":False,"method":"first-order original-KZT gradients"}})
    selected_history = pd.read_csv(root/"runs"/chosen["family"]/f'seed_{chosen["seed"]}'/"history.csv")
    selected_history.to_csv(output/"training_history.csv", index=False)
    old_results = read(ROOT/"artifacts/results.json")
    split_metadata = old_results["split"]
    deep = {"selected_family":chosen["family"],"selected_seed":chosen["seed"],"architecture":chosen["model_config"],
            "protocol":{"seeds":protocol["seeds"],"selection":selection["rule"]["seed_rule"],"data_split_reused":True},
            "seed_summary":summary,"training_history":selected_history.to_dict("records"),
            "representative_seeds":representative_seeds,
            "diagnostics":{"gradient_max_scaled_error":diagnostic["max_scaled_error"],
                           "dale_max_abs_center_kzt":max(abs(v["sample_effect_mean_kzt"]) for v in curves.values())}}
    result = {"model_id":model_id,"primary_metric_key":"ft_transformer","executed_at_utc":datetime.now(timezone.utc).isoformat(),
              "seed":chosen["seed"],"data_sha256":protocol["data_sha256"],"source":source,"row_count":len(frame),
              "group_count":frame.group_id.nunique(),"features":FEATURES,"target":"archived seller asking prices in KZT",
              "parameters":protocol["families"],"training":chosen,"metrics":measured,"interval":interval,"split":split_metadata,
              "runtime":training["runtime"] | {"pandas":pd.__version__, "sklearn":sklearn.__version__},"protocol_hash":protocol_hash,"deep_learning":deep,
              "limitations":protocol["limitations"]+old_results["limitations"],
              "classical_baselines":"Original frozen CSV predictions, same train/test/sanitized data; not retuned",
              "dale":{"reference":"training rows only","causal":False,"feature_status":{k:v["status"] for k,v in curves.items()}}}
    metadata = build_metadata(frame, indices["train"], primary.preprocessor, source, model_id)
    metadata.update(checkpoint_format=2, model_name="FT-Transformer-inspired", model_config=chosen["model_config"],
                    architecture="8 feature tokens × 32 + CLS → 3 Transformer blocks (4 heads) → LayerNorm → Linear → expm1",
                    inference_fingerprint=fingerprint, metrics=measured, interval=interval, split=split_metadata,
                    training=chosen, parameters=protocol["families"])
    primary.metadata = metadata
    save_deep_model(output/"model.pt", primary)
    write(output/"metadata.json", metadata)
    shutil.copy2(ROOT/"artifacts/split_indices.json", output/"split_indices.json")
    pd.DataFrame({"id":frame.iloc[indices["test"]].id.to_numpy(),"group_id":frame.iloc[indices["test"]].group_id.to_numpy(),
                  "actual_kzt":targets["test"],**prediction_columns,"interval80_low_kzt":lower,"interval80_high_kzt":upper}).to_csv(output/"predictions.csv",index=False)
    pd.DataFrame({"id":frame.iloc[indices["calibration"]].id.to_numpy(),"actual_kzt":targets["calibration"],"prediction_kzt":calibration_predictions,
                  "absolute_residual_kzt":np.abs(targets["calibration"]-calibration_predictions)}).to_csv(output/"calibration_predictions.csv",index=False)
    # Fixed train-price quartiles, descriptive post-selection error analysis.
    cuts = np.quantile(targets["train"],[.25,.5,.75])
    groups = {"district":frame.iloc[indices["test"]].district.to_numpy(),"train_price_quartile":np.digitize(targets["test"],cuts).astype(str)}
    group_results = {}
    for dimension, labels in groups.items():
        group_results[dimension] = []
        for label in sorted(set(labels)):
            mask = labels==label
            group_metrics = metrics(targets["test"][mask],selected_predictions[mask])
            if mask.sum() < 2 or np.ptp(targets["test"][mask]) == 0 or not np.isfinite(group_metrics["r2"]):
                group_metrics["r2"] = None
            group_results[dimension].append({"group":str(label),"n":int(mask.sum()),**group_metrics,
                                              "coverage":float(covered[mask].mean()),"small_sample":bool(mask.sum()<30)})
    write(output/"error_analysis.json", {"train_price_cuts_kzt":cuts.tolist(),"groups":group_results,"used_for_selection":False})
    encoded = torch.tensor(primary.transform_rows(records["train"][:1]),dtype=torch.float64)
    with torch.no_grad():
        diagnostic_output, attention_weights = primary.model.forward_with_attention(encoded)
    attn = attention_weights[-1][0,0].numpy()
    write(output/"attention_example.json", {"reference_id":frame.iloc[indices["train"][0]].id,"block":3,"head":1,
          "matrix":attn.tolist(),"meaning":"network routing weights for one training object, not causal or feature importance"})
    make_plots(output,result,selected_predictions,targets["test"],selected_history,curves,stability,attn)
    for name in ("deep_models.py","deep_train.py","deep_predictor.py","finalize_deep.py","predictor.py","dale.py"):
        result.setdefault("source_sha256",{})[name]=sha(ROOT/"ml"/name)
    artifact_names = ("model.pt","metadata.json","predictions.csv","calibration_predictions.csv","split_indices.json","dale.json",
                      "gradient_verification.json","dale_stability.json","error_analysis.json","attention_example.json","training_history.csv")
    result["artifact_sha256"] = {name:sha(output/name) for name in artifact_names}
    write(output/"results.json",result)
    restored = load_deep_model(output/"model.pt")
    np.testing.assert_allclose(restored.predict_many(records["test"],allow_unknown=True),selected_predictions,rtol=1e-12)
    write(evaluation/"finalization_complete.json",lock|{"model_id":model_id,"results_sha256":sha(output/"results.json"),"completed_at_utc":datetime.now(timezone.utc).isoformat()})
    print(json.dumps({"model_id":model_id,"metrics":measured,"interval":interval,"selection":selection,"gradient":diagnostic["max_scaled_error"]},ensure_ascii=False,indent=2))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=ROOT/"artifacts_deep_20261125")
    args=parser.parse_args()
    setup_runtime()
    with threadpool_limits(limits=2):
        finalize(args.output.resolve())
