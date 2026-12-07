"""Independent read-only audit of paired-image research and deployed inference.

The audit never trains a model, changes a split, or modifies a checkpoint.
Only its own JSON report is written. All figures are derived from saved results.
"""
from __future__ import annotations

from pathlib import Path
import csv
import hashlib
import io
import json
import sys
import time
from datetime import datetime, timezone

import numpy as np
from PIL import Image

WORK = Path(__file__).resolve().parent
WEB = WORK.parent / "webapp"
DATA = WEB / "data/photo_bishkek"
ARTIFACTS = WEB / "artifacts_photo_20261125"
sys.path.insert(0, str(WEB))
CHECKS = []


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check(name, condition, detail=None):
    CHECKS.append({"name": name, "status": "PASS" if bool(condition) else "FAIL", "detail": detail})
    if not condition:
        raise AssertionError(name)


def metric(actual, predicted):
    actual, predicted = np.asarray(actual, dtype=np.float64), np.asarray(predicted, dtype=np.float64)
    error = predicted - actual
    return {"mae": float(np.abs(error).mean()), "rmse": float(np.sqrt(np.square(error).mean())),
            "r2": float(1 - np.square(error).sum() / np.square(actual - actual.mean()).sum())}


def data_audit():
    manifest, records = read(DATA / "manifest.json"), read(DATA / "records.json")
    check("frozen_records_hash", sha(DATA / "records.json") == manifest["records_sha256"])
    check("source_revision", manifest["revision"] == "1e2df194144ce70989a5bb174a589ebe941cb90d")
    check("source_metadata_hash", manifest["source_sha256"] == "87588a8a63b2282e665dcf6a020fb1c02d104371263c3e79f32e642a1592e8b0")
    check("honest_market_currency", manifest["city"] == "Bishkek" and manifest["currency"] == "USD")
    check("row_count", len(records) == manifest["rows"])
    check("unique_record_ids", len({r["id"] for r in records}) == len(records))
    check("unique_canonical_property_ids", len({r["source_id"] for r in records}) == len(records)
          and all("?" not in r["source_id"] and "#" not in r["source_id"] for r in records))
    check("no_personal_metadata", all(not ({"address", "url", "description", "latitude", "longitude", "phone", "seller_type"} & set(r)) for r in records))
    sets = {split: {r["group_id"] for r in records if r["split"] == split} for split in ("train", "validation", "test")}
    for first, second in (("train", "validation"), ("train", "test"), ("validation", "test")):
        check(f"group_disjoint_{first}_{second}", not sets[first] & sets[second])
    check("all_split_counts", {split: sum(r["split"] == split for r in records) for split in sets} == manifest["split_counts"])
    check("all_group_count", len(set().union(*sets.values())) == manifest["groups"])
    decoded, image_paths = [], []
    for row in records:
        path = (DATA / row["image_path"]).resolve()
        check("image_" + row["id"], path.is_relative_to(DATA.resolve()) and path.is_file() and sha(path) == row["image_sha256"])
        with Image.open(path) as im:
            im.load()
            check("pixels_" + row["id"], im.format == "JPEG" and im.mode == "RGB" and min(im.size) >= 64 and max(im.size) <= 512 and not im.getexif())
            decoded.append(hashlib.sha256(im.tobytes()).hexdigest())
        image_paths.append(path)
    # Independently check that exact source/pixel repeats and the declared
    # pre-JPEG dHash-neighbour relation never cross an assigned split.
    for field, values in (("source_image_sha256", [r["source_image_sha256"] for r in records]),
                          ("pixel_sha256", [r["pixel_sha256"] for r in records]),
                          ("decoded_stored_pixels", decoded)):
        owner = {}
        for row, value in zip(records, values):
            check("duplicate_" + field + "_" + row["id"], value not in owner or owner[value] == row["split"])
            owner[value] = row["split"]
    dhash = [int(r["dhash"], 16) for r in records]
    bad = [(records[i]["id"], records[j]["id"]) for i in range(len(records)) for j in range(i)
           if records[i]["split"] != records[j]["split"] and (dhash[i] ^ dhash[j]).bit_count() <= 3]
    check("perceptual_neighbours_do_not_cross_splits", not bad)
    return manifest, records, image_paths


def scientific_audit(records, paths):
    import torch
    from ml.photo_model import FEATURES, PhotoPredictor, FusionRegressor, image_tensor
    torch.set_num_threads(2)
    bundle, protocol, results, selection = [read(ARTIFACTS / name) for name in
                                           ("bundle.json", "protocol.json", "results.json", "selection.json")]
    for filename, expected in bundle["artifact_sha256"].items():
        check("bundle_" + filename, sha(ARTIFACTS / filename) == expected)
    for filename, expected in protocol["source_sha256"].items():
        check("source_" + filename, sha(WEB / "ml" / filename) == expected)
    for key, path in (("data_sha256", DATA / "records.json"), ("data_manifest_sha256", DATA / "manifest.json"),
                      ("preparation_plan_sha256", DATA / "preparation_plan.json"), ("encoder_sha256", ARTIFACTS / "encoder.pt"),
                      ("embeddings_sha256", ARTIFACTS / "embeddings.npy")):
        check(key, sha(path) == protocol[key])
    check("protocol_seal", results["protocol_sha256"] == selection["protocol_sha256"] == sha(ARTIFACTS / "protocol.json"))
    check("selection_seal", results["selection_sha256"] == sha(ARTIFACTS / "selection.json"))
    check("selection_before_test", selection["frozen_at_utc"] <= results["evaluated_at_utc"] and selection["test_used_for_selection"] is False)
    check("expected_runs", protocol["families"] == ["multimodal", "tabular"] and protocol["seeds"] == [42, 43, 44]
          and len(results["runs"]) == 6)
    predictor = PhotoPredictor(ARTIFACTS)
    check("cnn_frozen", not any(p.requires_grad for p in predictor.encoder.parameters()) and not predictor.encoder.training)
    embeddings = np.load(ARTIFACTS / "embeddings.npy", allow_pickle=False)
    check("embedding_dimensions", embeddings.shape == (len(records), 576) and np.isfinite(embeddings).all())
    recomputed = []
    with torch.inference_mode():
        for start in range(0, len(paths), 24):
            batch = torch.stack([image_tensor(path.read_bytes()) for path in paths[start:start + 24]])
            recomputed.append(predictor.encoder(batch).numpy())
    recomputed = np.concatenate(recomputed)
    discrepancy = float(np.max(np.abs(recomputed - embeddings)))
    check("all_embeddings_recomputed_from_real_images", np.allclose(recomputed, embeddings, rtol=1e-5, atol=2e-5), discrepancy)
    train = np.array([i for i, r in enumerate(records) if r["split"] == "train"])
    validation = np.array([i for i, r in enumerate(records) if r["split"] == "validation"])
    test = np.array([i for i, r in enumerate(records) if r["split"] == "test"])
    tab = np.array([[r[f] for f in FEATURES] for r in records], dtype=np.float32)
    prices = np.array([r["price_usd"] for r in records], dtype=np.float64)
    p = predictor.preprocessor
    check("preprocessor_checkpoint_protocol", p == protocol["preprocessor"])
    for kind, values in (("tab", tab), ("image", recomputed)):
        mean, std = values[train].mean(axis=0), values[train].std(axis=0)
        std[std < 1e-6] = 1
        check(kind + "_mean_train_only", np.allclose(mean, p[kind + "_mean"], rtol=1e-5, atol=1e-6))
        check(kind + "_scale_train_only", np.allclose(std, p[kind + "_scale"], rtol=1e-5, atol=1e-6))
    check("target_mean_train_only", abs(np.log1p(prices[train]).mean() - p["target_mean"]) < 1e-12)
    check("target_scale_train_only", abs(np.log1p(prices[train]).std() - p["target_scale"]) < 1e-12)
    # Preserve trainer's float32 arithmetic for direct checkpoint replay.
    x = torch.tensor((tab - np.asarray(p["tab_mean"], dtype=np.float32)) / np.asarray(p["tab_scale"], dtype=np.float32))
    e = torch.tensor((embeddings - np.asarray(p["image_mean"], dtype=np.float32)) / np.asarray(p["image_scale"], dtype=np.float32))
    selected_models, all_metrics = {}, {}
    for family in protocol["families"]:
        summaries = []
        for seed in protocol["seeds"]:
            directory = ARTIFACTS / "runs" / family / f"seed_{seed}"
            summary = read(directory / "summary.json")
            summaries.append(summary)
            label = f"{family}_{seed}"
            check(label + "_checkpoint_sha", sha(directory / "best.pt") == summary["checkpoint_sha256"])
            check(label + "_history_sha", sha(directory / "history.csv") == summary["history_sha256"])
            history = list(csv.DictReader((directory / "history.csv").open(encoding="utf-8")))
            best, epoch = float("inf"), None
            for row in history:
                if float(row["validation_mse"]) < best - protocol["training"]["min_delta"]:
                    best, epoch = float(row["validation_mse"]), int(row["epoch"])
            check(label + "_validation_epoch", epoch == summary["best_epoch"] and abs(best - summary["validation_loss"]) < 1e-12)
            checkpoint = torch.load(directory / "best.pt", map_location="cpu", weights_only=True)
            check(label + "_checkpoint_protocol", checkpoint["protocol_sha256"] == sha(ARTIFACTS / "protocol.json") and checkpoint["preprocessor"] == p)
            model = FusionRegressor(family == "multimodal").eval()
            model.load_state_dict(checkpoint["state_dict"])
            with torch.inference_mode():
                pred = torch.expm1(model(x[test], e[test]) * p["target_scale"] + p["target_mean"]).numpy().astype(float)
                yv = torch.tensor((np.log1p(prices[validation]) - p["target_mean"]) / p["target_scale"], dtype=torch.float32)
                vl = float(torch.nn.functional.mse_loss(model(x[validation], e[validation]), yv))
            check(label + "_validation_reloaded", abs(vl - best) < 1e-7)
            csv_rows = list(csv.DictReader((directory / "test_predictions.csv").open(encoding="utf-8")))
            check(label + "_test_identity", [r["id"] for r in csv_rows] == [records[i]["id"] for i in test]
                  and [r["group_id"] for r in csv_rows] == [records[i]["group_id"] for i in test])
            check(label + "_test_actual", np.array_equal([float(r["actual_usd"]) for r in csv_rows], prices[test]))
            check(label + "_test_reloaded", np.allclose([float(r["predicted_usd"]) for r in csv_rows], pred, rtol=0, atol=1e-6))
            evidence = next(r for r in results["runs"] if r["model"] == family and r["seed"] == seed)
            check(label + "_test_csv_sha", sha(directory / "test_predictions.csv") == evidence["predictions_sha256"])
            measured = metric(prices[test], pred)
            for ours, theirs in (("mae", "mae_usd"), ("rmse", "rmse_usd"), ("r2", "r2")):
                check(label + "_" + ours, np.isclose(measured[ours], evidence[theirs], rtol=1e-12, atol=1e-8))
            all_metrics[(family, seed)] = measured
            if seed == selection["selected"][family]["seed"]:
                selected_models[family] = model
        chosen = min(summaries, key=lambda r: (r["validation_loss"], r["seed"]))
        check(family + "_seed_selection", chosen == selection["selected"][family])
        ui = next(r for r in results["metrics"] if r["model"] == family)
        measured = all_metrics[(family, chosen["seed"])]
        check(family + "_displayed_selected_metrics", all(np.isclose(measured[a], ui[b], rtol=1e-12, atol=1e-8)
              for a, b in (("mae", "mae_usd"), ("rmse", "rmse_usd"), ("r2", "r2"))))
        deployed = predictor.model if family == "multimodal" else predictor.tabular
        check(family + "_deployed_selected_weights", all(torch.equal(value, deployed.state_dict()[name])
              for name, value in selected_models[family].state_dict().items()))
        evidence = next(r for r in results["seed_summary"] if r["model"] == family)
        for ours, theirs in (("mae", "mae_usd"), ("rmse", "rmse_usd"), ("r2", "r2")):
            values = [all_metrics[(family, s)][ours] for s in protocol["seeds"]]
            check(family + "_seed_mean_" + ours, np.isclose(np.mean(values), evidence[theirs]["mean"], rtol=1e-12))
            check(family + "_seed_sd_" + ours, np.isclose(np.std(values, ddof=1), evidence[theirs]["sd"], rtol=1e-12))
    # A recorded reliance experiment is independently replayed, not reselected.
    for row in results["photo_shuffle"]["runs"]:
        perm = np.random.default_rng(row["permutation_seed"]).permutation(len(test))
        with torch.inference_mode():
            pred = torch.expm1(selected_models["multimodal"](x[test], e[test[perm]]) * p["target_scale"] + p["target_mean"]).numpy().astype(float)
        measured = metric(prices[test], pred)
        check("image_shuffle_" + str(row["permutation_seed"]), all(np.isclose(measured[a], row[b], rtol=1e-12, atol=1e-8)
              for a, b in (("mae", "mae_usd"), ("rmse", "rmse_usd"), ("r2", "r2"))))
    example_ids = results["fixed_fields_photo_swap"]["record_ids"]
    visual = read(WORK / "example_visual_review.json")
    check("examples_preselected_for_privacy", example_ids == [r["id"] for r in visual["accepted"]]
          and visual["reviewed_at_utc"] <= protocol["created_at_utc"])
    example_indices = [next(i for i, r in enumerate(records) if r["id"] == rid) for rid in example_ids]
    check("counterfactual_examples_heldout", all(i in test for i in example_indices))
    features = {f: records[example_indices[0]][f] for f in FEATURES}
    a, b = [paths[i].read_bytes() for i in example_indices]
    pa, pb = predictor.predict(a, features), predictor.predict(b, features)
    check("real_pixel_photo_effect", abs(pa["price_usd"] - pb["price_usd"]) > .01,
          {"same_features": features, "first_price_usd": pa["price_usd"], "second_price_usd": pb["price_usd"]})
    check("tabular_invariant_to_photo", pa["tabular_price_usd"] == pb["tabular_price_usd"])
    check("input_bytes_bound_to_hash", pa["photo_sha256"] == hashlib.sha256(a).hexdigest() and pb["photo_sha256"] == hashlib.sha256(b).hexdigest())
    check("repeat_same_pixels_stable", predictor.predict(bytes(a), dict(features)) == pa)
    check("reported_photo_swap", np.allclose([pa["price_usd"], pb["price_usd"]], results["fixed_fields_photo_swap"]["prices_usd"], rtol=1e-5, atol=.1))
    check("model_identifier_checkpoint", results["model_id"] == "bishkek-photo-" + sha(ARTIFACTS / "model.pt")[:16]
          and results["model_id"] == predictor.metadata["model_id"] == bundle["model_id"])
    for example in predictor.metadata["examples"]:
        index = next(i for i, r in enumerate(records) if r["id"] == example["source_record_id"])
        check("example_in_test_" + example["id"], index in test)
        check("example_true_bytes_" + example["id"], sha(predictor.example_path(example["id"])) == records[index]["image_sha256"])
    # No file name/path is accepted by predict(); its image branch derives only
    # tensors from bytes. Inspect this alongside the actual swap/repeat tests.
    import inspect
    signature = list(inspect.signature(PhotoPredictor.predict).parameters)
    check("runtime_has_no_filename_or_listing_id_input", signature == ["self", "image_bytes", "features"])
    return {"rows": len(records), "recomputed_real_image_embeddings": len(paths), "reloaded_heads": 6,
            "model_id": results["model_id"], "fixed_features_photo_change_usd": abs(pa["price_usd"] - pb["price_usd"]),
            "cnn_is_frozen_transfer_learning": True}


def main():
    started = time.perf_counter()
    report = {"status": "FAIL", "started_at_utc": datetime.now(timezone.utc).isoformat(),
              "command": "python -X utf8 audit_photo_results.py", "training_performed": False,
              "sources": {"dataset": "https://huggingface.co/datasets/raimbekovm/bishkek-real-estate",
                          "pinned_revision": "1e2df194144ce70989a5bb174a589ebe941cb90d",
                          "dataset_license": "CC-BY-4.0 declared by Murat Raimbekov; photograph ownership not independently verified",
                          "attribution": "Murat Raimbekov (2026), Bishkek Real Estate Dataset, HuggingFace",
                          "cnn_paper": "Andrew Howard et al. (2019), Searching for MobileNetV3, ICCV 2019; https://arxiv.org/abs/1905.02244",
                          "dataset_discovery_evidence": "dataset_discovery.json"},
              "limits": ["Perceptual grouping is heuristic, not a guarantee of unique real properties.",
                         "Pixel hashes/dHash used for grouping were recorded before JPEG re-encoding; all stored-image hashes and actual CNN embeddings are independently verified.",
                         "Numerical photo reliance is not proof that images improve future-market accuracy."]}
    try:
        manifest, records, paths = data_audit()
        report["summary"] = scientific_audit(records, paths)
        report["artifact_sha256"] = read(ARTIFACTS / "bundle.json")["artifact_sha256"]
        report["bundle_sha256"] = sha(ARTIFACTS / "bundle.json")
        report["protocol_sha256"] = sha(ARTIFACTS / "protocol.json")
        report["records_sha256"] = sha(DATA / "records.json")
        report["audit_source_sha256"] = sha(Path(__file__))
        report["status"] = "PASS"
    except Exception as error:
        report["failure"] = {"type": type(error).__name__, "message": str(error)}
        raise
    finally:
        report.update(checks=CHECKS, passed=sum(r["status"] == "PASS" for r in CHECKS),
                      failed=sum(r["status"] == "FAIL" for r in CHECKS), seconds=time.perf_counter() - started,
                      completed_at_utc=datetime.now(timezone.utc).isoformat())
        (WORK / "audit_photo_results.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({k: v for k, v in report.items() if k != "checks"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

