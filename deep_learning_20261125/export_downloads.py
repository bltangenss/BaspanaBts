"""Create standalone downloads only from the full release that passed its smoke.

Payload bytes are copied from the verified main ZIP, never regenerated here.
No training, held-out evaluation, web server or database is used.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

HERE = Path(__file__).resolve().parent
COURSE = HERE.parent
WEB = COURSE / "webapp"
sys.path.insert(0, str(COURSE))
from package_deep import FIXED_ZIP_TIME, PACKAGE_NAME, safe_name


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def encoded(value):
    return (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def main_payloads(archive_path, smoke_path):
    main_hash = sha(archive_path)
    smoke = read(smoke_path)
    require(smoke.get("status") == "PASS" and smoke.get("checks", {}).get("status") == "PASS", "Full release smoke has not passed")
    require(smoke.get("archive_sha256") == main_hash and smoke.get("own_server_terminated") is True, "Smoke evidence does not certify this archive")
    with zipfile.ZipFile(archive_path) as archive:
        names = archive.namelist()
        require(len(names) == len(set(names)) == len({name.casefold() for name in names}), "Duplicate main ZIP entries")
        manifest = json.loads(archive.read(PACKAGE_NAME + "/manifest.json"))
        require(manifest.get("package_root") == PACKAGE_NAME, "Wrong main package root")
        entries = {safe_name(item["path"]): item for item in manifest["entries"]}
        require(len(entries) == len(manifest["entries"]), "Duplicate main manifest paths")
        require(set(names) == {PACKAGE_NAME + "/" + name for name in entries} | {PACKAGE_NAME + "/manifest.json"}, "Main ZIP contains missing/unlisted files")

        def checked(name):
            item = entries[name]
            data = archive.read(PACKAGE_NAME + "/" + name)
            require(len(data) == item["bytes"] and hashlib.sha256(data).hexdigest() == item["sha256"], "Main manifest checksum mismatch: " + name)
            return data

        bundles = {}
        for subtree in ("dataset", "trained_model"):
            prefix = "exports/" + subtree + "/"
            bundles[subtree] = {safe_name(name[len(prefix):]): checked(name) for name in entries if name.startswith(prefix)}
            require(bool(bundles[subtree]), "Standalone subtree is absent: " + subtree)
            require("manifest.json" not in bundles[subtree], "Export payload cannot shadow its manifest")
        example_name = "deep_learning_20261125/example_prediction.json"
        example = json.loads(checked(example_name))
        require(example == read(HERE / "example_prediction.json"), "Local illustrative example differs from the sealed release")
    return main_hash, bundles, example


def write_export(path, package_root, subtree, payload, main_hash):
    require(not path.exists(), "Refusing to overwrite existing standalone archive: " + path.name)
    temporary = path.with_suffix(".zip.tmp")
    require(not temporary.exists(), "Temporary output already exists: " + temporary.name)
    manifest = {"schema_version": 1, "release": "2026-11-25", "package_root": package_root,
                "source_main_archive_sha256": main_hash, "source_subtree": "exports/" + subtree,
                "payload_policy": "Exact bytes from the verified main ZIP; this manifest excludes itself", "entries": []}
    try:
        with zipfile.ZipFile(temporary, "w") as archive:
            def write(name, data):
                member = zipfile.ZipInfo(package_root + "/" + safe_name(name), FIXED_ZIP_TIME)
                member.create_system = 3
                member.external_attr = 0o100644 << 16
                member.compress_type = zipfile.ZIP_DEFLATED
                archive.writestr(member, data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
            for name, data in sorted(payload.items()):
                write(name, data)
                manifest["entries"].append({"path": name, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()})
            write("manifest.json", encoded(manifest))
        with zipfile.ZipFile(temporary) as archive:
            require(archive.testzip() is None, "Standalone ZIP CRC failed")
        temporary.replace(path)
    except BaseException:
        if temporary.is_file():
            temporary.unlink()
        raise
    return manifest


def extract_export(path, destination, package_root, main_hash):
    with zipfile.ZipFile(path) as archive:
        members = archive.infolist()
        names = [item.filename for item in members]
        require(len(names) == len(set(names)) == len({name.casefold() for name in names}), "Duplicate standalone ZIP paths")
        require(sum(item.file_size for item in members) < 1_000_000_000, "Unexpected standalone archive size")
        manifest = json.loads(archive.read(package_root + "/manifest.json"))
        require(manifest["package_root"] == package_root and manifest["source_main_archive_sha256"] == main_hash, "Standalone manifest identity mismatch")
        entries = {safe_name(item["path"]): item for item in manifest["entries"]}
        require(len(entries) == len(manifest["entries"]), "Duplicate standalone manifest entries")
        require(set(names) == {package_root + "/" + name for name in entries} | {package_root + "/manifest.json"}, "Unlisted standalone file")
        for member in members:
            require(not member.is_dir() and (member.external_attr >> 16) & 0o170000 in (0, 0o100000), "Only regular export files are allowed")
            require((destination / member.filename).resolve().is_relative_to(destination.resolve()), "Unsafe standalone extraction path")
        for name, item in entries.items():
            data = archive.read(package_root + "/" + name)
            require(len(data) == item["bytes"] and hashlib.sha256(data).hexdigest() == item["sha256"], "Standalone payload checksum mismatch: " + name)
        archive.extractall(destination)
    return destination / package_root, len(entries)


def smoke_exports(paths, main_hash, example):
    cache = (WEB / ".cache").resolve()
    require(cache.is_relative_to(WEB.resolve()) and cache != WEB.resolve(), "Temporary cache must stay inside webapp")
    cache.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="download-export-smoke-", dir=cache) as temporary:
        destination = Path(temporary).resolve()
        require(destination.is_relative_to(cache), "Temporary directory escaped verified cache")
        dataset, dataset_entries = extract_export(paths["dataset"], destination, "Baspana_Dataset", main_hash)
        model, model_entries = extract_export(paths["trained_model"], destination, "Baspana_Trained_Model", main_hash)
        metadata = read(dataset / "metadata.json")
        require(sha(dataset / "data.csv") == metadata["sanitized_sha256"], "Dataset content differs from provenance")
        with (dataset / "data.csv").open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            rows = list(reader)
            columns = reader.fieldnames
        require(len(rows) == metadata["retained_rows"] == 3574, "Wrong standalone row count")
        require(len({row["group_id"] for row in rows}) == metadata["group_count"], "Wrong standalone group count")
        require(columns == metadata["columns"], "Standalone dataset schema mismatch")
        model_metadata = read(model / "metadata.json")
        require(model_metadata["source"] == metadata, "Model and dataset provenance differ")
        require(sha(model / "model.pt") == example["checkpoint_sha256"], "Standalone model differs from illustrative example")
        features_path = destination / "illustrative_features.json"
        features_path.write_bytes(encoded(example["features"]))
        env = {**os.environ, "PYTHONUTF8": "1", "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2"}
        env.pop("PYTHONPATH", None)
        env.pop("BASPANA_DATABASE", None)
        prediction = subprocess.run([sys.executable, "-X", "utf8", "predict.py", "--features", str(features_path)],
                                    cwd=model, env=env, capture_output=True, text=True, encoding="utf-8", timeout=60, check=True,
                                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        actual = json.loads(prediction.stdout)
        require(actual["features"] == example["features"], "Standalone model used different inputs")
        require(actual["model_id"] == model_metadata["model_id"] == example["model_version"], "Standalone inference version mismatch")
        expected_price = example["prediction"]["price_kzt"]
        require(math.isclose(expected_price, 43_010_448.11202123, rel_tol=0, abs_tol=1e-6), "Frozen release example changed; review before export")
        require(math.isclose(actual["prediction"]["price_kzt"], expected_price, rel_tol=0, abs_tol=1e-6), "Standalone inference price mismatch")
        for name in ("interval80_low_kzt", "interval80_high_kzt"):
            require(math.isclose(actual["prediction"][name], example["prediction"][name], rel_tol=0, abs_tol=1e-6), "Standalone interval mismatch")
        require(not list(destination.rglob("*.sqlite")) and not list(destination.rglob("*.db")), "Standalone smoke unexpectedly created database state")
        return {"status": "PASS", "model_id": actual["model_id"], "prediction_kzt": actual["prediction"]["price_kzt"],
                "illustrative_input_not_transaction": True, "dataset_rows": len(rows), "dataset_groups": metadata["group_count"],
                "dataset_sha256": metadata["sanitized_sha256"], "verified_manifest_entries": {"dataset": dataset_entries, "trained_model": model_entries},
                "checks": ["main manifest SHA256", "exact payload bytes", "standalone manifests", "dataset schema/count/hash/provenance",
                           "model checkpoint identity", "isolated exported predict.py", "model ID/price/interval against frozen example", "no database created"],
                "training_or_test_evaluation_performed": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=COURSE / "releases/Baspana_Deep_Learning_20261125.zip")
    parser.add_argument("--smoke-report", type=Path, default=HERE / "package_smoke.json")
    parser.add_argument("--output-dir", type=Path, default=COURSE / "releases")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    require(output.is_relative_to(COURSE.resolve()), "Export destinations must stay inside the coursework")
    paths = {"dataset": output / "Baspana_Dataset_20261125.zip", "trained_model": output / "Baspana_Trained_Model_20261125.zip"}
    require(not any(path.exists() for path in paths.values()), "Standalone archives already exist; refusing to overwrite")
    main_hash, payloads, example = main_payloads(args.archive.resolve(), args.smoke_report.resolve())
    output.mkdir(parents=True, exist_ok=True)
    report = {"created_at_utc": datetime.now(timezone.utc).isoformat(), "status": "FAIL", "source_main_archive_sha256": main_hash,
              "source_main_archive": args.archive.name, "archives": {}, "not_tested": ["Dependency installation on another computer"]}
    try:
        for subtree, package_root in (("dataset", "Baspana_Dataset"), ("trained_model", "Baspana_Trained_Model")):
            manifest = write_export(paths[subtree], package_root, subtree, payloads[subtree], main_hash)
            report["archives"][subtree] = {"path": paths[subtree].relative_to(COURSE).as_posix(), "bytes": paths[subtree].stat().st_size,
                                           "sha256": sha(paths[subtree]), "payload_files": len(manifest["entries"])}
        report["smoke"] = smoke_exports(paths, main_hash, example)
        report["status"] = "PASS"
    except Exception as error:
        report["failure_type"] = type(error).__name__
        report["failure"] = str(error).replace(str(COURSE), "<COURSE>")
        raise
    finally:
        # Sidecar only: including this in the already sealed main ZIP is recursive.
        (HERE / "download_exports.json").write_bytes(encoded(report))
        print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
