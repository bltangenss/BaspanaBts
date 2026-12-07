"""Extract a completed release and test its real HTTP server with temporary state."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
from http.cookiejar import CookieJar
import json
import os
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import zipfile

from package_deep import PACKAGE_NAME, ROOT, safe_name


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def extract_verified(archive_path, destination):
    """Validate members and manifest before any code from the archive is run."""
    with zipfile.ZipFile(archive_path) as archive:
        members = archive.infolist()
        names = [entry.filename for entry in members]
        require(len(names) == len(set(names)), "Duplicate ZIP paths")
        require(len(names) == len({name.casefold() for name in names}), "Case-colliding ZIP paths are unsafe on Windows")
        require(sum(entry.file_size for entry in members) < 2_000_000_000, "Unexpectedly large package")
        require(len(members) < 10000, "Unexpectedly many package members")
        for entry in members:
            parts = PurePosixPath(entry.filename).parts
            require(len(parts) > 1 and parts[0] == PACKAGE_NAME, "Unexpected ZIP root")
            relative = "/".join(parts[1:])
            require(entry.filename == PACKAGE_NAME + "/" + safe_name(relative), "Noncanonical ZIP path")
            require(not entry.is_dir(), "Release must contain regular files only")
            require((entry.external_attr >> 16) & 0o170000 in (0, 0o100000), "ZIP links are forbidden")
            require((destination / entry.filename).resolve().is_relative_to(destination.resolve()), "Unsafe extraction path")
        manifest = json.loads(archive.read(PACKAGE_NAME + "/manifest.json"))
        require(manifest["package_root"] == PACKAGE_NAME, "Manifest root mismatch")
        expected = {PACKAGE_NAME + "/" + safe_name(item["path"]): item for item in manifest["entries"]}
        require(len(expected) == len(manifest["entries"]), "Duplicate manifest entries")
        require(set(names) == set(expected) | {PACKAGE_NAME + "/manifest.json"}, "Unlisted or missing package files")
        for name, item in expected.items():
            data = archive.read(name)
            require(len(data) == item["bytes"] and hashlib.sha256(data).hexdigest() == item["sha256"], "Manifest checksum mismatch: " + item["path"])
        archive.extractall(destination)
    return destination / PACKAGE_NAME, manifest


class HTTP:
    def __init__(self, base):
        self.base = base
        self.opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(CookieJar()))

    def request(self, path, payload=None, headers=None):
        body = None if payload is None else json.dumps(payload, ensure_ascii=False).encode("utf-8")
        request_headers = dict(headers or {})
        if body is not None:
            request_headers["Content-Type"] = "application/json"
        request = urllib.request.Request(self.base + path, body, request_headers)
        with self.opener.open(request, timeout=15) as response:
            return response.status, {key.lower(): value for key, value in response.headers.items()}, response.read()

    def json(self, path, payload=None, headers=None):
        status, _, data = self.request(path, payload, headers)
        require(status == 200, "HTTP request failed: " + path)
        return json.loads(data)


def server_checks(package, state):
    webapp = package / "webapp"
    active = json.loads((webapp / "active_model.json").read_text(encoding="utf-8"))
    artifact_dir = (webapp / active["artifact_dir"]).resolve()
    require(artifact_dir.is_relative_to(webapp.resolve()), "Active model escaped extracted package")
    require(sha(artifact_dir / "results.json") == active["results_sha256"], "Active research hash mismatch")
    measured = json.loads((artifact_dir / "results.json").read_text(encoding="utf-8"))
    database = state / "isolated.sqlite"
    ready_path = state / "listener.json"
    # The child binds port 0 and keeps that same socket through uvicorn startup.
    # Its PID/port file means no existing user's server can satisfy readiness.
    program = '''import json, os, socket, sys
from pathlib import Path
import uvicorn
listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
listener.bind(("127.0.0.1", 0))
listener.listen(128)
port = listener.getsockname()[1]
os.environ["BASPANA_PORT"] = str(port)
ready = Path(sys.argv[1])
temporary = ready.with_suffix(".tmp")
temporary.write_text(json.dumps({"port": port, "pid": os.getpid()}), encoding="utf-8")
temporary.replace(ready)
server = uvicorn.Server(uvicorn.Config("server:app", host="127.0.0.1", port=port, access_log=False))
try:
    server.run(sockets=[listener])
finally:
    listener.close()
'''
    env = {**os.environ, "BASPANA_DATABASE": str(database), "PYTHONUTF8": "1"}
    env.pop("PYTHONPATH", None)
    env.pop("BASPANA_PORT", None)
    log_path = state / "server.log"
    started = time.monotonic()
    process = None
    try:
        with log_path.open("wb") as log:
            process = subprocess.Popen([sys.executable, "-X", "utf8", "-c", program, str(ready_path)],
                                       cwd=webapp, env=env, stdout=log, stderr=subprocess.STDOUT,
                                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            for _ in range(120):
                require(process.poll() is None, "Extracted server exited before binding")
                if ready_path.is_file():
                    break
                time.sleep(.25)
            else:
                raise TimeoutError("Own server did not bind a temporary port")
            bound = json.loads(ready_path.read_text(encoding="utf-8"))
            require(bound["pid"] == process.pid, "Server readiness PID mismatch")
            base = f'http://127.0.0.1:{bound["port"]}'
            client = HTTP(base)
            for _ in range(180):
                require(process.poll() is None, "Extracted server exited before readiness; temporary log available during failure")
                try:
                    health = client.json("/api/health")
                    if health.get("status") == "ready":
                        break
                except (urllib.error.URLError, TimeoutError, ConnectionError):
                    pass
                time.sleep(.5)
            else:
                raise TimeoutError("Extracted server did not become ready")
            require(process.poll() is None, "Extracted server is not running")
            status, _, page = client.request("/")
            require(status == 200, "Built frontend did not load")
            assets = re.findall(r'(?:src|href)="(/assets/[^\"]+)"', page.decode("utf-8"))
            require(bool(assets), "Built frontend has no assets")
            for asset in assets:
                require(client.request(asset)[0] == 200, "Missing compiled frontend asset")
            require(client.request("/favicon.svg")[0] == 200, "Missing favicon")
            meta, research = client.json("/api/meta"), client.json("/api/research")
            require(meta["model"]["version"] == research["model"]["version"] == measured["model_id"], "HTTP/model version mismatch")
            require(research["model"]["metric_key"] == measured["primary_metric_key"] == "ft_transformer", "Wrong active metric")
            require(research["deep_learning"] == measured["deep_learning"], "HTTP research differs from packaged measurements")
            require(len(research["deep_learning"]["seed_summary"]) == 6, "Missing model families")
            require(sum(row["runs"] for row in research["deep_learning"]["seed_summary"]) == 30, "Incomplete run cohort")
            require(research["deep_learning"]["selected_seed"] == measured["seed"], "Selected seed mismatch")
            cv_path = (webapp / active["cross_validation"]["results_file"]).resolve()
            require(cv_path.is_relative_to(webapp.resolve()), "CV path escaped extracted package")
            require(sha(cv_path) == active["cross_validation"]["results_sha256"], "CV hash mismatch")
            cv = json.loads(cv_path.read_text(encoding="utf-8"))
            require(research["cross_validation"] == {key: cv[key] for key in ("protocol_hash", "pool_rows", "outer_folds", "neural_seeds", "summary", "used_for_deployment_selection")}, "HTTP CV differs from packaged evidence")
            require(cv["used_for_deployment_selection"] is False and len(cv["runs"]) == 30, "Incomplete or selection-changing CV")
            require(client.json("/api/valuations")["total"] == 0, "Smoke database must start empty")
            csrf = client.json("/api/session")["csrf_token"]
            headers = {"Origin": base, "X-CSRF-Token": csrf, "Idempotency-Key": "deep-package-smoke-0001"}
            features = {field["name"]: field["default"] for field in meta["features"]}
            prediction = client.json("/api/predict", {"features": features}, headers)
            replay = client.json("/api/predict", {"features": features}, headers)
            require(prediction == replay, "Prediction retry is not idempotent")
            require(prediction["model_version"] == measured["model_id"], "Prediction version mismatch")
            require(prediction["prediction"]["empirical_coverage"] == measured["interval"]["test_coverage"], "Prediction interval evidence mismatch")
            require(prediction["provenance_status"] == "captured", "Missing prediction provenance")
            saved = client.json("/api/valuations", {"prediction_id": prediction["id"], "title": "Оқшауланған архив тексерісі"}, headers)
            require(client.json("/api/valuations")["total"] == 1, "Save did not persist")
            exported = client.json(f'/api/valuations/{prediction["id"]}/export')
            require(exported == saved, "Export differs from immutable saved record")
            require(exported["prediction"] == prediction["prediction"] and exported["provenance"] == prediction["provenance"], "Save changed prediction evidence")
            for lang in ("kk", "ru"):
                status, headers_out, report = client.request(f'/api/valuations/{prediction["id"]}/report?lang={lang}')
                require(status == 200 and "text/html" in headers_out.get("content-type", ""), "Printable report unavailable")
                text = report.decode("utf-8")
                require(measured["model_id"] in text and "@media print" in text, "Printable report lost model or print style")
            standalone = subprocess.run([sys.executable, "-X", "utf8", "predict.py"],
                                        cwd=package / "exports/trained_model", env=env,
                                        text=True, encoding="utf-8", capture_output=True, timeout=60, check=True,
                                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            exported_model = json.loads(standalone.stdout)
            require(exported_model["model_id"] == measured["model_id"], "Standalone export model differs")
            require(exported_model["features"] == features, "Standalone export default inputs differ")
            require(exported_model["prediction"]["price_kzt"] == prediction["prediction"]["price_kzt"], "Standalone export prediction differs")
            require(sha(package / "exports/dataset/data.csv") == sha(webapp / "data/data.csv"), "Standalone dataset differs")
            require(database.is_file(), "Server did not use the isolated database")
            return {"status": "PASS", "http_server": "real localhost subprocess", "isolated_database": True,
                    "compiled_assets": len(assets), "dataset_rows": meta["dataset"]["count"], "model_id": measured["model_id"],
                    "selected_seed": measured["seed"], "main_runs": 30, "cv_runs": 30, "prediction_kzt": prediction["prediction"]["price_kzt"],
                    "checks": ["manifest", "frontend assets", "API version/research/CV", "prediction", "idempotent retry", "save", "export", "immutable provenance", "KK/RU printable report", "standalone model inference", "standalone dataset identity"],
                    "elapsed_seconds": round(time.monotonic() - started, 3)}
    finally:
        if process is not None:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)
            require(process.poll() is not None, "Own smoke server did not terminate")


def document_input_check(package, interpreter):
    """Use the explicitly supplied document runtime; never pass --build."""
    protected = [*sorted((package / "deliverables").glob("*.docx")),
                 package / "deep_learning_20261125/manuscript_deep.json",
                 package / "deep_learning_20261125/build_result.json"]
    before = {path.relative_to(package).as_posix(): sha(path) for path in protected}
    env = {**os.environ, "PYTHONUTF8": "1", "PYTHONDONTWRITEBYTECODE": "1"}
    env.pop("PYTHONPATH", None)
    outcome = subprocess.run([str(interpreter), "-X", "utf8", "build_deep_documents.py", "--require-cv"],
                             cwd=package, env=env, capture_output=True, text=True, encoding="utf-8", timeout=60, check=True,
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    result = json.loads(outcome.stdout)
    require(result.get("action") == "read_only_input_check" and result.get("ready") is True and result.get("missing") == [], "Extracted document builder has missing inputs")
    after = {path.relative_to(package).as_posix(): sha(path) for path in protected}
    require(before == after, "Read-only document check changed protected outputs")
    return {"status": "PASS", "command": "python -X utf8 build_deep_documents.py --require-cv", "missing": [],
            "protected_outputs_unchanged": after, "documents_rebuilt": False, "runtime": "explicitly supplied document Python"}


def notebook_check(package):
    """Execute only the extracted notebook and retain evidence in its temp copy."""
    work = package / "deep_learning_20261125"
    original = json.loads((work / "notebook_execution.json").read_text(encoding="utf-8"))
    webapp = package / "webapp"
    protected = {}
    for name in original["input_sha256"]:
        path = (webapp / name).resolve()
        require(path.is_relative_to(webapp.resolve()), "Notebook input path escaped extracted bundle")
        protected[name] = sha(path)
    source_notebook_sha256 = sha(work / "Baspana_Deep_Learning.ipynb")
    env = {**os.environ, "PYTHONUTF8": "1", "PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2"}
    env.pop("PYTHONPATH", None)
    env.pop("BASPANA_DATABASE", None)
    subprocess.run([sys.executable, "-X", "utf8", "execute_notebook.py", "--require-results"],
                   cwd=work, env=env, capture_output=True, text=True, encoding="utf-8", timeout=180, check=True,
                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    executed = json.loads((work / "notebook_execution.json").read_text(encoding="utf-8"))
    cells, guards = executed["cells"], executed["guards"]
    require(executed["status"] == "PASS" and len(cells) == executed["expected_code_cells"] == 16 and all(cell["status"] == "PASS" for cell in cells), "Extracted notebook did not pass all sixteen cells")
    require(guards["completed_main_runs"] == 30 and guards["dale_status"] == "ok" and
            all(guards[key] for key in ("final_results_loaded", "deployment_checkpoint_loaded", "finite_difference_checked", "cv_summary_loaded")), "Extracted notebook skipped required scientific results")
    require(executed["full_training_invoked"] is False and executed["test_predictions_recomputed"] is False, "Notebook unexpectedly trained or re-evaluated holdout")
    require(executed["executed_notebook_sha256"] == sha(work / "Baspana_Deep_Learning.ipynb"), "Executed notebook evidence hash mismatch")
    require(all(sha(webapp / name) == expected for name, expected in protected.items()), "Notebook changed protected model/data inputs")
    return {"status": "PASS", "command": "python -X utf8 execute_notebook.py --require-results", "passed_cells": len(cells),
            "failed_cells": 0, "guards": guards, "seconds": executed["seconds"], "model_id": executed["model_id"],
            "source_notebook_sha256": source_notebook_sha256, "executed_notebook_sha256": executed["executed_notebook_sha256"],
            "protected_inputs_unchanged": protected, "outputs_written_only_to_extracted_temporary_copy": True,
            "full_training_invoked": False, "test_predictions_recomputed": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--report", type=Path, help="Optional JSON evidence path; no cookies, database contents or local absolute paths")
    parser.add_argument("--documents-python", type=Path, help="Bundled document Python for an additional read-only builder input check")
    args = parser.parse_args()
    archive_path = args.archive.resolve()
    report = {"checked_at_utc": datetime.now(timezone.utc).isoformat(), "archive_name": archive_path.name,
              "archive_sha256": sha(archive_path), "status": "FAIL", "not_tested": ["Installing dependencies on a different computer", "Public deployment"]}
    try:
        with tempfile.TemporaryDirectory(prefix="baspana-deep-smoke-") as temporary:
            destination = Path(temporary)
            package, manifest = extract_verified(archive_path, destination)
            report["manifest_entries_verified"] = len(manifest["entries"])
            state = destination / "isolated_state"
            state.mkdir()
            report["checks"] = server_checks(package, state)
            report["own_server_terminated"] = True
            report["notebook"] = notebook_check(package)
            if args.documents_python:
                report["document_inputs"] = document_input_check(package, args.documents_python)
            else:
                report["document_inputs"] = {"status": "NOT_RUN", "reason": "Supply --documents-python for the read-only document builder check"}
            report["status"] = "PASS"
    except Exception as error:
        # Do not persist server logs or secrets to the release evidence.
        report["failure_type"] = type(error).__name__
        report["failure"] = str(error).replace(str(ROOT), "<COURSE>")
        raise
    finally:
        if args.report:
            args.report.parent.mkdir(parents=True, exist_ok=True)
            args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
