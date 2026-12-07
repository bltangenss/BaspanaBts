"""Execute the educational notebook without Jupyter and record each code cell.

From this directory, after installing ../webapp/requirements.txt:
    python -X utf8 execute_notebook.py --require-results

Only notebook outputs and notebook_execution.json are written. Training and
test evaluation are deliberately not invoked. --require-results rejects an
otherwise successful walkthrough when final trained-model/CV branches skipped.
"""
from __future__ import annotations

import argparse
import base64
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import time
import traceback


HERE = Path(__file__).resolve().parent


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def execute(require_results=False):
    path = HERE / "Baspana_Deep_Learning.ipynb"
    notebook = json.loads(path.read_text(encoding="utf-8"))
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            cell["outputs"] = []
            cell["execution_count"] = None
    started = datetime.now(timezone.utc).isoformat()
    clock_start = time.perf_counter()
    namespace = {"__name__": "__main__"}
    report = {"command": "python -X utf8 execute_notebook.py" + (" --require-results" if require_results else ""),
              "started_at_utc": started, "python": platform.python_version(), "notebook": path.name,
              "expected_code_cells": sum(cell["cell_type"] == "code" for cell in notebook["cells"]),
              "full_training_invoked": False, "test_predictions_recomputed": False, "cells": []}
    execution = 0
    failure = None
    old_cwd = Path.cwd()
    # Notebook discovery works both in the repository and the portable ZIP.
    os.chdir(HERE)
    try:
        for cell in notebook["cells"]:
            if cell["cell_type"] != "code":
                continue
            execution += 1
            source = "".join(cell["source"])
            cell["outputs"] = []
            cell["execution_count"] = execution
            stdout, stderr = io.StringIO(), io.StringIO()

            def display(value, raw=False):
                if raw:
                    mime = value
                elif hasattr(value, "_repr_html_"):
                    mime = {"text/plain": value.to_string(index=False), "text/html": value._repr_html_()}
                elif hasattr(value, "_repr_png_"):
                    image = value._repr_png_()
                    mime = {"image/png": base64.b64encode(image).decode("ascii") if isinstance(image, bytes) else image}
                else:
                    mime = {"text/plain": repr(value)}
                cell["outputs"].append({"output_type": "display_data", "metadata": {}, "data": mime})

            namespace["display"] = display
            cell_start = time.perf_counter()
            try:
                with redirect_stdout(stdout), redirect_stderr(stderr):
                    exec(compile(source, f'{path.name}#{cell["id"]}', "exec"), namespace)
                status = "PASS"
            except Exception as error:
                status = "FAIL"
                failure = f'{cell["id"]}: {type(error).__name__}: {error}'
                cell["outputs"].append({"output_type": "error", "ename": type(error).__name__,
                                        "evalue": str(error), "traceback": traceback.format_exc().splitlines()})
            for name, buffer in (("stdout", stdout), ("stderr", stderr)):
                if buffer.getvalue():
                    cell["outputs"].insert(0, {"output_type": "stream", "name": name, "text": buffer.getvalue().splitlines(True)})
            duration = time.perf_counter() - cell_start
            report["cells"].append({"id": cell["id"], "execution_count": execution, "status": status,
                                    "seconds": duration, "source_sha256": hashlib.sha256(source.encode()).hexdigest(),
                                    "image_outputs": sum("image/png" in value.get("data", {}) for value in cell["outputs"])})
            print(f'{execution:02d} {cell["id"]}: {status} ({duration:.3f}s)', flush=True)
            if failure:
                break
    finally:
        os.chdir(old_cwd)

    predictor = namespace.get("predictor")
    dale = namespace.get("dale_result")
    guards = {"completed_main_runs": len(namespace.get("summaries", [])),
              "final_results_loaded": namespace.get("final_results") is not None,
              "deployment_checkpoint_loaded": predictor is not None,
              "finite_difference_checked": namespace.get("finite_difference_table") is not None,
              "dale_status": dale.get("status") if dale else None,
              "cv_summary_loaded": namespace.get("cv_results") is not None}
    complete = guards["completed_main_runs"] == 30 and all(guards[name] for name in
                ("final_results_loaded", "deployment_checkpoint_loaded", "finite_difference_checked", "cv_summary_loaded")) and guards["dale_status"] == "ok"
    if failure is None and require_results and not complete:
        failure = "Completed trained-model, DALE, finite-difference and CV branches are required."
    report.update(status="FAIL" if failure else ("PASS" if complete else "PASS_WITH_UNAVAILABLE_RESULTS"),
                  failure=failure, guards=guards, seconds=time.perf_counter()-clock_start,
                  completed_at_utc=datetime.now(timezone.utc).isoformat(),
                  model_id=predictor.metadata["model_id"] if predictor is not None else None)
    webapp = namespace.get("WEBAPP")
    if webapp is not None:
        relative_inputs = ["data/data.csv", "artifacts/split_indices.json", "artifacts_deep_20261125/protocol.json",
                           "artifacts_deep_20261125/deploy/model.pt", "artifacts_deep_20261125/deploy/results.json",
                           "artifacts_deep_20261125/cross_validation/results.json"]
        report["input_sha256"] = {value: digest(webapp / value) for value in relative_inputs if (webapp / value).is_file()}
    notebook.setdefault("metadata", {}).setdefault("baspana", {})["execution"] = {
        "executed_at_utc": report["completed_at_utc"], "status": report["status"],
        "code_cells_passed": sum(item["status"] == "PASS" for item in report["cells"]),
        "full_training_invoked": False, "test_predictions_recomputed": False,
        "deployment_checkpoint_available": predictor is not None, "execution_report": "notebook_execution.json"}
    path.write_text(json.dumps(notebook, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    report["executed_notebook_sha256"] = digest(path)
    (HERE / "notebook_execution.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(report["status"], json.dumps(guards, ensure_ascii=False), flush=True)
    if failure:
        raise SystemExit(failure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-results", action="store_true")
    execute(**vars(parser.parse_args()))
