"""Build the completed Deep Learning release from an explicit, state-free whitelist.

Default action is a read-only inventory. Build refuses incomplete experiments.
Identical input bytes produce identical ZIP bytes under the same Python/zlib.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path, PurePosixPath
import zipfile

ROOT = Path(__file__).resolve().parent
WORK = ROOT / "deep_learning_20261125"
RUN = ROOT / "webapp/artifacts_deep_20261125"
PACKAGE_NAME = "Baspana_Deep_Learning"
FIXED_ZIP_TIME = (2026, 11, 25, 0, 0, 0)
FORBIDDEN_PARTS = {".cache", ".venv", "venv", "node_modules", "__pycache__", ".git", ".env", "smoke", "qa", "qa_v1", "qa_v2"}
FORBIDDEN_SUFFIXES = {".sqlite", ".sqlite3", ".db", ".log", ".pyc", ".pyo", ".pem", ".key", ".har", ".tmp"}
COURSEWORK = "Курстық_жұмыс_Baspana_Deep_Learning_20261125.docx"
DEFENSE = "Қорғау_Baspana_Deep_Learning_20261125.docx"


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def safe_name(name):
    path = PurePosixPath(name)
    if "\\" in name or ":" in name or path.is_absolute() or not path.parts or any(part in {"", ".", ".."} for part in path.parts):
        raise ValueError(f"Unsafe package path: {name}")
    if any(part.lower() in FORBIDDEN_PARTS for part in path.parts) or path.suffix.lower() in FORBIDDEN_SUFFIXES:
        raise ValueError(f"Private/generated state is forbidden: {name}")
    if path.name in {"last.pt", "repro_before.json"} or path.name.startswith(".env") or path.name.endswith(("-wal", "-shm", "-journal")):
        raise ValueError(f"Private/checkpoint optimizer state is forbidden: {name}")
    return path.as_posix()


@dataclass(frozen=True)
class Entry:
    name: str
    source: Path | None = None
    generated: bytes | None = None

    def data(self):
        return self.source.read_bytes() if self.source is not None else self.generated


class Inventory:
    def __init__(self):
        self.entries = {}
        self.missing = []

    def add(self, path, name=None, required=True):
        path = Path(path)
        name = safe_name(name or path.relative_to(ROOT).as_posix())
        if not path.is_file():
            if required:
                self.missing.append(name)
            return
        if path.is_symlink() or not path.resolve().is_relative_to(ROOT.resolve()):
            raise ValueError(f"Source must be a regular file inside the coursework: {name}")
        if name in self.entries:
            raise ValueError(f"Duplicate package name: {name}")
        self.entries[name] = Entry(name, source=path)

    def generate(self, name, text):
        name = safe_name(name)
        if name in self.entries:
            raise ValueError(f"Duplicate generated name: {name}")
        self.entries[name] = Entry(name, generated=text.encode("utf-8"))

    def tree(self, directory, extensions):
        for path in sorted(directory.rglob("*")):
            relative = path.relative_to(directory)
            if any(part.lower() in FORBIDDEN_PARTS for part in relative.parts):
                continue
            if path.is_file() and path.suffix.lower() in extensions:
                self.add(path)


def collect(args):
    inventory = Inventory()
    for name in ("server.py", "run.py", "start.cmd", "install.cmd", "README.txt", "requirements.txt", "active_model.json"):
        inventory.add(ROOT / "webapp" / name)
    for name in ("data.csv", "metadata.json", "prepare_data.py", "PREPARATION.txt", "research.json"):
        inventory.add(ROOT / "webapp/data" / name)
    inventory.tree(ROOT / "webapp/ml", {".py", ".txt", ".md"})
    inventory.tree(ROOT / "webapp/tests", {".py", ".mjs"})
    for name in ("index.html", "package.json", "package-lock.json", "tsconfig.json", "vite.config.ts", "README.md"):
        inventory.add(ROOT / "webapp/frontend" / name)
    for subdir in ("src", "public", "dist"):
        inventory.tree(ROOT / "webapp/frontend" / subdir, {".ts", ".tsx", ".js", ".css", ".html", ".svg", ".png", ".jpg", ".webp", ".ico", ".woff", ".woff2", ".json", ".txt"})
    if "webapp/frontend/dist/index.html" not in inventory.entries:
        inventory.missing.append("webapp/frontend/dist/index.html")
    legacy = ROOT / "webapp/artifacts"
    inventory.add(legacy / "results.json")
    if (legacy / "results.json").is_file():
        for name in read(legacy / "results.json")["artifact_sha256"]:
            inventory.add(legacy / safe_name(name))
    for name in ("metrics.json", "example_input.json", "training_history.csv", "data_preparation_verification.json", "ml_verification.json"):
        inventory.add(legacy / name, required=False)
    for name in ("protocol.json", "selection.json", "training_results.json", "run_status.json", "implementation_verification.json"):
        inventory.add(RUN / name)
    for family in ("original_mlp", "residual_mlp", "transformer3_cls", "transformer1_cls", "transformer3_mean_attention", "transformer3_mean_noattention"):
        for seed in range(42, 47):
            for name in ("best.pt", "history.csv", "summary.json"):
                inventory.add(RUN / "runs" / family / f"seed_{seed}" / name)
            inventory.add(RUN / "evaluation" / f"{family}_seed_{seed}_predictions.csv")
            inventory.add(RUN / "figures" / f"{family}_seed_{seed}.png", required=False)
    for name in ("run_metrics.json", "finalization_started.json", "finalization_complete.json"):
        inventory.add(RUN / "evaluation" / name)
    inventory.add(RUN / "deploy/results.json")
    if (RUN / "deploy/results.json").is_file():
        for name in read(RUN / "deploy/results.json")["artifact_sha256"]:
            inventory.add(RUN / "deploy" / safe_name(name))
    inventory.tree(RUN / "deploy", {".png"})
    cv = RUN / "cross_validation"
    for name in ("protocol.json", "results.json", "status.json"):
        inventory.add(cv / name)
    if (cv / "protocol.json").is_file():
        protocol = read(cv / "protocol.json")
        for fold in range(protocol["outer_folds"]):
            for family in [*protocol["families"], "hgb"]:
                seeds = [protocol["hgb"]["random_state"]] if family == "hgb" else protocol["neural_seeds"]
                for seed in seeds:
                    directory = cv / "runs" / f"fold_{fold}" / family / f"seed_{seed}"
                    filenames = ("model.joblib", "evaluation.json", "outer_predictions.csv") if family == "hgb" else ("best.pt", "history.csv", "summary.json", "evaluation.json", "outer_predictions.csv")
                    for name in filenames:
                        inventory.add(directory / name)
        for family in [*protocol["families"], "hgb"]:
            seeds = [protocol["hgb"]["random_state"]] if family == "hgb" else protocol["neural_seeds"]
            for seed in seeds:
                inventory.add(cv / "oof" / f"{family}_seed_{seed}.csv")
    for name in ("Baspana.cmd", "README_BASPANA.txt", "package_deep.py", "smoke_deep_package.py", "research_sources.json", "requirements-documents.txt", "build_deep_documents.py", "build_web_documents.py", "build_documents.py", "revision_20261124/manuscript_revised.json", "revision_20261124/reference_corrections.json"):
        inventory.add(ROOT / name)
    for name in ("Baspana_Deep_Learning.ipynb", "WORK_PLAN_RU.txt", "scientific_design.json", "defense_design_kk.json", "deep_report_theory.json", "audit_deep_results.py", "independent_audit.json", "independent_cv_audit.json", "execute_notebook.py", "notebook_execution.json", "generate_model_cards.py", "MODEL_CARD_KK.txt", "DATASET_CARD_RU.txt", "make_example.py", "example_prediction.json", "architecture_analysis.json", "verification.json", "build_result.json", "manuscript_deep.json", "assets/estimate-result-kk-1280.png", "assets/comparison-kk-1280.png"):
        inventory.add(WORK / name)
    for name in ("audit_cv_results.py", "verification_deep.json", "build_deep_documents.py", "defense_deep_kk.json", "legacy_guides/webapp/README.txt", "legacy_guides/webapp/ml/README.md", "legacy_guides/README_BASPANA.txt"):
        inventory.add(WORK / name, required=False)
    for name in ("error_diagnostics.json", "post_selection_diagnostics.py", "export_downloads.py", "parameter_components.json", "api_browser_verification.json"):
        inventory.add(WORK / name)
    inventory.add(args.readme, "README_DEEP_LEARNING_RU.txt")
    inventory.add(args.readme)
    inventory.add(args.coursework, "deliverables/" + args.coursework.name)
    inventory.add(args.defense, "deliverables/" + args.defense.name)
    for path in args.include:
        if path.suffix.lower() not in {".json", ".txt", ".md", ".py", ".ipynb", ".docx", ".pdf"}:
            raise ValueError("Additional release evidence has an unsupported extension")
        relative = path.resolve().relative_to(ROOT.resolve()).as_posix()
        if relative not in inventory.entries:
            inventory.add(path.resolve())
    add_exports(inventory)
    return inventory


def add_exports(inventory):
    for name in ("data.csv", "metadata.json", "prepare_data.py", "PREPARATION.txt"):
        inventory.add(ROOT / "webapp/data" / name, "exports/dataset/" + name)
    inventory.add(WORK / "DATASET_CARD_RU.txt", "exports/dataset/DATASET_CARD_RU.txt")
    inventory.generate("exports/dataset/README.txt", """Baspana: самостоятельный экспорт очищенного датасета
data.csv — 3574 объявления Астаны; архивный срез марта 2026 года.
price_kzt — запрашиваемая цена продавца, не подтверждённая сделка.
Идентификаторы и группы сохранены. Адресов, телефонов и URL объектов нет.
Источник, CC0-декларация, фильтры и SHA256 указаны в metadata.json.
prepare_data.py и PREPARATION.txt описывают воспроизводимое преобразование
авторского raw CSV; исходный raw CSV в этот экспорт не включён.
Разбиение и все обучающие эксперименты находятся в полном архиве проекта.
""")
    for name in ("model.pt", "metadata.json", "results.json", "dale.json"):
        inventory.add(RUN / "deploy" / name, "exports/trained_model/" + name)
    inventory.add(WORK / "MODEL_CARD_KK.txt", "exports/trained_model/MODEL_CARD_KK.txt")
    for name in ("__init__.py", "predictor.py", "deep_models.py", "deep_predictor.py", "dale.py"):
        inventory.add(ROOT / "webapp/ml" / name, "exports/trained_model/ml/" + name)
    inventory.add(ROOT / "webapp/ml/requirements.txt", "exports/trained_model/requirements.txt")
    inventory.generate("exports/trained_model/predict.py", '''"""Predict with the supplied checkpoint; no database or web server."""
import argparse
import json
from pathlib import Path
from ml.deep_predictor import load_deep_model

root = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--features", type=Path, help="JSON object with the eight original input fields")
args = parser.parse_args()
predictor = load_deep_model(root / "model.pt")
features = json.loads(args.features.read_text(encoding="utf-8-sig")) if args.features else {
    field["name"]: field["default"] for field in predictor.metadata["features"]}
print(json.dumps({"model_id": predictor.metadata["model_id"], "features": features,
                  "prediction": predictor.predict_one(features)}, ensure_ascii=False, indent=2))
''')
    inventory.generate("exports/trained_model/README.txt", """Baspana: самостоятельный экспорт обученной модели
FT-Transformer-inspired, восемь исходных признаков, train-only preprocessing.
Из этой папки: python -m pip install -r requirements.txt
Затем: python -X utf8 predict.py
Свои данные: python -X utf8 predict.py --features apartment.json
Схема полей, категории и допустимые границы: metadata.json -> features.
model.pt загружается через torch.load(weights_only=True), только CPU.
Прогноз — модельная оценка архивной цены объявления в KZT; это не сделка
и не актуальная рыночная оценка. Интервал не гарантирует цену отдельного жилья.
Выбор checkpoint/seed сделан по validation; results.json содержит реальные
метрики, ограничения повторно использованного test и происхождение данных.
Полные 30 запусков, дополнительный CV и исследовательский notebook находятся
в полном архиве. Здесь обучение не выполняется и база данных не создаётся.
""")


def validate_complete(inventory):
    if inventory.missing:
        raise ValueError("Required release files are missing: " + ", ".join(inventory.missing))
    protocol, training, selection = [read(RUN / name) for name in ("protocol.json", "training_results.json", "selection.json")]
    protocol_hash = digest(protocol)
    expected = {(family, seed) for family in protocol["families"] for seed in protocol["seeds"]}
    rows = training["all_runs"]
    if len(expected) != 30 or len(rows) != 30 or {(row["family"], row["seed"]) for row in rows} != expected:
        raise ValueError("All thirty frozen main runs must be complete")
    if protocol["mode"] != "main" or training["protocol_hash"] != protocol_hash or selection["protocol_hash"] != protocol_hash:
        raise ValueError("Frozen main protocol mismatch")
    for name, expected_hash in protocol["source_sha256"].items():
        if sha(ROOT / "webapp/ml" / safe_name(name)) != expected_hash:
            raise ValueError("Frozen main training source changed: " + name)
    for row in rows:
        directory = RUN / "runs" / row["family"] / f'seed_{row["seed"]}'
        if read(directory / "summary.json") != row or sha(directory / "best.pt") != row["best_checkpoint_sha256"] or sha(directory / "history.csv") != row["history_sha256"]:
            raise ValueError("Main run/checkpoint/history mismatch")
    chosen = min((row for row in rows if row["family"] == protocol["primary_family"]), key=lambda row: (row["best_validation_mse_standardized_log"], row["seed"]))
    if (selection["family"], selection["seed"], selection["best_checkpoint_sha256"]) != (chosen["family"], chosen["seed"], chosen["best_checkpoint_sha256"]):
        raise ValueError("Selection does not match the validation rule")
    active = read(ROOT / "webapp/active_model.json")
    if active["artifact_dir"] != "artifacts_deep_20261125/deploy" or active["results_sha256"] != sha(RUN / "deploy/results.json"):
        raise ValueError("Completed deep bundle must be active before packaging")
    completion = read(RUN / "evaluation/finalization_complete.json")
    if completion["protocol_hash"] != protocol_hash or completion["selection_sha256"] != sha(RUN / "selection.json") or completion["results_sha256"] != active["results_sha256"]:
        raise ValueError("Finalization seal mismatch")
    for directory in (ROOT / "webapp/artifacts", RUN / "deploy"):
        results = read(directory / "results.json")
        if results["data_sha256"] != sha(ROOT / "webapp/data/data.csv"):
            raise ValueError("Dataset provenance mismatch")
        for name, expected_hash in results["artifact_sha256"].items():
            if sha(directory / safe_name(name)) != expected_hash:
                raise ValueError("Artifact checksum mismatch: " + name)
    cv = RUN / "cross_validation"
    cv_protocol, cv_results, cv_status = [read(cv / name) for name in ("protocol.json", "results.json", "status.json")]
    cv_hash = digest(cv_protocol)
    cv_count = cv_protocol["outer_folds"] * (len(cv_protocol["families"]) * len(cv_protocol["neural_seeds"]) + 1)
    if cv_status["state"] != "complete" or cv_status["completed_runs"] != cv_count or len(cv_results["runs"]) != cv_count or cv_status["results_sha256"] != sha(cv / "results.json"):
        raise ValueError("Supplemental cross-validation is incomplete")
    if cv_results["protocol_hash"] != cv_hash or cv_protocol["parent_protocol_hash"] != protocol_hash:
        raise ValueError("Cross-validation protocol mismatch")
    for name, expected_hash in cv_protocol["source_sha256"].items():
        if sha(ROOT / "webapp/ml" / safe_name(name)) != expected_hash:
            raise ValueError("Frozen CV source changed: " + name)
    cv_active = active.get("cross_validation", {})
    if cv_active.get("results_file") != "artifacts_deep_20261125/cross_validation/results.json" or cv_active.get("results_sha256") != sha(cv / "results.json"):
        raise ValueError("Completed cross-validation must be linked in the active manifest")
    for row in cv_results["runs"]:
        directory = cv / "runs" / f'fold_{row["outer_fold"]}' / row["family"] / f'seed_{row["seed"]}'
        checkpoint = "model.joblib" if row["family"] == "hgb" else "best.pt"
        if row != read(directory / "evaluation.json") or sha(directory / checkpoint) != row["checkpoint_sha256"] or sha(directory / "outer_predictions.csv") != row["predictions_sha256"]:
            raise ValueError("Cross-validation run checksum mismatch")
    for row in cv_results["pooled_oof"]:
        if sha(cv / "oof" / f'{row["family"]}_seed_{row["seed"]}.csv') != row["predictions_sha256"]:
            raise ValueError("Cross-validation OOF checksum mismatch")
    notebook = read(WORK / "Baspana_Deep_Learning.ipynb")
    code_cells = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
    if not code_cells or any(cell.get("execution_count") is None for cell in code_cells) or not any(cell.get("outputs") for cell in code_cells):
        raise ValueError("The teaching notebook must contain executed cells and actual outputs")
    if any(output.get("output_type") == "error" for cell in code_cells for output in cell.get("outputs", [])):
        raise ValueError("The executed notebook contains an error")
    execution = read(WORK / "notebook_execution.json")
    if execution.get("status") != "PASS" or execution.get("executed_notebook_sha256") != sha(WORK / "Baspana_Deep_Learning.ipynb") or not execution.get("guards", {}).get("cv_summary_loaded"):
        raise ValueError("Notebook must pass strict execution with completed main and CV results")
    if read(WORK / "independent_audit.json").get("status") != "PASS":
        raise ValueError("Independent scientific audit has not passed")
    if read(WORK / "independent_cv_audit.json").get("status") != "PASS":
        raise ValueError("Independent cross-validation audit has not passed")
    documents = read(WORK / "build_result.json")
    visual = documents.get("visual_qa", {})
    if documents.get("status") != "PASS" or documents.get("model_id") != results["model_id"] or visual.get("status") != "PASS" or visual.get("all_pages_inspected") is not True:
        raise ValueError("Final Word documents require completed all-page visual QA")
    if any(type(visual.get(name)) is not int or visual[name] < 1 for name in ("coursework_pages", "defense_pages")):
        raise ValueError("Final visual QA must record both page counts")
    final_hashes = documents.get("final_docx_sha256", {})
    delivered = {name for name in inventory.entries if name.startswith("deliverables/") and name.endswith(".docx")}
    if set(final_hashes) != delivered or len(delivered) != 2:
        raise ValueError("Final post-Word hashes must cover exactly both delivered DOCX files")
    for name, expected_hash in final_hashes.items():
        if hashlib.sha256(inventory.entries[safe_name(name)].data()).hexdigest() != expected_hash:
            raise ValueError("DOCX changed after final Word/visual verification: " + name)
    return {"model_id": completion["model_id"], "protocol_sha256": protocol_hash, "main_runs": len(rows), "cv_runs": cv_count}


def build(inventory, output, evidence):
    if output.exists():
        raise FileExistsError("Preserving existing release; choose a new --output filename")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    if temporary.exists():
        raise FileExistsError("Temporary build already exists; choose a new output filename")
    manifest = {"schema_version": 1, "release": "2026-11-25", "package_root": PACKAGE_NAME,
                "reproducibility": "Sorted paths, fixed ZIP metadata; identical inputs/Python/zlib give identical bytes",
                "scope": evidence, "excludes": ["local databases", "logs", "secrets", "dependency directories", "optimizer/resume last.pt", "smoke experiments", "QA/browser traces"],
                "entries": []}
    def write_member(archive, name, data):
        info = zipfile.ZipInfo(PACKAGE_NAME + "/" + safe_name(name), FIXED_ZIP_TIME)
        info.create_system = 3
        info.external_attr = 0o100644 << 16
        info.compress_type = zipfile.ZIP_DEFLATED
        archive.writestr(info, data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
    try:
        with zipfile.ZipFile(temporary, "w") as archive:
            for name, entry in sorted(inventory.entries.items()):
                data = entry.data()
                write_member(archive, name, data)
                manifest["entries"].append({"path": name, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()})
            write_member(archive, "manifest.json", json_bytes(manifest))
        with zipfile.ZipFile(temporary) as archive:
            if archive.testzip() is not None:
                raise ValueError("ZIP integrity check failed")
        temporary.replace(output)
    except BaseException:
        if temporary.is_file():
            temporary.unlink()
        raise
    return {"archive": str(output), "files": len(manifest["entries"]) + 1, "bytes": output.stat().st_size, "sha256": sha(output), "scope": evidence}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", nargs="?", choices=("plan", "build"), default="plan")
    parser.add_argument("--output", type=Path, default=ROOT / "releases/Baspana_Deep_Learning_20261125.zip")
    parser.add_argument("--coursework", type=Path, default=ROOT / "deliverables" / COURSEWORK)
    parser.add_argument("--defense", type=Path, default=ROOT / "deliverables" / DEFENSE)
    parser.add_argument("--readme", type=Path, default=WORK / "README_DEEP_LEARNING_RU.txt")
    parser.add_argument("--include", action="append", type=Path, default=[], help="Additional explicit coursework evidence file, repeatable; never a directory")
    args = parser.parse_args()
    inventory = collect(args)
    if args.action == "plan":
        evidence, problem = None, None
        if not inventory.missing:
            try:
                evidence = validate_complete(inventory)
            except (ValueError, KeyError, FileNotFoundError) as error:
                problem = str(error)
        print(json.dumps({"status": "READY" if evidence else "NOT_READY", "action": "inventory_only_no_zip_written",
                          "available_files": len(inventory.entries), "groups": dict(Counter(name.split('/')[0] for name in inventory.entries)),
                          "missing_required_files": inventory.missing, "completion_issue": problem, "scope": evidence}, ensure_ascii=False, indent=2))
        return
    evidence = validate_complete(inventory)
    print(json.dumps(build(inventory, args.output.resolve(), evidence), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
