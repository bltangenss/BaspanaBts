"""Create a self-contained source/build bundle, excluding personal state."""
from datetime import datetime, timezone
import argparse
import hashlib
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parent
EXCLUDED = {".cache", ".venv", "node_modules", "__pycache__", "artifacts_rerun"}


def files():
    for path in sorted((ROOT / "webapp").rglob("*")):
        relative = path.relative_to(ROOT)
        if not path.is_file() or any(p in EXCLUDED for p in relative.parts):
            continue
        if path.suffix in {".pyc", ".sqlite", ".log"} or path.name in {"repro_before.json"}:
            continue
        yield path, relative.as_posix()
    for name in ("Baspana.cmd", "manuscript_web.json", "defense_web_kk.json", "build_web_documents.py", "build_documents.py", "research_sources.json", "verification_web.json", "verification_web_20261122.json", "README_BASPANA.txt", "Жаңартулар_20261122.txt", "requirements-documents.txt", "package_web.py", "smoke_package.py"):
        path=ROOT / name
        if not path.exists():raise FileNotFoundError(path)
        yield path,name
    for name in ("Курстық_жұмыс_Baspana_Астана_DALE.docx", "Қорғау_Baspana_Астана_DALE.docx"):
        path=ROOT / "deliverables" / name
        if not path.exists():raise FileNotFoundError(path)
        yield path,"deliverables/"+name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="ZIP destination; defaults to the 2026-11-22 release")
    args = parser.parse_args()
    release = ROOT / "releases"
    release.mkdir(exist_ok=True)
    output = args.output or release / "Baspana_Astana_DALE_20261122.zip"
    if output.resolve() == (release / "Baspana_Astana_DALE_20261121.zip").resolve():
        raise ValueError("The original 2026-11-21 release is preserved; choose a new filename")
    output.parent.mkdir(parents=True, exist_ok=True)
    entries=[]
    with zipfile.ZipFile(output,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=9) as archive:
        for path,name in files():
            data=path.read_bytes()
            archive.writestr("Baspana/"+name,data)
            entries.append({"path":name,"bytes":len(data),"sha256":hashlib.sha256(data).hexdigest()})
        manifest={"created_at_utc":datetime.now(timezone.utc).isoformat(),"entries":entries}
        archive.writestr("Baspana/manifest.json",json.dumps(manifest,ensure_ascii=False,indent=2))
    with zipfile.ZipFile(output) as archive:
        assert archive.testzip() is None
        assert not any(any(part in EXCLUDED for part in Path(n).parts) for n in archive.namelist())
    print(json.dumps({"archive":str(output),"files":len(entries)+1,"bytes":output.stat().st_size,"sha256":hashlib.sha256(output.read_bytes()).hexdigest()},ensure_ascii=False))


if __name__ == "__main__":main()
