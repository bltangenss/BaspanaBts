"""Create a self-contained source/build bundle, excluding personal state."""
from datetime import datetime, timezone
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
    for name in ("Baspana.cmd", "manuscript_web.json", "defense_web_kk.json", "build_web_documents.py", "build_documents.py", "research_sources.json", "verification_web.json", "README_BASPANA.txt", "requirements-documents.txt", "package_web.py", "smoke_package.py"):
        path=ROOT / name
        if not path.exists():raise FileNotFoundError(path)
        yield path,name
    for name in ("Курстық_жұмыс_Baspana_Астана_DALE.docx", "Қорғау_Baspana_Астана_DALE.docx"):
        path=ROOT / "deliverables" / name
        if not path.exists():raise FileNotFoundError(path)
        yield path,"deliverables/"+name


def main():
    release = ROOT / "releases"
    release.mkdir(exist_ok=True)
    output = release / "Baspana_Astana_DALE_20261121.zip"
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
