"""Versioned photo extension release; preserves the prior deep-learning ZIP."""
from pathlib import Path
import hashlib, json, zipfile
from package_deep import safe_name

ROOT=Path(__file__).resolve().parent
WORK=ROOT/'photo_learning_20261125'
OLD=ROOT/'releases/Baspana_Deep_Learning_20261125.zip'
OUT=ROOT/'releases/Baspana_Photo_CNN_20261125_v2.zip'
PREFIX='Baspana_Deep_Learning/'
def sha(data):return hashlib.sha256(data).hexdigest()
def read(path):return json.loads(path.read_text(encoding='utf-8'))

def main():
    if OUT.exists():raise FileExistsError('Preserve existing release; choose a new version')
    assert sha(OLD.read_bytes())=='386f8ac0776e6cb0e18e52ad7f38aab438dd1b2d9e09658416e276bd779924e6'
    art=ROOT/'webapp/artifacts_photo_20261125'
    bundle=read(art/'bundle.json')
    for name,expected in bundle['artifact_sha256'].items():assert sha((art/name).read_bytes())==expected
    assert read(WORK/'audit_photo_results.json')['status']=='PASS'
    assert read(WORK/'verification.json')['status']=='PASS'
    with zipfile.ZipFile(OLD) as z:
        payload={name.removeprefix(PREFIX):z.read(name) for name in z.namelist() if name!=PREFIX+'manifest.json' and not name.startswith(PREFIX+'webapp/frontend/dist/')}
    files=[ROOT/'webapp/server.py',ROOT/'webapp/run.py',ROOT/'webapp/photo_api.py',ROOT/'webapp/requirements.txt',ROOT/'build_photo_supplement.py',ROOT/'package_photo.py',ROOT/'smoke_photo_package.py']
    files.extend((ROOT/'webapp/ml').glob('photo*.py'))
    files.extend((ROOT/'webapp/ml/tests').glob('test_photo*.py'))
    files.extend((ROOT/'webapp/tests').glob('*photo*'))
    for directory in [ROOT/'webapp/frontend/src',ROOT/'webapp/frontend/dist',ROOT/'webapp/data/photo_bishkek',art]:
        files.extend(p for p in directory.rglob('*') if p.is_file() and p.suffix.lower() in {'.py','.json','.npy','.jpg','.png','.pt','.csv','.tsx','.ts','.css','.js','.html','.svg','.woff2','.txt'} and '__pycache__' not in p.parts and '.cache' not in p.parts)
    post_build={'package.json','package_smoke.json','release_verification.json'}
    files.extend(p for p in WORK.iterdir() if p.is_file() and p.suffix in {'.json','.txt','.py'} and p.name not in post_build)
    files.extend((WORK/'assets').glob('*.png'))
    files.append(ROOT/'deliverables/Қосымша_CNN_Фото_Baspana_20261125.docx')
    files.append(ROOT/'deliverables/Қосымша_CNN_Фото_Baspana_20261125.pdf')
    for path in files:
        if path.name=='last.pt':continue
        assert path.is_file() and path.resolve().is_relative_to(ROOT.resolve())
        payload[path.relative_to(ROOT).as_posix()]=path.read_bytes()
    payload['README_PHOTO_CNN_RU.txt']=(WORK/'README_PHOTO_CNN_RU.txt').read_bytes()
    for name in payload:assert safe_name(name)==name
    manifest={'schema_version':1,'release':'20261125-photo','package_root':'Baspana_Deep_Learning','model_id':bundle['model_id'],'parent_archive_sha256':sha(OLD.read_bytes()),'notes':'Prior deep_learning_20261125 evidence and DOCX describe the archived Astana experiment. photo_learning_20261125 describes the new separate Bishkek USD photo experiment.','entries':[{'path':name,'bytes':len(data),'sha256':sha(data)} for name,data in sorted(payload.items())]}
    payload['manifest.json']=(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n').encode()
    with zipfile.ZipFile(OUT,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for name,data in sorted(payload.items()):
            assert not any(x in Path(name).parts for x in ['..','.cache','node_modules'])
            info=zipfile.ZipInfo(PREFIX+name,date_time=(2026,11,25,0,0,0));info.compress_type=zipfile.ZIP_DEFLATED
            z.writestr(info,data)
    with zipfile.ZipFile(OUT) as z:assert z.testzip() is None
    report={'archive':OUT.name,'bytes':OUT.stat().st_size,'sha256':sha(OUT.read_bytes()),'entries':len(payload),'model_id':bundle['model_id']}
    (WORK/'package.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()
