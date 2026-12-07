"""Verify the actual ZIP in a fresh directory with isolated local storage."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parent


def main():
    archive_path = Path(sys.argv[1]) if len(sys.argv)>1 else ROOT / "releases/Baspana_Astana_DALE_20261122.zip"
    cache=ROOT / ".cache"
    cache.mkdir(exist_ok=True)
    destination=Path(tempfile.mkdtemp(prefix="package-smoke-",dir=cache)).resolve()
    with zipfile.ZipFile(archive_path) as archive:
        for name in archive.namelist():
            resolved=(destination / name).resolve()
            if not resolved.is_relative_to(destination):raise ValueError("Unsafe archive path")
        archive.extractall(destination)
    package=destination / "Baspana"
    manifest=json.loads((package / "manifest.json").read_text(encoding="utf-8"))
    for entry in manifest["entries"]:
        data=(package / entry["path"]).read_bytes()
        assert len(data)==entry["bytes"]
        assert hashlib.sha256(data).hexdigest()==entry["sha256"]
    program=r'''
from pathlib import Path
import json,re
from fastapi.testclient import TestClient
from server import create_app
with TestClient(create_app(Path('.cache/package-test.sqlite'))) as c:
    assert c.get('/api/health').json()['status']=='ready'
    page=c.get('/'); assert page.status_code==200
    assets=re.findall(r'(?:src|href)="(/assets/[^\"]+)"',page.text)
    assert assets
    for asset in assets: assert c.get(asset).status_code==200
    assert c.get('/favicon.svg').status_code==200
    meta=c.get('/api/meta').json();assert meta['dataset']['count']==3574
    token=c.get('/api/session').json()['csrf_token']
    headers={'Origin':'http://127.0.0.1:8765','X-CSRF-Token':token,'Idempotency-Key':'package-smoke-0001'}
    features={f['name']:f['default'] for f in meta['features']}
    response=c.post('/api/predict',json={'features':features},headers=headers)
    assert response.status_code==200,response.text
    result=response.json();assert result['model_version']==meta['model']['version']
    saved=c.post('/api/valuations',json={'prediction_id':result['id'],'title':'Package verification'},headers=headers)
    assert saved.status_code==200
    assert c.get('/api/valuations').json()['total']==1
    history=c.get('/api/valuations',params={'q':'PACKAGE','sort':'price_desc','page_size':1}).json()
    assert history['total']==1 and history['items'][0]['id']==result['id']
    assert c.get('/api/valuations/'+result['id']).json()['title']=='Package verification'
    exported=c.get('/api/valuations/'+result['id']+'/export').json()
    assert exported['prediction']==result['prediction']
    assert exported['provenance_status']=='captured'
    assert exported['source']['data_sha256']==result['source']['data_sha256']
    for language in ('kk','ru'):
        report=c.get('/api/valuations/'+result['id']+'/report',params={'lang':language})
        assert report.status_code==200 and 'text/html' in report.headers['content-type']
        assert 'Package verification' in report.text and result['model_version'] in report.text
        assert '@media print' in report.text
    print(json.dumps({'status':'PASS','assets':len(assets),'catalog_count':meta['dataset']['count'],'model':meta['model']['version'],'prediction_kzt':result['prediction']['price_kzt'],'save_search_sort_detail_export_report_provenance':'PASS'}))
'''
    result=subprocess.run([sys.executable,"-X","utf8","-c",program],cwd=package / "webapp",text=True,capture_output=True,timeout=60,check=True)
    report={"checked_at_utc":datetime.now(timezone.utc).isoformat(),"archive_sha256":hashlib.sha256(archive_path.read_bytes()).hexdigest(),
            "manifest_entries_verified":len(manifest["entries"]),"isolated_extracted_package":True,
            "checks":json.loads(result.stdout),"not_tested":"Fresh Python dependency installation on another computer"}
    (cache / "package_smoke_latest.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__ == "__main__":main()
