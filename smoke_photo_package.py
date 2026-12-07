"""Verify the extracted complete release, including real photo inference."""
from pathlib import Path
import argparse, hashlib, json, os, subprocess, sys, tempfile
from datetime import datetime,timezone
from smoke_deep_package import extract_verified, server_checks

def main():
    parser=argparse.ArgumentParser();parser.add_argument('archive',type=Path);parser.add_argument('--report',type=Path,required=True)
    args=parser.parse_args()
    report={'status':'FAIL','archive':args.archive.name,'archive_sha256':hashlib.sha256(args.archive.read_bytes()).hexdigest(),'checked_at_utc':datetime.now(timezone.utc).isoformat()}
    try:
        with tempfile.TemporaryDirectory(prefix='baspana-photo-release-') as tmp:
            destination=Path(tmp);package,manifest=extract_verified(args.archive,destination)
            report['manifest_entries_verified']=len(manifest['entries'])
            state=destination/'isolated_state';state.mkdir()
            report['legacy_runtime']=server_checks(package,state)
            env={**os.environ,'PYTHONUTF8':'1','OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2'}
            env.pop('PYTHONPATH',None);env.pop('BASPANA_DATABASE',None)
            outcome=subprocess.run([sys.executable,'-X','utf8','-m','unittest','discover','-s','tests','-p','test_photo_integration.py','-v'],cwd=package/'webapp',env=env,capture_output=True,text=True,encoding='utf-8',timeout=120)
            output=outcome.stdout+outcome.stderr
            if outcome.returncode or 'Ran 3 tests' not in output or 'OK' not in output or 'skipped=' in output:
                raise RuntimeError('Extracted real-photo acceptance failed: '+output[-3000:])
            report['photo_integration']={'status':'PASS','real_tests':3,'output_sha256':hashlib.sha256(output.encode()).hexdigest(),'scope':['actual pixel swap with fixed tabular features','filename invariance','real decoder and invalid fields','Bishkek USD metadata','no skips']}
            report['status']='PASS'
            report['not_tested']=['Fresh dependency installation on another machine','Public hosting','Future-market accuracy']
    except Exception as error:
        report['error']=str(error)
        raise
    finally:
        args.report.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        print(json.dumps(report,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
