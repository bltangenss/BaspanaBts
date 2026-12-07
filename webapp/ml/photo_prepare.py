"""Pinned public paired-photo cohort; original listing text stays in excluded cache."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import csv, hashlib, io, json, time
from urllib.parse import quote
import numpy as np
import requests
from PIL import Image, ImageOps
from sklearn.model_selection import GroupShuffleSplit

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/photo_bishkek'
REVISION = '1e2df194144ce70989a5bb174a589ebe941cb90d'
BASE = f'https://huggingface.co/datasets/raimbekovm/bishkek-real-estate/resolve/{REVISION}'
SOURCE_SHA = '87588a8a63b2282e665dcf6a020fb1c02d104371263c3e79f32e642a1592e8b0'
FEATURES = ['area_m2', 'rooms', 'floor', 'total_floors']

def sha(b): return hashlib.sha256(b).hexdigest()
def write_json(p,v): p.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')

def download(row):
    path=DATA/'images'/f"{row['id']}.jpg"
    evidence=path.with_suffix('.json')
    if path.is_file() and evidence.is_file():
        info=json.loads(evidence.read_text(encoding='utf-8'))
        if sha(path.read_bytes())==info['image_sha256']:
            with Image.open(path) as cached:
                if min(cached.size)>=64:return row|info
    url=BASE+'/images/'+quote(row['source_id'],safe='')+'/01.jpg'
    for attempt in range(3):
        try:
            response=requests.get(url,timeout=45); response.raise_for_status(); raw=response.content
            if len(raw)>8*1024*1024: raise ValueError('source image exceeds limit')
            with Image.open(io.BytesIO(raw)) as original:
                if original.width*original.height>16_000_000: raise ValueError('image too large')
                image=ImageOps.exif_transpose(original).convert('RGB')
                if min(image.size)<64: raise ValueError('image too small')
                image.thumbnail((512,512))
                if min(image.size)<64:raise ValueError('Extreme image aspect ratio')
                pixels=sha(image.tobytes())
                gray=np.asarray(image.convert('L').resize((9,8)),dtype=np.int16)
                dhash=sum(int(bit)<<i for i,bit in enumerate((gray[:,1:]>gray[:,:-1]).flat))
                image.save(path,'JPEG',quality=92)
            info={'image_path':f"images/{row['id']}.jpg",'source_image_sha256':sha(raw),'image_sha256':sha(path.read_bytes()),'pixel_sha256':pixels,'dhash':f'{dhash:016x}','downloaded_bytes':len(raw)}
            write_json(evidence,info)
            return row|info
        except Exception as error:
            if attempt==2: return {'failed_id':row['id'],'reason':type(error).__name__}
            time.sleep(attempt+1)

def main():
    DATA.mkdir(exist_ok=True); (DATA/'images').mkdir(exist_ok=True)
    if (DATA/'manifest.json').exists():
        print('Existing frozen cohort preserved'); return
    source=ROOT/'.cache/photo_source/bishkek_apartments.csv'; source.parent.mkdir(parents=True,exist_ok=True)
    if not source.exists():
        r=requests.get(BASE+'/data/bishkek_apartments.csv',timeout=90);r.raise_for_status();source.write_bytes(r.content)
    raw=source.read_bytes(); assert sha(raw)==SOURCE_SHA
    rows=list(csv.DictReader(io.StringIO(raw.decode('utf-8-sig'))))
    candidates=[];seen=set();reasons={}
    for row in rows:
        sid=row['listing_id'].split('?')[0].split('#')[0]
        try:
            if sid in seen: raise ValueError('canonical duplicate')
            if row.get('raw_период_аренды'): raise ValueError('rental period present')
            v={k:float(row['area' if k=='area_m2' else k]) for k in FEATURES}
            price=float(row['price_usd'])
            if not all(np.isfinite(list(v.values())+[price])): raise ValueError('nonfinite')
            if not (15<=v['area_m2']<=500 and 1<=v['rooms']<=6 and 1<=v['floor']<=40 and v['floor']<=v['total_floors']<=50 and 10000<=price<=2000000): raise ValueError('physical or price bounds')
            if any(v[k]!=int(v[k]) for k in FEATURES[1:]): raise ValueError('fractional discrete field')
            if float(row.get('photos_downloaded') or 0)<1: raise ValueError('no photos')
            seen.add(sid)
            candidates.append({'id':sha(sid.encode())[:16],'source_id':sid,**v,'price_usd':price})
        except (ValueError,TypeError) as error: reasons[str(error)]=reasons.get(str(error),0)+1
    candidates.sort(key=lambda r:r['source_id'])
    selected=candidates[:1800]
    write_json(DATA/'preparation_plan.json',{'revision':REVISION,'source_sha256':SOURCE_SHA,'selection':'first 1800 canonical source IDs in lexical order after prespecified filters, independent of price ranking','fields':FEATURES,'filters':{'area_m2':[15,500],'rooms':[1,6],'floor':[1,40],'total_floors':[1,50],'price_usd':[10000,2000000],'photos_downloaded_min':1,'rental_period':'must be empty'},'image':'first photo only; EXIF transpose RGB max512 JPEG92, no EXIF retained','split':'connected components for exact source/pixel hashes and dHash distance<=3; group70/15/15,seed2026/2027','candidates':len(candidates),'selected':len(selected)})
    completed=[]; failures=[]
    with ThreadPoolExecutor(max_workers=24) as pool:
        for i,item in enumerate(pool.map(download,selected)):
            if 'failed_id' in item: failures.append(item)
            else: completed.append(item)
            if (i+1)%100==0: print(f'downloaded {i+1}/{len(selected)}, accepted {len(completed)}',flush=True)
    if len(completed)<1000: raise RuntimeError('Insufficient paired samples; inspect download failures')
    n=len(completed); parents=list(range(n))
    def find(i):
        while parents[i]!=i: parents[i]=parents[parents[i]];i=parents[i]
        return i
    def union(i,j):
        a,b=find(i),find(j)
        if a!=b:parents[max(a,b)]=min(a,b)
    exact={}
    hashes=[int(r['dhash'],16) for r in completed]
    for i,r in enumerate(completed):
        for key in ('source_image_sha256','pixel_sha256'):
            tag=(key,r[key])
            if tag in exact:union(i,exact[tag])
            else:exact[tag]=i
        for j in range(i):
            if (hashes[i]^hashes[j]).bit_count()<=3:union(i,j)
    groups=np.array([find(i) for i in range(n)])
    train,other=next(GroupShuffleSplit(n_splits=1,test_size=.3,random_state=2026).split(np.arange(n),groups=groups))
    val_i,test_i=next(GroupShuffleSplit(n_splits=1,test_size=.5,random_state=2027).split(other,groups=groups[other]))
    split={int(i):name for name,indices in [('train',train),('validation',other[val_i]),('test',other[test_i])] for i in indices}
    for i,row in enumerate(completed):row['group_id']=f'g{groups[i]}';row['split']=split[i]
    write_json(DATA/'records.json',completed)
    manifest={'dataset':'Bishkek apartment photo cohort','city':'Bishkek','country':'Kyrgyzstan','currency':'USD','target':'asking_price_not_transaction','source_url':'https://huggingface.co/datasets/raimbekovm/bishkek-real-estate','revision':REVISION,'license':'CC-BY-4.0 declared by dataset author; underlying listing-photo rights retained by owners','period':'December 2025 – January 2026','source_sha256':SOURCE_SHA,'records_sha256':sha((DATA/'records.json').read_bytes()),'rows':n,'groups':len(set(groups.tolist())),'split_counts':{s:sum(r['split']==s for r in completed) for s in ('train','validation','test')},'filters_rejections':reasons,'download_failures':failures,'downloaded_bytes':sum(r['downloaded_bytes'] for r in completed),'duplicate_method':'canonical listing IDs, exact original and decoded-pixel hashes; dHash Hamming<=3 connected components','limitations':['Photos are listing images and may include exteriors, plans or agency graphics; no manually verified room labels.','Perceptual grouping is heuristic; undetected duplicate properties may remain.','Only first photo and deterministic subset; not a full-market sample.','No Kazakhstan/Astana generalization or currency conversion is claimed.']}
    write_json(DATA/'manifest.json',manifest);print(json.dumps(manifest,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
