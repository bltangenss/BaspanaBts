"""Reproducible paired-photo transfer learning; selection precedes test evaluation."""
import argparse, csv, hashlib, json, os, platform, shutil, time
from pathlib import Path
from datetime import datetime, timezone
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ.setdefault(name,'2')
import numpy as np
import torch
import torchvision, PIL, sklearn
from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
from .photo_model import ROOT,FEATURES,FusionRegressor,make_encoder,image_tensor
from .photo_prepare import DATA,write_json,sha

OUTPUT=ROOT/'artifacts_photo_20261125'
EXAMPLE_IDS=['1a4ad0ffa66452e9','329e8ea2ac3dbd2b']
def read(path):return json.loads(path.read_text(encoding='utf-8'))
def digest(path):return sha(path.read_bytes())
def now():return datetime.now(timezone.utc).isoformat()
def save_csv(path,rows):
    with path.open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)

def prepare_features():
    OUTPUT.mkdir(exist_ok=True)
    records=read(DATA/'records.json'); manifest=read(DATA/'manifest.json')
    assert digest(DATA/'records.json')==manifest['records_sha256']
    path=OUTPUT/'embeddings.npy'; evidence=OUTPUT/'embeddings.json'
    if path.exists() and evidence.exists():
        saved=read(evidence)
        assert digest(path)==saved['embeddings_sha256'] and saved['records_sha256']==manifest['records_sha256']
        print('Verified existing frozen CNN embeddings');return
    pretrained=mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.IMAGENET1K_V1)
    pretrained.classifier=torch.nn.Identity();pretrained.eval()
    for parameter in pretrained.parameters():parameter.requires_grad_(False)
    torch.save(pretrained.state_dict(),OUTPUT/'encoder.pt')
    outputs=[]; started=time.perf_counter()
    with torch.inference_mode():
        for start in range(0,len(records),24):
            batch=[]
            for record in records[start:start+24]:
                raw=(DATA/record['image_path']).read_bytes();assert sha(raw)==record['image_sha256']
                batch.append(image_tensor(raw))
            outputs.append(pretrained(torch.stack(batch)).numpy())
            if start%240==0:print(f'CNN embeddings {min(start+24,len(records))}/{len(records)}',flush=True)
    values=np.concatenate(outputs);assert values.shape==(len(records),576) and np.isfinite(values).all()
    np.save(path,values)
    write_json(evidence,{'encoder':'MobileNet_V3_Small_Weights.IMAGENET1K_V1','encoder_frozen':True,'encoder_sha256':digest(OUTPUT/'encoder.pt'),'embeddings_sha256':digest(path),'records_sha256':manifest['records_sha256'],'shape':list(values.shape),'seconds':time.perf_counter()-started,'transforms':'RGB resize256 bilinear -> center crop224 -> ImageNet mean/std','price_labels_used':False,'pretrained_source_url':'https://download.pytorch.org/models/mobilenet_v3_small-047dcff4.pth','pretrained_original_sha256':digest(Path(torch.hub.get_dir())/'checkpoints/mobilenet_v3_small-047dcff4.pth')})

def prepare_training():
    records=read(DATA/'records.json');embeddings=np.load(OUTPUT/'embeddings.npy',allow_pickle=False)
    assert digest(DATA/'records.json')==read(DATA/'manifest.json')['records_sha256']
    assert digest(OUTPUT/'embeddings.npy')==read(OUTPUT/'embeddings.json')['embeddings_sha256']
    split={s:np.array([i for i,r in enumerate(records) if r['split']==s]) for s in ['train','validation','test']}
    tab=np.array([[r[k] for k in FEATURES] for r in records],dtype=np.float32)
    ix=split['train']; train_prices=np.array([records[i]['price_usd'] for i in ix]); target=np.log1p(train_prices)
    immean=embeddings[ix].mean(axis=0);imstd=embeddings[ix].std(axis=0);imstd[imstd<1e-6]=1
    tmean=tab[ix].mean(axis=0);tstd=tab[ix].std(axis=0);tstd[tstd<1e-6]=1
    pre={'tab_mean':tmean.tolist(),'tab_scale':tstd.tolist(),'image_mean':immean.tolist(),'image_scale':imstd.tolist(),'target_mean':float(target.mean()),'target_scale':float(target.std())}
    x=torch.tensor((tab-tmean)/tstd);e=torch.tensor((embeddings-immean)/imstd)
    y={s:torch.tensor((np.log1p([records[i]['price_usd'] for i in split[s]])-pre['target_mean'])/pre['target_scale'],dtype=torch.float32) for s in ['train','validation']}
    return records,split,x,e,y,pre

def protocol(pre):
    return {'schema_version':1,'experiment':'Bishkek paired photos 20261125','created_at_utc':now(),'data_sha256':digest(DATA/'records.json'),'data_manifest_sha256':digest(DATA/'manifest.json'),'preparation_plan_sha256':digest(DATA/'preparation_plan.json'),'source_sha256':{name:digest(ROOT/'ml'/name) for name in ['photo_model.py','photo_train.py','photo_prepare.py']},'encoder_sha256':digest(OUTPUT/'encoder.pt'),'embeddings_sha256':digest(OUTPUT/'embeddings.npy'),'example_ids':EXAMPLE_IDS,'example_selection':'First privacy-suitable test photos selected before training: test ordinals0,2; ordinal1 excluded from public demo only due visible pedestrians/cars. No prediction-based choice.','seeds':[42,43,44],'families':['multimodal','tabular'],'training':{'max_epochs':300,'patience':35,'min_delta':1e-6,'batch_size':64,'optimizer':'AdamW','learning_rate':.001,'weight_decay':.001,'loss':'MSE train-standardized log1p price','scheduler':None},'selection':'Best validation loss epoch per run; lowest validation loss seed separately for each family. Primary family multimodal fixed before evaluation. No selection by test or photo-effect magnitude.','preprocessor':pre,'runtime':{'python':platform.python_version(),'torch':str(torch.__version__),'torchvision':str(torchvision.__version__),'pillow':PIL.__version__,'scikit_learn':sklearn.__version__,'numpy':np.__version__,'device':'CPU','threads':2},'limitations':['Frozen ImageNet CNN transfer learning; convolutional weights are not fine-tuned on house prices.','Tabular and multimodal heads differ in input dimension/parameter count; comparison is not capacity-matched.','Foreign-city asking prices in USD, not Kazakhstan prices.','Single first listing image may be exterior, floorplan or watermarked; not a validated room-condition classifier.','Grouped random split is not future-market validation.']}

def train():
    records,split,x,e,y,pre=prepare_training();candidate=protocol(pre)
    pp=OUTPUT/'protocol.json'
    if pp.exists():
        frozen=read(pp)
        assert {k:v for k,v in candidate.items() if k!='created_at_utc'}=={k:v for k,v in frozen.items() if k!='created_at_utc'},'Frozen protocol changed; preserve and start new cohort'
    else:write_json(pp,candidate);frozen=candidate
    ph=digest(pp); summaries=[];cfg=frozen['training']
    for family in frozen['families']:
        for seed in frozen['seeds']:
            run=OUTPUT/'runs'/family/f'seed_{seed}';run.mkdir(parents=True,exist_ok=True)
            if (run/'summary.json').exists():
                summary=read(run/'summary.json');assert summary['protocol_sha256']==ph and digest(run/'best.pt')==summary['checkpoint_sha256'];summaries.append(summary);continue
            torch.manual_seed(seed);net=FusionRegressor(family=='multimodal');opt=torch.optim.AdamW(net.parameters(),lr=cfg['learning_rate'],weight_decay=cfg['weight_decay'])
            gen=torch.Generator().manual_seed(seed);best=float('inf');waiting=0;history=[];started=time.perf_counter()
            trainidx=torch.tensor(split['train']);valididx=torch.tensor(split['validation'])
            for epoch in range(1,cfg['max_epochs']+1):
                net.train();permutation=torch.randperm(len(trainidx),generator=gen)
                for ids in permutation.split(cfg['batch_size']):
                    ix=trainidx[ids];opt.zero_grad();loss=torch.nn.functional.mse_loss(net(x[ix],e[ix]),y['train'][ids]);assert torch.isfinite(loss);loss.backward();opt.step()
                net.eval()
                with torch.no_grad():
                    tl=float(torch.nn.functional.mse_loss(net(x[trainidx],e[trainidx]),y['train']));vl=float(torch.nn.functional.mse_loss(net(x[valididx],e[valididx]),y['validation']))
                improved=vl<best-cfg['min_delta']
                if improved:
                    best=vl;bestepoch=epoch;waiting=0
                    torch.save({'state_dict':net.state_dict(),'family':family,'seed':seed,'best_epoch':epoch,'best_validation_loss':best,'preprocessor':pre,'protocol_sha256':ph},run/'best.pt')
                else:waiting+=1
                history.append({'epoch':epoch,'train_mse':tl,'validation_mse':vl,'elapsed_seconds':time.perf_counter()-started,'selected_improvement':improved})
                if epoch==1 or epoch%25==0:print(f'{family} seed{seed} epoch{epoch} train{tl:.4f} val{vl:.4f}',flush=True)
                if waiting>=cfg['patience']:break
            save_csv(run/'history.csv',history)
            summary={'family':family,'seed':seed,'best_epoch':bestepoch,'epochs_executed':epoch,'validation_loss':best,'seconds':time.perf_counter()-started,'trainable_parameters':sum(p.numel() for p in net.parameters()),'protocol_sha256':ph,'checkpoint_sha256':digest(run/'best.pt'),'history_sha256':digest(run/'history.csv')}
            write_json(run/'summary.json',summary);summaries.append(summary)
    selected={f:min([r for r in summaries if r['family']==f],key=lambda r:(r['validation_loss'],r['seed'])) for f in frozen['families']}
    selection={'selected':selected,'protocol_sha256':ph,'test_used_for_selection':False,'frozen_at_utc':now()}
    if (OUTPUT/'selection.json').exists():assert read(OUTPUT/'selection.json')['selected']==selected
    else:write_json(OUTPUT/'selection.json',selection)
    write_json(OUTPUT/'training_results.json',{'runs':summaries,'test_evaluated':False,'selection':selected})
    print('All six price-head fits complete; selection frozen before test evaluation',flush=True)

def metrics(y,pred):return {'mae_usd':float(mean_absolute_error(y,pred)),'rmse_usd':float(np.sqrt(mean_squared_error(y,pred))),'r2':float(r2_score(y,pred))}

def evaluate():
    if (OUTPUT/'bundle.json').exists():print('Completed bundle preserved');return
    records,split,x,e,y,pre=prepare_training();p=read(OUTPUT/'protocol.json');assert p['preprocessor']==pre
    assert all(digest(ROOT/'ml'/name)==h for name,h in p['source_sha256'].items())
    assert digest(DATA/'records.json')==p['data_sha256'] and digest(OUTPUT/'encoder.pt')==p['encoder_sha256'] and digest(OUTPUT/'embeddings.npy')==p['embeddings_sha256']
    selection=read(OUTPUT/'selection.json');assert not selection['test_used_for_selection']
    assert selection['protocol_sha256']==digest(OUTPUT/'protocol.json')
    test=split['test'];actual=np.array([records[i]['price_usd'] for i in test]);rows=[];chosen={};chosen_ckpts={};means=[]
    for family in p['families']:
        perseed=[]
        for seed in p['seeds']:
            run=OUTPUT/'runs'/family/f'seed_{seed}';saved=read(run/'summary.json')
            assert digest(run/'best.pt')==saved['checkpoint_sha256'] and digest(run/'history.csv')==saved['history_sha256'] and saved['protocol_sha256']==digest(OUTPUT/'protocol.json')
            checkpoint=torch.load(run/'best.pt',map_location='cpu',weights_only=True)
            net=FusionRegressor(family=='multimodal').eval();net.load_state_dict(checkpoint['state_dict'])
            with torch.no_grad():prediction=torch.expm1(net(x[test],e[test])*pre['target_scale']+pre['target_mean']).numpy().astype(float)
            result={'model':family,'seed':seed,**metrics(actual,prediction)};rowseed=[{'id':records[i]['id'],'group_id':records[i]['group_id'],'actual_usd':float(a),'predicted_usd':float(b)} for i,a,b in zip(test,actual,prediction)]
            save_csv(run/'test_predictions.csv',rowseed);result['predictions_sha256']=digest(run/'test_predictions.csv');rows.append(result);perseed.append(result)
            if seed==selection['selected'][family]['seed']:chosen[family]=(net,prediction,result);chosen_ckpts[family]=checkpoint
        means.append({'model':family,'runs':3,**{key:{'mean':float(np.mean([r[key] for r in perseed])),'sd':float(np.std([r[key] for r in perseed],ddof=1))} for key in ['mae_usd','rmse_usd','r2']}})
    net=chosen['multimodal'][0];shuffles=[]
    with torch.no_grad():
        for seed in range(10):
            perm=np.random.default_rng(500+seed).permutation(len(test));prediction=torch.expm1(net(x[test],e[test[perm]])*pre['target_scale']+pre['target_mean']).numpy().astype(float)
            shuffles.append({'permutation_seed':500+seed,**metrics(actual,prediction)})
    joint=chosen_ckpts['multimodal']|{'tabular_state_dict':chosen_ckpts['tabular']['state_dict']}
    torch.save(joint,OUTPUT/'model.pt');modelid='bishkek-photo-'+digest(OUTPUT/'model.pt')[:16]
    examples=[];(OUTPUT/'examples').mkdir(exist_ok=True)
    example_indices=[next(i for i,r in enumerate(records) if r['id']==eid) for eid in p['example_ids']]
    assert all(i in test for i in example_indices)
    for ordinal,i in enumerate(example_indices):
        record=records[i];eid=f'example-{ordinal+1}';shutil.copyfile(DATA/record['image_path'],OUTPUT/'examples'/f'{eid}.jpg')
        examples.append({'id':eid,'label_kk':f'Тест нысаны {ordinal+1}','label_ru':f'Тестовый объект {ordinal+1}','features':{k:record[k] for k in FEATURES},'source_record_id':record['id']})
    with torch.no_grad():
        fixed=x[example_indices[:1]].repeat(2,1);photo=e[example_indices]
        prices=torch.expm1(net(fixed,photo)*pre['target_scale']+pre['target_mean']).tolist()
    comparison=[{'model':f,'label':'Фото + сипаттамалар / Фото + характеристики' if f=='multimodal' else 'Тек сипаттамалар / Только характеристики',**{key:chosen[f][2][key] for key in ['mae_usd','rmse_usd','r2']}} for f in p['families']]
    results={'model_id':modelid,'protocol_sha256':digest(OUTPUT/'protocol.json'),'selection_sha256':digest(OUTPUT/'selection.json'),'dataset_sha256':digest(DATA/'records.json'),'metrics':comparison,'runs':rows,'seed_summary':means,'photo_shuffle':{'method':'Permute held-out images across held-out rows with tabular fields unchanged; descriptive reliance test, not causal effect','runs':shuffles},'fixed_fields_photo_swap':{'record_ids':[records[i]['id'] for i in example_indices],'features':examples[0]['features'],'prices_usd':prices,'absolute_change_usd':abs(prices[1]-prices[0]),'chosen_before_evaluation':p['example_selection']},'test_n':len(test),'limitations':p['limitations'],'evaluated_at_utc':now()}
    write_json(OUTPUT/'results.json',results)
    definitions=[]
    for name,kk,ru,low,high,default,step,unit in [('area_m2','Ауданы','Площадь',15,500,65,.1,'м²'),('rooms','Бөлме саны','Комнаты',1,6,2,1,''),('floor','Қабат','Этаж',1,40,4,1,''),('total_floors','Үйдегі қабат саны','Этажность',1,50,9,1,'')]:
        definitions.append({'name':name,'label_kk':kk,'label_ru':ru,'type':'number','required':True,'min':low,'max':high,'default':default,'step':step,'unit':unit})
    data=read(DATA/'manifest.json')
    metadata={'model_id':modelid,'model_name':'MobileNetV3 + multimodal MLP','dataset':{key:data[key] for key in ['city','currency','source_url','license','rows','period']},'features':definitions,'examples':examples,'cnn':{'name':'MobileNetV3-Small / ImageNet-1K','frozen':True,'frozen_parameters':sum(v.numel() for v in make_encoder().parameters()),'trainable_parameters':selection['selected']['multimodal']['trainable_parameters']},'notes_kk':['Фото мен сипаттамалар бір нысанның хабарландыруымен байланыстырылған.','Баға USD валютасында; деректер Бішкекке қатысты, Астанаға емес.','CNN алдын ала ImageNet-те үйретілген және бекітілген; баға басы нақты жұптарда үйретілді.','Фото болжамға әсер етеді, бірақ жақсаруға кепілдік бермейді. Фото ауыстыру айырмасы себептік баға үстемесі емес.'],'notes_ru':['Фотография и характеристики связаны с ценой одного объявления.','Цены в USD; данные Бишкека, а не Астаны.','CNN предобучена на ImageNet и заморожена; ценовая голова обучена на реальных парах.','Фото влияет на прогноз, но не гарантирует улучшения. Разница при замене фото не является причинной надбавкой к цене.']}
    write_json(OUTPUT/'metadata.json',metadata)
    files=['model.pt','encoder.pt','metadata.json','results.json']+[f'examples/{r["id"]}.jpg' for r in examples]
    write_json(OUTPUT/'bundle.json',{'model_id':modelid,'artifact_sha256':{name:digest(OUTPUT/name) for name in files},'source_sha256':p['source_sha256']})
    print(json.dumps({'metrics':comparison,'fixed_photo_swap':results['fixed_fields_photo_swap'],'model_id':modelid},ensure_ascii=False,indent=2))
    plot()

def plot():
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    result=read(OUTPUT/'results.json');selection=read(OUTPUT/'selection.json')
    fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    for family in ['multimodal','tabular']:
        run=OUTPUT/'runs'/family/f"seed_{selection['selected'][family]['seed']}"
        history=list(csv.DictReader((run/'history.csv').open(encoding='utf-8')))
        axes[0].plot([int(r['epoch']) for r in history],[float(r['validation_mse']) for r in history],label=family)
    axes[0].set(xlabel='Epoch',ylabel='Validation standardized log MSE');axes[0].legend()
    axes[1].bar([r['model'] for r in result['metrics']],[r['mae_usd'] for r in result['metrics']],color=['#2563eb','#94a3b8'])
    axes[1].set(ylabel='Test MAE, USD',title='Same grouped holdout')
    fig.savefig(OUTPUT/'comparison.png',dpi=160);plt.close(fig)

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('command',choices=['features','train','evaluate']);args=parser.parse_args()
    torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    {'features':prepare_features,'train':train,'evaluate':evaluate}[args.command]()

if __name__=='__main__':main()
