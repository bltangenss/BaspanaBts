"""Offline MobileNetV3-small image encoder + learned apartment-price fusion head.

The CNN is ImageNet-pretrained and frozen. Regression weights learn from genuine
paired Bishkek listing images/prices; no Astana/KZT transfer is implied.
"""
from pathlib import Path
import hashlib, io, json, threading, warnings
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
import torch
from torch import nn
from torchvision.models import mobilenet_v3_small
from torchvision.transforms import Compose, Resize, CenterCrop, ToTensor, Normalize, InterpolationMode

ROOT=Path(__file__).resolve().parents[1]
FEATURES=['area_m2','rooms','floor','total_floors']
BOUNDS={'area_m2':(15,500),'rooms':(1,6),'floor':(1,40),'total_floors':(1,50)}
TRANSFORM=Compose([Resize(256,interpolation=InterpolationMode.BILINEAR),CenterCrop(224),ToTensor(),Normalize([.485,.456,.406],[.229,.224,.225])])
MAX_BYTES=8*1024*1024

def image_tensor(data:bytes):
    if not isinstance(data,bytes) or not data or len(data)>MAX_BYTES:raise ValueError('Image must contain 1 byte to 8 MiB')
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('error',Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(data)) as opened:
                if opened.format not in {'JPEG','PNG','WEBP'}:raise ValueError('Only JPEG, PNG and WebP images are supported')
                if opened.width*opened.height>16_000_000 or min(opened.size)<64:raise ValueError('Image must have at least 64 px per side and at most 16 megapixels')
                if getattr(opened,'n_frames',1)!=1:raise ValueError('Animated images are not supported')
                opened.load()
                return TRANSFORM(ImageOps.exif_transpose(opened).convert('RGB'))
    except (UnidentifiedImageError,OSError,Image.DecompressionBombError,Image.DecompressionBombWarning) as e:
        raise ValueError('Invalid or oversized image') from e

def validate_features(features):
    if not isinstance(features,dict) or set(features)!=set(FEATURES):raise ValueError('Exactly area_m2, rooms, floor and total_floors are required')
    values=[]
    for name in FEATURES:
        value=features[name]
        if isinstance(value,bool) or not isinstance(value,(int,float)) or not np.isfinite(value):raise ValueError(f'{name} must be finite numeric')
        low,high=BOUNDS[name]
        if not low<=value<=high or (name!='area_m2' and value!=int(value)):raise ValueError(f'{name} outside valid bounds')
        values.append(float(value))
    if values[2]>values[3]:raise ValueError('Floor exceeds total floors')
    return np.asarray(values,dtype=np.float32)

def make_encoder():
    encoder=mobilenet_v3_small(weights=None)
    encoder.classifier=nn.Identity()
    encoder.eval()
    for p in encoder.parameters():p.requires_grad_(False)
    return encoder

class FusionRegressor(nn.Module):
    def __init__(self,use_image=True):
        super().__init__();self.use_image=use_image
        self.tabular=nn.Sequential(nn.Linear(4,32),nn.GELU())
        if use_image:self.visual=nn.Sequential(nn.Linear(576,64),nn.GELU(),nn.Dropout(.15))
        self.head=nn.Sequential(nn.Linear(96 if use_image else 32,32),nn.GELU(),nn.Dropout(.1),nn.Linear(32,1))
    def forward(self,tabular,image):
        values=self.tabular(tabular)
        if self.use_image:values=torch.cat([values,self.visual(image)],dim=1)
        return self.head(values).squeeze(-1)

class PhotoPredictor:
    def __init__(self,artifact_dir=None):
        self.directory=Path(artifact_dir or ROOT/'artifacts_photo_20261125')
        self.bundle=json.loads((self.directory/'bundle.json').read_text(encoding='utf-8'))
        for name,expected in self.bundle['artifact_sha256'].items():
            path=(self.directory/name).resolve()
            if not path.is_relative_to(self.directory.resolve()) or hashlib.sha256(path.read_bytes()).hexdigest()!=expected:raise ValueError('Photo model artifact checksum mismatch')
        self.metadata=json.loads((self.directory/'metadata.json').read_text(encoding='utf-8'))
        self.results=json.loads((self.directory/'results.json').read_text(encoding='utf-8'))
        checkpoint=torch.load(self.directory/'model.pt',map_location='cpu',weights_only=True)
        self.preprocessor=checkpoint['preprocessor'];self.model=FusionRegressor(True).eval();self.model.load_state_dict(checkpoint['state_dict'])
        self.tabular=FusionRegressor(False).eval();self.tabular.load_state_dict(checkpoint['tabular_state_dict'])
        self.encoder=make_encoder();self.encoder.load_state_dict(torch.load(self.directory/'encoder.pt',map_location='cpu',weights_only=True))
        self.lock=threading.Lock()
    @classmethod
    def load(cls,artifact_dir=None):return cls(artifact_dir)
    def meta(self):return self.metadata|{'ready':True,'metrics':self.results['metrics']}
    def example_path(self,example_id):
        example=next((row for row in self.metadata['examples'] if row['id']==example_id),None)
        if example is None:raise KeyError(example_id)
        return self.directory/'examples'/f'{example_id}.jpg'
    def image_path(self,example_id):return self.example_path(example_id)
    def predict(self,image_bytes,features):
        raw=validate_features(features); tensor=image_tensor(image_bytes)
        p=self.preprocessor
        tab=torch.tensor((raw-np.array(p['tab_mean']))/np.array(p['tab_scale']),dtype=torch.float32)[None]
        with self.lock,torch.inference_mode():
            embedding=self.encoder(tensor[None]);embedding=(embedding-torch.tensor(p['image_mean']))/torch.tensor(p['image_scale'])
            value=self.model(tab,embedding); baseline=self.tabular(tab,embedding)
            price=float(torch.expm1(value*p['target_scale']+p['target_mean']).item())
            tab_price=float(torch.expm1(baseline*p['target_scale']+p['target_mean']).item())
        if not np.isfinite([price,tab_price]).all() or min(price,tab_price)<=0:raise ValueError('Prediction outside valid positive range')
        return {'model_id':self.metadata['model_id'],'price_usd':price,'tabular_price_usd':tab_price,'photo_sha256':hashlib.sha256(image_bytes).hexdigest(),'currency':'USD','warnings_kk':['Бұл Бішкек хабарландырулары бойынша зерттеу моделі; Астана бағасы емес. Фотоның жарамдылығы автоматты түрде расталмайды.'],'warnings_ru':['Исследовательская модель объявлений Бишкека, не оценка Астаны. Пригодность фотографии автоматически не подтверждается.']}
