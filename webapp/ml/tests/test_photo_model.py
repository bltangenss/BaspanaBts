import hashlib,io,json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from PIL import Image
import torch
from ml.photo_model import image_tensor,validate_features,FusionRegressor,make_encoder,PhotoPredictor

def encoded(color=(120,80,40),size=(128,128),fmt='PNG'):
    out=io.BytesIO();Image.new('RGB',size,color).save(out,fmt);return out.getvalue()

class PhotoModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
    def test_real_image_decode_and_shape(self):
        self.assertEqual(tuple(image_tensor(encoded()).shape),(3,224,224))
        self.assertTrue(torch.isfinite(image_tensor(encoded(fmt='JPEG'))).all())
    def test_invalid_image_and_size_limits(self):
        for data in [b'',b'not image',b'x'*(8*1024*1024+1),encoded(size=(63,100)),encoded(fmt='GIF')]:
            with self.assertRaises(ValueError):image_tensor(data)
    def test_feature_constraints(self):
        valid={'area_m2':65,'rooms':2,'floor':4,'total_floors':9}
        self.assertEqual(validate_features(valid).tolist(),[65,2,4,9])
        for key,value in [('area_m2',float('nan')),('rooms',True),('floor',10),('rooms',1.5),('area_m2','65')]:
            with self.assertRaises(ValueError):validate_features(valid|{key:value})
        with self.assertRaises(ValueError):validate_features(valid|{'price':1})
    def test_fusion_image_gradient_and_batch_independence(self):
        torch.manual_seed(5);net=FusionRegressor(True).double().eval()
        tab=torch.randn(3,4,dtype=torch.float64);img=torch.randn(3,576,dtype=torch.float64,requires_grad=True)
        value=net(tab,img);value.sum().backward();self.assertGreater(float(img.grad.norm()),0)
        torch.testing.assert_close(value[:1],net(tab[:1],img[:1]))
        self.assertFalse(torch.equal(value,net(tab,torch.zeros_like(img))))
    def test_tabular_baseline_is_photo_independent(self):
        net=FusionRegressor(False).eval();tab=torch.randn(2,4)
        torch.testing.assert_close(net(tab,torch.randn(2,576)),net(tab,torch.randn(2,576)))
    def test_cnn_is_frozen_and_offline(self):
        with patch('torch.hub.load_state_dict_from_url',side_effect=AssertionError('No network')):
            encoder=make_encoder()
            self.assertFalse(any(p.requires_grad for p in encoder.parameters()))
            with torch.no_grad():self.assertEqual(tuple(encoder(torch.rand(1,3,224,224)).shape),(1,576))
    def test_offline_roundtrip_and_hash_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp);torch.manual_seed(9)
            pre={'tab_mean':[0]*4,'tab_scale':[100,3,10,10],'image_mean':[0]*576,'image_scale':[1]*576,'target_mean':11.,'target_scale':.5}
            torch.save({'state_dict':FusionRegressor(True).state_dict(),'tabular_state_dict':FusionRegressor(False).state_dict(),'preprocessor':pre},path/'model.pt')
            torch.save(make_encoder().state_dict(),path/'encoder.pt')
            (path/'metadata.json').write_text(json.dumps({'model_id':'unit-test','examples':[]}),encoding='utf-8')
            (path/'results.json').write_text(json.dumps({'metrics':[]}),encoding='utf-8')
            (path/'bundle.json').write_text(json.dumps({'artifact_sha256':{n:hashlib.sha256((path/n).read_bytes()).hexdigest() for n in ['model.pt','encoder.pt','metadata.json','results.json']}}),encoding='utf-8')
            with patch('torch.hub.load_state_dict_from_url',side_effect=AssertionError('No network')):
                runtime=PhotoPredictor(path);features={'area_m2':65,'rooms':2,'floor':4,'total_floors':9}
                prediction=runtime.predict(encoded(),features)
                self.assertGreater(prediction['price_usd'],0)
                self.assertEqual(prediction,runtime.predict(encoded(),features))
                with self.assertRaises(KeyError):runtime.image_path('../model.pt')
            (path/'results.json').write_text('{}')
            with self.assertRaises(ValueError):PhotoPredictor(path)

if __name__=='__main__':unittest.main()
