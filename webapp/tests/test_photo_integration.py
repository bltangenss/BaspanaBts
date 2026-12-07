"""Real offline photo/CNN acceptance; run after the measured bundle is sealed."""
import hashlib
import json
import os
for variable in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(variable, '2')
from pathlib import Path
import tempfile
import unittest
from fastapi.testclient import TestClient
from server import ROOT, create_app


@unittest.skipUnless((ROOT/'artifacts_photo_20261125/bundle.json').is_file(), 'Photo training bundle not yet available')
class PhotoIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from ml.photo_model import PhotoPredictor
        cls.predictor = PhotoPredictor()

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.client = TestClient(create_app(Path(self.directory.name)/'test.sqlite', lambda: None, lambda: self.predictor))
        self.client.__enter__()
        csrf = self.client.get('/api/session').json()['csrf_token']
        self.headers = {'Origin': 'http://127.0.0.1:8765', 'X-CSRF-Token': csrf}
        self.meta = self.client.get('/api/photo/meta').json()

    def tearDown(self):
        self.client.__exit__(None, None, None)
        self.directory.cleanup()

    def upload(self, content, features, filename='property.jpg'):
        return self.client.post('/api/photo/predict', headers=self.headers,
            files={'photo': (filename, content, 'image/jpeg')}, data={'features': json.dumps(features)})

    def test_pixels_change_prediction_with_fixed_features(self):
        examples = self.meta['examples']
        self.assertGreaterEqual(len(examples), 2)
        fields = examples[0]['features']
        images = [self.client.get(f"/api/photo/examples/{x['id']}/image").content for x in examples[:2]]
        responses = [self.upload(content, fields) for content in images]
        self.assertEqual([r.status_code for r in responses], [200, 200])
        first, second = [r.json() for r in responses]
        self.assertGreater(abs(first['price_usd']-second['price_usd']), .01)
        self.assertAlmostEqual(first['tabular_price_usd'], second['tabular_price_usd'], places=4)
        for result, content in zip([first, second], images):
            self.assertEqual(result['photo_sha256'], hashlib.sha256(content).hexdigest())
            self.assertEqual(result['model_id'], self.meta['model_id'])
        renamed = self.upload(images[0], fields, 'unrelated-name.jpg').json()
        self.assertEqual(renamed['price_usd'], first['price_usd'])

    def test_real_decoder_rejects_spoof_and_animated_input(self):
        from PIL import Image
        import io
        fields = self.meta['examples'][0]['features']
        self.assertEqual(self.upload(b'<svg>notjpeg</svg>', fields).status_code, 422)
        stream = io.BytesIO()
        Image.new('RGB',(16,16)).save(stream,format='PNG')
        self.assertEqual(self.upload(stream.getvalue(), fields).status_code, 422)
        animated = io.BytesIO()
        Image.new('RGB',(80,80),'red').save(animated,format='WEBP',save_all=True,
            append_images=[Image.new('RGB',(80,80),'blue')],duration=100,loop=0)
        self.assertEqual(self.upload(animated.getvalue(), fields).status_code, 422)

    def test_bishkek_currency_and_invalid_features(self):
        self.assertEqual(self.meta['dataset']['currency'], 'USD')
        row = self.meta['examples'][0]
        data = self.client.get(f"/api/photo/examples/{row['id']}/image").content
        for values in ({**row['features'], 'floor':999}, {**row['features'], 'rooms':True}, {**row['features'], 'area_m2':float('nan')}):
            self.assertEqual(self.upload(data, values).status_code, 422)


if __name__ == '__main__':
    unittest.main()
