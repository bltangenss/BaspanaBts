"""Transport/auth regression; actual learned predictions have separate tests."""
import json
from contextlib import closing
from pathlib import Path
import tempfile
import unittest
from fastapi.testclient import TestClient
from server import create_app
from photo_api import MAX_REQUEST_BYTES


class StubPhoto:
    def meta(self):
        return {'ready': True, 'examples': [], 'dataset': {'currency': 'USD'}}

    def predict(self, photo, features):
        if photo != b'valid fixture':
            raise ValueError('decode failure')
        return {'price_usd': 123.0, 'tabular_price_usd': 120.0, 'model_id': 'fixture'}


class PhotoTransportTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.path = Path(self.directory.name) / 'isolated.sqlite'
        self.client = TestClient(create_app(self.path, lambda: None, StubPhoto))
        self.client.__enter__()
        csrf = self.client.get('/api/session').json()['csrf_token']
        self.headers = {'Origin': 'http://127.0.0.1:8765', 'X-CSRF-Token': csrf}
        self.fields = {'area_m2': 65, 'rooms': 2, 'floor': 4, 'total_floors': 9}

    def tearDown(self):
        self.client.__exit__(None, None, None)
        self.directory.cleanup()

    def post(self, photo=b'valid fixture', features=None, headers=None, mime='image/jpeg'):
        return self.client.post('/api/photo/predict',
            files={'photo': ('unused.jpg', photo, mime)},
            data={'features': json.dumps(self.fields if features is None else features)},
            headers=self.headers if headers is None else headers)

    def test_upload_requires_origin_and_csrf(self):
        self.assertEqual(self.post(headers={}).status_code, 403)
        self.assertEqual(self.post(headers={**self.headers, 'Origin': 'https://evil.invalid'}).status_code, 403)
        self.assertEqual(self.post(headers={'X-CSRF-Token': self.headers['X-CSRF-Token']}).status_code, 403)

    def test_valid_upload_not_saved_to_history(self):
        self.assertEqual(self.post().json()['model_id'], 'fixture')
        import sqlite3
        with closing(sqlite3.connect(self.path)) as conn:
            self.assertEqual(conn.execute('SELECT COUNT(*) FROM predictions').fetchone()[0], 0)

    def test_empty_invalid_and_unsupported_uploads(self):
        for photo in (b'', b'not an image'):
            self.assertEqual(self.post(photo=photo).status_code, 422)
        self.assertEqual(self.post(mime='image/svg+xml').status_code, 422)

    def test_feature_schema_and_duplicate_fields(self):
        self.assertEqual(self.post(features={'area_m2': 65}).status_code, 422)
        result = self.client.post('/api/photo/predict', headers=self.headers,
            files=[('photo', ('a.jpg', b'valid fixture', 'image/jpeg')),
                   ('features', (None, json.dumps(self.fields))),
                   ('features', (None, json.dumps(self.fields)))])
        self.assertIn(result.status_code, (400, 422))

    def test_body_limit_even_without_content_length(self):
        def chunks():
            for _ in range(10):
                yield b'x' * (1024 * 1024)
        response = self.client.post('/api/photo/predict', content=chunks(),
            headers={**self.headers, 'Content-Type': 'multipart/form-data; boundary=test'})
        self.assertEqual(response.status_code, 413)

    def test_file_limit_including_valid_multipart(self):
        self.assertEqual(self.post(photo=b'x' * (8 * 1024 * 1024 + 1)).status_code, 413)

    def test_wrong_encoding_and_example_id(self):
        self.assertEqual(self.client.post('/api/photo/predict', json={}, headers=self.headers).status_code, 415)
        self.assertEqual(self.client.get('/api/photo/examples/unknown/image').status_code, 404)
        self.assertEqual(self.client.get('/api/photo/meta').json()['dataset']['currency'], 'USD')

    def test_model_unavailable_does_not_expose_paths(self):
        def unavailable():
            raise FileNotFoundError('private/path/secret')
        with TestClient(create_app(Path(self.directory.name) / 'other.sqlite', lambda: None, unavailable)) as client:
            response = client.get('/api/photo/meta')
            self.assertEqual(response.status_code, 503)
            self.assertEqual(response.json()['detail'], 'PHOTO_MODEL_UNAVAILABLE')


if __name__ == '__main__':
    unittest.main()
