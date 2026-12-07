"""Isolated RAG transport, provenance and no-private-history mutation checks."""
from contextlib import closing
from pathlib import Path
import sqlite3
import tempfile
import unittest

from fastapi.testclient import TestClient
from rag_api import validate_generated
from server import create_app


class FixtureRetriever:
    def meta(self):
        return {'corpus_documents': 2, 'method': 'fixture', 'corpus_sha256': 'fixture'}

    def search(self, question, language='kk', market='bishkek', limit=3):
        if question == 'no matching evidence':
            return []
        return [self.source('K01', language)]

    def source(self, source_id, language='kk'):
        if source_id not in ('K01', 'B-fixture'):
            return None
        return {'id': source_id, 'title': 'Test evidence', 'text': 'Model MAE is 21408 USD. Area is 65 m².',
                'source_type': 'fixture', 'source_ref': 'fixture.json', 'score': .8}

    def analogs(self, market, features, limit=3):
        return [{'id': 'B-fixture', 'city': 'Bishkek' if market == 'bishkek' else 'Astana',
                 'currency': 'USD' if market == 'bishkek' else 'KZT', 'price': 21408,
                 'features': features, 'distance': .2, 'split': 'train', 'source_ref': 'fixture.json'}]

    def image_path(self, property_id):
        return Path('C:/private/forbidden.jpg') if property_id == 'escape' else None


class FixtureGenerator:
    def __init__(self):
        self.calls = 0
        self.text = 'Ошибка модели — 21 408 USD [K01].'

    def status(self):
        return {'ready': True, 'loaded': False, 'model': 'test-fixture', 'private_path': 'do-not-expose'}

    def generate(self, question, sources, language, context=None):
        self.calls += 1
        return {'text': self.text, 'model': 'test-fixture', 'elapsed_ms': 1}


class RagApiTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db = Path(self.tmp.name) / 'isolated.sqlite'
        self.generator = FixtureGenerator()
        self.client = TestClient(create_app(self.db, lambda: None,
            rag_retriever_factory=FixtureRetriever, rag_generator_factory=lambda: self.generator))
        self.client.__enter__()
        token = self.client.get('/api/session').json()['csrf_token']
        self.headers = {'Origin': 'http://127.0.0.1:8765', 'X-CSRF-Token': token}

    def tearDown(self):
        self.client.__exit__(None, None, None)
        self.tmp.cleanup()

    def ask(self, **changes):
        return self.client.post('/api/rag/ask', headers=self.headers,
            json={'question': 'Какая ошибка модели?', 'market': 'bishkek', 'language': 'ru', **changes})

    def test_csrf_origin_and_no_history_writes(self):
        self.assertEqual(self.client.post('/api/rag/ask', json={}).status_code, 403)
        self.assertEqual(self.client.post('/api/rag/ask', json={}, headers={**self.headers,
            'Origin': 'https://other.invalid'}).status_code, 403)
        response = self.ask()
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()['answer_mode'], 'generated')
        with closing(sqlite3.connect(self.db)) as conn:
            self.assertEqual(conn.execute('SELECT COUNT(*) FROM predictions').fetchone()[0], 0)

    def test_empty_retrieval_does_not_generate(self):
        response = self.ask(question='no matching evidence').json()
        self.assertEqual(response['answer_mode'], 'insufficient_evidence')
        self.assertEqual(self.generator.calls, 0)
        self.assertEqual(response['sources'], [])

    def test_unknown_citations_or_numbers_never_present_as_answer(self):
        for text in ['Данные [K99].', 'Цена 9999999 USD [K01].',
                     'Источник https://invented.invalid [K01].', 'Ответ без ссылки.']:
            self.generator.text = text
            result = self.ask().json()
            self.assertEqual(result['answer_mode'], 'evidence_only', text)
            self.assertNotEqual(result['answer'], text)
            self.assertTrue(result['sources'])

    def test_request_constraints(self):
        for changes in ({'question': ' ' * 5}, {'question': 'x' * 1001}, {'question': 123},
                        {'language': 'en'}, {'market': 'other'}, {'extra': 'injected'}):
            self.assertEqual(self.ask(**changes).status_code, 422)

    def test_model_unavailable_does_not_expose_exception(self):
        def unavailable(*args):
            raise RuntimeError('private C:/user/model-location')
        self.generator.generate = unavailable
        result = self.ask()
        self.assertEqual(result.status_code, 503)
        self.assertEqual(result.json()['detail'], 'RAG_MODEL_UNAVAILABLE')

    def test_invalid_extractive_selection_keeps_only_real_evidence(self):
        def rejected(*args):
            raise RuntimeError('RAG_UNSUPPORTED_GENERATION')
        self.generator.generate = rejected
        result = self.ask()
        self.assertEqual(result.status_code, 200)
        body = result.json()
        self.assertEqual(body['answer_mode'], 'evidence_only')
        self.assertEqual(body['generator']['style'], 'extractive')
        self.assertEqual(body['validation']['rejection_reason'], 'unsupported_source_selection')
        self.assertTrue(body['sources'])

    def test_metadata_and_allowlisted_source_paths(self):
        meta = self.client.get('/api/rag/meta').json()
        self.assertTrue(meta['ready'])
        self.assertNotIn('private_path', meta['generator'])
        self.assertEqual(self.client.get('/api/rag/sources/K01').status_code, 200)
        self.assertEqual(self.client.get('/api/rag/sources/missing').status_code, 404)
        for name in ('missing', 'escape'):
            self.assertEqual(self.client.get('/api/rag/analogs/'+name+'/image').status_code, 404)

    def test_analogs_constraints_currency_and_generation_fallback(self):
        fields = {'area_m2': 65, 'rooms': 2, 'floor': 4, 'total_floors': 9}
        self.generator.text = 'Площадь 65 m² [B-fixture].'
        response = self.client.post('/api/rag/analogs', headers=self.headers,
            json={'market': 'bishkek', 'language': 'ru', 'features': fields}).json()
        self.assertEqual(response['currency'], 'USD')
        self.assertEqual(response['items'][0]['split'], 'train')
        self.assertEqual(response['answer_mode'], 'generated')
        for changed in ({'floor': 10}, {'rooms': True}, {'area_m2': 0}):
            result = self.client.post('/api/rag/analogs', headers=self.headers,
                json={'market': 'bishkek', 'features': {**fields, **changed}})
            self.assertEqual(result.status_code, 422)
        def unavailable(*args):
            raise TimeoutError('private')
        self.generator.generate = unavailable
        response = self.client.post('/api/rag/analogs', headers=self.headers,
            json={'market': 'astana', 'features': fields}).json()
        self.assertEqual(response['currency'], 'KZT')
        self.assertEqual(response['answer_mode'], 'evidence_only')
        self.assertIsNone(response['summary'])
        self.assertEqual(len(response['items']), 1)

    def test_mechanical_grounding_is_not_semantic_guarantee(self):
        sources = [FixtureRetriever().source('K01')]
        self.assertEqual(validate_generated('Ошибка 21 408 USD [K01].', sources), (True, None))
        self.assertFalse(self.ask().json()['validation']['semantic_entailment_guaranteed'])

    def test_observed_cnn_negation_regression(self):
        sources = [{'id': 'K01', 'topic': 'photo_cnn', 'text': 'CNN заморожена. CNN на квартирных ценах заново не обучалась.'}]
        valid, reason = validate_generated('Вся CNN обучена на квартирных ценах заново. [K01]', sources)
        self.assertFalse(valid)
        self.assertEqual(reason, 'contradictory_cnn_training_claim')
        self.assertTrue(validate_generated('CNN на квартирных ценах заново не обучалась. [K01]', sources)[0])
        self.assertFalse(validate_generated('CNN пәтер бағаларымен қайта оқытылған. [K01]', sources)[0])
        self.assertTrue(validate_generated('CNN пәтер бағаларымен қайта оқытылмаған. [K01]', sources)[0])


if __name__ == '__main__':
    unittest.main()
