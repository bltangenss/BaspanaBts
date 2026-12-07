"""Small offline RAG retriever and leakage-safe numeric apartment analogs.

The text index is lexical TF-IDF (word + character ngrams), not a neural
embedding model. Its score measures retrieval similarity, not confidence in an
answer. The separate local generator supplies neural language generation.
"""
from pathlib import Path
import copy
import csv
from decimal import Decimal
import hashlib
import json
import math
import re

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parents[1]
FIELDS = ('area_m2', 'rooms', 'floor', 'total_floors')
MARKETS = ('all', 'astana', 'bishkek')
LANGUAGES = ('kk', 'ru')
STOP = set('что это как какой какая какие такое такой расскажи объясни пожалуйста мне про по о об и или на в во для у из к ли а the is what how about please tell me a an of to не но это мне мен маған не қалай қандай туралы және үшін осы бұл мына бер айтып объясни расскажите көрсет берші айтшы'.split())
# Lightweight domain vocabulary normalization, applied equally to corpus and
# query. These are lexical word stems, not a linguistic or embedding model.
TOKEN_PREFIXES = (('фотосурет', 'фото'), ('фотограф', 'фото'), ('фото', 'фото'),
                  ('дерек', 'дерек'), ('сипаттама', 'сипаттама'), ('сурет', 'сурет'),
                  ('пәтер', 'пәтер'), ('бөлме', 'бөлме'), ('аудан', 'аудан'),
                  ('қабат', 'қабат'), ('модел', 'модель'), ('оқыт', 'оқыту'),
                  ('үйрет', 'үйрету'), ('дәлді', 'дәлдік'), ('қате', 'қате'),
                  ('нейрожел', 'нейрожелі'), ('бішкек', 'бішкек'))
TOPIC_PATTERNS = {
    'photo_cnn': r'\bcnn\b|mobilenet|image.?net|св[её]ртк|сверт|пиксел|transfer|заморож|бекітіл|мобилнет',
    'photo_swap': r'влия.*фото|фото.*влия|фото.*меня|замен.*фото|фото.*ауыст|сурет.*әсер|фото.*әсер|разниц.*фото|имя.*файл',
    'photo_upload': r'загруз|жүкте|jpeg|webp|png|мегапиксел|формат|сурет.*қос',
    'dale': r'\bdale\b|дале|дэйл|производн|туынды|градиент',
    'astana_model': r'transformer|трансформер|attention|\bcls\b|архитектур|құрылым|токен',
    'interval': r'интервал|аралы[қғ]|покрыти|қамту|conformal|сенімді|доверит',
    'training': r'эпох|\bseed\b|оптимизатор|adam|қалай.*оқыт|как.*обуч|таңдал|выбра|nested|cross.?val',
    'rag': r'\brag\b|\bраг\b|retriev|generat|tf.?idf|көмекші|помощник',
    'analogs': r'аналог|похож|ұқсас|подобн|салыстыр|сравни.*квартир',
    'markets': r'валют|теңге|тенге|доллар|\busd\b|\bkzt\b|конвер|сегодня|текущ|будущ|болашақ|қазіргі|2027',
}
METRIC = re.compile(r'\bmae\b|\brmse\b|\br2\b|r²|точност|ошиб|метрик|қате|дәлді[кг]|сапа', re.I)
DATA = re.compile(r'датасет|dataset|дерек|данны|источник|откуда|қайдан|автор|лицензи|разбиен|бөлініс|train.*test|сколько.*(?:квартир|объект)|қанша.*(?:пәтер|нысан)', re.I)


def _read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _tokens(text):
    result = []
    for token in re.findall(r'[^\W_]+', text.casefold().replace('ё', 'е')):
        if len(token) <= 1 or token in STOP:
            continue
        result.append(next((canonical for prefix, canonical in TOKEN_PREFIXES if token.startswith(prefix)), token))
    return result


def _plain_number(value):
    text = format(Decimal(str(value)), 'f')
    return text.rstrip('0').rstrip('.') if '.' in text else text


def _topics(question, market):
    q = question.casefold()
    found = {name for name, pattern in TOPIC_PATTERNS.items() if re.search(pattern, q)}
    photo = bool(re.search(r'фото|сурет|cnn|бишкек|бішкек|bishkek|mobilenet', q))
    astana = bool(re.search(r'астана|astana|трансформер|transformer', q))
    effective = 'bishkek' if photo and not astana else 'astana' if astana and not photo else market
    if METRIC.search(q):
        found |= {'photo_metrics'} if effective == 'bishkek' else {'astana_metrics'} if effective == 'astana' else {'photo_metrics', 'astana_metrics'}
    if DATA.search(q):
        found |= {'photo_data'} if effective == 'bishkek' else {'astana_data'} if effective == 'astana' else {'photo_data', 'astana_data'}
    if photo and not found:
        found.add('photo_cnn')
    if re.search(r'терең.*оқыту|deep.*learn|глубок.*обуч', q) and not photo:
        found.add('astana_model')
    return found


class RagRetriever:
    def __init__(self, root=ROOT, corpus_path=None):
        self.root = Path(root).resolve()
        self.corpus_path = Path(corpus_path or self.root / 'artifacts_rag_20261125/corpus.json').resolve()
        self.manifest = _read(self.corpus_path.parent / 'retrieval_manifest.json')
        if _sha(self.corpus_path) != self.manifest['corpus_sha256']:
            raise ValueError('RAG corpus checksum mismatch')
        corpus = _read(self.corpus_path)
        for name, expected in corpus['source_sha256'].items():
            path = (self.root / name).resolve()
            if not path.is_relative_to(self.root) or _sha(path) != expected:
                raise ValueError('RAG evidence source checksum mismatch')
        self.documents = corpus['documents']
        self.by_id = {d['id']: d for d in self.documents}
        if len(self.by_id) != len(self.documents):
            raise ValueError('Duplicate RAG source IDs')
        searchable = [d['title'] + ' ' + d['keywords'] + ' ' + d['text'] for d in self.documents]
        self.word = TfidfVectorizer(tokenizer=_tokens, token_pattern=None, ngram_range=(1, 2), sublinear_tf=True)
        self.char = TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5), sublinear_tf=True)
        self.word_index = self.word.fit_transform(searchable)
        self.char_index = self.char.fit_transform(searchable)
        self._load_analogs()

    def _load_analogs(self):
        active = _read(self.root / 'active_model.json')
        split = _read(self.root / active['artifact_dir'] / 'split_indices.json')
        meta = _read(self.root / active['artifact_dir'] / 'metadata.json')
        train_ids = set(split['train']['ids'])
        if train_ids != set(meta['training_ids']):
            raise ValueError('Astana training source mismatch')
        forbidden_ids = set().union(*(set(s['ids']) for k, s in split.items() if k != 'train'))
        forbidden_groups = set().union(*(set(s['group_ids']) for k, s in split.items() if k != 'train'))
        if train_ids & forbidden_ids or set(split['train']['group_ids']) & forbidden_groups:
            raise ValueError('Astana split leakage')
        with (self.root / 'data/data.csv').open(encoding='utf-8', newline='') as stream:
            all_astana = list(csv.DictReader(stream))
        photo = _read(self.root / 'data/photo_bishkek/records.json')
        train_photo = [r for r in photo if r['split'] == 'train']
        photo_forbidden = {r['group_id'] for r in photo if r['split'] != 'train'}
        if {r['group_id'] for r in train_photo} & photo_forbidden:
            raise ValueError('Photo split leakage')
        self.rows = {'astana': [], 'bishkek': []}
        self.analog_by_id = {}
        for market, rows in [('astana', [r for r in all_astana if r['id'] in train_ids]), ('bishkek', train_photo)]:
            for row in rows:
                source_id = row['id']
                item = {'id': ('A-' if market == 'astana' else 'B-') + source_id,
                        'record_id': source_id, 'market': market,
                        'city': 'Astana' if market == 'astana' else 'Bishkek',
                        'currency': 'KZT' if market == 'astana' else 'USD',
                        'price': float(row['price_kzt'] if market == 'astana' else row['price_usd']),
                        'features': {key: float(row[key]) for key in FIELDS},
                        'group_id': row['group_id'], 'split': 'train',
                        'source_ref': ('webapp/data/data.csv#id=' if market == 'astana' else 'webapp/data/photo_bishkek/records.json#id=') + source_id,
                        'image_url': None}
                if market == 'bishkek':
                    item['image_url'] = '/api/rag/analogs/' + item['id'] + '/image'
                    item['_image_path'] = row['image_path']
                    item['_image_sha256'] = row['image_sha256']
                self.rows[market].append(item)
                self.analog_by_id[item['id']] = item
        if len(self.rows['astana']) != len(train_ids):
            raise ValueError('Missing Astana train records')
        for market in ('astana', 'bishkek'):
            expected = self.manifest['analogs'][market + '_train_rows']
            if len(self.rows[market]) != expected:
                raise ValueError('Analog train count mismatch')
        self.analog_matrix, self.analog_scale = {}, {}
        for market, rows in self.rows.items():
            matrix = np.array([[r['features'][key] for key in FIELDS] for r in rows])
            iqr = np.quantile(matrix, .75, axis=0) - np.quantile(matrix, .25, axis=0)
            self.analog_matrix[market] = matrix
            self.analog_scale[market] = np.maximum(iqr, [1, 1, 1, 1])

    def meta(self):
        return {'ready': True, 'method': 'word_char_tfidf', 'semantic_embeddings': False,
                'corpus_documents': len(self.documents), 'corpus_sha256': self.manifest['corpus_sha256'],
                'languages': list(LANGUAGES),
                'markets': [{'id': m, 'city': self.rows[m][0]['city'], 'currency': self.rows[m][0]['currency'],
                             'train_rows': len(self.rows[m])} for m in ('astana', 'bishkek')],
                'analogs': {'allowed_split': 'train', 'features': list(FIELDS),
                            'method': 'IQR-scaled Euclidean distance; price excluded', 'images_market': 'bishkek'},
                'retrieval': {'word_weight': .35, 'char_weight': .65, 'minimum_raw_score': .055,
                              'relative_top_score': .45, 'topic_gate': True,
                              'score_is_probability': False},
                'source_count': len(self.manifest['source_sha256'])}

    def search(self, question, language='kk', market='all', limit=3):
        if not isinstance(question, str) or not 3 <= len(question.strip()) <= 1600:
            raise ValueError('Question must contain 3 to 1600 characters')
        if language not in LANGUAGES or market not in MARKETS or isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 5:
            raise ValueError('Invalid retrieval options')
        topics = _topics(question, market)
        if not topics:
            return []
        # Non-domain words alone must never produce a plausible but irrelevant answer.
        tokens = _tokens(question)
        query = ' '.join(tokens)
        if not query:
            return []
        word_scores = (self.word_index @ self.word.transform([query]).T).toarray().ravel()
        char_scores = (self.char_index @ self.char.transform([query]).T).toarray().ravel()
        # Character ngrams receive more weight because Russian/Kazakh suffixes
        # often make an otherwise relevant question have zero exact word overlap.
        raw = .35 * word_scores + .65 * char_scores
        candidates = []
        for index, doc in enumerate(self.documents):
            # DALE is a named project method. An explicit question may explain
            # it from its Astana source even when the UI currently shows Bishkek.
            # The source retains its Astana market label; numerical analogs never cross.
            explicit_dale = doc['topic'] == 'dale' and 'dale' in topics
            if doc['language'] != language or (market != 'all' and doc['market'] not in ('all', market) and not explicit_dale):
                continue
            if doc['topic'] not in topics:
                continue
            if raw[index] < .055:
                continue
            candidates.append((float(raw[index]), doc))
        candidates.sort(key=lambda x: (-x[0], x[1]['id']))
        if not candidates:
            return []
        cutoff = candidates[0][0] * .45
        result = []
        for score, doc in candidates:
            if score < cutoff or len(result) == limit:
                break
            result.append({key: copy.deepcopy(value) for key, value in doc.items() if key != 'keywords'} | {'score': round(score, 6)})
        return result

    def analogs(self, market, features, limit=3):
        if market not in ('astana', 'bishkek') or isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 5:
            raise ValueError('Invalid analog options')
        if not isinstance(features, dict):
            raise ValueError('Features must be an object')
        values = dict(features)
        if 'current_floor' in values and 'floor' not in values:
            values['floor'] = values.pop('current_floor')
        if set(values) != set(FIELDS):
            raise ValueError('Provide exactly area_m2, rooms, floor, total_floors')
        bounds = {'area_m2': (15 if market == 'bishkek' else 10, 500),
                  'rooms': (1, 6 if market == 'bishkek' else 10),
                  'floor': (1, 40 if market == 'bishkek' else 60),
                  'total_floors': (1, 50 if market == 'bishkek' else 70)}
        for name in FIELDS:
            value = values[name]
            if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value):
                raise ValueError('Analog features must be finite numbers')
            if not bounds[name][0] <= value <= bounds[name][1] or (name != 'area_m2' and value != int(value)):
                raise ValueError('Analog feature outside supported bounds')
        if values['floor'] > values['total_floors']:
            raise ValueError('Floor exceeds building height')
        x = np.array([values[key] for key in FIELDS])
        distances = np.sqrt(np.mean(((self.analog_matrix[market] - x) / self.analog_scale[market]) ** 2, axis=1))
        order = sorted(range(len(distances)), key=lambda i: (float(distances[i]), self.rows[market][i]['id']))
        selected, groups = [], set()
        for i in order:
            row = self.rows[market][i]
            if row['group_id'] in groups:
                continue
            groups.add(row['group_id'])
            result = {key: copy.deepcopy(value) for key, value in row.items() if not key.startswith('_')}
            result['distance'] = round(float(distances[i]), 6)
            selected.append(result)
            if len(selected) == limit:
                break
        return selected

    def source(self, source_id, language='kk'):
        if not isinstance(source_id, str) or language not in LANGUAGES:
            return None
        if source_id in self.by_id:
            return {key: copy.deepcopy(value) for key, value in self.by_id[source_id].items() if key != 'keywords'}
        row = self.analog_by_id.get(source_id)
        if row is None:
            return None
        f = row['features']
        if language == 'ru':
            title = ('Аналог Астаны' if row['market'] == 'astana' else 'Аналог Бишкека') + ' · ' + row['record_id']
            text = f"Архивное объявление: {f['area_m2']:g} м², {f['rooms']:g} комнат, этаж {f['floor']:g} из {f['total_floors']:g}. Цена предложения {_plain_number(row['price'])} {row['currency']}. Объект только из train. Это не подтверждённая сделка и не новая оценка."
        else:
            title = ('Астана аналогы' if row['market'] == 'astana' else 'Бішкек аналогы') + ' · ' + row['record_id']
            text = f"Мұрағат хабарландыруы: {f['area_m2']:g} м², {f['rooms']:g} бөлме, {f['total_floors']:g} қабатты үйдің {f['floor']:g}-қабаты. Ұсыныс бағасы {_plain_number(row['price'])} {row['currency']}. Нысан тек train бөлігінен. Бұл расталған мәміле немесе жаңа бағалау емес."
        return {'id': source_id, 'title': title, 'text': text, 'source_type': 'train_listing',
                'source_ref': row['source_ref'], 'market': row['market'], 'language': language,
                'topic': 'analogs', 'source_url': None}

    def image_path(self, source_id):
        row = self.analog_by_id.get(source_id) if isinstance(source_id, str) else None
        if not row or row['market'] != 'bishkek' or row['split'] != 'train':
            return None
        directory = (self.root / 'data/photo_bishkek').resolve()
        path = (directory / row['_image_path']).resolve()
        if not path.is_relative_to(directory) or not path.is_file() or _sha(path) != row['_image_sha256']:
            raise ValueError('Analog image checksum mismatch')
        return path
