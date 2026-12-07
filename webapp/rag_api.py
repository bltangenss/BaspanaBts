"""Local, read-only retrieval augmented assistant; price models are unchanged."""
from __future__ import annotations

import math
from pathlib import Path
import re
import threading
import uuid
from typing import Literal

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field, StrictFloat, StrictInt, field_validator, model_validator
from starlette.concurrency import run_in_threadpool


class AskRequest(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    question: str = Field(min_length=3, max_length=1000)
    language: Literal['kk', 'ru'] = 'kk'
    market: Literal['astana', 'bishkek'] = 'bishkek'

    @field_validator('question')
    @classmethod
    def clean_question(cls, value):
        value = value.strip()
        if len(value) < 3 or any(ord(c) < 32 and c not in '\n\t' for c in value):
            raise ValueError('Invalid question')
        return value


class AnalogFeatures(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    area_m2: StrictFloat | StrictInt = Field(ge=15, le=500)
    rooms: StrictInt = Field(ge=1, le=6)
    floor: StrictInt = Field(ge=1, le=40)
    total_floors: StrictInt = Field(ge=1, le=50)

    @model_validator(mode='after')
    def check_floor(self):
        if not math.isfinite(self.area_m2) or self.floor > self.total_floors:
            raise ValueError('Invalid apartment features')
        return self


class AnalogRequest(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    market: Literal['astana', 'bishkek']
    language: Literal['kk', 'ru'] = 'kk'
    features: AnalogFeatures
    limit: StrictInt = Field(default=3, ge=1, le=3)


CITATION = re.compile(r'\[([A-Za-z][A-Za-z0-9_-]{0,80})\]')
NUMBER = re.compile(r'(?<![\w])\d+(?:[.,]\d+)?')


def numeric_tokens(text):
    # Collapse thousands separators only between complete 3-digit groups.
    text = re.sub(r'(?<=\d)[ \u00a0\u202f](?=\d{3}(?:\D|$))', '', text)
    text = re.sub(r'(?<=\d),(?=\d{3}(?:\D|$))', '', text)
    return {float(x.replace(',', '.')) for x in NUMBER.findall(text)}


def validate_generated(text, sources):
    """Mechanical provenance checks; this is not semantic entailment proof."""
    if not isinstance(text, str) or not 10 <= len(text.strip()) <= 8000:
        return False, 'invalid_length'
    ids = {str(source['id']) for source in sources}
    cited = CITATION.findall(text)
    if not cited or not set(cited).issubset(ids):
        return False, 'invalid_citations'
    if re.search(r'https?://|<\s*(script|iframe)|<think>', text, re.I):
        return False, 'unsupported_output'
    if any(source.get('topic') == 'photo_cnn' for source in sources):
        # Conservative regression guard for an observed lost-negation error.
        # Full semantic entailment is still not guaranteed by this pattern.
        for sentence in re.split(r'(?<=[.!?])\s+|\n', text):
            if not re.search(r'квартир|цен|заново|пәтер|баға|қайта', sentence, re.I):
                continue
            russian = re.search(r'\bCNN\b[^.!?\n]{0,100}\b(?:обучена|обучалась|переобучена|дообучена|обучили|обучали)\b', sentence, re.I)
            kazakh = re.search(r'\bCNN\b[^.!?\n]{0,100}(?:оқытылған|үйретілген)', sentence, re.I)
            price_training = re.search(r'заново|переобучен|дообучен|на\s+(?:квартирн\w*\s+)?цен\w*', sentence, re.I)
            if russian and price_training and not re.search(r'\bне\s+(?:была\s+)?(?:обучена|обучалась|переобучена|дообучена|обучили|обучали)', russian.group(), re.I):
                return False, 'contradictory_cnn_training_claim'
            if kazakh and not re.search(r'ImageNet|емес', sentence, re.I):
                return False, 'contradictory_cnn_training_claim'
    # Cite source cards instead of allowing model-invented URLs or numeric facts.
    clean = CITATION.sub('', text)
    clean = re.sub(r'(?m)^\s*\d+[.)]\s+', '', clean)
    source_numbers = numeric_tokens(' '.join(CITATION.sub('', s['text']) for s in sources))
    if not numeric_tokens(clean).issubset(source_numbers):
        return False, 'unsupported_numbers'
    return True, None


def rag_router(root: Path, retriever_factory=None, generator_factory=None):
    router = APIRouter(prefix='/api/rag')
    initialization = threading.Lock()
    generation = threading.Lock()
    retriever = generator = None

    def retrieval():
        nonlocal retriever
        with initialization:
            if retriever is None:
                try:
                    if retriever_factory:
                        retriever = retriever_factory()
                    else:
                        from ml.rag_retrieval import RagRetriever
                        retriever = RagRetriever(root=root)
                except (ImportError, ValueError, KeyError, RuntimeError, OSError):
                    raise HTTPException(503, 'RAG_CORPUS_UNAVAILABLE') from None
        return retriever

    def language_model():
        nonlocal generator
        with initialization:
            if generator is None:
                try:
                    if generator_factory:
                        generator = generator_factory()
                    else:
                        from ml.rag_generation import LocalGenerator
                        generator = LocalGenerator()
                except (ImportError, ValueError, KeyError, RuntimeError, OSError):
                    raise HTTPException(503, 'RAG_MODEL_UNAVAILABLE') from None
        return generator

    @router.get('/meta')
    def meta():
        corpus = retrieval().meta()
        try:
            status = language_model().status()
        except HTTPException:
            status = {'ready': False, 'model': 'Local language model'}
        return {
            'ready': bool(status.get('ready')),
            'generator': {key: status[key] for key in ('ready', 'model', 'loaded', 'backend', 'style') if key in status},
            'corpus': {'documents': corpus.get('corpus_documents', 0),
                       'method': corpus.get('method'), 'sha256': corpus.get('corpus_sha256')},
            'markets': [
                {'id': 'bishkek', 'label_kk': 'Бішкек', 'label_ru': 'Бишкек', 'currency': 'USD'},
                {'id': 'astana', 'label_kk': 'Астана', 'label_ru': 'Астана', 'currency': 'KZT'}],
            'sample_questions': {
                'kk': ['Фото баға болжамына қалай қатысады?', 'Модельдің орташа қатесі қандай?', 'DALE нені түсіндіреді?'],
                'ru': ['Как фотография участвует в прогнозе цены?', 'Какая средняя ошибка у модели?', 'Что объясняет DALE?']}}

    @router.get('/sources/{source_id}')
    def source(source_id: str, language: Literal['kk', 'ru'] = 'kk'):
        item = retrieval().source(source_id, language=language)
        if item is None:
            raise HTTPException(404, 'RAG_SOURCE_NOT_FOUND')
        return item

    @router.get('/analogs/{property_id}/image')
    def image(property_id: str):
        path = retrieval().image_path(property_id)
        if path is None:
            raise HTTPException(404, 'RAG_IMAGE_NOT_FOUND')
        path = Path(path).resolve()
        allowed = (root / 'data/photo_bishkek/images').resolve()
        if not path.is_relative_to(allowed) or not path.is_file() or path.suffix != '.jpg':
            raise HTTPException(404, 'RAG_IMAGE_NOT_FOUND')
        return FileResponse(path, media_type='image/jpeg')

    async def compose(question, sources, language, market):
        if not sources:
            return {
                'answer': ('База ішінен бұл сұраққа жеткілікті дерек табылмады.' if language == 'kk' else
                           'В базе не найдено достаточно сведений для ответа на этот вопрос.'),
                'answer_mode': 'insufficient_evidence', 'sources': [],
                'generator': {'model': None, 'elapsed_ms': 0}}
        if not generation.acquire(blocking=False):
            raise HTTPException(429, 'RAG_BUSY')
        try:
            engine = await run_in_threadpool(language_model)
            try:
                result = await run_in_threadpool(engine.generate, question, sources, language,
                    {'market': market, 'currency': 'USD' if market == 'bishkek' else 'KZT'})
            except (TimeoutError, ConnectionError, OSError, ValueError, RuntimeError) as error:
                if str(error) == 'RAG_UNSUPPORTED_GENERATION':
                    result = {'text': '', 'model': engine.status().get('model'),
                              'style': 'extractive', 'elapsed_ms': 0, 'invalid_selection': True}
                else:
                    raise HTTPException(503, 'RAG_MODEL_UNAVAILABLE') from None
            answer = result.get('text', '')
            valid, reason = validate_generated(answer, sources)
            if result.get('invalid_selection'):
                valid, reason = False, 'unsupported_source_selection'
            if result.get('finish_reason') == 'length':
                valid, reason = False, 'truncated_generation'
            if not valid:
                answer = ('Жасалған жауап дереккөздерді тексеруден өтпеді. Табылған үзінділер төменде берілген.'
                          if language == 'kk' else 'Сгенерированный ответ не прошёл проверку источников. Найденные выдержки приведены ниже.')
            return {'answer': answer, 'answer_mode': 'generated' if valid else 'evidence_only',
                    'sources': sources, 'generator': {'model': result.get('model'),
                    'elapsed_ms': result.get('elapsed_ms', 0), 'style': result.get('style')}, 'validation': {
                    'citations_and_numbers_checked': valid, 'rejection_reason': reason,
                    'semantic_entailment_guaranteed': False}}
        finally:
            generation.release()

    @router.post('/ask')
    async def ask(body: AskRequest):
        rt = await run_in_threadpool(retrieval)
        sources = await run_in_threadpool(rt.search, body.question, body.language, body.market, 3)
        result = await compose(body.question, sources, body.language, body.market)
        return {**result, 'request_id': str(uuid.uuid4())}

    @router.post('/analogs')
    async def analogs(body: AnalogRequest):
        rt = await run_in_threadpool(retrieval)
        items = await run_in_threadpool(rt.analogs, body.market, body.features.model_dump(), body.limit)
        sources = [rt.source(item['id'], language=body.language) for item in items]
        sources = [item for item in sources if item is not None]
        question = ('Осы ұқсас пәтерлерді қысқаша салыстыр. Тек берілген сипаттамалар мен хабарландыру бағасын пайдалан.'
                    if body.language == 'kk' else 'Кратко сравни эти похожие квартиры по указанным характеристикам и ценам объявлений.')
        # Retrieval cards remain useful when local generation is unavailable.
        try:
            result = await compose(question, sources, body.language, body.market)
        except HTTPException as error:
            if error.status_code not in (503, 429):
                raise
            result = {'answer': None, 'answer_mode': 'evidence_only', 'sources': sources,
                      'generator': {'model': None, 'elapsed_ms': 0}, 'generation_error': error.detail}
        summary = result.pop('answer')
        return {**result, 'summary': summary, 'items': items, 'market': body.market,
                'currency': 'USD' if body.market == 'bishkek' else 'KZT', 'request_id': str(uuid.uuid4())}

    def close():
        if generator is not None and callable(getattr(generator, 'close', None)):
            generator.close()

    router.rag_close = close
    return router
