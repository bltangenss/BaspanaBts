"""Run real local LLM on actual project retrieval, preserving answers and timing."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import re
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'webapp'))
from ml.rag_generation import LocalGenerator
from ml.rag_retrieval import RagRetriever


def main(only_cnn=False):
    retriever = RagRetriever()
    generator = LocalGenerator()
    report = {'status': 'RUNNING', 'started_at_utc': datetime.now(timezone.utc).isoformat(),
              'actual_retrieved_sources': True, 'cases': [], 'before': generator.status()}
    path = Path(__file__).with_name('generator_precision_verification.json' if only_cnn else 'generator_verification.json')
    cases = [('ru', 'bishkek', 'Как CNN использует фотографию квартиры?'),
             ('kk', 'bishkek', 'CNN пәтердің суретін қалай қолданады?'),
             ('ru', 'bishkek', 'Какая ошибка MAE у модели с фото?'),
             ('kk', 'bishkek', 'Фото моделі қандай деректермен оқытылған?'),
             ('ru', 'astana', 'Что делает DALE в проекте?'),
             ('kk', 'astana', 'DALE әдісі нені түсіндіреді?')]
    if only_cnn:
        cases = cases[:2]
    try:
        for language, market, question in cases:
            sources = retriever.search(question, language, market, limit=3)
            if not sources:
                raise AssertionError('Actual retriever returned no evidence for probe')
            started = time.monotonic()
            answer = generator.generate(question, sources, language, {'market': market})
            ids = set(re.findall(r'\[([^\]]+)\]', answer['text']))
            supplied = {source['id'] for source in sources}
            checked = bool(ids) and ids <= supplied and answer['finish_reason'] == 'stop'
            item = {'question': question, 'language': language, 'market': market,
                    'source_ids': sorted(supplied), 'source_text': [s['text'] for s in sources],
                    'response': answer, 'seconds': round(time.monotonic()-started, 3),
                    'citations_known_and_complete': checked}
            report['cases'].append(item)
            print(json.dumps(item, ensure_ascii=False), flush=True)
            path.write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
        report['status'] = 'PASS' if all(x['citations_known_and_complete'] for x in report['cases']) else 'REVIEW_REQUIRED'
        report['loaded'] = generator.status()
    except Exception as error:
        report['status'] = 'FAIL'
        report['error'] = str(error)
        raise
    finally:
        generator.close()
        report['after_close'] = generator.status()
        report['source_sha256'] = {name: hashlib.sha256((ROOT / 'webapp/ml' / name).read_bytes()).hexdigest()
                                   for name in ['rag_generation.py', 'rag_setup.py']}
        report['completed_at_utc'] = datetime.now(timezone.utc).isoformat()
        report['limits'] = ['Six development probes, not a held-out estimate of factuality',
                            'Citation-ID and stop checks do not prove semantic support; manual answer review required']
        path.write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
        print(json.dumps({'status': report['status'], 'cases': len(report['cases']), 'engine_closed': not report['after_close']['loaded']}, ensure_ascii=False))


if __name__ == '__main__':
    main(only_cnn='--only-cnn' in sys.argv[1:])
