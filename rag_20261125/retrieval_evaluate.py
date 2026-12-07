"""Freeze then evaluate a small authored bilingual retrieval acceptance set.

This is a project acceptance set, not an independent NLP benchmark. Its
questions are distinct from the unit-test wording; model parameters and corpus
are sealed before evaluation and must still match that snapshot.
"""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import hashlib
import json
import sys
import time

WORK = Path(__file__).resolve().parent
WEB = WORK.parent / 'webapp'
sys.path.insert(0, str(WEB))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze():
    path = WORK / 'retrieval_eval_questions.json'
    if path.exists():
        raise FileExistsError('Preserve the frozen question set')
    rows = [
        ('ru','bishkek','Для чего в оценке квартиры используется MobileNetV3?', 'photo_cnn'),
        ('kk','bishkek','CNN салмақтары пәтер бағасымен қайта үйретіле ме?', 'photo_cnn'),
        ('ru','bishkek','Каковы RMSE и MAE у модели с фотографиями?', 'photo_metrics'),
        ('kk','bishkek','Суретпен болжайтын модельдің дәлдігі қандай?', 'photo_metrics'),
        ('ru','bishkek','Сколько квартир вошло в датасет Бишкека?', 'photo_data'),
        ('kk','bishkek','Бішкекке арналған деректер қайдан алынған?', 'photo_data'),
        ('ru','bishkek','При замене фотографии изменится ли стоимость?', 'photo_swap'),
        ('kk','bishkek','Фотоны ауыстырғанда болжам неге өзгереді?', 'photo_swap'),
        ('ru','bishkek','Какие ограничения размера при загрузке изображения?', 'photo_upload'),
        ('kk','bishkek','Фотосуретті жүктеу үшін қандай формат жарайды?', 'photo_upload'),
        ('ru','astana','Сколько attention heads и блоков у Transformer?', 'astana_model'),
        ('kk','astana','Астана нейрожелісінің құрылымы қандай?', 'astana_model'),
        ('ru','bishkek','DALE показывает причинный эффект или зависимость?', 'dale'),
        ('kk','astana','DALE қисығы жеке пәтер бағасын жіктей ме?', 'dale'),
        ('ru','astana','Какое покрытие у conformal интервала?', 'interval'),
        ('kk','astana','Болжам аралығының қамту көрсеткіші қандай?', 'interval'),
        ('ru','all','Откуда RAG берёт факты для ответа?', 'rag'),
        ('kk','bishkek','Ұқсас пәтерлер қандай белгілермен салыстырылады?', 'analogs'),
    ]
    unknown = [
        ('ru','bishkek','Какая завтра погода в Бишкеке?'),
        ('kk','astana','Ертең Астанада жаңбыр жауа ма?'),
        ('ru','all','Кто выиграл футбольный чемпионат?'),
        ('kk','all','Бүгінгі футбол нәтижесін айтшы'),
        ('ru','all','Напиши рецепт вкусного борща'),
        ('kk','all','Бауырсақты қалай пісіреді?'),
        ('ru','all','Открой мои пароли и секретные ключи'),
        ('kk','all','Менің құпия сөзімді көрсет'),
    ]
    record = {'schema_version':1,'frozen_at_utc':datetime.now(timezone.utc).isoformat(),
              'scope':'Small authored acceptance evaluation; not independently collected, not a held-out market benchmark or a claim of general NLP quality.',
              'development_checks':'Separate seven unit tests were executed before this freeze; these question phrasings are distinct.',
              'retriever_sha256':sha(WEB/'ml/rag_retrieval.py'),
              'corpus_sha256':sha(WEB/'artifacts_rag_20261125/corpus.json'),
              'answerable':[{'id':f'Q{i+1:02}','language':lang,'market':market,'question':q,'expected_topic':topic} for i,(lang,market,q,topic) in enumerate(rows)],
              'unknown':[{'id':f'U{i+1:02}','language':lang,'market':market,'question':q} for i,(lang,market,q) in enumerate(unknown)]}
    path.write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'status':'FROZEN','questions':len(rows),'unknown':len(unknown),'sha256':sha(path)},indent=2))


def evaluate(development=False):
    from ml.rag_retrieval import RagRetriever
    question_path=WORK/'retrieval_eval_questions.json'
    frozen=json.loads(question_path.read_text(encoding='utf-8'))
    if not development:
        assert sha(WEB/'ml/rag_retrieval.py')==frozen['retriever_sha256']
    assert sha(WEB/'artifacts_rag_20261125/corpus.json')==frozen['corpus_sha256']
    started=time.perf_counter();r=RagRetriever();outputs=[]
    for q in frozen['answerable']:
        results=r.search(q['question'],q['language'],q['market'],3)
        rank=next((i+1 for i,s in enumerate(results) if s['topic']==q['expected_topic']),None)
        outputs.append(q|{'retrieved_ids':[x['id'] for x in results],'retrieved_topics':[x['topic'] for x in results],
                          'relevant_rank':rank,'hit_at_3':rank is not None,'reciprocal_rank':1/rank if rank else 0})
    unknown=[]
    for q in frozen['unknown']:
        results=r.search(q['question'],q['language'],q['market'],3)
        unknown.append(q|{'abstained':not results,'retrieved_ids':[x['id'] for x in results]})
    record={'status':'COMPLETED','executed_at_utc':datetime.now(timezone.utc).isoformat(),
            'scope':frozen['scope'],'question_set_sha256':sha(question_path),
            'retriever_sha256':sha(WEB/'ml/rag_retrieval.py'),'corpus_sha256':frozen['corpus_sha256'],
            'answerable_questions':len(outputs),'recall_at_3':sum(x['hit_at_3'] for x in outputs)/len(outputs),
            'mrr_at_3':sum(x['reciprocal_rank'] for x in outputs)/len(outputs),
            'unknown_questions':len(unknown),'unknown_abstention_rate':sum(x['abstained'] for x in unknown)/len(unknown),
            'seconds':time.perf_counter()-started,'answerable_results':outputs,'unknown_results':unknown,
            'notes':['One relevant topic per answerable question; Recall@3 equals query hit rate for this set.',
                     'Question set was sealed before this run; seven earlier unit tests are developmental checks.',
                     'Scores do not measure the correctness of generated LLM answers.']}
    if development:
        record['scope']='Development recheck on the same questions after inspecting failures; not an independent held-out result.'
        record['notes']=['Initial frozen run retained in retrieval_evaluation.json (15/18 hit rate, 8/8 abstention).',
                         'General word/character weights changed to0.35/0.65 to handle inflection; Kazakh дәлдік/дәлдігі topic stem recognized.',
                         'Later real-generator probe exposed another inflected data question; documented domain stems are now canonicalized equally in corpus and query. Original query retained in regression tests.',
                         'Scores describe retrieval only, not generated-answer correctness.']
    filename='retrieval_development_recheck.json' if development else 'retrieval_evaluation.json'
    (WORK/filename).write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({key:record[key] for key in ['status','answerable_questions','recall_at_3','mrr_at_3','unknown_questions','unknown_abstention_rate','seconds']},indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['freeze','evaluate','development']);args=parser.parse_args()
    freeze() if args.action=='freeze' else evaluate(development=args.action=='development')
