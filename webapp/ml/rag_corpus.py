"""Build an allowlisted, bilingual evidence corpus from frozen project results.

This builder never reads private valuation history, raw listing descriptions or
source prompts. Numeric claims come from the actual saved research artifacts.
"""
from pathlib import Path
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / 'artifacts_rag_20261125'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(root=ROOT, output=None):
    root = Path(root).resolve()
    output = Path(output or root / 'artifacts_rag_20261125')
    hashes = {}

    def load(name):
        path = (root / name).resolve()
        if not path.is_relative_to(root):
            raise ValueError('Corpus source outside project')
        hashes[name] = sha(path)
        return json.loads(path.read_text(encoding='utf-8'))

    active = load('active_model.json')
    deploy = active['artifact_dir']
    am = load(deploy + '/metadata.json')
    ar = load(deploy + '/results.json')
    splits = load(deploy + '/split_indices.json')
    dale = load(deploy + '/dale.json')
    pm = load('artifacts_photo_20261125/metadata.json')
    pr = load('artifacts_photo_20261125/results.json')
    pd = load('data/photo_bishkek/manifest.json')
    inference = load('artifacts_photo_20261125/inference_verification.json')
    for name in ['data/data.csv', 'data/photo_bishkek/records.json', 'ml/README.md', 'ml/photo_model.py']:
        hashes[name] = sha(root / name)
    assert hashes[deploy + '/results.json'] == active['results_sha256']
    assert hashes['data/data.csv'] == ar['data_sha256']
    assert hashes['data/photo_bishkek/records.json'] == pd['records_sha256']
    docs = []

    def add(topic, market, title_ru, title_kk, ru, kk, source, keywords, url=None):
        for lang, title, text in [('ru', title_ru, ru), ('kk', title_kk, kk)]:
            docs.append({'id': f'K{len(docs)+1:02}', 'topic': topic,
                         'market': market, 'language': lang, 'title': title,
                         'text': text, 'source_type': 'project',
                         'source_ref': 'webapp/' + source,
                         'source_url': url, 'keywords': keywords})

    add('photo_cnn', 'bishkek', 'Как CNN использует фотографию', 'CNN фотосуретті қалай пайдаланады',
        'Фото-модель использует предварительно обученную MobileNetV3-Small (ImageNet). '
        f'CNN заморожена: {pm["cnn"]["frozen_parameters"]} параметров. Она преобразует пиксели в 576 признаков. '
        f'Обученная регрессионная сеть с {pm["cnn"]["trainable_parameters"]} параметрами объединяет их с площадью, '
        'комнатами, этажом и этажностью и выдаёт USD. Это transfer learning: ценовая часть обучена на парах фото/цена, '
        'вся CNN на квартирных ценах заново не обучалась.',
        'Фото-модельде ImageNet арқылы алдын ала үйретілген MobileNetV3-Small қолданылады. '
        f'CNN-нің {pm["cnn"]["frozen_parameters"]} параметрі бекітілген. Ол сурет пиксельдерінен 576 белгі шығарады. '
        f'{pm["cnn"]["trainable_parameters"]} параметрі бар регрессиялық желі кескін белгілерін аудан, бөлме саны, '
        'қабат және үй қабаттарымен біріктіріп, USD бағасын есептейді. Бұл transfer learning: бағалау басы фото–баға '
        'жұптарымен үйретілген; CNN түгелдей пәтер бағасымен қайта оқытылмаған.',
        'artifacts_photo_20261125/metadata.json#cnn',
        'cnn свертка свёртка мобилнет mobilenet image фото фотосурет сурет пиксель transfer learning frozen заморожена',
        'https://arxiv.org/abs/1905.02244')
    mm, tb = pr['metrics']
    add('photo_metrics', 'bishkek', 'Измеренная ошибка фото-модели', 'Фото-модельдің өлшенген қатесі',
        f'На {pr["test_n"]} одинаковых тестовых объектах Бишкека фото + характеристики: '
        f'MAE {mm["mae_usd"]:.2f} USD, RMSE {mm["rmse_usd"]:.2f} USD, R² {mm["r2"]:.4f}. '
        f'Модель только по характеристикам: MAE {tb["mae_usd"]:.2f} USD. '
        'Показаны модели, выбранные по validation. Размеры двух регрессионных сетей различаются. '
        'Этот результат не гарантирует улучшения на другом рынке; R² не является процентом точности.',
        f'Бішкектің бірдей {pr["test_n"]} тест нысанында фото + сипаттамалар моделі: '
        f'MAE {mm["mae_usd"]:.2f} USD, RMSE {mm["rmse_usd"]:.2f} USD, R² {mm["r2"]:.4f}. '
        f'Тек сипаттамалар моделі: MAE {tb["mae_usd"]:.2f} USD. '
        'Модельдер validation арқылы таңдалған. Екі регрессиялық желінің параметр саны әртүрлі. '
        'Басқа нарықта жақсару кепілдігі жоқ; R² — дәлдік пайызы емес.',
        'artifacts_photo_20261125/results.json#metrics',
        'ошибка точность mae rmse r2 r² сапа қате дәлдік метрика нәтиже фото')
    add('photo_data', 'bishkek', 'Датасет Бишкека и цены USD', 'Бішкек датасеті және USD бағасы',
        f'Источник — Murat Raimbekov, Bishkek Real Estate Dataset. Использовано {pd["rows"]} пар '
        f'фотография/характеристики/цена, {pd["groups"]} групп возможных дублей. '
        f'Train {pd["split_counts"]["train"]}, validation {pd["split_counts"]["validation"]}, test {pd["split_counts"]["test"]}. '
        'Период источника: декабрь 2025 — январь 2026. Цена — предложение продавца в USD, не подтверждённая сделка. '
        'Автор декларирует CC-BY-4.0; права владельцев исходных фотографий отдельно не подтверждены.',
        f'Дереккөзі — Murat Raimbekov жариялаған Bishkek Real Estate Dataset. '
        f'{pd["rows"]} фото–сипаттама–баға жұбы және {pd["groups"]} ықтимал қайталану тобы бар. '
        f'Train {pd["split_counts"]["train"]}, validation {pd["split_counts"]["validation"]}, test {pd["split_counts"]["test"]}. '
        'Кезеңі: 2025 жылғы желтоқсан — 2026 жылғы қаңтар. Баға — сатушы ұсынған USD сомасы, расталған мәміле емес. '
        'Автор CC-BY-4.0 лицензиясын көрсеткен; бастапқы фото иелерінің құқықтары бөлек расталмаған.',
        'data/photo_bishkek/manifest.json',
        'датасет dataset дерек жинақ источник автор лицензия лицензиясы train test validation split бөлу бишкек bishkek бішкек usd доллар',
        pd['source_url'])
    add('photo_swap', 'bishkek', 'Проверка реального влияния фото', 'Фото әсерін нақты тексеру',
        'При одинаковых характеристиках 69 м², 3 комнаты, этаж 1 из 2 две заранее выбранные фотографии '
        f'дали {inference["photo_one"]["price_usd"]:.2f} и {inference["photo_two"]["price_usd"]:.2f} USD. '
        f'Табличный прогноз в обоих случаях {inference["photo_one"]["tabular_price_usd"]:.2f} USD. '
        'Имя файла не входит в модель. Эта проверка показывает зависимость от пикселей, '
        'но разность не является стоимостью ремонта или причинной надбавкой.',
        'Бірдей 69 м², 3 бөлме, 2 қабатты үйдің 1-қабаты сипаттамаларында алдын ала таңдалған екі фото '
        f'{inference["photo_one"]["price_usd"]:.2f} және {inference["photo_two"]["price_usd"]:.2f} USD берді. '
        f'Тек сипаттамалар бағасы екеуінде де {inference["photo_one"]["tabular_price_usd"]:.2f} USD. '
        'Файл атауы модель кірісіне берілмейді. Бұл пиксельге тәуелділікті көрсетеді; '
        'айырма жөндеу құны немесе себептік үстеме емес.',
        'artifacts_photo_20261125/inference_verification.json',
        'влияние фото поменять заменить разница ремонт пиксели әсер ауыстыр өзгер айырма жөндеу')
    add('photo_upload', 'bishkek', 'Как загрузить фото и получить прогноз', 'Фото жүктеп болжам алу',
        'В разделе «Фото арқылы / По фотографии» загрузите JPEG, PNG или WebP до 8 МиБ. '
        'Каждая сторона минимум 64 px, максимум 16 мегапикселей, без анимации. Введите площадь 15–500 м², '
        '1–6 комнат, этаж 1–40, этажность 1–50; этаж не выше этажности. '
        'Фото обрабатывается локально и не записывается в историю оценок. '
        'Модель не подтверждает, что фото принадлежит указанной квартире.',
        '«Фото арқылы» бөлімінде 8 МиБ-тан аспайтын JPEG, PNG немесе WebP жүктеңіз. '
        'Әр жағы кемінде 64 px, көлемі 16 мегапиксельге дейін, анимациясыз болуы керек. '
        'Аудан 15–500 м², бөлме 1–6, қабат 1–40, үй қабаты 1–50; пәтер қабаты үйден аспайды. '
        'Фото жергілікті өңделеді, бағалау тарихына жазылмайды. '
        'Модель фотоның осы пәтерге тиесілі екенін растамайды.',
        'ml/photo_model.py#image_tensor-and-validate_features',
        'загрузить загрузка формат jpeg png webp размер ограничение жүктеу жүктеймін суретті файл')
    add('markets', 'all', 'Астана/KZT и Бишкек/USD — разные эксперименты', 'Астана/KZT және Бішкек/USD — бөлек тәжірибелер',
        'В Baspana два отдельных рынка: табличная модель Астаны выдаёт KZT, фото-модель Бишкека — USD. '
        'В астанинском датасете нет фотографий. Снимки Бишкека не прикреплялись к астанинским строкам. '
        'Пересчёт валют не превращает модель Бишкека в модель Астаны. '
        'Данные архивные; текущая или будущая рыночная цена по ним отдельно не проверена.',
        'Baspana-да екі бөлек нарық бар: Астана сипаттамалар моделі KZT, Бішкек фото-моделі USD береді. '
        'Астана датасетінде фотосуреттер жоқ. Бішкек фотолары Астана жолдарына тіркелмеген. '
        'Валюта ауыстыру Бішкек моделін Астана моделіне айналдырмайды. '
        'Деректер мұрағаттық; қазіргі немесе болашақ нарық бағасы бөлек тексерілмеген.',
        'artifacts_photo_20261125/metadata.json#dataset-and-notes',
        'валюта доллар тенге теңге usd kzt қала город астана бишкек бішкек будущий текущий сегодня 2027 нарық нарығы')
    add('astana_model', 'astana', 'Архитектура модели Астаны', 'Астана моделінің құрылымы',
        f'Активная модель Астаны — FT-Transformer-inspired, {ar["training"]["parameter_count"]} параметра. '
        'Пять числовых и три категориальных признака преобразуются в 8 токенов размерности 32; '
        'добавляется CLS, затем 3 Transformer-блока с 4 attention heads. '
        'LayerNorm и Linear выдают log1p-цену; обратное преобразование возвращает KZT. '
        'Это обученная сеть для табличных признаков; она не обрабатывает фотографию.',
        f'Астананың белсенді моделі — FT-Transformer-inspired, {ar["training"]["parameter_count"]} параметр. '
        'Бес сандық және үш категориялық белгі 32 өлшемді 8 токенге түрленеді; CLS қосылады. '
        'Одан кейін 4 attention head бар 3 Transformer блогы өтеді. '
        'LayerNorm және Linear log1p-бағаны шығарады, кері түрлендіру KZT береді. '
        'Бұл кестелік белгілермен үйретілген желі; фотосурет бұл модельге берілмейді.',
        deploy + '/metadata.json#architecture',
        'transformer трансформер архитектура модель терең оқыту deep learning attention токен cls құрылым')
    at = ar['metrics']['ft_transformer']; hgb = ar['metrics']['hgb']
    add('astana_metrics', 'astana', 'Ошибка модели Астаны', 'Астана моделінің қатесі',
        f'На {ar["split"]["test"]["n"]} тестовых квартирах FT-Transformer: MAE {at["mae_kzt"]:.2f} KZT, '
        f'RMSE {at["rmse_kzt"]:.2f} KZT, R² {at["r2"]:.4f}. '
        f'HGB имеет меньшую MAE: {hgb["mae_kzt"]:.2f} KZT. '
        'Основная нейросеть выбрана по validation среди заранее заданных моделей. '
        'Глубокое обучение здесь не оказалось лучшим по всем метрикам. R² — не процент точности.',
        f'{ar["split"]["test"]["n"]} тест пәтерінде FT-Transformer: MAE {at["mae_kzt"]:.2f} KZT, '
        f'RMSE {at["rmse_kzt"]:.2f} KZT, R² {at["r2"]:.4f}. '
        f'HGB қатесі төмен: MAE {hgb["mae_kzt"]:.2f} KZT. '
        'Негізгі желі алдын ала белгіленген модельдер арасында validation бойынша таңдалған. '
        'Терең оқыту барлық метрикада үздік болмады. R² — дәлдік пайызы емес.',
        deploy + '/results.json#metrics',
        'ошибка точность mae rmse r2 r² hgb лучший салыстыру қате дәлдік нәтиже метрика')
    add('astana_data', 'astana', 'Источник и разбиение данных Астаны', 'Астана деректерінің көзі және бөлінісі',
        f'Источник — Turarr, Astana Real Estate Dataset, снимок конца марта 2026. '
        f'После очистки {ar["row_count"]} объявлений и {ar["group_count"]} групп. '
        'Разбиение: train 2143, validation 535, calibration 359, test 537. '
        'Группы возможных дублей не пересекаются. Признаки и цель стандартизованы только по train. '
        'Цена в KZT — предложение продавца. Фото и адреса в очищенный набор не включены.',
        f'Дереккөзі — Turarr, Astana Real Estate Dataset, 2026 жылғы наурыз соңы. '
        f'Тазалаудан кейін {ar["row_count"]} хабарландыру, {ar["group_count"]} топ бар. '
        'Бөлініс: train 2143, validation 535, calibration 359, test 537. '
        'Ықтимал қайталану топтары бөліктер арасында қиылыспайды. Белгілер мен мақсат тек train арқылы стандартталады. '
        'KZT бағасы — сатушы ұсынысы. Тазаланған жинаққа фото және мекенжай кірмейді.',
        deploy + '/results.json#source-and-split',
        'датасет dataset дерек жинақ источник автор train test validation calibration бөлу split астана',
        ar['source']['source_page'])
    add('dale', 'astana', 'Что объясняет DALE', 'DALE нені түсіндіреді',
        'DALE — Derivative-based Accumulated Local Effects. В Baspana вычисляются производные цены '
        'по числовым признакам модели Астаны в исходных единицах. На train производные усредняются '
        'по интервалам, интегрируются и центрируются. Кривая описывает среднюю зависимость предсказания от признака. '
        'DALE не является причинным эффектом или разложением цены отдельной квартиры. '
        'Это объяснение уже обученной сети; DALE не обучает модель и сам по себе не улучшает MAE.',
        'DALE — Derivative-based Accumulated Local Effects. Baspana-да Астана моделі бағасының сандық '
        'белгілер бойынша бастапқы өлшемдегі туындылары есептеледі. Train бөлігінде туындылар аралықтарда '
        'орташаланып, интегралданып, центрленеді. Қисық болжамның белгіге орташа тәуелділігін көрсетеді. '
        'DALE себептік әсер немесе жеке пәтер бағасының жіктелуі емес. '
        'Ол үйретілген желіні түсіндіреді; модельді оқытпайды және MAE-ні өздігінен жақсартпайды.',
        'ml/README.md#interval-and-dale',
        'dale дале дэйл түсіндір түсіндіреді explain derivative градиент производная туынды әсер влияние площадь аудан')
    iv = ar['interval']
    add('interval', 'astana', 'Прогнозный интервал и его ограничение', 'Болжам аралығы және шектеуі',
        f'У модели Астаны split conformal интервал: номинальное покрытие {iv["nominal_coverage"]*100:.0f}%, '
        f'calibration {iv["calibration_n"]} объектов, радиус {iv["radius_kzt"]:.2f} KZT. '
        f'Измеренное покрытие test {iv["test_coverage"]*100:.2f}% на {iv["test_n"]} объектах. '
        'Это не вероятность правильности конкретной цены. Для дорогих объектов покрытие хуже. '
        'При изменении рынка гарантии требуют проверки. У фото-модели калиброванный интервал не измерен.',
        f'Астана моделінде split conformal аралығы бар: номиналды қамту {iv["nominal_coverage"]*100:.0f}%, '
        f'calibration {iv["calibration_n"]} нысан, радиус {iv["radius_kzt"]:.2f} KZT. '
        f'{iv["test_n"]} тест нысанында өлшенген қамту {iv["test_coverage"]*100:.2f}%. '
        'Бұл жеке бағаның дұрыс болу ықтималдығы емес. Қымбат нысандарда қамту төмен. '
        'Нарық ауысқанда кепілдік бөлек тексеріледі. Фото-модельдің калибрленген аралығы өлшенбеген.',
        deploy + '/results.json#interval',
        'интервал доверие уверенность диапазон покрытие conformal сенімді аралық қамту кепілдік guarantee')
    add('training', 'astana', 'Как обучались и выбирались модели', 'Модельдер қалай оқытылып таңдалды',
        'В основном опыте сравнивались 6 нейросетевых семейств по 5 seed: всего 30 запусков. '
        f'Выбрана 3-блочная CLS Transformer, seed {ar["seed"]}, эпоха {ar["training"]["best_epoch"]} '
        f'из {ar["training"]["epochs_executed"]} выполненных. Выбор основан на validation, а не test. '
        'Параметры шкал и категорий вычисляются только по train. Повторно использованный ранее изученный test '
        'не называется новым слепым тестом. Nested CV проведена отдельно и не меняла выбранную модель.',
        'Негізгі тәжірибеде 6 нейрожелі отбасы 5 seed бойынша салыстырылды: барлығы 30 іске қосу. '
        f'3 блокты CLS Transformer таңдалды: seed {ar["seed"]}, орындалған '
        f'{ar["training"]["epochs_executed"]} эпоханың {ar["training"]["best_epoch"]}-і. '
        'Таңдау test емес, validation арқылы жасалды. Шкалалар мен категориялар тек train арқылы есептелді. '
        'Бұрын қаралған test жаңа соқыр тест деп аталмайды. Nested CV бөлек өткізіліп, таңдалған модельді өзгертпеді.',
        deploy + '/results.json#training',
        'обучение train эпоха seed validation выбор оқыту үйрету таңдау эксперимент эксперименті')
    add('rag', 'all', 'Как работает помощник RAG', 'RAG көмекшісі қалай жұмыс істейді',
        'RAG — Retrieval-Augmented Generation: сначала поиск подтверждающих фрагментов, затем языковая '
        'генерация ответа с этими фрагментами в контексте. В Baspana поиск использует слова и символьные '
        'TF-IDF-признаки по проверенным материалам проекта; это лексический поиск, не нейронные embeddings. '
        'Языковая модель составляет ответ по найденным источникам. '
        'Расчёт цены остаётся у нейросетей оценки, RAG не переобучает их и не исправляет метрики.',
        'RAG — Retrieval-Augmented Generation: алдымен дәлел фрагменттері ізделеді, кейін тілдік модель '
        'сол мәтіндерді контекст ретінде пайдаланып жауап құрастырады. Baspana іздеуі тексерілген жоба '
        'материалдарындағы сөздер мен таңбалық TF-IDF белгілеріне сүйенеді; бұл лексикалық іздеу, нейрондық embedding емес. '
        'Тілдік модель табылған дереккөздер бойынша жауап береді. '
        'Бағаны бағалау нейрожелілері есептейді; RAG оларды қайта оқытпайды және метрикаларын өзгертпейді.',
        'artifacts_rag_20261125/corpus.json#rag',
        'rag раг помощник assistant көмекші поиск retrieval generation генерация tfidf tf-idf источник дереккөз',
        'https://arxiv.org/abs/2005.11401')
    add('analogs', 'all', 'Как подбираются похожие квартиры', 'Ұқсас пәтерлер қалай таңдалады',
        'Раздел аналогов ищет только среди обучающих train-объектов выбранного города. '
        'Сравниваются площадь, комнаты, этаж и этажность по расстоянию с масштабами IQR, вычисленными по train. '
        'Цена не используется для ранжирования; test, validation и calibration в индекс аналогов не входят. '
        'Один найденный дубль-групповой компонент показывается один раз. Фото доступно только у Бишкека. '
        'Цены аналогов — архивные предложения, не текущие сделки и не новый прогноз.',
        'Ұқсас пәтерлер тек таңдалған қаланың train нысандарынан ізделеді. '
        'Аудан, бөлме, қабат және үй қабаты train бойынша есептелген IQR шкалаларымен салыстырылады. '
        'Баға реттеуге қолданылмайды; test, validation және calibration нысандары аналог индексіне кірмейді. '
        'Бір қайталану тобынан бір ғана нысан көрсетіледі. Фото тек Бішкекте бар. '
        'Аналог бағалары — мұрағаттағы ұсыныстар, қазіргі мәмілелер немесе жаңа болжам емес.',
        'artifacts_rag_20261125/retrieval_manifest.json#analogs',
        'аналог похож подоб ұқсас салыстыр сравни сравнение train квартира пәтер')
    payload = {'schema_version': 1, 'kind': 'curated_bilingual_evidence',
               'source_sha256': hashes, 'documents': docs,
               'policy': 'Allowlist only; no private history/raw descriptions/source prompts. Numerical source chunks describe measured aggregate results; analog index uses train only.'}
    output.mkdir(parents=True, exist_ok=True)
    corpus = output / 'corpus.json'
    corpus.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    manifest = {'schema_version': 1, 'corpus_sha256': sha(corpus),
                'method': 'word_char_tfidf', 'semantic_embeddings': False,
                'documents': len(docs), 'source_sha256': hashes,
                'analogs': {'astana_train_rows': len(splits['train']['ids']),
                            'bishkek_train_rows': pd['split_counts']['train'],
                            'splits_allowed': ['train'], 'distance': 'root mean squared IQR-scaled numeric difference; no price',
                            'group_deduplication': True}}
    (output / 'retrieval_manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    return manifest


if __name__ == '__main__':
    print(json.dumps(build(), ensure_ascii=False, indent=2))
