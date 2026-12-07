# Baspana: FT-Transformer-inspired и DALE

Полное руководство: [README_DEEP_LEARNING_RU.txt](../../deep_learning_20261125/README_DEEP_LEARNING_RU.txt). Предыдущий текст сохранён в ../../deep_learning_20261125/legacy_guides/webapp/ml/README.md.

Модуль оценивает архивную **цену предложения продавца в KZT** для квартиры Астаны. Источник — Turarr, снимок автора конца марта 2026 года. Это не сумма подтверждённой сделки и не текущая рыночная оценка. История источника, CC0-декларация и оговорка отдельного raw-репозитория: ../data/metadata.json.

Входы: area_m2, rooms, current_floor, total_floors, year_of_construction, district, building_type, apartment_condition. CSV использует алиасы floor, year_built, condition. ID, цена и её производные не являются признаками. Неизвестные тип дома и состояние остаются категорией «Не указано».

## Архитектура и протокол

Пять стандартизованных числовых признаков получают обучаемые токены z_j*w_j+b_j; три категориальные one-hot группы преобразуются собственными embedding-таблицами. Это восемь исходных признаков, а не 23 отдельных dummy-токена. Основная сеть добавляет CLS: три pre-LayerNorm блока, размер токена 32, четыре attention heads, FFN 32→64→32 с GELU, dropout 0.1 и residual connections. Последние LayerNorm и Linear выдают стандартизованную log1p-цену; expm1 возвращает KZT. Поправка на логнормальное смещение среднего не применяется.

Название **FT-Transformer-inspired** отражает адаптацию принципа статьи, не точное повторение всех деталей. Внешний API и предобученная языковая модель не используются.

Шесть семейств × seed 42–46 дают 30 запусков: исходная MLP, residual MLP, Transformer 3/CLS, 1/CLS и две сети 3/mean с attention и без него. Последняя пара сохраняет pooling; число параметров не уравнивается. Сеть без attention не означает отсутствие любых взаимодействий. Original MLP сохраняет Adam/patience25, остальные — AdamW/patience35; общее сравнение включает различие режима обучения. Точные конфигурации: ../artifacts_deep_20261125/protocol.json.

Прежнее разбиение содержит 2143 train, 535 validation, 359 calibration и 537 test строк. Группы возможных дублей не пересекаются; они не доказывают идентичность физических квартир. Масштабы, словари и параметры цели вычисляются только по train. Все 30 запусков используют те же индексы. Заранее выбрано семейство 3/CLS; его seed выбирается по лучшему validation MSE, точные совпадения разрешаются меньшим seed. Calibration/test не выбирают эпоху или seed. Пять seed отражают вариативность обучения на одном split, не cross-validation и не доверительный интервал.

Старый test изучался в предыдущей курсовой. Эти результаты нельзя называть новым слепым, внешним или временным тестом. Классические baseline взяты из сохранённых проверенных прогнозов на том же test и не донастраиваются.

## Артефакты и измерения

../active_model.json связывает приложение с deploy через SHA256. Метрики и фактический интервал находятся в ../artifacts_deep_20261125/deploy/results.json; показатели прежней MLP здесь не повторяются. MODEL_CARD_KK.txt в папке нового исследования генерируется из завершённого комплекта. ../artifacts/ остаётся исходным MLP-экспериментом.

Каждый runs/<family>/seed_<n>/ содержит best.pt, history.csv, summary.json. Во время обучения last.pt сохраняет optimizer/RNG для возобновления. Журнал содержит train/validation MSE, нормы градиента и время. Selection.json фиксируется до отдельной финализации. Evaluation/run_metrics.json содержит все 30 результатов. Deploy содержит модель приложения, DALE, калибровку, численную проверку производных, анализ ошибок и кривые. Данные, split, исходники и runtime связаны хешами.

В release ZIP last.pt не включён. Завершённые runs можно проверить и пропустить с --resume; продолжение незавершённого обучения требует исходного локального last.pt.

Дополнительный cross_validation/ использует только 2678 исходных train+validation строк: три внешних GroupKFold и отдельный внутренний групповой holdout для эпохи. Три нейронных семейства × три seed × три fold плюс три HGB дают 30 запусков. Сначала усредняются seed внутри fold, затем среднее и выборочное SD трёх fold. Это описательная устойчивость, не доверительный интервал. Calibration и исходный test сюда не входят; CV не меняет deployment-selection. Его результат подключается отдельным SHA256 в active manifest.

## Команды

Из папки webapp, зависимости requirements.txt. CPU; версии выполненной среды сохранены в protocol/results. Побайтная воспроизводимость на другой ОС заранее не заявляется. Команды ниже сами по себе не означают успешное выполнение:

    python -X utf8 -m unittest discover -s ml/tests -p "test_*.py" -v
    python -X utf8 -m unittest discover -s tests -p "test_*.py" -v

Deep API-тестам нужны завершённые активные main+CV. Они используют временную SQLite. Notebook из ../deep_learning_20261125 без Jupyter:

    python -X utf8 execute_notebook.py --require-results

Runner использует зависимости webapp/requirements.txt, записывает cell outputs и notebook_execution.json, не запускает полный trainer и не повторяет оценку test. Для интерактивного чтения необязательно установить notebook и вызвать python -m notebook Baspana_Deep_Learning.ipynb; отдельный Jupyter UI не заявлен проверенным.

Для нового воспроизведения выберите пустой output, сохранив поставленный комплект:

    python -X utf8 -m ml.deep_train plan --output artifacts_deep_rerun
    # Прочитайте frozen protocol перед полным обучением.
    python -X utf8 -m ml.deep_train train --output artifacts_deep_rerun --resume
    python -X utf8 -m ml.deep_cv --plan --cohort artifacts_deep_rerun
    python -X utf8 -m ml.deep_cv --train --cohort artifacts_deep_rerun --resume
    # Только после всех main runs и validation-selection:
    python -X utf8 -m ml.finalize_deep --output artifacts_deep_rerun

--resume сверяет frozen protocol/source/runtime; не удаляйте протокол для обхода несовпадения. Короткая проверка механики: python -X utf8 -m ml.deep_train smoke --output artifacts_deep_rerun. Её отдельная подпапка не является итоговым экспериментом. Повторная финализация неизменного завершённого комплекта проверяет хеши без пересчёта test. Новый output автоматически не активируется и не заменяет историю.

Для воспроизведения прежней MLP отдельно: python -X utf8 -m ml.train --output artifacts_mlp_rerun. Не запускайте её с исходным output для замены сохранённой версии.

## Интервал и DALE

После выбора модели calibration задаёт абсолютные остатки в KZT. Радиус — элемент с однобазным рангом ceil((n_cal+1)*0.8). Нижняя граница ограничена нулём. Измеренное test-покрытие хранится отдельно от номинальных 80%. Обменность строк — условие формальной интерпретации; зависимость групп и смена рынка могут её нарушать. Индивидуальной гарантии нет, вне train-диапазонов интервал скрывается.

DALE вычисляет первые производные по исходным единицам, включая масштабы и expm1. На train задаются квантильные границы с удалением повторов, градиенты усредняются и интегрируются по ширинам bins. Центрирование — по фактическим train-строкам. Равные интервалы сохранены как sensitivity analysis; пустые bins не заменяются нулями. Для комнат/этажей/года это чувствительность непрерывного продолжения сети. DALE не является причинным или локальным разложением цены и не повышает точность сам по себе. Между-seed SD кривых не является доверительным интервалом, attention weights не заменяют DALE.

Для n строк, L блоков, T токенов, ширины d и FFN-ширины f порядок прямого прохода и first-order backward: O(n L (T d² + T² d + T d f)). Attention-память на batch: O(batch × heads × T²) на блок; T=9 для CLS и 8 для mean. Явная агрегация пяти числовых признаков по K bins стоит O(n × 5 × K), массив градиентов — n × 5; выбор квантилей добавляет работу по порядковым статистикам. Это оценка алгоритма, не измеренное ускорение.

## Inference без сервера

    from ml.deep_predictor import load_deep_model
    predictor = load_deep_model("artifacts_deep_20261125/deploy/model.pt")
    features = {f["name"]: f["default"] for f in predictor.metadata["features"]}
    result = predictor.predict_one(features)
    gradients_kzt = predictor.gradient_rows([features])

Доступны predict_one, predict_many, transform_rows, gradient_rows. Неизвестные пользовательские категории, дробные целые поля и невозможные этажи отклоняются. Исследовательские unseen категории кодируются нулевым вектором и учитываются. Safe checkpoint использует torch.load(weights_only=True); fingerprint включает веса, препроцессинг, конфигурацию и радиус. Model_id фиксирует этот inference-комплект. Сохранённые ранее оценки не пересчитываются новой моделью.
