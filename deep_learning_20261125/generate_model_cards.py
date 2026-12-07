"""Generate plain-text cards only from a completed, hash-verified experiment.

No training, test evaluation, inference or database access is performed.
Run after main finalization: python -X utf8 generate_model_cards.py
"""
from __future__ import annotations

from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
COURSE = HERE.parent
WEB = COURSE / "webapp"
RUN = WEB / "artifacts_deep_20261125"
DEPLOY = RUN / "deploy"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def number(value, digits=0):
    if not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError("Card requires a finite measured numeric value")
    return f"{value:,.{digits}f}".replace(",", " ").replace(".", ",")


def evidence():
    results, metadata, protocol, training, selection, completion = [read(path) for path in (
        DEPLOY / "results.json", DEPLOY / "metadata.json", RUN / "protocol.json", RUN / "training_results.json",
        RUN / "selection.json", RUN / "evaluation/finalization_complete.json")]
    source = read(WEB / "data/metadata.json")
    if completion["results_sha256"] != sha(DEPLOY / "results.json") or completion["selection_sha256"] != sha(RUN / "selection.json"):
        raise ValueError("Finalization seal mismatch; do not publish model cards")
    protocol_hash = digest(protocol)
    if any(item["protocol_hash"] != protocol_hash for item in (results, training, selection, completion)):
        raise ValueError("Main protocol mismatch")
    expected = {(family, seed) for family in protocol["families"] for seed in protocol["seeds"]}
    if len(expected) != 30 or len(training["all_runs"]) != 30 or {(row["family"], row["seed"]) for row in training["all_runs"]} != expected:
        raise ValueError("All thirty runs must be complete")
    chosen = min((row for row in training["all_runs"] if row["family"] == protocol["primary_family"]), key=lambda row: (row["best_validation_mse_standardized_log"], row["seed"]))
    if results["training"] != chosen or (selection["family"], selection["seed"]) != (chosen["family"], chosen["seed"]):
        raise ValueError("Deployment does not follow frozen validation selection")
    if metadata["model_id"] != results["model_id"] or metadata["source"] != source or metadata["metrics"] != results["metrics"] or metadata["interval"] != results["interval"]:
        raise ValueError("Metadata differs from finalized model evidence")
    if source["sanitized_sha256"] != sha(WEB / "data/data.csv") or results["data_sha256"] != source["sanitized_sha256"]:
        raise ValueError("Dataset checksum mismatch")
    for name, expected_hash in results["artifact_sha256"].items():
        if sha(DEPLOY / name) != expected_hash:
            raise ValueError("Deployment artifact mismatch: " + name)
    for name, expected_hash in protocol["source_sha256"].items():
        if sha(WEB / "ml" / name) != expected_hash:
            raise ValueError("Frozen source mismatch: " + name)
    with (WEB / "data/data.csv").open(encoding="utf-8-sig", newline="") as stream:
        records = list(csv.DictReader(stream))
    if len(records) != source["retained_rows"] or len({row["group_id"] for row in records}) != source["group_count"]:
        raise ValueError("Dataset row/group count mismatch")
    return results, metadata, protocol, source, records


def model_card(results, metadata, protocol, source):
    measured = results["metrics"][results["primary_metric_key"]]
    interval, trained = results["interval"], results["training"]
    configuration = trained["model_config"]
    recipe = trained["training_config"]
    error_analysis = read(DEPLOY / "error_analysis.json")
    if error_analysis["used_for_selection"] is not False:
        raise ValueError("Subgroup analysis must remain descriptive after selection")
    expensive = max(error_analysis["groups"]["train_price_quartile"], key=lambda row: int(row["group"]))
    covered_total = round(interval["test_coverage"] * interval["test_n"])
    covered_expensive = round(expensive["coverage"] * expensive["n"])
    units_kk = {"area_m2": "м²", "rooms": "бөлме", "current_floor": "қабат",
                "total_floors": "қабат", "year_of_construction": "жыл"}
    feature_lines = ["Енгізу белгілері"]
    for field in metadata["features"]:
        description = f"{field['name']} — {field['label_kk']}"
        if field["type"] == "number":
            def feature_number(value):
                return str(int(value)) if field["name"] == "year_of_construction" else number(value, 0 if field.get("integer") else 1)
            description += f"; өлшемі: {units_kk[field['name']]}; train ауқымы {feature_number(field['train_min'])}–{feature_number(field['train_max'])}."
        else:
            description += "; санаттары: " + "; ".join(field["options"]) + "."
        feature_lines.append(description)
    lines = [
        "BASPANA · МОДЕЛЬ КАРТОЧКАСЫ", "FT-Transformer-inspired · 25.11.2026 зерттеу нұсқасы", "",
        "Мақсаты", "Модель Астана пәтерінің сегіз сипаттамасы бойынша сатушы хабарландыруда",
        "көрсеткен архивтік бағаны теңгемен болжайды. Бұл нақты мәміле сомасы да,",
        "бүгінгі нарықтың бағасы да емес. Дерек авторының кезеңі — 2026 жылғы наурыз.", "",
        "Модельдің сәйкестендіргіші: " + metadata["model_id"],
        "Есептелген нәтиже уақыты (UTC): " + results["executed_at_utc"], "",
        *feature_lines, "",
        "Құрылымы және үйретілуі",
        f"Сандық белгілер: {len(metadata['numeric_features'])}; санаттық белгілер: {len(metadata['categorical_features'])}.",
        "Әр сандық z белгісі z·w+b арқылы, әр санат one-hot·E+b арқылы токенге айналады.",
        f"Сегіз белгі токені + CLS; токен өлшемі {configuration['d_token']}; блок саны {configuration['blocks']}; attention heads {configuration['heads']}.",
        f"Әр блок: pre-LayerNorm, attention, residual; pre-LayerNorm, GELU FFN {configuration['d_token']}→{configuration['ffn_dim']}→{configuration['d_token']}, residual.",
        "Шығыс: CLS → LayerNorm → Linear → стандартталған log1p бағаның кері түрленуі.",
        "Кері expm1 үшін орташа бағаның логнормаль ығысу түзетуі қолданылған жоқ.",
        f"Үйретілетін параметр саны: {number(trained['parameter_count'])}; dropout: {number(configuration['dropout'], 2)}.",
        f"Оптимизатор: {recipe['optimizer']}; learning rate {recipe['lr']}; weight decay {recipe['weight_decay']}; batch {recipe['batch_size']}.",
        f"Ең көп эпоха: {recipe['max_epochs']}; patience: {recipe['patience']}; min_delta: {recipe['min_delta']}.",
        f"Таңдалған seed: {trained['seed']}; checkpoint эпохасы: {trained['best_epoch']}; орындалған эпоха: {trained['epochs_executed']}.",
        f"Осы іске қосудың оқыту уақыты: {number(trained['elapsed_seconds'], 2)} секунд.", "",
        "Таңдау тәртібі",
        f"Негізгі хаттама: {len(protocol['families'])} архитектура × {len(protocol['seeds'])} seed = 30 оқыту; seed: " + ", ".join(map(str, protocol["seeds"])) + ".",
        "Қолданба үшін үш блокты CLS тобы алдын ала белгіленді. Сол топтағы ең аз",
        "validation MSE берген checkpoint/seed алынды; тең болса, кіші seed алынады.",
        "Calibration мен test эпоханы немесе seed таңдауға қолданылған жоқ.",
        "Бастапқы MLP Adam/patience25 тәртібін сақтайды; өзге топтар AdamW/patience35",
        "қолданады. Сондықтан жалпы салыстыру архитектурамен бірге оқыту тәртібін де қамтиды.",
        "Attention абляциясы орташа pooling бірдей жұппен салыстырылады; параметр саны тең емес.", "",
        "Дерек және бөлу",
        f"Тазартылған жол: {number(source['retained_rows'])}; ықтимал қайталау топтары: {number(source['group_count'])}.",
    ]
    for part in ("train", "validation", "calibration", "test"):
        lines.append(f"{part}: {number(results['split'][part]['n'])} жол.")
    lines += ["Бір топтың жолдары әртүрлі бөлікке түспейді. Масштабтар, санат сөздіктері",
              "және log1p мақсаттың параметрлері тек train арқылы есептеледі.", "",
              "Таңдалған модельдің нақты test өлшемдері",
              f"MAE: {number(measured['mae_kzt'], 2)} ₸",
              f"RMSE: {number(measured['rmse_kzt'], 2)} ₸",
              f"R²: {number(measured['r2'], 6)}. Бұл дәл бағаланған пәтерлердің пайызы емес.", "",
              "Бір test бойынша салыстыру (MAE / RMSE / R²)"]
    for name, row in results["metrics"].items():
        lines.append(f"{name}: {number(row['mae_kzt'], 2)} ₸ / {number(row['rmse_kzt'], 2)} ₸ / {number(row['r2'], 6)}")
    lines += ["Үш классикалық baseline бұрын сақталған болжамдардан алынды; жаңа нәтиже",
              "қаралғаннан кейін қайта бапталған жоқ. Әр нейрондық топтың өкілі validation арқылы таңдалды.", "",
              "Калибрленген аралық",
              f"Номинал деңгей: {number(interval['nominal_coverage'] * 100, 0)}%; calibration: {interval['calibration_n']} жол; реттелген қалдық орны: {interval['quantile_rank_one_based']}.",
              f"Абсолют қалдық радиусы: {number(interval['radius_kzt'], 2)} ₸.",
              f"Test қамтуы: {covered_total}/{interval['test_n']} = {number(interval['test_coverage'] * 100, 2)}%.",
              f"Test бойынша орташа аралық ені: {number(interval['test_mean_width_kzt'], 2)} ₸.",
              "Төменгі шек нөлден кем болмайды. Train шегінен тыс енгізуде аралық көрсетілмейді.",
              "Бұл жеке пәтерге кепілдік емес. Жолдардың алмасымдылығы қажет; топ ішіндегі",
              "тәуелділік пен нарықтың өзгеруі осы шартты бұзуы мүмкін.",
              f"Train бағасының жоғарғы квартиль шегі: {number(error_analysis['train_price_cuts_kzt'][-1])} ₸.",
              f"Осы ең қымбат топтағы test қамтуы: {covered_expensive}/{expensive['n']} = {number(expensive['coverage'] * 100, 2)}%.",
              "Демек, жалпы қамту әр баға сегментінде бірдей сапаны білдірмейді. Бұл топтар",
              "бойынша талдау модельді таңдағаннан кейін жасалды және оны ауыстыруға қолданылмады.", "",
              "DALE және түсіндіру шегі",
              "DALE дайын модельдің сандық белгілерге орташа сезімталдығын көрсетеді.",
              "Градиент бастапқы өлшем бірліктерінде, expm1 кері түрленуін қоса есептеледі.",
              "Интервалдар train квантильдерінен алынып, әсер нақты train жолдары бойынша",
              "центрленеді. Бос интервал нөлдік әсерге ауыстырылмайды. Бұл жеке пәтердің",
              "бағасын себептерге бөлу емес. Бөлме/қабат/жыл үшін туынды желінің үздіксіз",
              "жалғасының сезімталдығы; нақты өзгерістің себептік әсерін дәлелдемейді.",
              "Attention салмақтары маңыздылық не себептілік дәлелі емес. DALE өзі дәлдікті арттырмайды.", "",
              "Шектеулер",
              "Бастапқы test бұрынғы курстық нұсқада қаралған: бұл жаңа соқыр не болашақ тест емес.",
              "Бес seed бір бөліністегі инициализация ауытқуын көрсетеді, сенімділік аралығы емес.",
              "Қайталау топтары нақты меншік сәйкестігін толық анықтамайды. Кездейсоқ бөлу",
              "болашақ уақыттағы, өзге қаладағы немесе басқа дерек көзіндегі сапаны дәлелдемейді.",
              "Белгісіз санат пайдаланушыдан қабылданбайды; қолдаусыз дерек ойдан толықтырылмайды.", "",
              "Орындау ортасы"]
    lines += [f"{key}: {value}" for key, value in results["runtime"].items()]
    lines += ["", "SHA256 және бастапқы дәлелдер", "data.csv: " + results["data_sha256"],
              "model.pt: " + results["artifact_sha256"]["model.pt"],
              "results.json: " + sha(DEPLOY / "results.json"),
              "split_indices.json: " + protocol["split_sha256"],
              "Хаттаманың канондық SHA256: " + results["protocol_hash"],
              "Inference fingerprint: " + metadata["inference_fingerprint"],
              "Толық дәлелдер: webapp/artifacts_deep_20261125/ және deep_learning_20261125/.",
              "Осы карточка аяқталған артефакттардан generate_model_cards.py арқылы жасалды."]
    return "\n".join(lines) + "\n"


def dataset_card(source, records, protocol):
    columns = {
        "id": "строковый ID объявления; не вход модели",
        "source_row_id": "порядковый ID строки исходной версии; не вход модели",
        "group_id": "хеш группы возможных дублей без целевой цены; только для разбиения",
        "city": "город, строка; Астана; фиксированный контекст, не вход модели",
        "district": "район, категория; исходное название без слияния Сарайшык и Сарыарка",
        "area_m2": "общая площадь, м²; числовой вход",
        "rooms": "количество комнат, целое число; числовой вход",
        "floor": "этаж квартиры, целое число; API current_floor",
        "total_floors": "количество этажей дома, целое число; числовой вход",
        "year_built": "год постройки, календарный год; API year_of_construction",
        "building_type": "тип здания, категория; вход модели",
        "condition": "состояние квартиры, категория; API apartment_condition",
        "price_kzt": "точная запрашиваемая сумма в KZT; целевая переменная, не вход модели",
    }
    lines = ["BASPANA · КАРТОЧКА ДАТАСЕТА", "Очищенные архивные объявления квартир Астаны", "",
             "Назначение и происхождение", "Источник: " + source["source_page"], "Автор: " + source["author"],
             "Версия публикации: " + str(source["source_version"]), "Обновление публикации: " + source["source_last_updated"],
             "Период по заявлению автора: конец марта 2026 года; точных дат сбора каждой строки нет.",
             "Дата получения для проекта: " + source["retrieved_date_local"],
             "Публичный авторский raw CSV: " + source["raw_download_url"], "",
             "Целевая цена — предложение продавца, а не подтверждённая сумма сделки.",
             "Строки не синтетические. Происхождение объявлений заявлено автором; независимая",
             "сверка с каждой страницей Krisha не проводилась. Живой сбор сайта не использован.", "",
             "Лицензия", "Заявление публикации Kaggle: " + source["license_declared_on_kaggle"], source["license_url"],
             "В отдельном raw-репозитории самостоятельный LICENSE не обнаружен при проверке.",
             "Связь репозитория и публикации дана автором; это оговорка о происхождении,",
             "а не утверждение об отдельно проверенной лицензии каждого исходного поля.", "",
             f"Объём: исходных строк {number(source['raw_rows'])}; исключено {number(source['total_excluded_rows'])}; сохранено {number(source['retained_rows'])}.",
             f"Групп по входным характеристикам: {number(source['group_count'])}.",
             "Формат: UTF-8 CSV, десятичная точка, первая строка содержит названия столбцов.", "", "Столбцы и единицы"]
    for name in source["columns"]:
        if name not in columns:
            raise ValueError("Dataset schema changed; document new column: " + name)
        lines.append(name + " — " + columns[name] + ".")
    lines += ["", "Очистка до разбиения", "Порядок фильтров зафиксирован до построения train/validation/calibration/test.",
              "Исходные поля восстановлены из raw CSV. Общевыборочное заполнение этажей",
              "медианой и типа здания модой из авторского processed-файла не переносилось."]
    descriptions = ["Цены с префиксом «от», то есть нижние границы",
                    "Пропущенные или нечисловые обязательные поля; без числового заполнения",
                    "Цена вне 1 000 000–1 000 000 000 KZT",
                    "Площадь вне 10–500 м²", "Число комнат вне целых 1–10",
                    "Некорректные этажи: квартира 1–60, дом 1–70, этаж квартиры не выше дома",
                    "Год вне 1900–2026", "Повтор исходного URL объявления; сохраняется первая строка",
                    "Повтор точных восьми входов вместе с ценой; сохраняется первая строка"]
    if len(source["filter_stages"]) != len(descriptions):
        raise ValueError("Filter sequence changed; review card wording")
    for description, stage in zip(descriptions, source["filter_stages"]):
        lines.append(f"{description}: исключено {stage['excluded_rows']}, осталось {stage['retained_rows']}.")
    lines += ["", "Неизвестные значения и группы",
              "Неизвестные тип здания и состояние — явная категория «Не указано».",
              "Значение района «Астана» означает, что район не уточнён; он не угадывается.",
              "Группа объединяет одинаковые восемь входных характеристик без price_kzt.",
              "Это консервативный признак возможного дубля, не доказанная идентичность квартиры.",
              "Все строки одной группы остаются в одной части разбиения.", "", "Фактические категории районов"]
    lines += [f"{name}: {count}" for name, count in sorted(Counter(row["district"] for row in records).items())]
    lines += ["", "Употребление в исследовании"]
    for name, row in protocol["split_counts"].items():
        lines.append(f"{name}: {row['rows']} строк, {row['groups']} групп.")
    lines += ["Параметры преобразования признаков обучаются только на train. Цена за м²,",
              "price_usd, price_category, идентификаторы и производные цены не входят в модель.",
              "Дополнительный CV ограничен исходными train+validation; его результаты не выбирают",
              "версию модели приложения. Случайное разбиение не является временным тестом.", "",
              "Исключённые сведения",
              "В очищенном CSV нет адресов, телефонов, заголовков, точных координат или URL",
              "отдельных объявлений. Строковый ID получен из хеша исходного URL. Raw CSV в",
              "самостоятельный экспорт не включён; данные пользователя и история оценок тоже.", "",
              "Ограничения",
              "Архив не представляет весь рынок, будущий период или другой город. Публикационная",
              "цена может отличаться от суммы сделки. Идентичность близких дублей не полностью",
              "наблюдаема. Фильтры ограничивают область исследования и меняют состав выборки.", "",
              "Контрольные суммы SHA256", "Очищенный data.csv: " + source["sanitized_sha256"],
              "Исходный raw CSV: " + source["raw_sha256"], "Kaggle ZIP: " + source["kaggle_zip_sha256"],
              "metadata.json: " + sha(WEB / "data/metadata.json"),
              "Правила преобразования и команда воспроизведения: PREPARATION.txt и prepare_data.py.",
              "Полная история источника и последовательность фильтров: metadata.json."]
    return "\n".join(lines) + "\n"


def main():
    results, metadata, protocol, source, records = evidence()
    cards = {"MODEL_CARD_KK.txt": model_card(results, metadata, protocol, source),
             "DATASET_CARD_RU.txt": dataset_card(source, records, protocol)}
    for name, text in cards.items():
        path = HERE / name
        temporary = path.with_suffix(".txt.tmp")
        temporary.write_text(text, encoding="utf-8")
        temporary.replace(path)
    print(json.dumps({"model_id": results["model_id"], "cards": {name: {"bytes": (HERE / name).stat().st_size, "sha256": sha(HERE / name)} for name in cards},
                      "source_results_sha256": sha(DEPLOY / "results.json"), "training_or_evaluation_performed": False}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
