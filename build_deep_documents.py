"""Build a new Kazakh deep-learning report from completed measured artifacts.

Run with the workspace-bundled Python resolved by load_workspace_dependencies.
No training, inference, test evaluation or rendering is performed by this file.
The default action only lists missing inputs. --build explicitly creates new
documents; the render-and-inspect gate is a separate required release step.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import re
import statistics

import build_web_documents as previous
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

ROOT = Path(__file__).resolve().parent
NEW = ROOT / "deep_learning_20261125"
ART = ROOT / "webapp/artifacts_deep_20261125"
DEPLOY = ART / "deploy"
OUT = ROOT / "deliverables"
base = previous.base
REPORT_NAME = "Курстық_жұмыс_Baspana_Deep_Learning_20261125.docx"
DEFENSE_NAME = "Қорғау_Baspana_Deep_Learning_20261125.docx"
LABELS = {
    "median": "Медиана", "ridge": "Ridge", "hgb": "HGB",
    "mlp": "MLP", "original_mlp": "MLP", "residual_mlp": "Қалдық MLP",
    "ft_transformer": "Transformer 3 CLS", "transformer3_cls": "Transformer 3 CLS",
    "transformer1_cls": "Transformer 1 CLS",
    "transformer3_mean_attention": "Transformer 3 mean",
    "transformer3_mean_noattention": "Назарсыз 3 mean",
}
FEATURE_LABELS = {"area_m2": "Жалпы аудан", "rooms": "Бөлме саны", "current_floor": "Пәтер қабаты",
                  "total_floors": "Үй қабаттары", "year_of_construction": "Құрылыс жылы"}
FIGURES = ("deep_architecture.png", "learning_curve.png", "seed_comparison.png", "model_comparison.png",
           "prediction_scatter.png", "dale_area_m2.png", "dale_year_of_construction.png", "dale_stability.png",
           "attention_example.png")
FORMULA_PARAGRAPHS = {
    "Attention(Q,K,V) = softmax(QKᵀ/√dₖ)V",
    "U = T + Dropout(MHSA(LayerNorm(T)))", "Tnext = U + FFN(LayerNorm(U))",
    "ŷ = exp(μlog + slog·a) − 1", "L = (1/B)Σ(aᵢ − qᵢ)²",
    "MAPE = (100/n)Σ|(yᵢ − ŷᵢ)/yᵢ|",
    "Dⱼ(h) = [f(x + heⱼ) − f(x − heⱼ)]/(2h)",
    "k = ⌈(ncal + 1)·0,8⌉",
}


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fmt(value, digits=0):
    if value is None:
        return "—"
    if not math.isfinite(float(value)):
        raise ValueError("Nonfinite value in report")
    return f"{value:,.{digits}f}".replace(",", "\u00a0").replace(".", ",")


def million(value, digits=3):
    return fmt(value / 1_000_000, digits)


def mean_sd(row, metric="mae", unit=True):
    suffix = "_kzt" if unit else ""
    scale = 1_000_000 if unit else 1
    return f'{fmt(row[metric+"_mean"+suffix]/scale, 3)} ± {fmt(row[metric+"_sd"+suffix]/scale, 3)}'


def required_inputs(require_cv=False):
    paths = [NEW / "deep_report_theory.json", NEW / "defense_design_kk.json", NEW / "scientific_design.json",
            ROOT / "revision_20261124/manuscript_revised.json", ART / "protocol.json", ART / "selection.json",
            ROOT / "research_sources.json", ROOT / "revision_20261124/reference_corrections.json",
            ROOT / "webapp/data/metadata.json", ROOT / "webapp/artifacts/results.json",
            ROOT / "webapp/artifacts/predictions.csv", ROOT / "webapp/artifacts/split_indices.json",
            ART / "training_results.json", ART / "evaluation/run_metrics.json", ART / "evaluation/finalization_complete.json",
            DEPLOY / "results.json", DEPLOY / "metadata.json",
            DEPLOY / "dale.json", DEPLOY / "dale_stability.json", DEPLOY / "gradient_verification.json",
            DEPLOY / "error_analysis.json", NEW / "parameter_components.json", NEW / "independent_audit.json",
            NEW / "error_diagnostics.json",
            NEW / "example_prediction.json", NEW / "assets/estimate-result-kk-1280.png",
            NEW / "assets/comparison-kk-1280.png", *[DEPLOY / filename for filename in FIGURES]]
    if require_cv:
        paths.append(ART / "cross_validation/results.json")
        paths.append(ART / "cross_validation/protocol.json")
        paths.append(NEW / "independent_cv_audit.json")
    # Completed result manifests seal further inputs (including model.pt).
    # Enumerate them for the read-only preflight as well as checking their
    # hashes in load_inputs(), so an extracted package fails before building.
    result_path = DEPLOY / "results.json"
    if result_path.is_file():
        paths.extend(DEPLOY / name for name in read(result_path).get("artifact_sha256", {}))
    return list(dict.fromkeys(paths))


def load_inputs(require_cv=False):
    missing = [str(path.relative_to(ROOT)) for path in required_inputs(require_cv) if not path.is_file()]
    if missing:
        raise FileNotFoundError("Required completed artifacts missing:\n" + "\n".join(missing))
    data = {"theory": read(NEW / "deep_report_theory.json"), "defense": read(NEW / "defense_design_kk.json"),
            "old": read(ROOT / "revision_20261124/manuscript_revised.json"), "result": read(DEPLOY / "results.json"),
            "meta": read(DEPLOY / "metadata.json"), "protocol": read(ART / "protocol.json"),
            "selection": read(ART / "selection.json"), "runs": read(ART / "evaluation/run_metrics.json")["runs"],
            "training": read(ART / "training_results.json"),
            "cv": read(ART / "cross_validation/results.json") if (ART / "cross_validation/results.json").exists() else None,
            "dale": read(DEPLOY / "dale.json"), "stability": read(DEPLOY / "dale_stability.json"),
            "gradient": read(DEPLOY / "gradient_verification.json"), "example": read(NEW / "example_prediction.json"),
            "error_analysis": read(DEPLOY / "error_analysis.json"), "components": read(NEW / "parameter_components.json"),
            "audit": read(NEW / "independent_audit.json"), "error_diagnostics": read(NEW / "error_diagnostics.json")}
    data["archive"] = read(ROOT / "webapp/artifacts/results.json")
    data["cv_audit"] = read(NEW / "independent_cv_audit.json") if data["cv"] is not None else None
    r, protocol, runs = data["result"], data["protocol"], data["runs"]
    if protocol["mode"] != "main" or r["primary_metric_key"] != "ft_transformer":
        raise ValueError("Completed primary experiment required")
    if r["model_id"] != data["meta"]["model_id"] or r["model_id"] != data["dale"]["model_id"]:
        raise ValueError("Deployment artifact identity mismatch")
    if r["data_sha256"] != data["archive"]["data_sha256"]:
        raise ValueError("Archived comparison belongs to another dataset")
    for name in ("predictions.csv", "split_indices.json"):
        if sha(ROOT / "webapp/artifacts" / name) != data["archive"]["artifact_sha256"][name]:
            raise ValueError("Archived comparison provenance differs")
    for filename, expected in r["artifact_sha256"].items():
        if sha(DEPLOY / filename) != expected:
            raise ValueError(f"Deployment artifact checksum mismatch: {filename}")
    if data["components"]["model_id"] != r["model_id"] or data["components"]["checkpoint_sha256"] != sha(DEPLOY / "model.pt"):
        raise ValueError("Component analysis belongs to another model")
    if sum(row["parameters"] for row in data["components"]["components"]) != r["training"]["parameter_count"]:
        raise ValueError("Component parameter counts differ from total")
    if data["error_analysis"]["used_for_selection"] is not False:
        raise ValueError("Post-selection diagnostic provenance required")
    if not data["audit"]["checks"] or any(check["status"] != "PASS" for check in data["audit"]["checks"]):
        raise ValueError("Independent measured-artifact audit must pass")
    if data["audit"]["model_id"] != r["model_id"] or data["audit"]["protocol_hash"] != r["protocol_hash"]:
        raise ValueError("Independent audit belongs to another experiment")
    if data["error_diagnostics"]["model_id"] != r["model_id"] or data["error_diagnostics"]["used_for_selection"] is not False:
        raise ValueError("Error diagnostics belong to another experiment")
    for name, expected in data["error_diagnostics"]["source_sha256"].items():
        if sha(DEPLOY / name) != expected:
            raise ValueError("Error diagnostics source changed")
    expected_pairs = {(name, seed) for name in protocol["families"] for seed in protocol["seeds"]}
    if {(row["family"], row["seed"]) for row in runs} != expected_pairs or len(runs) != len(expected_pairs):
        raise ValueError("Incomplete or duplicated seed experiment")
    if len(expected_pairs) != 30 or r["protocol_hash"] != data["selection"]["protocol_hash"]:
        raise ValueError("Unexpected experimental protocol")
    chosen = min((row for row in runs if row["family"] == "transformer3_cls"),
                 key=lambda row: (row["best_validation_mse_standardized_log"], row["seed"]))
    if chosen["seed"] != r["seed"] or chosen["best_checkpoint_sha256"] != data["selection"]["best_checkpoint_sha256"]:
        raise ValueError("Model selection differs from validation rule")
    example_version = data["example"].get("model_version", data["example"].get("model_id"))
    if example_version != r["model_id"]:
        raise ValueError("UI example belongs to another model")
    if data["cv"] is not None and (data["cv"]["pool_rows"] != 2678 or data["cv"]["outer_folds"] != 3):
        raise ValueError("Unexpected cross-validation data scope")
    if data["cv"] is not None and {row["family"] for row in data["cv"]["summary"]} != {"original_mlp", "residual_mlp", "transformer3_cls", "hgb"}:
        raise ValueError("Incomplete cross-validation summary")
    if data["cv"] is not None and any(row["folds"] != 3 or row["runs"] != (3 if row["family"] == "hgb" else 9)
                                       for row in data["cv"]["summary"]):
        raise ValueError("Cross-validation summary is incomplete")
    if data["cv"] is not None:
        if data["cv"]["used_for_deployment_selection"] is not False or data["cv"]["original_calibration_test_numeric_fields_parsed"] is not False:
            raise ValueError("Cross-validation scope differs from protocol")
        if data["cv_audit"]["protocol_hash"] != data["cv"]["protocol_hash"] or data["cv_audit"]["status"] != "PASS":
            raise ValueError("Cross-validation audit differs from results")
        if any(check["status"] != "PASS" for check in data["cv_audit"]["checks"]):
            raise ValueError("Cross-validation audit contains failures")
        for filename, expected_hash in data["cv_audit"]["audited_file_hashes"].items():
            if sha(ART / "cross_validation" / filename.replace("\\", "/")) != expected_hash:
                raise ValueError("Cross-validation audited artifact changed")
    return data


def section(heading, paragraphs, level=2):
    return {"heading": heading, "level": level, "paragraphs": paragraphs}


def paired_ablation(data, control, ablation):
    controls = {row["seed"]: row for row in data["runs"] if row["family"] == control}
    other = {row["seed"]: row for row in data["runs"] if row["family"] == ablation}
    if set(controls) != set(other):
        raise ValueError("Ablation seeds differ")
    return {key: [other[seed]["test_metrics"][key] - controls[seed]["test_metrics"][key]
                  for seed in sorted(controls)] for key in ("mae_kzt", "rmse_kzt", "r2")}


def actual_example(data):
    e = data["example"]
    f, prediction = e["features"], e["prediction"]
    low, high = prediction.get("interval80_low_kzt"), prediction.get("interval80_high_kzt")
    interval = (f'Калибрленген аралығы {fmt(low)}–{fmt(high)} теңге болды.' if low is not None and high is not None
                else "Осы енгізуге калибрленген аралық қолданылмайды, сондықтан интерфейсте оның орнына ескерту берілген.")
    return (f'Есептеу мысалы ретінде жалпы ауданы {fmt(f["area_m2"], 1)} м², {fmt(f["rooms"])} бөлмелі пәтер алынды: '
            f'ол {fmt(f["total_floors"])} қабатты үйдің {fmt(f["current_floor"])}-қабатында, үй {int(f["year_of_construction"])} жылы салынған. '
            f'Санаттары бастапқы сөздікпен берілген: аудан — {f["district"]}, құрылыс түрі — {f["building_type"]}, '
            f'жағдайы — {f["apartment_condition"]}. Таңдалған Transformer моделі осы оқу мысалы үшін '
            f'{fmt(prediction["price_kzt"])} теңге есептеді. {interval} '
            'Форма мен нәтиже 2.1-суретте көрсетілген. Бұл кіріс бағдарламаның жұмысын көрсетуге арналған; ол расталған мәміле ретінде ұсынылмайды.')


def experiment_sections(data):
    r, protocol, runs, cv = data["result"], data["protocol"], data["runs"], data["cv"]
    training, metrics = r["training"], r["metrics"]
    primary = metrics["ft_transformer"]
    summary = r["deep_learning"]["seed_summary"]
    selected_summary = next(item for item in summary if item["family"] == "transformer3_cls")
    mlp_summary = next(item for item in summary if item["family"] == "original_mlp")
    best_mae, best_rmse = (min(metrics, key=lambda key: metrics[key][measure]) for measure in ("mae_kzt", "rmse_kzt"))
    depth = paired_ablation(data, "transformer3_cls", "transformer1_cls")
    attention = paired_ablation(data, "transformer3_mean_attention", "transformer3_mean_noattention")
    training_seconds = sum(item["elapsed_seconds"] for item in runs)
    interval = r["interval"]
    curve = data["dale"]["features"]["area_m2"]
    slopes = [value for value in curve["mean_derivative"] if value is not None]
    positive = sum(value > 0 for value in slopes)
    negative = sum(value < 0 for value in slopes)
    cv_primary = next(item for item in cv["summary"] if item["family"] == "transformer3_cls") if cv else None
    cv_best_mae = min(cv["summary"], key=lambda item: item["mae_mean_kzt"]) if cv else None
    cv_best_rmse = min(cv["summary"], key=lambda item: item["rmse_mean_kzt"]) if cv else None
    top_quartile = next(item for item in data["error_analysis"]["groups"]["train_price_quartile"] if item["group"] == "3")
    archived = data["archive"]["metrics"]["mlp"]
    archived_matches_current = all(abs(archived[key] - metrics["mlp"][key]) < 1e-8 for key in ("mae_kzt", "rmse_kzt", "r2"))
    concentration = data["error_diagnostics"]["error_concentration"]["ft_transformer"]
    largest = concentration["largest_absolute_errors"][0]
    attention_example = data["error_diagnostics"]["attention_single_example"]
    def compare(metric, left, right, label):
        difference = left[metric] - right[metric]
        return f'{label} {million(abs(difference))} миллион теңгеге ' + ("жоғары" if difference > 0 else "төмен" if difference < 0 else "бірдей")
    return [
        section("3 Терең модельдердің тәжірибелік зерттеуі", [], 1),
        section("3.1 Бекітілген хаттама және орындалған оқыту", [
            "Негізгі тәжірибеге дейін архитектуралар, оңтайландырғыштар, генератор мәндері, тоқтау ережесі және деректердің бөлінуі хаттамаға жазылды. "
            "Алты конфигурацияның әрқайсысы бес бастапқы күймен орындалды. Бір іске қосудың нәтижесі басқа генератор мәніне ауыстырылып жасырылмайды: "
            "барлық аяқталған оқыту журналдары мен салмақ файлдары сақталады. Жиындарды бөлу бұрынғы split_indices.json файлынан алынды, қайта іріктеу жүргізілген жоқ.",
            "{{CONFIG_TABLE}}",
            f'Нақты орындалған негізгі оқыту саны — {len(runs)}. Олардың журналдарында тіркелген оқыту уақыттарының қосындысы '
            f'{fmt(training_seconds/60, 1)} минут болды. Бұл жергілікті CPU ортасындағы іске қосулардың уақытын сипаттайды; '
            'дерек дайындау, қорытынды бағалау және бағдарламаны пайдалану уақыты оған кірмейді. '
            'Қосымшадағы толық кесте әр конфигурацияның параметр санын, таңдалған эпохасын, орындалған эпохаларын және тест метрикаларын береді.',
            'MLP-дің бастапқы рецепті Adam және ReLU арқылы сақталды. Қалдық MLP мен токендік желілер AdamW қолданады. '
            'Осы себепті жалпы отбасылар салыстыруы архитектура мен оқыту тәртібінің бірлескен нәтижесін көрсетеді. '
            'Тереңдік пен назар абляцияларында Transformer-дің қалған баптаулары өзгермейді. HGB және Ridge үшін бұрын бекітілген болжамдар '
            'сол тест идентификаторлары мен нақты бағаларына сәйкестігі тексерілгеннен кейін қолданылды [8; 14].',
            'Бұл тест бөлігі Baspana-ның алдыңғы нұсқасында қарастырылған. Сондықтан кеңейтілген тәжірибе жаңа соқыр сыртқы тексеру деп берілмейді. '
            'Хаттаманы алдын ала бекіту осы тәжірибеде тестке қарап қайта баптауды шектейді. Уақыт бойынша жалпылауды тексеру үшін кейінгі кезеңнен '
            'бөлек мәлімет жинау қажет. Модельдің таңдалуы мен өлшенген нәтижесін осы шектеумен бірге оқу керек.',
        ]),
        section("3.2 Негізгі модельді таңдау және оқыту қисықтары", [
            f'Қолданбаға арналған отбасы алдын ала үш блокты CLS моделі ретінде бекітілді. Оның бес іске қосылуы ішінде '
            f'валидация бойынша {r["seed"]} генератор мәні таңдалды. Бұл іске қосуда оқыту '
            f'{training["epochs_executed"]} эпоха орындалып, {training["best_epoch"]}-эпохадағы салмақтар қалпына келтірілді. '
            f'Сол checkpoint үшін валидациялық стандартталған log MSE {fmt(training["best_validation_mse_standardized_log"], 6)}, '
            f'оқыту шығыны {fmt(training["train_mse_at_best_epoch"], 6)} болды.',
            "{{TRAINING_FIGURE}}",
            'Қисықтағы әр нүкте бір эпоха аяқталғаннан кейін ағымдағы салмақтармен толық оқыту немесе валидация жиынында қайта есептелген шығынды береді. '
            'Штрих сызық таңдалған эпоханы көрсетеді. Кейінгі эпохаларда валидациялық шығын жақсармаған жағдайда да оқыту шығыны төмендеуі мүмкін. '
            'Сондықтан соңғы салмақтарды автоматты түрде пайдалану орнына валидациямен таңдалған күй қалпына келтіріледі.',
            'Градиент нормасының графигі оңтайландыру кезіндегі қадамдардың ауқымын бақылауға мүмкіндік береді. Ол параметр жаңартуы алдында өлшенген '
            'нормалардың эпохалық орташа мәнін көрсетеді. Осы тәжірибеде градиентті қию мен оқыту қадамының кестесі қолданылған жоқ. '
            'Норма жалғыз өзі сапа өлшемі болмайды; оны шығын қисықтарымен және ақырлы сан тексерулерімен бірге қарастыру қажет.',
            f'Таңдалған желіде {fmt(training["parameter_count"])} үйретілетін параметр бар. Бұл сан токенизаторды, CLS векторын, үш назар блогын '
            'және шығыс басын қамтиды. Модель файлы осы құрылымды сипаттайтын конфигурациямен бірге сақталады. '
            'Веб-қолданба сол файлды жүктеп, жаңа сұраныстарға қайта оқытусыз жауап береді.',
        ]),
        section("3.3 Бес бастапқы күйдегі қателік және базалық салыстыру", [
            'Кестеде әр отбасының бес іске қосылуындағы теңгелік қате орташа мән және таңдама стандартты ауытқу түрінде берілген. '
            'Барлық іске қосуда тест жолдары бірдей. Сондықтан шашырау деректердің бес тәуелсіз үлгісінен алынған белгісіздікті емес, '
            'осы бөлінудегі бастапқы салмақтар мен оқыту ретінің әсерін көрсетеді. Оның аз болуы модельдің жаңа айдағы қатесі де аз болады деген қорытындыға жеткіліксіз.',
            "{{SEED_TABLE}}", "{{SEED_FIGURE}}",
            f'Негізгі CLS отбасының орташа MAE мәні {mean_sd(selected_summary)} миллион теңге, орташа RMSE мәні '
            f'{mean_sd(selected_summary, "rmse")} миллион теңге болды. Қолданбаға енгізілген нақты іске қосудың MAE мәні '
            f'{million(primary["mae_kzt"])} миллион теңге, RMSE мәні {million(primary["rmse_kzt"])} миллион теңге, '
            f'R² мәні {fmt(primary["r2"], 4)}. Отбасының орташа көрсеткіші мен таңдалған модельдің көрсеткіші бөлек шамалар ретінде беріледі.',
            'Бес бастапқы күйдің орташа нәтижесін бастапқы MLP-мен салыстырғанда Transformer үшін '
            + compare("mae_mean_kzt", selected_summary, mlp_summary, "MAE") + ', ал '
            + compare("rmse_mean_kzt", selected_summary, mlp_summary, "RMSE") + '. '
            'Осы екі өлшемнің қарама-қарсы қорытындысы желіні жалпы жақсы немесе жалпы нашар деп бір сөзбен бағалауға жеткіліксіз екенін көрсетеді. '
            'Логарифмдік шығын типтік салыстырмалы айырмашылықтарды азайтуға бағытталғанымен, бастапқы теңгедегі ірі қателер сақталуы мүмкін.',
            "{{METRICS_TABLE}}", "{{MODEL_FIGURE}}",
            f'Валидация бойынша таңдалған нейрондық нұсқалар және бекітілген базалық әдістер арасында ең аз MAE '
            f'{LABELS.get(best_mae, best_mae)} әдісінде тіркелді: {million(metrics[best_mae]["mae_kzt"])} миллион теңге. '
            f'Ең аз RMSE {LABELS.get(best_rmse, best_rmse)} әдісінде: {million(metrics[best_rmse]["rmse_kzt"])} миллион теңге. '
            'Осы қорытынды нақты салыстырылған конфигурацияларға қатысты. Отбасының ең жақсы тест нәтижесін таңдап алу '
            'қолданба моделін бекіту ережесіне кірмейді.',
            "{{ARCHIVED_TABLE}}",
            f'Алдыңғы нұсқаның {data["archive"]["executed_at_utc"][:10]} күні есептелген MLP нәтижесі жеке көрсетілген. '
            f'Оның генератор мәні {data["archive"]["seed"]}, сақталған нұсқасы {data["archive"]["model_id"]}. '
            'Бұл жол бұрын сақталған файлдың шығу тегін жеке көрсетеді. '
            + ('Жаңа отыз іске қосуда валидация бойынша таңдалған бастапқы MLP де 42 генератор мәнін пайдаланды және оның метрикалары мұрағаттық нәтижемен сәйкес келді. '
               'Сондықтан екі жол екі тәуелсіз сапа дәлелі ретінде саналмайды. ' if archived_matches_current else
               'Жаңа тәжірибедегі бастапқы MLP жеке оқытылып, валидация бойынша қайта таңдалды; осы екі нәтиженің шығу тегі бөлек сақталады. ') +
            'Таңдалған Transformer-дің мұрағаттық MLP-мен салыстырғандағы '
            + compare("mae_kzt", primary, archived, "MAE мәні") + ', ал '
            + compare("rmse_kzt", primary, archived, "RMSE мәні") + '.',
            "{{PREDICTIONS_FIGURE}}",
            'Нақты ұсыныс пен болжам диаграммасында y = x сызығы толық сәйкестікті білдіреді. Сызықтан жоғары нүктеде модель бағасы ұсыныстан жоғары, '
            'төмен нүктеде керісінше болады. Қымбат сегменттегі үлкен ауытқулар RMSE-ге қатты әсер етеді. '
            'Диаграмма қатенің орналасуын көрсетеді, бірақ нақты пәтердегі айырманың экономикалық себебін өздігінен анықтамайды. '
            'Осы қателерді көргеннен кейін тест құрамына жаңа сүзгі енгізілген жоқ.',
            f'Қате квадраттары қосындысының {fmt(100*concentration["top_one_squared_error_share"], 2)} пайызы бір бақылауға, '
            f'{fmt(100*concentration["top_five_squared_error_share"], 2)} пайызы ең үлкен бес қатеге тиесілі. '
            f'Ең үлкен ауытқуда ұсыныс бағасы {million(largest["actual_kzt"], 1)} миллион теңге болғанда модель '
            f'{million(largest["prediction_kzt"])} миллион теңге болжаған. '
            f'Сонымен бірге абсолюттік қатенің медианасы {million(concentration["median_absolute_error_kzt"])} миллион, '
            f'90-процентилі {million(concentration["p90_absolute_error_kzt"])} миллион теңге. '
            'Бұл таралу RMSE-нің бірнеше шеткі қатеге сезімтал екенін нақтылайды. Үлкен қалдықтары бар жолдар тесттен шығарылған жоқ және '
            'осындай жолдарсыз жасанды түрде жақсартылған метрика есептелген жоқ.',
        ]),
        section("3.4 Тереңдік пен назар тетігінің абляциялары", [
            'Тереңдік абляциясында үш блокты CLS желісі бір блокты CLS нұсқасымен салыстырылады. Токен өлшемі, назар басы, pooling, '
            'оңтайландырғыш және тоқтау ережесі сақталады. Әр генератор мәні үшін бір блоктың метрикасынан үш блоктың метрикасы алынады. '
            'Осылай жұптардың бірдей бастапқы генераторға қатысты болуы сақталады, бірақ әртүрлі параметр саны бар желілердің бастапқы тензорлары дәл бірдей деп есептелмейді.',
            "{{ABLATION_TABLE}}",
            f'Бір блокты нұсқаның MAE айырмасы орта есеппен {million(statistics.mean(depth["mae_kzt"]))} миллион теңге, '
            f'RMSE айырмасы {million(statistics.mean(depth["rmse_kzt"]))} миллион теңге болды. '
            'Кестеде оң қате айырмасы абляцияның қатесі үлкен екенін, теріс айырма оның қатесі кіші екенін білдіреді. '
            'Тереңдікті өзгерту параметр санын да өзгертеді; салыстыру қуаты тең екі модельдің жеке ғана қабат санын зерттеу ретінде түсіндірілмейді.',
            f'Тереңдік жұбындағы MAE айырмасының таңдама стандартты ауытқуы '
            f'{million(statistics.stdev(depth["mae_kzt"]))} миллион теңге. '
            'Оны орташа айырмамен қатар оқу қажет: бір іске қосудың нәтижесін барлық бастапқы күйге таратуға болмайды. '
            'Бұл тәжірибенің орташа MAE мәндері бір-біріне жақын, ал үш блок RMSE бойынша бір блоктан артықшылық көрсеткен жоқ. '
            'Осы бақылау қабат санын өсірудің өздігінен сапаны жақсартпайтынын нақты конфигурацияда көрсетеді.',
            'Назар абляциясы үшін екі модель де сегіз белгі токенін орташа алу арқылы біріктіреді және CLS қолданбайды. '
            'Бақылау нұсқасында үш self-attention блогы бар, ал екіншісінде сол амалдар алып тасталған. Токенизатор, токендік FFN, '
            'орташалау және шығыс басы сақталады. Назарсыз CLS нұсқасы алынбады, өйткені кіріспен байланыспайтын тұрақты CLS векторы мағыналы бақылау бере алмас еді.',
            f'Назарсыз нұсқа мен mean-attention бақылауы арасындағы орташа MAE айырмасы '
            f'{million(statistics.mean(attention["mae_kzt"]))} миллион теңге, RMSE айырмасы '
            f'{million(statistics.mean(attention["rmse_kzt"]))} миллион теңге болды. '
            'Бұл нәтиже нақты tokenizer, pooling және оқыту рецепті жағдайында түсіндіріледі. Назарсыз нұсқаның соңғы нормалауы мен шығыс түрлендіруі '
            'сақталғандықтан, оны бастапқы белгілердің қатаң аддитивті моделі деп атауға болмайды.',
            'Назарды алып тастаған нұсқада орташа MAE өскенімен, орташа RMSE төмендеді. '
            'Демек осы бес бастапқы күйде назар тетігінің пайдасы қателіктің қай өлшемімен бағаланатынына тәуелді. '
            'Бұл қарама-қарсы өзгерістер назардың әмбебап артықшылығын жариялауға негіз бермейді; олар архивтегі әртүрлі бағалық сегменттердің '
            'қатесін бөлек қарастыруға себеп болады.',
            "{{ATTENTION_FIGURE}}",
            'Назар матрицасы таңдалған желінің соңғы блогындағы бірінші бас үшін бір оқыту жазбасынан алынған. '
            'Әр жол белгілі query токенінің key токендерге бөлген softmax салмақтарын көрсетеді. '
            f'Осы мысалдағы салмақтар {fmt(attention_example["min_weight"], 5)}–{fmt(attention_example["max_weight"], 5)} аралығында; '
            f'біркелкі таралудың мәні 1/9 = {fmt(attention_example["uniform_weight"], 5)}. '
            'Демек көрсетілген бас біркелкі таралуға жақын, бірақ бір бас пен бір бақылауды барлық желіге таратуға болмайды. '
            'Бұл ішкі есептеуді көруге арналған мысал. Қалдық жолдар, басқа бастар және кейінгі шығыс түрлендіруі де болжамға қатысатындықтан, '
            'матрицадағы үлкен ұяшық бағаның үлкен теңгелік үлесі деп түсіндірілмейді. Модель жауабының бастапқы белгіге сезімталдығы DALE арқылы бөлек қарастырылады.',
        ]),
        section("3.5 Бөлінуге сезімталдықты топтық кросс-валидациямен тексеру", [
            f'Қосымша тұрақтылық тәжірибесі бастапқы оқыту мен валидацияның {cv["pool_rows"]} жолын қамтыды. '
            f'Олар қайталану топтары бойынша {cv["outer_folds"]} сыртқы бөлікке бөлінді. Әр бөлікте сыртқы оқыту топтарының 20 пайызы '
            'ішкі валидацияға бөлініп, ол тек ерте тоқтатуға қолданылды. Масштабтар мен санат сөздіктері әр ішкі оқыту жиынында қайта есептелді. '
            'Бастапқы калибрлеу және 537 жолдық тест бұл есептеуге кірмеді.',
            'Үш нейрондық отбасы әр сыртқы бөлікте үш генератор мәнімен оқытылды; HGB әр бөлікте бір рет есептелді. '
            'Бұл жерде гиперпараметр іздеу жүргізілген жоқ. Алдымен нейрондық нәтижелер бір сыртқы бөліктің ішінде үш бастапқы күй бойынша орташаланды. '
            'Кестедегі орташа мән мен стандартты ауытқу содан кейін үш сыртқы бөліктің орташа көрсеткіштері бойынша есептелді. '
            'Барлық нейрондық іске қосуды тәуелсіз деректер үлгілері ретінде біріктіру қолданылмады.',
            "{{CV_TABLE}}",
            f'Үш блокты CLS желісі үшін сыртқы бөліктердегі MAE орташа мәні {mean_sd(cv_primary)} миллион теңге, '
            f'RMSE орташа мәні {mean_sd(cv_primary, "rmse")} миллион теңге болды. '
            'Бұл кесте негізгі бес бастапқы күй тәжірибесіндегі кестеден басқа сұраққа жауап береді: бақылауларды оқыту мен тексеруге '
            'басқаша бөлгенде алынатын өзгерісті сипаттайды. Оның нәтижесі қолданбадағы модельді немесе негізгі генератор мәнін алмастыру үшін пайдаланылмайды.',
            'Кросс-валидация мен негізгі тест әртүрлі бақылауларда есептеледі. Сондықтан олардың RMSE мәндерін '
            'бір модельді кезекпен жақсартудың нәтижесі ретінде тікелей салыстыруға болмайды.',
            f'Осы төрт отбасының ішінде ең төмен орташа MAE {LABELS[cv_best_mae["family"]]} моделінде '
            f'тіркелді: {million(cv_best_mae["mae_mean_kzt"])} миллион теңге. Ең төмен орташа RMSE '
            f'{LABELS[cv_best_rmse["family"]]} моделінде: {million(cv_best_rmse["rmse_mean_kzt"])} миллион теңге. '
            f'Transformer-дің сыртқы бөліктердегі орташа MAE мәндері '
            f'{million(min(row["mae_kzt"] for row in cv_primary["fold_averages"]))}–'
            f'{million(max(row["mae_kzt"] for row in cv_primary["fold_averages"]))} миллион теңге аралығында өзгерді. '
            'Демек әдістердің орналасуы қателік өлшеміне байланысты, ал үш бөліктің нәтижесі әмбебап не статистикалық маңызды артықшылық жариялауға жеткіліксіз.',
            'Сыртқы бөліктер өзара бөлек болғанымен, олардың оқыту жиындары бір-бірімен қабысады. Сондықтан үш бөліктен алынған '
            'шашырауды қарапайым тәуелсіз бақылаулардың сенімділік аралығы ретінде оқу дұрыс емес. Бұл тексеру сол архивтің ішінде қалады; '
            'жаңа қала не кейінгі айдың тәуелсіз сыртқы деректерін алмастырмайды. Қайта пайдаланылған негізгі тесттің шектеуі де сақталады.',
            f'Қосымша зерттеудің тәуелсіз аудитінде {len(data["cv_audit"]["checks"])} тексеру өтті. '
            'Сақталған модельдер қайта жүктеліп, сыртқы бөліктердің болжамдары мен жинақталған метрикалар қайта есептелді. '
            'Әр толық OOF жинағы 2 678 бірегей жолды қамтиды. Бастапқы калибрлеу мен тесттің бұл жолдарға кірмейтіні бөлек тексерілген.',
        ] if cv else [
            'Бөлінуге сезімталдықты зерттеу үшін бастапқы оқыту мен валидация жолдарымен үш бөлікті топтық кросс-валидация хаттамасы дайындалған. '
            'Осы құжат жиналған кезде толық нәтижелер файлы болмағандықтан, оның метрикалары берілмейді. Бұл бөлім жоспарланған қосымша тексеруді сипаттайды; '
            'негізгі модельдің таңдауы мен тест метрикалары оған сүйенбейді.',
        ]),
        section("3.6 DALE қисықтары және бастапқы күйге тұрақтылығы", [
            'DALE қолданбаға енгізілген Transformer файлының бастапқы теңгедегі градиенттерінен есептелді. Тірек жиыны — тек оқыту бақылаулары. '
            'Квантиль шекаралары осы белгілерден алынып, бірдей мәндерден туған қайталанулар жойылды. '
            'Қисықтың центрі нақты оқыту бақылауларының үлестірімімен есептелген. Төменгі панельдегі бақылау саны қисық бөлігінің қанша тірек нүктеге сүйенетінін көрсетеді.',
            "{{DALE_TABLE}}", "{{DALE_AREA}}", "{{DALE_YEAR}}",
            f'Ауданның қолжетімді {len(slopes)} аралығында орташа туындының {positive}-і оң, {negative}-і теріс болды. '
            f'Ең кіші және ең үлкен жергілікті орташа мәндер тиісінше {fmt(min(slopes))} және {fmt(max(slopes))} теңге/м². '
            'Олардың таңбасы осы модельдің байқалған кірістер маңындағы жауабын сипаттайды. Әсіресе кең соңғы квантиль аралығында '
            'бір түзу кесіндіні дәл экономикалық заң ретінде қабылдауға болмайды; ол сол аралықтағы туындылардың орташа жуықтауын береді.',
            f'Ауданның соңғы аралығы {fmt(curve["edges"][-2])}–{fmt(curve["edges"][-1])} м² аумағын қамтиды. '
            f'Оң шеттегі центрленген жинақталған әсер {million(curve["effects"][-1], 1)} миллион теңгеге жетеді. '
            'Бұл сан пәтердің болжанған бағасы емес: ол орташа жергілікті туындыны кең аралық бойымен жинақтаудың нәтижесі. '
            f'Бес бастапқы күй бойынша осы шеткі нүктедегі стандартты ауытқу '
            f'{million(data["stability"]["area_m2"]["sd"][-1], 1)} миллион теңге. '
            'Қисықтың сирек әрі кең құйрығын түсіндіргенде биннің ені мен оқыту өзгергіштігі қатар ескеріледі; бұл ауытқу сенімділік аралығы ретінде берілмейді.',
            'Құрылыс жылының қисығы да басқа сипаттамалармен бірге үйренілген модель жауабын көрсетеді. '
            'Ескі және жаңа үйлердің орналасуы, құрылыс түрі және бағалық сегменті қатар өзгеруі мүмкін. '
            'DALE шартты тірек деректерін пайдаланғанымен, бұл байланыстардан себептік әсерді жеке анықтамайды. '
            'Жылды бір бірлікке өзгертудегі туынды желінің үздіксіз жалғасының сезімталдығы ретінде беріледі.',
            "{{DALE_STABILITY}}",
            'Тұрақтылық графигінде негізгі CLS отбасының бес іске қосылуынан алынған қисықтар бірдей оқыту тірегі мен бірдей шекараларда салыстырылады. '
            'Айырмашылықтар модельді оқыту бастамасы өзгергенде түсіндірудің де өзгеруі мүмкін екенін көрсетеді. '
            'Бұл сызықтардан алынған стандартты ауытқу параметрді үйрену өзгергіштігін сипаттайды. Оны болжам аралығы немесе '
            'центрленген DALE бағасының формалды сенімділік жолағы ретінде көрсетуге негіз жоқ.',
        ]),
        section("3.7 Калибрлеу және сандық тексерулер", [
            f'Модельді таңдау аяқталғаннан кейін {interval["calibration_n"]} калибрлеу бақылауының абсолюттік қалдықтары есептелді. '
            f'Номинал қамту {fmt(100*interval["nominal_coverage"])} пайыз үшін '
            f'{interval["quantile_rank_one_based"]}-ші реттік қалдық алынды. Жаңа модельдің радиусы '
            f'{fmt(interval["radius_kzt"])} теңге болды. Тесттегі нақты қамту {fmt(100*interval["test_coverage"], 2)} пайыз, '
            f'орташа аралық ені {million(interval["test_mean_width_kzt"])} миллион теңге. '
            'Бұл шамалар таңдалған жаңа модельден қайта есептелген; алдыңғы MLP радиусы оған көшірілген жоқ [13].',
            "{{COVERAGE_SEGMENTS}}",
            'Бағалық сегменттер оқыту бағаларының квартиль шектерімен белгіленді. Тест жазбалары осы бекітілген шектерге нақты ұсыныс бағасы арқылы жатқызылды. '
            'Бұл модельді таңдау аяқталғаннан кейінгі сипаттамалық талдау; сегмент бағасы болжам жасау кезінде қосымша кіріс ретінде қолданылмайды. '
            'Тест сегменттерінің саны тең болуға міндетті емес, өйткені шекаралар оқыту жиынынан алынған.',
            f'Жоғарғы бағалық сегментте {top_quartile["n"]} тест хабарландыруының '
            f'{round(top_quartile["n"]*top_quartile["coverage"])}-і ғана аралыққа кірді: нақты қамту '
            f'{fmt(100*top_quartile["coverage"], 2)} пайыз. Ал барлық тест бойынша ол '
            f'{fmt(100*interval["test_coverage"], 2)} пайыз болды. '
            'Осы айырма жалпы қамту мәні қымбат пәтерлер үшін жеткілікті қорғаныс бар екенін білдірмейтінін көрсетеді. '
            'Бірдей абсолюттік радиус жоғары баға сегментіндегі үлкен қалдықтарды толық қамтымайды. Нәтижені көргеннен кейін радиус осы сегментке қайта бапталған жоқ.',
            f'Туындыны тексеру нақты оқытылған checkpoint үшін {data["gradient"]["rows"]} оқыту жазбасында жүргізілді. '
            'Бес сандық белгінің әрқайсысы екі қадам өлшемімен екі бағытта өзгертіліп, орталық ақырлы айырма autograd туындысымен салыстырылды. '
            f'Кіші қадамдағы ең үлкен масштабталған қате {data["gradient"]["max_scaled_error"]:.3e} болды. '
            'Бүтін белгілер үшін бұл тексеру интерфейстің бүтін енгізу талабын өзгертпей, желінің математикалық үздіксіз жалғасында орындалады.',
            f'DALE қисықтарының оқыту мәндеріндегі центрленген орташа шамасының ең үлкен абсолют мәні '
            f'{r["deep_learning"]["diagnostics"]["dale_max_abs_center_kzt"]:.3e} теңге. '
            'Нөлге жуық бұл шама центрлеу амалын тексереді. Қисық шекаралары, аралықтағы бақылау саны және '
            'сақталған модель идентификаторы бөлек файлдарда берілген. Пакетке басқа пәтерлерді қосу бір жазбаның болжамын өзгертпеуі тиіс; '
            'токендік модельдің осы қасиеті архитектуралық тексерулерге енгізілген.',
            'Қайта жүктелген модельдің болжамдары сақталған болжам массивімен салыстырылады. '
            'Файл хештері салмақ, алдын ала өңдеу, конфигурация және нәтижелердің бір нұсқаға жатуын бақылайды. '
            'Оқу ноутбугында Q, K, V амалдары модуль салмақтарынан ашық есептеліп, бір блоктың forward жауабымен салыстырылады. '
            'Бір пакетпен орындалатын оқу қадамы градиенттердің қалай өтетінін түсіндіреді; ол толық эксперимент метрикасына қосылмайды.',
            f'Сақталған негізгі экспериментке тәуелсіз қайта есептеу аудитінде '
            f'{len(data["audit"]["checks"])} тексеру өтті. Ол хаттама мен файл сәйкестігін, барлық оқыту нұсқаларын, '
            'жолдық болжамдардан есептелген метрикаларды, калибрлеу ретін және DALE центрлеуін қамтиды. '
            'Бұл тексерулер есептеу нәтижесінің файлдармен сәйкестігін растайды; олар жаңа нарықтағы сапа туралы бөлек дәлел емес.',
        ]),
        section("3.8 Нәтижелердің қолданылу шегі", [
            'Жиын көлемі шағын және бір қаладағы бір кезеңнің ұсыныстарын қамтиды. Сегіз белгі пәтердің барлық қасиетін бере алмайды: '
            'нақты мекенжай, жөндеудің егжей-тегжейі, көрініс және сатушының баға қою уәжі толық сипатталмаған. '
            'Үлкен қателерді архитектураға ғана телу осы дерек шектеулерін елемеуге әкеледі. Нәтиже хабарландыру бағасын модельдеуге қатысты, '
            'кәсіби бағалау қорытындысы немесе расталған мәміле сомасы ретінде берілмейді.',
            'Негізгі эксперимент бір бекітілген бөлінудегі бес кездейсоқ бастаманы, ал қосымша зерттеу үш топтық сыртқы бөлікті қарастырады. '
            'Екеуі де деректердің көлемін ұлғайтпайды. Әсіресе сирек санаттар мен қымбат пәтерлердегі нәтиже аз бақылауға тәуелді болуы мүмкін. '
            'Жалпы метрика белгілі ауданға немесе нақты баға сегментіне бірдей сапа бар екенін білдірмейді.',
            'Абляциялар назар мен тереңдіктің осы конфигурациядағы үлесін тексереді. Параметр саны және модель отбасының оқыту рецепті '
            'толық теңестірілмеген. Сондықтан желілер арасындағы айырманы жеке бір математикалық амалдың әмбебап пайдасы ретінде түсіндіру шектеледі. '
            'Дегенмен барлық орындалған нұсқаны көрсету қай модельдің қай өлшемде жақсы немесе нашар болғанын ашық бағалауға мүмкіндік береді.',
            'Келесі тексеру үшін кейінгі мерзімде жиналған, бұрынғы хабарландырулармен топтық қиылысы бақыланған сыртқы дерек қажет. '
            'Жаңа дерек келгенде метрикалармен бірге аралықтың нақты қамтуы және DALE қисықтарының өзгеруі қайта қарастырылуы тиіс. '
            'Өндірістік көп пайдаланушы жүйесіне ауысу бөлек қолжетімділік, сақтық көшірме және дерек жаңарту тәртібін талап етеді; '
            'осы жұмыс жергілікті оқу жүйесі ретінде іске асырылған.',
        ]),
    ]


def compose(data):
    theory, old, r = data["theory"], data["old"], data["result"]
    sections = [section("Кіріспе", theory["intro"], 1), *copy.deepcopy(theory["chapter1"]),
                section("2 Baspana жүйесін жобалау және іске асыру", [], 1)]
    sections.extend(copy.deepcopy(old["sections"][8:11]))
    sections.append(section("2.4 Бағдарламалық архитектура және дерек ағыны", theory["implementation_2_4"]))
    scenario = copy.deepcopy(old["sections"][12])
    scenario["paragraphs"] = [actual_example(data) if p.startswith("Есептеу мысалы ретінде") else p for p in scenario["paragraphs"]]
    sections.extend([scenario, copy.deepcopy(old["sections"][13])])
    sections.extend(experiment_sections(data))
    m = r["metrics"]["ft_transformer"]
    sections.append(section("Қорытынды", [
        'Жұмыста Baspana жүйесінің терең кестелік модельдері зерттелді. Бес сандық және үш санаттық белгі жеке үйретілетін токендерге айналып, '
        'үш көпбасты назар блогы арқылы өңделді. Қалдық MLP мен бастапқы MLP сақталып, тереңдік пен назарға арналған бөлек абляциялар орындалды. '
        'Осы құрылым модельдің ішкі ұсынуын, градиентпен оқытылуын және архитектуралық таңдауын бір есептеу тізбегінде қарастыруға мүмкіндік берді.',
        f'Негізгі тәжірибеде алты конфигурация бес бастапқы күймен орындалды. Валидация бойынша таңдалған Transformer үшін '
        f'MAE {million(m["mae_kzt"])} миллион теңге, RMSE {million(m["rmse_kzt"])} миллион теңге және R² {fmt(m["r2"], 4)} алынды. '
        'Базалық әдістермен салыстыру мен абляциялар '
        'әр архитектураның нәтижесін өлшенген қателер және есептеу шығыны арқылы бағалауға негіз болды.',
        ('Қосымша үш бөлікті топтық кросс-валидация бастапқы оқыту мен валидация бақылауларының басқа бөлінуіндегі тұрақтылықты тексерді. '
        'Оның ішкі валидациясы ерте тоқтатуға ғана қолданылды, ал калибрлеу мен негізгі тест бұл зерттеуге қатыспады. '
        'Қолданба моделін таңдау ережесі сақталды.' if data["cv"] else
         'Деректердің бөлінуіне сезімталдықты бөлек топтық кросс-валидация арқылы тексеру жоспарланған. Оның толық нәтижелері осы құжатқа енгізілмеген.'),
        f'DALE таңдалған желінің бастапқы теңгедегі туындыларынан есептеліп, ақырлы айырмалармен сандық тексерілді. '
        f'Бөлек калибрлеуден алынған 80 пайыздық аралықтың тесттегі нақты қамтуы {fmt(100*r["interval"]["test_coverage"], 2)} пайыз болды. '
        'Назар матрицалары ішкі ақпарат алмасуды, ал DALE сандық белгілерге орташа сезімталдықты көрсетеді. '
        'Олардың мағыналары интерфейс пен қорытындыда ажыратылып беріледі.',
        'Дайын модель веб-қолданбаға енгізілді. Нұсқамен байланыстырылған есеп, тарих, салыстыру және баспа көрінісі сақталады. '
        'Ноутбук пен эксперимент файлдары есептеуді қайта тексеруге мүмкіндік береді. Келесі қадам — модельді кейінгі мерзімнің тәуелсіз деректерінде тексеру.',
    ], 1))
    return {"title": old["title"], "author": old["author"], "group": old["group"], "sections": sections,
            "model_id": r["model_id"], "source_report": "revision_20261124/manuscript_revised.json"}


def source_records(content):
    sources = {item["id"]: item for item in read(ROOT / "research_sources.json")["sources"]}
    for item in read(ROOT / "revision_20261124/manuscript_revised.json")["references_web"]:
        sources.setdefault(item["id"], {}).update(item)
    for item in read(ROOT / "revision_20261124/reference_corrections.json"):
        sources.setdefault(item["id"], {}).update(item)
    for item in read(NEW / "scientific_design.json")["primary_sources"]:
        if "suggested_new_source_id" in item:
            sources[item["suggested_new_source_id"]] = {
                "id": item["suggested_new_source_id"], "authors": "; ".join(item["authors"]),
                "title": item["title"], "year": item["year"], "venue": item["venue"], "url": item["url"]}
    order = []
    for item in content["sections"]:
        for text in item["paragraphs"]:
            for match in re.finditer(r"\[(\d+(?:\s*;\s*\d+)*)\]", text):
                for value in match.group(1).split(";"):
                    number = int(value)
                    if number not in sources:
                        raise ValueError(f"Unknown source {number}")
                    if number not in order:
                        order.append(number)
    return sources, order


def citation_rewriter(order):
    mapping = {number: index + 1 for index, number in enumerate(order)}
    def transform(text):
        return re.sub(r"\[(\d+(?:\s*;\s*\d+)*)\]",
                      lambda m: "[" + "; ".join(str(mapping[int(n)]) for n in m[1].split(";")) + "]", text)
    return transform


def setup():
    doc = base.setup()
    for name in ("TOC 1", "TOC 2"):
        style = doc.styles[name] if name in doc.styles else doc.styles.add_style(name, WD_STYLE_TYPE.PARAGRAPH, builtin=True)
        style.font.name, style.font.size = "Times New Roman", Pt(12)
        style.paragraph_format.line_spacing = 1.0
        style.paragraph_format.space_before = Pt(0)
        style.paragraph_format.space_after = Pt(3)
        style.paragraph_format.first_line_indent = Cm(0)
    lang = OxmlElement("w:lang"); lang.set(qn("w:val"), "kk-KZ")
    doc.styles["Normal"]._element.get_or_add_rPr().append(lang)
    doc.core_properties.title = "Baspana жүйесіндегі терең оқыту және DALE зерттеуі"
    return doc


def formula(doc, text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Cm(0)
    p.paragraph_format.line_spacing = 1.15
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(8)
    p.paragraph_format.keep_with_next = False
    math_node = OxmlElement("m:oMath")
    if text in base.MATH_PATTERNS:
        math_node.extend(base.MATH_PATTERNS[text]())
    elif text.startswith("Attention("):
        math_node.extend([base.mr("Attention(Q,K,V) = softmax("), base.math_fraction("QKᵀ", "√dₖ"), base.mr(")V")])
    elif text.startswith("MAPE"):
        math_node.extend([base.mr("MAPE = "), base.math_fraction("100", "n"), base.mr(" ∑ᵢ |"), base.math_fraction("yᵢ − ŷᵢ", "yᵢ"), base.mr("|")])
    elif text.startswith("Dⱼ("):
        math_node.extend([base.mr("Dⱼ(h) = "), base.math_fraction("f(x + heⱼ) − f(x − heⱼ)", "2h")])
    else:
        math_node.append(base.mr(text))
    p._p.append(math_node)
    return p


def body(doc, paragraphs, transform):
    for index, text in enumerate(paragraphs):
        if text in base.MATH_PATTERNS or text in FORMULA_PARAGRAPHS:
            p = formula(doc, text)
            if index + 1 < len(paragraphs) and (paragraphs[index+1] in base.MATH_PATTERNS or paragraphs[index+1] in FORMULA_PARAGRAPHS):
                p.paragraph_format.keep_with_next = True
            continue
        p = base.para(doc, transform(text))
        if index + 1 < len(paragraphs) and (paragraphs[index+1] in base.MATH_PATTERNS or paragraphs[index+1] in FORMULA_PARAGRAPHS):
            p.paragraph_format.keep_with_next = True


def picture(doc, path, caption, width=15.5, max_height=15.5):
    from PIL import Image
    with Image.open(path) as image:
        ratio = image.height / image.width
    width = min(width, max_height / ratio)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Cm(0)
    p.paragraph_format.keep_with_next = True
    p.paragraph_format.line_spacing = 1
    shape = p.add_run().add_picture(str(path), width=Cm(width))
    shape._inline.docPr.set("descr", caption)
    p = base.para(doc, caption, WD_ALIGN_PARAGRAPH.CENTER, size=12)
    p.paragraph_format.line_spacing = 1
    p.paragraph_format.space_after = Pt(10)


def table(doc, caption, headers, rows, widths, compact=False):
    base.caption(doc, caption)
    item = base.table(doc, headers, rows, widths)
    for cell in item.rows[0].cells:
        for p in cell.paragraphs:
            p.paragraph_format.keep_with_next = True
    if compact:
        for row in item.rows:
            for cell in row.cells:
                for node in cell._tc.xpath('.//w:tcMar/w:top | .//w:tcMar/w:bottom'):
                    node.set(qn('w:w'), '55')
                for p in cell.paragraphs:
                    p.paragraph_format.space_before = Pt(1.5)
                    p.paragraph_format.space_after = Pt(1.5)
    return item


def screenshot(doc, path, caption, crop, width=15.5, max_height=18):
    """Native Word crop; original screenshot bytes remain embedded unchanged."""
    from PIL import Image
    with Image.open(path) as image:
        visible_width = image.width * (1-(crop["l"]+crop["r"])/100000)
        visible_height = image.height * (1-(crop["t"]+crop["b"])/100000)
    ratio = visible_height / visible_width
    width = min(width, max_height/ratio)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Cm(0)
    p.paragraph_format.keep_with_next = True
    p.paragraph_format.line_spacing = 1
    shape = p.add_run().add_picture(str(path), width=Cm(width), height=Cm(width*ratio))
    rect = OxmlElement("a:srcRect")
    for key, value in crop.items():
        rect.set(key, str(value))
    shape._inline.xpath(".//pic:blipFill")[0].insert(1, rect)
    shape._inline.docPr.set("descr", caption)
    p = base.para(doc, caption, WD_ALIGN_PARAGRAPH.CENTER, size=12)
    p.paragraph_format.line_spacing = 1
    p.paragraph_format.space_after = Pt(10)


def insert(doc, marker, data):
    r, runs, protocol = data["result"], data["runs"], data["protocol"]
    pictures = {
        "{{DEEP_ARCHITECTURE}}": (DEPLOY / "deep_architecture.png", "Сурет 1.1 Сегіз белгіден бағаға дейінгі токендік желі"),
        "{{WEB_SCREENSHOT}}": (NEW / "assets/estimate-result-kk-1280.png", "Сурет 2.1 Жаңа модельмен пәтер бағасын есептеу"),
        "{{COMPARISON_SCREENSHOT}}": (NEW / "assets/comparison-kk-1280.png", "Сурет 2.2 Бағалауларды салыстыру кестесінің үзіндісі"),
        "{{TRAINING_FIGURE}}": (DEPLOY / "learning_curve.png", "Сурет 3.1 Таңдалған модельдің шығыны және градиент нормасы"),
        "{{SEED_FIGURE}}": (DEPLOY / "seed_comparison.png", "Сурет 3.2 Бес бастапқы күйдегі MAE орташа мәні мен стандартты ауытқуы"),
        "{{MODEL_FIGURE}}": (DEPLOY / "model_comparison.png", "Сурет 3.3 Валидация бойынша таңдалған нұсқалар мен базалық әдістер"),
        "{{PREDICTIONS_FIGURE}}": (DEPLOY / "prediction_scatter.png", "Сурет 3.4 Ұсыныс бағасы мен таңдалған Transformer болжамы"),
        "{{ATTENTION_FIGURE}}": (DEPLOY / "attention_example.png", "Сурет 3.5 Бір бақылаудағы соңғы блоктың бірінші назар басы"),
        "{{DALE_AREA}}": (DEPLOY / "dale_area_m2.png", "Сурет 3.6 Жалпы ауданның DALE қисығы және тірек жиілігі"),
        "{{DALE_YEAR}}": (DEPLOY / "dale_year_of_construction.png", "Сурет 3.7 Құрылыс жылының DALE қисығы және тірек жиілігі"),
        "{{DALE_STABILITY}}": (DEPLOY / "dale_stability.png", "Сурет 3.8 Бес бастапқы күйдегі DALE қисықтарының өзгеруі"),
    }
    if marker in pictures:
        if marker == "{{WEB_SCREENSHOT}}":
            screenshot(doc, *pictures[marker], crop={"l": 20000, "r": 2500, "t": 16000, "b": 33000})
        elif marker == "{{COMPARISON_SCREENSHOT}}":
            screenshot(doc, *pictures[marker], crop={"l": 19500, "r": 3000, "t": 17000, "b": 31400})
        else:
            picture(doc, *pictures[marker], max_height=14)
        if marker == "{{DEEP_ARCHITECTURE}}":
            table(doc, "Кесте 1.1 Негізгі желінің бөліктеріндегі параметр саны", ["Бөлік", "Параметр саны"],
                  [[row["label_kk"], fmt(row["parameters"])] for row in data["components"]["components"]]
                  + [["Барлығы", fmt(data["components"]["total_parameters"])]], [11, 5.5])
    elif marker == "{{FEATURES_TABLE}}":
        table(doc, "Кесте 2.1 Модельге берілетін сипаттамалар", ["Белгі", "Түрі", "Қолданылатын мәндер"],
              [[f["label_kk"], "Сандық" if f["type"] == "number" else "Санаттық",
                f'{f["min"]}–{f["max"]}' if f["type"] == "number" else f'{len(f["options"])} санат']
               for f in data["meta"]["features"]], [6.5, 3, 7])
    elif marker == "{{DATA_CLEANING_TABLE}}":
        source = read(ROOT / "webapp/data/metadata.json")
        labels = ["«Бастап» бағаларын алып тастау", "Сандық белгілердің толықтығы", "Баға ауқымы", "Жалпы аудан ауқымы",
                  "Бөлме саны", "Қабаттардың дұрыстығы", "Құрылыс жылы", "Қайталанған хабарландыру сілтемесі", "Бірдей белгілер мен баға"]
        table(doc, "Кесте 2.2 Алдын ала бекітілген тазалау кезеңдері", ["Ереже", "Алынған жол", "Қалған жол"],
              [[label, stage["excluded_rows"], stage["retained_rows"]] for label, stage in zip(labels, source["filter_stages"])], [9.5, 3.5, 3.5])
    elif marker == "{{SPLIT_TABLE}}":
        table(doc, "Кесте 2.3 Деректердің төрт бөлікке бөлінуі", ["Бөлік", "Жол", "Топ", "Қызметі"],
              [[label, r["split"][name]["n"], r["split"][name]["groups"], purpose] for name, label, purpose in
               [("train", "Оқыту", "Салмақтар және түрлендіру"), ("validation", "Валидация", "Эпоха мен іске қосуды таңдау"),
                ("calibration", "Калибрлеу", "Аралық радиусы"), ("test", "Тест", "Бекітілген модельді бағалау")]], [3.5, 2, 2, 9])
    elif marker == "{{CONFIG_TABLE}}":
        rows = []
        for family, config in protocol["families"].items():
            training = config["training_config"]
            parameter_count = next(row["parameter_count"] for row in runs if row["family"] == family)
            rows.append([LABELS[family], fmt(parameter_count), training["optimizer"], fmt(training["lr"], 4),
                         fmt(training["weight_decay"], 4), training["patience"]])
        table(doc, "Кесте 3.1 Алты конфигурацияның оқыту баптаулары", ["Модель", "Параметр", "Әдіс", "Қадам", "Кему", "Күту эпохасы"], rows, [4.7, 2.4, 2.2, 2.2, 2.2, 2.8])
    elif marker == "{{SEED_TABLE}}":
        table(doc, "Кесте 3.2 Бес іске қосудың орташа нәтижесі және таңдама стандартты ауытқуы", ["Модель", "MAE млн ₸", "RMSE млн ₸", "R²"],
              [[LABELS[row["family"]], mean_sd(row), mean_sd(row, "rmse"), mean_sd(row, "r2", False)] for row in r["deep_learning"]["seed_summary"]], [4.8, 4, 4, 3.7], compact=True)
    elif marker == "{{METRICS_TABLE}}":
        table(doc, "Кесте 3.3 Бір тесттегі валидациямен таңдалған модельдер және базалық әдістер", ["Модель", "MAE млн ₸", "RMSE млн ₸", "R²"],
              [[LABELS.get(key, key), million(row["mae_kzt"]), million(row["rmse_kzt"]), fmt(row["r2"], 4)] for key, row in r["metrics"].items()], [5.5, 3.5, 3.5, 4], compact=True)
    elif marker == "{{ARCHIVED_TABLE}}":
        archived = data["archive"]
        value = archived["metrics"]["mlp"]
        table(doc, "Кесте 3.4 Алдыңғы нұсқаның жеке сақталған MLP нәтижесі",
              ["Мұрағаттық модель", "MAE млн ₸", "RMSE млн ₸", "R²"],
              [[f'MLP {archived["executed_at_utc"][:10]}\nГенератор {archived["seed"]}', million(value["mae_kzt"]),
                million(value["rmse_kzt"]), fmt(value["r2"], 4)]], [5.5, 3.5, 3.5, 4])
    elif marker == "{{ABLATION_TABLE}}":
        rows = []
        for label, control, ablation in [("1 CLS − 3 CLS", "transformer3_cls", "transformer1_cls"),
                                          ("Назарсыз − назарлы mean", "transformer3_mean_attention", "transformer3_mean_noattention")]:
            values = paired_ablation(data, control, ablation)
            rows.append([label, f'{million(statistics.mean(values["mae_kzt"]))} ± {million(statistics.stdev(values["mae_kzt"]))}',
                         f'{million(statistics.mean(values["rmse_kzt"]))} ± {million(statistics.stdev(values["rmse_kzt"]))}',
                         fmt(statistics.mean(values["r2"]), 4)])
        table(doc, "Кесте 3.5 Бес бірдей генератор мәніндегі жұптық айырма", ["Абляция − бақылау", "ΔMAE млн ₸", "ΔRMSE млн ₸", "ΔR²"], rows, [5, 4, 4, 3.5])
    elif marker == "{{CV_TABLE}}":
        table(doc, "Кесте 3.6 Үш сыртқы бөліктің орташа нәтижесі және стандартты ауытқуы", ["Модель", "MAE млн ₸", "RMSE млн ₸", "R²"],
              [[LABELS.get(row["family"], row["label"]), mean_sd(row), mean_sd(row, "rmse"), mean_sd(row, "r2", False)] for row in data["cv"]["summary"]], [4.8, 4, 4, 3.7])
    elif marker == "{{DALE_TABLE}}":
        table(doc, "Кесте 3.7 DALE аралықтарындағы тірек бақылаулар", ["Белгі", "Аралық саны", "Ең аз n", "Бос аралық"],
              [[FEATURE_LABELS[name], len(curve["counts"]), min(curve["counts"]), sum(n == 0 for n in curve["counts"])] for name, curve in data["dale"]["features"].items()], [6, 3.5, 3.5, 3.5])
    elif marker == "{{COVERAGE_SEGMENTS}}":
        cuts = data["error_analysis"]["train_price_cuts_kzt"]
        ranges = [f'y < {million(cuts[0], 1)}',
                  f'{million(cuts[0], 1)} ≤ y < {million(cuts[1], 1)}',
                  f'{million(cuts[1], 1)} ≤ y < {million(cuts[2], 1)}',
                  f'y ≥ {million(cuts[2], 1)}']
        table(doc, "Кесте 3.8 Оқыту бағасының квартильдерімен бөлінген тест нәтижелері",
              ["Ұсыныс бағасы млн ₸", "n", "MAE млн ₸", "Қамту %"],
              [[ranges[int(row["group"])], row["n"], million(row["mae_kzt"]), fmt(100*row["coverage"], 2)]
               for row in data["error_analysis"]["groups"]["train_price_quartile"]], [6, 2, 4.5, 4])
    else:
        raise ValueError(f"Unknown marker {marker}")


def appendices(doc, data):
    r = data["result"]
    p = doc.add_heading("ҚОСЫМША А ІСКЕ ҚОСУЛАРДЫҢ НӘТИЖЕЛЕРІ", 1); p.paragraph_format.page_break_before = True
    base.para(doc, "Әр жол бір толық оқытуға сәйкес келеді. Ең жақсы эпоха валидациялық шығынмен таңдалған. Кестедегі тест метрикалары модельді таңдау аяқталғаннан кейін есептелген; негізгі модель тестке қарап ауыстырылған жоқ.")
    table(doc, "Кесте А.1 Негізгі отыз іске қосудың көрсеткіштері", ["Модель", "Ген. мәні", "Таңд. / барлық эпоха", "MAE млн ₸", "RMSE млн ₸", "R²"],
          [[LABELS[row["family"]], row["seed"], f'{row["best_epoch"]} / {row["epochs_executed"]}', million(row["test_metrics"]["mae_kzt"]),
            million(row["test_metrics"]["rmse_kzt"]), fmt(row["test_metrics"]["r2"], 4)] for row in data["runs"]], [4.7, 1.5, 2.8, 2.5, 2.5, 2.5])
    p = doc.add_heading("ҚОСЫМША Ә ҚАЙТА ОРЫНДАУ ЖӘНЕ ЖҮЙЕНІ ПАЙДАЛАНУ", 1); p.paragraph_format.page_break_before = True
    texts = [
        'Windows жүйесінде дайын қолданбаны webapp бумасындағы start.cmd файлы іске қосады. Тәуелділіктері орнатылған компьютерде дайын модельмен есептеу үшін интернет қажет емес. Басқа компьютерде install.cmd орындалады; пакеттерді жүктеу кезеңіне интернет керек. Жергілікті мекенжай — http://127.0.0.1:8765.',
        '«Бағалау» бөлімінде сегіз сипаттама толтырылады. «Нысандар» каталогы мұрағаттық кірістерді формаға көшіреді. Нәтижені «Сақтау» арқылы тарихқа қосып, үшке дейін бағалауды салыстыруға болады. Сақталған есептің JSON экспорты мен баспа көрінісі бұрынғы нәтижені қолданады; оларды ашу модельді қайта есептемейді.',
        'Жаңа экспериментті бастапқы файлдарға тимей қайталау үшін webapp бумасынан төмендегі командалар орындалады. Plan командалары негізгі және қосымша зерттеудің хаттамаларын сақтайды; train оқытуды бастайды. Негізгі оқытуға --resume параметрі берілгенде ол соңғы сақталған эпохадан жалғасады. Жаңа нәтиже бумасында тестті қорытынды бағалау тек оқыту мен валидациялық таңдау аяқталған соң орындалады.',
        'python -X utf8 -m ml.deep_train plan --output artifacts_deep_rerun',
        'python -X utf8 -m ml.deep_cv --plan --cohort artifacts_deep_rerun',
        'python -X utf8 -m ml.deep_train train --output artifacts_deep_rerun --resume',
        'python -X utf8 -m ml.finalize_deep --output artifacts_deep_rerun',
        'python -X utf8 -m ml.deep_cv --train --cohort artifacts_deep_rerun',
        'Baspana_Deep_Learning.ipynb файлы жергілікті деректі, токендерді, назар амалының қолмен есептелуін және бір оқу қадамын көрсетеді. Толық оқыту ноутбук ішінде автоматты басталмайды. Ол аяқталған журналдар мен нәтижелерді оқиды; дайын checkpoint болғанда оның теңгелік туындысы тексеріледі.',
        f'Эксперимент ортасы: Python {r["runtime"]["python"]}, PyTorch {r["runtime"]["torch"]}, NumPy {r["runtime"]["numpy"]}, scikit-learn {r["runtime"]["sklearn"]}. Қолданба моделінің идентификаторы — {r["model_id"]}.',
        'Тазаланған деректердің SHA-256 бақылау қосындысы:', r["data_sha256"],
        'Модельдің есептеу мазмұнына байланған бақылау қосындысы:', data["meta"]["inference_fingerprint"],
        'protocol.json эксперименттің алдын ала бекітілген шарттарын береді. runs бумасында әр іске қосудың салмақтары, тарихы және қорытындысы орналасады. evaluation бумасы тесттің жолдық болжамдарын, deploy бумасы нақты қолданба моделін сақтайды. cross_validation бөлек тұрақтылық зерттеуіне арналған. Осы файлдардағы жаңа нәтижелер бұрынғы MLP бағалауларын үстінен өзгертпейді.',
    ]
    for text in texts:
        small = text.startswith("python ") or re.fullmatch(r"[0-9a-f]{64}", text)
        p = base.para(doc, text, size=10 if small else None)
        if small:
            p.paragraph_format.first_line_indent = Cm(0)
            p.paragraph_format.line_spacing = 1
        if text.endswith("қосындысы:"):
            p.paragraph_format.keep_with_next = True


def defense_document(data):
    r = data["result"]; m = r["metrics"]["ft_transformer"]
    top_quartile = next(row for row in data["error_analysis"]["groups"]["train_price_quartile"] if row["group"] == "3")
    d = setup(); d.sections[0].different_first_page_header_footer = False
    d.add_heading("Baspana терең оқыту зерттеуін қорғау", 0)
    base.para(d, "Болат Тәңірберді Байжанұлы · ЖИТ-31")
    d.add_heading("Баяндама және көрсету реті", 1)
    for part in data["defense"]["talk_plan"]:
        d.add_heading(f'{part["minutes"]} {part["title"]}', 2)
        base.para(d, part["say"])
        p = base.para(d, "Көрсету: " + part["show"], size=12)
        p.paragraph_format.line_spacing = 1.15
    d.add_heading("Өлшенген нәтижелерді айту", 1)
    actual = [
        f'Негізгі тәжірибеде 30 оқыту орындалды. Валидация бойынша үш блокты CLS моделінің {r["seed"]} генератор мәні таңдалды. '
        f'Желі {r["training"]["epochs_executed"]} эпоха оқытылып, {r["training"]["best_epoch"]}-эпохадағы салмақтар алынды. '
        f'Параметр саны {fmt(r["training"]["parameter_count"])}.',
        f'Осы модельдің тесттегі MAE мәні {million(m["mae_kzt"])} миллион теңге, RMSE мәні {million(m["rmse_kzt"])} миллион теңге, '
        f'R² мәні {fmt(m["r2"], 4)}. MAE мен RMSE бағаның абсолюттік айырмасын өлшейді; R² пайыздық дәлдік деп айтылмайды.',
        f'Бөлек 359 бақылаумен калибрленген аралықтың радиусы {million(r["interval"]["radius_kzt"])} миллион теңге. '
        f'Номинал қамтуы 80 пайыз, ал осы тестте өлшенген қамтуы {fmt(100*r["interval"]["test_coverage"], 2)} пайыз болды.',
        'Жалпы қамту бағалық сегменттердің сапасын бірдей сипаттамайды. Оқыту бағасының жоғарғы квартиль шегіне жататын '
        f'тест ұсыныстарында {top_quartile["n"]} бақылаудың {round(top_quartile["n"]*top_quartile["coverage"])}-і ғана аралыққа кірді, '
        f'яғни {fmt(100*top_quartile["coverage"], 2)} пайыз. '
        'Бұл модельді бекіткеннен кейінгі сипаттамалық талдау; қымбат пәтерлер үшін тұрақты абсолют радиустың шектеуін көрсетеді.',
        ('Бес бастапқы күй бір дерек бөлінуіндегі оқыту тұрақтылығын көрсетеді. Қосымша топтық кросс-валидацияда үш сыртқы бөлік қолданылды. '
        'Ол 2 678 оқыту және валидация жолына ғана сүйенеді. Калибрлеу мен негізгі тест оған кірмейді; қолданбаға енгізілген модельдің таңдауы өзгермейді.' if data["cv"] else
         'Бес бастапқы күй бір дерек бөлінуіндегі оқыту тұрақтылығын көрсетеді. Қосымша топтық кросс-валидацияның аяқталған нәтижелері бұл нұсқаға енгізілмеген.'),
        'Градиент дайын модельде бастапқы өлшемдермен есептелді. Ақырлы айырма арқылы тексеру автоматты дифференциалдаудың іске асырылуын растайды. '
        'DALE қисығы бағаның себептік өзгерісін немесе жеке пәтердің дәл үлестерін бермейді.',
    ]
    for text in actual:
        base.para(d, text)
    insert(d, "{{METRICS_TABLE}}", data)
    insert(d, "{{ABLATION_TABLE}}", data)
    if data["cv"]:
        insert(d, "{{CV_TABLE}}", data)
    for p in d.paragraphs:
        for old_number, new_number in (("Кесте 3.3", "Кесте 1"), ("Кесте 3.5", "Кесте 2"), ("Кесте 3.6", "Кесте 3")):
            if p.text.startswith(old_number):
                p.runs[0].text = p.runs[0].text.replace(old_number, new_number, 1)
    d.add_heading("Сұрақтар мен жауаптар", 1)
    for item in data["defense"]["questions"]:
        p = base.para(d, item["question"])
        p.runs[0].bold = True; p.paragraph_format.keep_with_next = True
        base.para(d, item["answer"])
    extra = [
        ("Топтық кросс-валидация бес бастапқы күйден несімен ерекшеленеді?",
         "Бес бастапқы күйде деректердің бөлінуі өзгермейді. Үш сыртқы бөлікте тексеруге қалатын топтар өзгереді. Ішкі валидация әр бөліктегі оқытуды ерте тоқтатуға арналған. Нәтижелер алдымен бір сыртқы бөліктің ішінде үш бастапқы күй бойынша, кейін үш бөлік бойынша жинақталады."),
        ("Неліктен кросс-валидация нәтижесімен қолданба моделі ауыстырылмады?",
         "Негізгі модельдің отбасы мен оны таңдау ережесі алдын ала бекітілген. Қосымша зерттеу бөлінуге сезімталдықты тексереді; сол қорытындыны көргеннен кейін бастапқы таңдауды өзгерту тәжірибенің мақсатын өзгертер еді."),
    ]
    for question, answer in extra:
        p = base.para(d, question); p.runs[0].bold = True; p.paragraph_format.keep_with_next = True
        base.para(d, answer)
    return d


def build(require_cv=False):
    data = load_inputs(require_cv)
    content = compose(data)
    sources, order = source_records(content)
    transform = citation_rewriter(order)
    doc = setup()
    base.title(doc)
    for p in doc.paragraphs:
        if p.text.startswith("Пәні"):
            p.text = "Пәні  Терең оқыту"
            for run in p.runs:
                base.font(run)
    doc.add_heading("АҢДАТПА", 1)
    r = data["result"]; m = r["metrics"]["ft_transformer"]
    abstract = [
        'Курстық жұмыста Астана пәтерлерінің мұрағаттық ұсыныс бағасын болжайтын Baspana жүйесі және терең кестелік модельдердің тәжірибелік салыстыруы берілген. '
        'Тазаланған 3 574 хабарландыру бес сандық және үш санаттық белгімен сипатталады. Негізгі желі әр белгіні үйретілетін токенге айналдырып, '
        'төрт назар басы бар үш блок арқылы өңдейді. Қалдық MLP, бастапқы MLP, тереңдік пен назар абляциялары бес бастапқы күймен зерттелген.',
        f'Валидация бойынша таңдалған модельдің тест MAE мәні {million(m["mae_kzt"])} миллион теңге, '
        f'RMSE мәні {million(m["rmse_kzt"])} миллион теңге болды. '
        + ('Негізгі экспериментке қосымша үш сыртқы бөлікті топтық кросс-валидация орындалған. ' if data["cv"] else '') +
        'DALE дайын желінің бастапқы теңгедегі туындыларынан есептеледі. Калибрлеу, токендер мен градиенттерді сандық тексеру, '
        'модельдің нұсқасын сақтау және жергілікті веб-интерфейсте пайдалану бір есептеу тізбегіне біріктірілген.',
    ]
    for text in abstract:
        base.para(doc, text)
    base.para(doc, "Түйін сөздер: терең оқыту, ұсыныс бағасы, белгі токені, өзіндік назар, қалдық MLP, DALE, калибрлеу, Baspana.")
    doc.add_page_break()
    p = doc.add_paragraph("МАЗМҰНЫ", "Title"); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p = doc.add_paragraph(); p.paragraph_format.first_line_indent = Cm(0)
    field = OxmlElement("w:fldSimple"); field.set(qn("w:instr"), 'TOC \\o "1-2" \\h \\z \\u'); p._p.append(field)
    doc.add_page_break()
    for item in content["sections"]:
        p = doc.add_heading(item["heading"], item["level"])
        if item["level"] == 1:
            p.paragraph_format.page_break_before = True
        pending = []
        for text in item["paragraphs"]:
            if text.startswith("{{"):
                body(doc, pending, transform); pending = []
                insert(doc, text, data)
            else:
                pending.append(text)
        body(doc, pending, transform)
    base.bibliography(doc, [{**sources[number], "id": i + 1} for i, number in enumerate(order)])
    for p in doc.paragraphs:
        if p.text == "ПАЙДАЛАНЫЛҒАН ӘДЕБИЕТТЕР":
            p.paragraph_format.page_break_before = True
    appendices(doc, data)
    if any("{{" in p.text for p in doc.paragraphs):
        raise ValueError("Unresolved marker")
    OUT.mkdir(exist_ok=True)
    report, defense = OUT / REPORT_NAME, OUT / DEFENSE_NAME
    doc.save(report)
    defense_doc = defense_document(data); defense_doc.save(defense)
    content.update(abstract=abstract, references_order=order, references=[sources[number] for number in order])
    content["body_words"] = sum(len(p.split()) for s in content["sections"] for p in s["paragraphs"] if not p.startswith("{{"))
    write(NEW / "manuscript_deep.json", content)
    result = {"status": "BUILT_AWAITING_RENDER_AND_ALL_PAGE_VISUAL_QA", "model_id": r["model_id"],
              "body_words": content["body_words"], "sections": len(content["sections"]), "references": len(order),
              "tables": len(doc.tables), "figures": len(doc.inline_shapes),
              "outputs": [{"path": str(path), "sha256_before_word_field_update": sha(path)} for path in (report, defense)]}
    write(NEW / "build_result.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", action="store_true", help="Build only after all training, finalization and UI assets are complete")
    parser.add_argument("--require-cv", action="store_true", help="Require completed cross-validation results for final release")
    args = parser.parse_args()
    if args.build:
        build(require_cv=args.require_cv)
    else:
        missing = [str(path.relative_to(ROOT)) for path in required_inputs(args.require_cv) if not path.is_file()]
        print(json.dumps({"action": "read_only_input_check", "missing": missing, "ready": not missing}, ensure_ascii=False, indent=2))
