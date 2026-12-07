"""Build the edited Kazakh report without overwriting prior coursework artifacts."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import shutil

import build_web_documents as previous
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

ROOT = Path(__file__).resolve().parent
REV = ROOT / "revision_20261124"
ART = ROOT / "webapp/artifacts"
OUTPUT = ROOT / "deliverables/Курстық_жұмыс_Baspana_өңделген_20261124.docx"
base = previous.base


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def merge_manuscript():
    content = read(ROOT / "manuscript_web.json")
    theory = read(REV / "part_theory.json")
    system = read(REV / "part_system_results.json")
    edited = theory["sections"] + system["sections"]
    indices = [section["index"] for section in edited]
    if sorted(indices) != list(range(len(content["sections"]))):
        raise ValueError(f"Missing or duplicate section indices: {indices}")
    content["abstract"] = theory["abstract"]
    content.pop("abstract_kk", None)
    content["sections"] = [{key: value for key, value in item.items() if key != "index"}
                           for item in sorted(edited, key=lambda item: item["index"])]
    corrections = read(REV / "reference_corrections.json")
    for entry in corrections:
        if entry["id"] not in content["references_order"]:
            content["references_order"].append(entry["id"])
            content["references_web"].append(entry)
    content["revision_date"] = "2026-11-24"
    content["word_count_body"] = sum(len(text.split()) for section in content["sections"]
                                      for text in section["paragraphs"] if not text.startswith("{{"))
    (REV / "manuscript_revised.json").write_text(json.dumps(content, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return content


def discussion(results):
    metrics = results["metrics"]
    fmt = previous.fmt
    return [
        f'537 тест хабарландыруында MLP үшін MAE {fmt(metrics["mlp"]["mae_kzt"], 2)} ₸, '
        f'RMSE {fmt(metrics["mlp"]["rmse_kzt"], 2)} ₸, ал R² {metrics["mlp"]["r2"]:.4f} болды. '
        'MAE бір хабарландыруға шаққандағы абсолют қателіктің орташа шамасын береді. '
        'Оны әр пәтер бағасының дәл осынша қателесетіні немесе R² мәнін пайыздық дәлдік деп түсіндіруге болмайды.',
        f'Кестедегі ең төмен MAE — HGB моделінде: {fmt(metrics["hgb"]["mae_kzt"], 2)} ₸. '
        f'Ең төмен RMSE — Ridge моделінде: {fmt(metrics["ridge"]["rmse_kzt"], 2)} ₸. '
        'Демек, осы деректе MLP екі қателік өлшемі бойынша да үздік нәтиже берген жоқ. '
        'Нейрондық желіні қолдану терең регрессияны іске асыруға және оның туындылары арқылы DALE қисықтарын есептеуге мүмкіндік берді.',
        f'80% номинал қамту үшін бөлек калибрлеу жиынынан алынған радиус '
        f'{fmt(results["interval"]["radius_kzt"], 2)} ₸ болды. Тесттегі 537 ұсыныс бағасының 462-сі '
        f'есептелген аралыққа кірді, яғни эмпирикалық қамту {100 * results["interval"]["test_coverage"]:.2f}%. '
        'Бұл көрсеткіш осы тест жиынына қатысты; жеке пәтердің бағасы аралыққа міндетті түрде түседі деген кепілдік бермейді.',
    ]


def body_paragraph(doc, text):
    # Display equations separately; parsing is independent of editorial wording.
    pattern = re.compile("(" + "|".join(re.escape(key) for key in sorted(base.MATH_PATTERNS, key=len, reverse=True)) + ")")
    parts = pattern.split(text)
    for index, item in enumerate(parts):
        item = item.strip()
        if not item or item in (".", ";", ":"):
            continue
        if item in base.MATH_PATTERNS:
            previous.equation(doc, item)
        else:
            item = item.lstrip(".; ")
            if item:
                p = base.para(doc, item)
                if index + 1 < len(parts) and parts[index + 1].strip() in base.MATH_PATTERNS:
                    p.paragraph_format.keep_with_next = True


def insert(doc, marker, results):
    if marker == "{{RESULTS_DISCUSSION}}":
        for text in discussion(results):
            base.para(doc, text)
    elif marker == "{{WEB_SCREENSHOT}}":
        picture = REV / "assets/estimate-result-kk-1280.png"
        if not picture.exists():
            picture.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / "webapp/.cache/browser-2026-11-22T19-00-28-393Z/estimate-result-kk-1280.png", picture)
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.first_line_indent = Cm(0)
        p.paragraph_format.keep_with_next = True
        # Native Word crop keeps the original screenshot; the form and result
        # remain readable at print size, with no invented UI content.
        shape = p.add_run().add_picture(str(picture), width=Cm(14.5), height=Cm(14.147))
        crop = OxmlElement("a:srcRect")
        for key, value in {"l": "20000", "t": "15500", "r": "2600", "b": "33500"}.items():
            crop.set(key, value)
        shape._inline.xpath(".//pic:blipFill")[0].insert(1, crop)
        p = base.para(doc, "Сурет 2.1 Бағалау формасы мен есептеу нәтижесі", WD_ALIGN_PARAGRAPH.CENTER, size=12)
        p.paragraph_format.line_spacing = 1
        p.paragraph_format.space_after = Pt(12)
    elif marker == "{{COMPARISON_SCREENSHOT}}":
        base.figure(doc, "web_comparison_20261122.jpg", "Сурет 2.2 Сақталған екі оқу мысалын салыстыру")
    elif marker == "{{SPLIT_TABLE}}":
        base.caption(doc, "Кесте 2.3 Деректердің төрт бөлікке бөлінуі")
        base.table(doc, ["Бөлік", "Жол", "Топ", "Мақсаты"],
                   [[label, results["split"][key]["n"], results["split"][key]["groups"], purpose]
                    for key, label, purpose in [("train", "Оқыту", "Салмақтар мен түрлендіру"),
                                                ("validation", "Валидация", "Эпоханы таңдау"),
                                                ("calibration", "Калибрлеу", "Болжам аралығы"),
                                                ("test", "Тест", "Соңғы сапа")]], [4, 2, 2, 8.5])
    else:
        previous.insert(doc, marker, results)


def appendices(doc, results):
    p = doc.add_heading("ҚОСЫМША А ЖҮЙЕНІ ПАЙДАЛАНУ", 1)
    p.paragraph_format.page_break_before = True
    for text in [
        "Бағдарлама webapp бумасында орналасқан. Windows жүйесінде start.cmd файлын ашқанда жергілікті сервер іске қосылып, браузерде http://127.0.0.1:8765 мекенжайы ашылады. Басқа компьютерде алдымен Python 3.13 орнатып, install.cmd файлын орындау қажет. Пакеттерді орнатуға интернет керек; дайын модельмен баға есептеу үшін интернет қажет емес.",
        "«Бағалау» бөлімінде пәтердің сегіз сипаттамасы толтырылады. Есептелген нәтижені тарихта қалдыру үшін оған атау беріп, «Сақтау» батырмасын басу керек. «Нысандар» бөліміндегі хабарландыру сипаттамаларын формаға көшіруге болады. Форманы өзгерту бұрын сақталған бағалауды өзгертпейді.",
        "«Тарих» бөлімінде бағалаулар атауы бойынша ізделеді, сақталған уақыты немесе бағасы бойынша сұрыпталады. Бір бетте 20 жазба көрсетіледі. Үшке дейін бағалауды «Салыстыру» бөліміне қосуға болады. Салыстыру тізімінен алып тастау тарихтағы жазбаны жоймайды.",
        "Сақталған бағалаудың «Есеп» сілтемесі басып шығаруға арналған бетті ашады. Оны Ctrl+P арқылы қағазға шығаруға немесе браузерде PDF ретінде сақтауға болады. JSON файлы есептің машина оқитын нұсқасын береді. Екі нұсқа да сақталған нәтижеге сүйенеді; оларды ашу жаңа болжам жасамайды.",
        "«Зерттеу» бөлімінде модельдер метрикалары, деректердің бөлінісі және DALE графиктері берілген. ҚАЗ және РУС батырмалары интерфейс тілін ауыстырады. Қолданба бір компьютерде жұмыс істеуге арналған; тарих .cache/baspana.sqlite файлында сақталады. Дерекқордың көшірмесі сервер тоқтатылған кезде жасалады.",
    ]:
        base.para(doc, text)
    p = doc.add_heading("ҚОСЫМША Ә ТӘЖІРИБЕНІ ҚАЙТА ОРЫНДАУ", 1)
    p.paragraph_format.page_break_before = True
    base.para(doc, f'Сақталған модельдің идентификаторы: {results["model_id"]}. Кездейсоқ сандар генераторының seed мәні — {results["seed"]}. Оқытуға 2143, валидацияға 535, калибрлеуге 359 және тестке 537 жол бөлінген. Эксперимент ортасы: Python {results["runtime"]["python"]}, PyTorch {results["runtime"]["torch"]}, NumPy {results["runtime"]["numpy"]}, scikit-learn {results["runtime"]["sklearn"]}.')
    base.para(doc, "Тазаланған CSV файлының SHA-256 бақылау қосындысы:")
    p = base.para(doc, results["data_sha256"], size=10)
    p.paragraph_format.first_line_indent = Cm(0)
    base.para(doc, "Оқытуды webapp бумасынан төмендегі командамен қайталауға болады. Жаңа нәтиже бөлек бумаға жазылады, сондықтан курстық жұмыста пайдаланылған өлшемдер сақталады.")
    p = base.para(doc, "python -X utf8 -m ml.train --output artifacts_rerun", size=11)
    p.paragraph_format.first_line_indent = Cm(0)
    base.para(doc, "results.json файлында модель параметрлері, қателік өлшемдері, дерек пен код хештері және орындалу ортасы сақталған. split_indices.json төрт бөліктің индекстері мен топтарын береді. predictions.csv файлында тесттегі ұсыныс бағалары мен төрт модельдің болжамдары жазылған. dale.json аралық шекараларын, бақылау санын, орташа туындыларды және центрленген әсерді сақтайды. Қайта орындалған тәжірибенің бастапқы нәтижемен салыстыруы reproducibility_check.json файлында берілген.")
    base.para(doc, "Бағдарлама тексерулерінің соңғы хаттамасы — verification_web_20261122.json. Онда 19 API, 18 модель және 17 браузер тексеруінің өткен нәтижесі тіркелген. Модельді сандық тексеру мен бағдарламаның жұмысын тексеру хаттамалары бөлек сақталады: интерфейстің дұрыс жұмыс істеуі болжам қатесінің аз екенін өздігінен дәлелдемейді.")


def build():
    content = merge_manuscript()
    results = read(ART / "results.json")
    sources = {entry["id"]: entry for entry in read(ROOT / "research_sources.json")["sources"]}
    sources.update({entry["id"]: entry for entry in content["references_web"]})
    overrides = REV / "reference_corrections.json"
    if overrides.exists():
        for correction in read(overrides):
            sources.setdefault(correction["id"], {}).update(correction)
    order = content["references_order"]
    renumber = {source_id: index + 1 for index, source_id in enumerate(order)}

    def citations(text):
        def replace(match):
            ids = [int(value.strip()) for value in match.group(1).split(";")]
            if any(value not in renumber for value in ids):
                raise ValueError(f"Unknown reference in {match.group(0)}")
            return "[" + "; ".join(str(renumber[value]) for value in ids) + "]"
        return re.sub(r"\[(\d+(?:\s*;\s*\d+)*)\]", replace, text)

    doc = base.setup()
    for name in ("TOC 1", "TOC 2"):
        style = doc.styles[name] if name in doc.styles else doc.styles.add_style(name, WD_STYLE_TYPE.PARAGRAPH, builtin=True)
        style.font.name, style.font.size = "Times New Roman", Pt(12)
        style.paragraph_format.line_spacing = 1.1
        style.paragraph_format.space_before = Pt(0)
        style.paragraph_format.space_after = Pt(5)
        style.paragraph_format.first_line_indent = Cm(0)
    lang = OxmlElement("w:lang")
    lang.set(qn("w:val"), "kk-KZ")
    doc.styles["Normal"]._element.get_or_add_rPr().append(lang)
    doc.core_properties.title = "Baspana: Астана пәтерлерінің ұсыныс бағасын болжау"
    base.title(doc)
    for p in doc.paragraphs:
        if p.text.startswith("Пәні"):
            p.text = "Пәні  Терең оқыту"
            for run in p.runs:
                base.font(run)
    doc.add_heading("АҢДАТПА", 1)
    abstract = content["abstract"]
    for text in abstract if isinstance(abstract, list) else [abstract]:
        base.para(doc, citations(text))
    base.para(doc, "Түйін сөздер: " + ", ".join(content["keywords"]))
    doc.add_page_break()
    p = doc.add_paragraph("МАЗМҰНЫ", "Title")
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p = doc.add_paragraph()
    p.paragraph_format.first_line_indent = Cm(0)
    field = OxmlElement("w:fldSimple")
    field.set(qn("w:instr"), 'TOC \\o "1-2" \\h \\z \\u')
    p._p.append(field)
    doc.add_page_break()
    for section in content["sections"]:
        level = section["level"]
        p = doc.add_heading(section["heading"], level)
        if level == 1:
            p.paragraph_format.page_break_before = True
        for text in section["paragraphs"]:
            if text.startswith("{{"):
                insert(doc, text.strip(), results)
            else:
                body_paragraph(doc, citations(text))
    base.bibliography(doc, [{**sources[key], "id": renumber[key]} for key in order])
    for p in doc.paragraphs:
        if p.text == "ПАЙДАЛАНЫЛҒАН ӘДЕБИЕТТЕР":
            p.paragraph_format.page_break_before = True
    appendices(doc, results)
    for p in doc.paragraphs:
        if "{{" in p.text:
            raise ValueError("Unresolved manuscript marker")
    doc.save(OUTPUT)
    report = {"output": str(OUTPUT), "body_words": content["word_count_body"],
              "sections": len(content["sections"]), "references": len(order),
              "tables": len(doc.tables), "figures": len(doc.inline_shapes),
              "sha256_before_word_field_update": hashlib.sha256(OUTPUT.read_bytes()).hexdigest()}
    (REV / "build_result.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    build()
