"""Build the Kazakh coursework and defense notes from measured artifacts."""
from __future__ import annotations

import json
from pathlib import Path
import re

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parent
ART = ROOT / "prototype/artifacts"
OUTPUT = ROOT / "deliverables"
OUTPUT.mkdir(exist_ok=True)


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def font(run, size=None, bold=None):
    run.font.name = "Times New Roman"
    run._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), "Times New Roman")
    run.font.color.rgb = RGBColor(0, 0, 0)
    if size:
        run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold


def setup():
    doc = Document()
    for style in doc.styles:
        for border in style._element.xpath('.//w:pBdr'):
            border.getparent().remove(border)
        for rf in style._element.xpath('.//w:rFonts'):
            for key in list(rf.attrib):
                if 'theme' in key.lower():
                    del rf.attrib[key]
            for kind in ('ascii', 'hAnsi', 'eastAsia', 'cs'):
                rf.set(qn('w:' + kind), 'Times New Roman')
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21), Cm(29.7)
    sec.top_margin, sec.bottom_margin = Cm(2), Cm(2)
    sec.left_margin, sec.right_margin = Cm(3), Cm(1.5)
    sec.footer_distance = Cm(1)
    sec.different_first_page_header_footer = True
    normal = doc.styles["Normal"]
    normal.font.name, normal.font.size = "Times New Roman", Pt(14)
    normal.font.color.rgb = RGBColor(0, 0, 0)
    normal.paragraph_format.line_spacing = 1.5
    normal.paragraph_format.first_line_indent = Cm(1.25)
    normal.paragraph_format.space_after = Pt(0)
    normal.paragraph_format.widow_control = True
    for name, size in [("Title", 16), ("Heading 1", 14), ("Heading 2", 14), ("Heading 3", 14)]:
        style = doc.styles[name]
        style.font.name, style.font.size, style.font.bold = "Times New Roman", Pt(size), True
        style.font.color.rgb = RGBColor(0, 0, 0)
        style.paragraph_format.first_line_indent = Cm(0)
        style.paragraph_format.line_spacing = 1.2
        style.paragraph_format.space_before = Pt(18)
        style.paragraph_format.space_after = Pt(12)
        style.paragraph_format.keep_with_next = True
    for name in ("TOC 1", "TOC 2"):
        if name in doc.styles:
            doc.styles[name].font.name, doc.styles[name].font.size = "Times New Roman", Pt(12)
            doc.styles[name].paragraph_format.line_spacing = 1.15
    p = sec.footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Cm(0)
    field = OxmlElement("w:fldSimple")
    field.set(qn("w:instr"), "PAGE")
    p._p.append(field)
    doc.core_properties.title = "Терең оқыту және DALE негізінде жылжымайтын мүлік құнын болжау"
    doc.core_properties.author = "Болат Тәңірберді Байжанұлы"
    doc.core_properties.subject = "Машиналық оқыту және терең оқыту бойынша курстық жұмыс"
    return doc


def mr(text):
    run = OxmlElement('m:r')
    value = OxmlElement('m:t')
    value.text = text
    run.append(value)
    return run


def math_sub(text, index):
    node = OxmlElement('m:sSub')
    base = OxmlElement('m:e'); base.append(mr(text))
    sub = OxmlElement('m:sub'); sub.append(mr(index))
    node.extend([base, sub])
    return node


def math_fraction(top, bottom):
    node = OxmlElement('m:f')
    for tag, text in [('num', top), ('den', bottom)]:
        part = OxmlElement('m:' + tag); part.append(mr(text)); node.append(part)
    return node


def integral():
    node = OxmlElement('m:nary')
    props = OxmlElement('m:naryPr')
    char = OxmlElement('m:chr'); char.set(qn('m:val'), '∫'); props.append(char)
    loc = OxmlElement('m:limLoc'); loc.set(qn('m:val'), 'subSup'); props.append(loc)
    node.append(props)
    for tag, text in [('sub', 'xⱼ,min'), ('sup', 'z')]:
        part = OxmlElement('m:' + tag); part.append(mr(text)); node.append(part)
    body = OxmlElement('m:e')
    body.append(mr('E[')); body.append(math_fraction('∂f(X)', '∂xⱼ')); body.append(mr(' | Xⱼ = t] dt'))
    node.append(body)
    return node


MATH_PATTERNS = {
    'gⱼ(z) = ∫[xⱼ,min → z] E[∂f(X)/∂xⱼ | Xⱼ = t] dt − cⱼ': lambda: [math_sub('g', 'j'), mr('(z) = '), integral(), mr(' − '), math_sub('c', 'j')],
    'zⱼ = (xⱼ − μⱼ) / sⱼ': lambda: [math_sub('z', 'j'), mr(' = '), math_fraction('xⱼ − μⱼ', 'sⱼ')],
    '∂fUSD/∂xⱼ = sᵧ · (∂fстандарт/∂zⱼ) / sⱼ': lambda: [math_fraction('∂fUSD', '∂xⱼ'), mr(' = '), math_fraction('sᵧ', 'sⱼ'), mr(' · '), math_fraction('∂fстандарт', '∂zⱼ')],
    'MSE = (1/n)Σ(yᵢ − ŷᵢ)²': lambda: [mr('MSE = '), math_fraction('1', 'n'), mr(' ∑ᵢ (yᵢ − ŷᵢ)²')],
    'MAE = (1/n)Σ|yᵢ − ŷᵢ|': lambda: [mr('MAE = '), math_fraction('1', 'n'), mr(' ∑ᵢ |yᵢ − ŷᵢ|')],
    'RMSE = √[(1/n)Σ(yᵢ − ŷᵢ)²]': lambda: [mr('RMSE = √['), math_fraction('1', 'n'), mr(' ∑ᵢ (yᵢ − ŷᵢ)²]')],
    'R² = 1 − Σ(yᵢ − ŷᵢ)² / Σ(yᵢ − ȳтест)²': lambda: [mr('R² = 1 − '), math_fraction('∑ᵢ (yᵢ − ŷᵢ)²', '∑ᵢ (yᵢ − ȳтест)²')],
}


def para(doc, text, align=None, size=None):
    p = doc.add_paragraph()
    if align is not None:
        p.alignment = align
        p.paragraph_format.first_line_indent = Cm(0)
    else:
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    remaining = re.sub(r'(?<=\d) (?=\d{3}(?:\D|$))', '\u00a0', str(text))
    while remaining:
        matches = [(remaining.find(key), key) for key in MATH_PATTERNS if key in remaining]
        if not matches:
            font(p.add_run(remaining), size=size)
            break
        pos, key = min(matches)
        font(p.add_run(remaining[:pos]), size=size)
        math = OxmlElement('m:oMath')
        math.extend(MATH_PATTERNS[key]())
        p._p.append(math)
        remaining = remaining[pos + len(key):]
    return p


def table(doc, headers, rows, widths):
    t = doc.add_table(rows=1, cols=len(headers))
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    for column, width in zip(t.columns, widths):
        column.width = Cm(width)
    tbl_pr = t._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for tag in ("top", "left", "bottom", "right", "insideH", "insideV"):
        edge = OxmlElement("w:" + tag)
        for key, value in {"val": "single", "sz": "4", "color": "D9D9D9"}.items():
            edge.set(qn("w:" + key), value)
        borders.append(edge)
    tbl_pr.append(borders)
    for i, data in enumerate([headers, *rows]):
        row = t.rows[0] if i == 0 else t.add_row()
        if i == 0:
            repeat = OxmlElement("w:tblHeader")
            row._tr.get_or_add_trPr().append(repeat)
        no_split = OxmlElement("w:cantSplit")
        row._tr.get_or_add_trPr().append(no_split)
        for j, (cell, value, width) in enumerate(zip(row.cells, data, widths)):
            cell.width = Cm(width)
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            pr = cell._tc.get_or_add_tcPr()
            margins = OxmlElement("w:tcMar")
            for edge in ("top", "left", "bottom", "right"):
                item = OxmlElement("w:" + edge)
                item.set(qn("w:w"), "85")
                item.set(qn("w:type"), "dxa")
                margins.append(item)
            pr.append(margins)
            if i == 0:
                shading = OxmlElement("w:shd")
                shading.set(qn("w:fill"), "E7EDF3")
                pr.append(shading)
            p = cell.paragraphs[0]
            p.paragraph_format.first_line_indent = Cm(0)
            p.paragraph_format.line_spacing = 1.0
            p.paragraph_format.space_after = Pt(3)
            p.paragraph_format.space_before = Pt(3)
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER
            font(p.add_run(str(value)), size=11, bold=i == 0)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return t


def figure(doc, filename, caption, width=16):
    p = doc.add_paragraph()
    p.paragraph_format.first_line_indent = Cm(0)
    p.paragraph_format.keep_with_next = True
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run().add_picture(str(ART / filename), width=Cm(width))
    p = para(doc, caption, WD_ALIGN_PARAGRAPH.CENTER, size=12)
    p.paragraph_format.line_spacing = 1.0
    p.paragraph_format.space_after = Pt(12)


def caption(doc, text):
    p = para(doc, text, size=12)
    p.paragraph_format.first_line_indent = Cm(0)
    p.paragraph_format.keep_with_next = True
    p.paragraph_format.space_before = Pt(8)
    p.paragraph_format.space_after = Pt(6)


def title(doc, short=False):
    para(doc, "Білім беру ұйымы ____________________________________", WD_ALIGN_PARAGRAPH.CENTER)
    para(doc, "Кафедра _____________________________________________", WD_ALIGN_PARAGRAPH.CENTER)
    for _ in range(2):
        doc.add_paragraph()
    p = doc.add_paragraph("ҚОРҒАУҒА ДАЙЫНДЫҚ" if short else "КУРСТЫҚ ЖҰМЫС", "Title")
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    para(doc, "Пәні  Машиналық оқыту және терең оқыту", WD_ALIGN_PARAGRAPH.CENTER)
    para(doc, "Терең оқыту және DALE алгоритмі негізінде жылжымайтын мүлік бағасын болжау жүйесін әзірлеу", WD_ALIGN_PARAGRAPH.CENTER)
    for _ in range(2):
        doc.add_paragraph()
    para(doc, "Орындаған  Болат Тәңірберді Байжанұлы", WD_ALIGN_PARAGRAPH.RIGHT)
    para(doc, "Тобы  ЖИТ-31", WD_ALIGN_PARAGRAPH.RIGHT)
    para(doc, "Тексерген  ____________________________", WD_ALIGN_PARAGRAPH.RIGHT)
    doc.add_paragraph()
    para(doc, "2026", WD_ALIGN_PARAGRAPH.CENTER)
    doc.add_page_break()


def results_discussion(r):
    m = r["metrics"]
    improvement = (1 - m["mlp"]["rmse_usd"] / m["mean"]["rmse_usd"]) * 100
    best = min(m, key=lambda key: m[key]["rmse_usd"])
    return [
        f'Нейрондық желінің тест жиынындағы MAE мәні {m["mlp"]["mae_usd"]:,.2f} USD, RMSE мәні {m["mlp"]["rmse_usd"]:,.2f} USD, ал R² мәні {m["mlp"]["r2"]:.4f} болды. Орташа мәнді тұрақты болжайтын модельмен салыстырғанда RMSE {improvement:.2f}% төмендеді. Бұл салыстырмалы қате азаюын жеке нысан бағасын анықтаудың пайыздық дәлдігімен теңестіруге болмайды.',
        f'Осы бекітілген тестте ең төмен RMSE көрсеткіші {best.upper()} моделінде тіркелді: {m[best]["rmse_usd"]:,.2f} USD. HGB үшін RMSE {m["hgb"]["rmse_usd"]:,.2f} USD, Ridge үшін {m["ridge"]["rmse_usd"]:,.2f} USD. Бір конфигурация мен бір бөлуге сүйенетін нәтиже модельдер класының жалпы артықшылығын дәлелдемейді. Гиперпараметрлерді іздеуге тең бюджет бөлінген зерттеу жүргізілген жоқ.',
        f'Оқыту {r["training"]["epochs_executed"]} эпоха орындалды. Валидациялық қате бойынша {r["training"]["best_epoch"]}-эпохадағы салмақтар таңдалып, тестке дейін қалпына келтірілді. Параметр саны {r["training"]["parameter_count"]}. Өлшенген оқыту уақыты {r["training"]["elapsed_seconds"]:.2f} секунд болды; бұл бір жергілікті CPU ортасының нәтижесі және басқа компьютердегі жылдамдыққа кепіл емес.',
        f'Нысаналы мәннің жоғарғы шегінде {r["dataset"]["target_at_max_count"]} бақылау ({100*r["dataset"]["target_at_max_share"]:.2f}%) орналасқан. Жоғарғы шек {r["dataset"]["target_max_usd"]:,.0f} USD. Сондықтан қымбат аудандардағы нақты құнның барлық өзгерісі берілген нысанада сақталмайды; шашырау диаграммасындағы шеткі шоғырлануды модель қатесімен ғана түсіндіру дұрыс емес.',
    ]


def insert_marker(doc, marker, r):
    if marker == "{{RESULTS_TABLE}}":
        caption(doc, "Кесте 3.1 — Бірдей тест жиынындағы модельдерді салыстыру")
        table(doc, ["Модель", "MAE, USD", "RMSE, USD", "R²"], [[name.upper(), f'{m["mae_usd"]:,.2f}', f'{m["rmse_usd"]:,.2f}', f'{m["r2"]:.4f}'] for name, m in r["metrics"].items()], [4.5, 4, 4, 4])
        figure(doc, "model_comparison.png", "Сурет 3.1 — Ортақ тесттегі RMSE мәндерін салыстыру")
    elif marker == "{{TRAINING_FIGURE}}":
        figure(doc, "learning_curve.png", "Сурет 3.2 — Оқыту және валидация қателерінің өзгерісі")
    elif marker == "{{DALE_FIGURE}}":
        figure(doc, "dale_effects.png", "Сурет 3.4 — Нейрондық желінің оқыту жиыны бойынша центрленген DALE әсерлері")
        counts = load(ART / "dale.json")["features"]
        caption(doc, "Кесте 3.2 — DALE интервалдарының дерекпен қамтылуы")
        table(doc, ["Белгі", "Бос интервал", "Ең аз n", "Толық қисық"], [[name, sum(n == 0 for n in item["counts"]), min(item["counts"]), "Бар" if item["status"] == "ok" else "Жоқ"] for name, item in counts.items()], [4.5, 4, 4, 4])
    elif marker == "{{PREDICTIONS_FIGURE}}":
        figure(doc, "prediction_scatter.png", "Сурет 3.3 — Тест жиынындағы бақыланған және болжанған құн", width=14)
    elif marker == "{{RESULTS_DISCUSSION}}":
        for text in results_discussion(r):
            para(doc, text)
    else:
        raise ValueError(f"Unknown manuscript marker: {marker}")


def bibliography(doc, sources):
    doc.add_heading("ПАЙДАЛАНЫЛҒАН ӘДЕБИЕТТЕР", level=1)
    for source in sources:
        text = f'{source["id"]}. {source["authors"]} {source["title"]}. {source["venue"]}.'
        if source.get("year"):
            text += f' {source["year"]}.'
        if source.get("pages"):
            text += f' {source["pages"]}.'
        p = para(doc, text, size=12)
        p.paragraph_format.first_line_indent = Cm(0)
        p.paragraph_format.line_spacing = 1.15
        p.paragraph_format.keep_with_next = True
        p = para(doc, source["url"], size=11)
        p.paragraph_format.first_line_indent = Cm(0)
        p.paragraph_format.line_spacing = 1.0
        p.paragraph_format.space_after = Pt(10)


def build():
    manuscript = load(ROOT / "manuscript.json")
    r = load(ART / "results.json")
    sources = load(ROOT / "research_sources.json")["sources"]
    doc = setup()
    title(doc)
    doc.add_heading("АҢДАТПА", level=1)
    abstract = manuscript.get("abstract_kk", manuscript.get("abstract", ""))
    if isinstance(abstract, list):
        for text in abstract:
            para(doc, text)
    else:
        para(doc, abstract)
    keywords = manuscript.get("keywords", manuscript.get("keywords_kk", []))
    para(doc, "Түйін сөздер: " + (", ".join(keywords) if isinstance(keywords, list) else keywords))
    doc.add_page_break()
    p = doc.add_paragraph("МАЗМҰНЫ", "Title")
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p = doc.add_paragraph()
    p.paragraph_format.first_line_indent = Cm(0)
    field = OxmlElement("w:fldSimple")
    field.set(qn("w:instr"), 'TOC \\o "1-2" \\h \\z \\u')
    p._p.append(field)
    doc.add_page_break()
    used_markers = []
    for section in manuscript["sections"]:
        level = int(section.get("level", 1))
        heading = section["heading"]
        if level == 1:
            p = doc.add_heading(heading, level=level)
            p.paragraph_format.page_break_before = True
        else:
            doc.add_heading(heading, level=level)
        for text in section["paragraphs"]:
            if text.startswith("{{"):
                insert_marker(doc, text.strip(), r)
                used_markers.append(text.strip())
            else:
                para(doc, text)
    bibliography(doc, sources)
    doc.add_page_break()
    doc.add_heading("ҚОСЫМША А ЖҮЙЕНІ ІСКЕ ҚОСУ", level=1)
    instructions = [
        "Жоба файлдары prototype бумасында орналасқан. Python 3.13 және requirements.txt файлындағы тәуелділіктер қолданылады. Тәуелділіктер орнатылған соң Windows жүйесінде start.ps1 файлын іске қосуға немесе терминалда python app.py командасын орындауға болады. Әдепкі интерфейс тілі — қазақша; жоғарғы оң жақтағы kk/ru таңдауы тілді ауыстырады.",
        "Болжам қойындысында «Тест мысалын толтыру» батырмасын басып, сегіз белгіні тексеру керек. «Болжау» батырмасы сақталған нейрондық желіні қолданады. Көрсетілетін USD нәтижесі тарихи санақ ауданының медианалық құнына қатысты. «Нәтижені сақтау» JSON файлына кірістерді, болжамды және қолданылу шегін жазады.",
        "DALE қойындысында қажетті белгі таңдалады. Қисық оқыту жиыны бойынша есептелген жаһандық әсерді көрсетеді; төменгі гистограмма интервалдағы бақылау санын көрсетеді. Бос интервалдары бар белгі үшін толық қисық көрсетілмейді. Эксперимент қойындысы бірдей тесттегі төрт модельдің метрикаларын көрсетеді.",
        "Экспериментті қайта орындау: python train.py --output artifacts_rerun. Бөлек output бумасы бастапқы тексерілген нәтижені сақтайды. Алғашқы іске қосуда ашық деректерді жүктеу үшін интернет керек; сақталған модель арқылы болжам жасау интернетсіз орындалады. Python тексерулері: python -m unittest discover -s tests -v. Интерфейс тексеруі: python app.py --smoke.",
    ]
    for text in instructions:
        para(doc, text)
    if (ART / "app_screenshot.png").exists():
        figure(doc, "app_screenshot.png", "Сурет А.1 — Қазақша интерфейстегі тест мысалы")
    doc.add_heading("ҚОСЫМША Ә ҚАЙТАЛАНЫМДЫЛЫҚ ДЕРЕКТЕРІ", level=1)
    para(doc, f'Тұқым мәні: {r["seed"]}. Оқыту / валидация / тест көлемі: {r["split"]["train"]["n"]} / {r["split"]["validation"]["n"]} / {r["split"]["test"]["n"]}. Жүйе ортасы: Python {r["runtime"]["python"]}, NumPy {r["runtime"]["numpy"]}, scikit-learn {r["runtime"]["sklearn"]}, PyTorch {r["runtime"]["torch"]}.')
    para(doc, "Деректердің SHA-256 бақылау қосындысы", size=12)
    p = para(doc, r["dataset"]["sha256"], size=10)
    p.paragraph_format.first_line_indent = Cm(0)
    para(doc, "Толық параметрлер, бөлінген жол индекстері, хештер, оқыту тарихы және әрбір тест болжамы artifacts бумасында сақталған. results.json файлында нақты тәжірибе нәтижесі мен шектеулер, dale.json файлында интервалдар, туындылар және центрленген әсерлер берілген.")
    for p in doc.paragraphs:
        for run in p.runs:
            if "{{" in run.text or "}}" in run.text:
                raise ValueError("Unresolved marker")
    output = OUTPUT / "Курстық_жұмыс_Болат_Тәңірберді_DALE.docx"
    doc.save(output)
    build_defense(r)
    print(json.dumps({"output": str(output), "markers": used_markers, "paragraphs": len(doc.paragraphs)}, ensure_ascii=False))


def build_defense(r):
    content = load(ROOT / "defense_kk.json")
    doc = setup()
    doc.sections[0].different_first_page_header_footer = False
    doc.add_heading("Курстық жұмысты қорғауға дайындық", level=0)
    para(doc, "Болат Тәңірберді Байжанұлы · ЖИТ-31")
    doc.add_heading("Баяндама", level=1)
    speech = content.get("speech", content.get("speech_paragraphs", []))
    if isinstance(speech, str):
        speech = speech.split("\n\n")
    for item in speech:
        if isinstance(item, str):
            paragraphs = [item]
        else:
            if item.get("heading"):
                doc.add_heading(item["heading"], level=2)
            paragraphs = item.get("paragraphs", [item.get("text", item.get("paragraph", ""))])
        for text in paragraphs:
            if "{{RESULTS" in text:
                para(doc, results_discussion(r)[0])
            else:
                para(doc, text)
    doc.add_heading("Нақты эксперимент нәтижесі", level=1)
    for text in results_discussion(r)[:2]:
        para(doc, text)
    doc.add_heading("Қорғаудағы сұрақтар мен жауаптар", level=1)
    for item in content.get("questions", content.get("qa", [])):
        para(doc, item["question"]).runs[0].bold = True
        para(doc, item["answer"])
    doc.save(OUTPUT / "Қорғау_сөзі_және_сұрақтар_DALE.docx")


if __name__ == "__main__":
    build()
