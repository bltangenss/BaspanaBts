"""Build the revised Astana web coursework, preserving the California edition."""
from pathlib import Path
import json
import re

import build_documents as base
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.style import WD_STYLE_TYPE
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

ROOT = Path(__file__).resolve().parent
ART = ROOT / "webapp/artifacts"
OUT = ROOT / "deliverables"
base.ART = ART
load = base.load
para = base.para
table = base.table
figure = base.figure
base.MATH_PATTERNS.update({
    'q = (log(1 + y) − μlog) / slog': lambda: [base.mr('q = '), base.math_fraction('log(1 + y) − μlog', 'slog')],
    '∂ŷ/∂xⱼ = (ŷ + 1)·slog·(∂a/∂zⱼ)/sⱼ': lambda: [base.math_fraction('∂ŷ','∂xⱼ'),base.mr(' = (ŷ + 1) · '),base.math_fraction('slog','sⱼ'),base.mr(' · '),base.math_fraction('∂a','∂zⱼ')],
    'd̄ⱼₖ = (1/nₖ)Σ∂f(xᵢ)/∂xⱼ': lambda: [base.mr('d̄ⱼₖ = '),base.math_fraction('1','nₖ'),base.mr(' ∑ᵢ '),base.math_fraction('∂f(xᵢ)','∂xⱼ')],
    'cⱼ = (1/ntrain)ΣAⱼ(xᵢⱼ)': lambda: [base.mr('cⱼ = '),base.math_fraction('1','ntrain'),base.mr(' ∑ᵢ Aⱼ(xᵢⱼ)')],
    'Δgⱼₖ = (bₖ − bₖ₋₁)·d̄ⱼₖ': lambda: [base.mr('Δgⱼₖ = (bₖ − bₖ₋₁) · d̄ⱼₖ')],
})


def equation(doc, text):
    p = para(doc,text,WD_ALIGN_PARAGRAPH.CENTER)
    p.paragraph_format.line_spacing = 1.15
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(8)
    p.paragraph_format.keep_with_next = True


def body_paragraph(doc,text):
    if text.startswith("Практикалық есептеуде k аралығындағы"):
        para(doc,"Практикалық есептеуде k аралығындағы орташа градиент төмендегі өрнекпен анықталады. Қосынды сол аралықтағы оқыту бақылауларымен есептеледі.")
        equation(doc,'d̄ⱼₖ = (1/nₖ)Σ∂f(xᵢ)/∂xⱼ')
        p=para(doc,"Шекарадағы жинақталған өзгеріс:");p.paragraph_format.keep_with_next=True
        equation(doc,'Δgⱼₖ = (bₖ − bₖ₋₁)·d̄ⱼₖ')
        para(doc,text[text.index("Аралықтар ені"):])
    elif text.startswith("Градиент бастапқы белгі мен теңге"):
        p=para(doc,"Градиент бастапқы белгі мен теңге масштабында есептелуі тиіс. Логарифмдік нысанадан кері түрлендіру тізбекті дифференциалдау ережесін қажет етеді:")
        p.paragraph_format.keep_with_next=True
        equation(doc,'∂ŷ/∂xⱼ = (ŷ + 1)·slog·(∂a/∂zⱼ)/sⱼ')
        para(doc,text[text.index("Мұндағы"):])
    else:
        para(doc,text)


def fmt(value, decimals=0):
    return f"{value:,.{decimals}f}".replace(",", "\u00a0")


def discussion(r):
    m = r["metrics"]
    return [
        f'MLP моделінің MAE мәні {fmt(m["mlp"]["mae_kzt"], 2)} ₸, RMSE мәні {fmt(m["mlp"]["rmse_kzt"], 2)} ₸, R² мәні {m["mlp"]["r2"]:.4f}. Бұл көрсеткіштер 537 тест хабарландыруында есептелді. R² көрсеткішін пайыздық дәлдікпен теңестіруге болмайды.',
        f'Ең аз RMSE Ridge моделінде тіркелді: {fmt(m["ridge"]["rmse_kzt"], 2)} ₸. Ең аз MAE HGB моделінде: {fmt(m["hgb"]["mae_kzt"], 2)} ₸. Сондықтан осы тәжірибеде нейрондық желі барлық базалық модельден жақсы нәтиже берді деген қорытынды жасалмайды. Желі терең оқыту мен градиенттік DALE әдісін іске асыру және зерттеу үшін қолданылды.',
        f'Номинал 80% аралық үшін калибровка радиусы {fmt(r["interval"]["radius_kzt"], 2)} ₸ болды. Тесттегі эмпирикалық қамту {100*r["interval"]["test_coverage"]:.2f}%. Бұл бір пәтер бағасына кепілдік емес; калибровканың формалды түсіндірмесі бақылаулардың алмасымдылығы шартына тәуелді.',
    ]


def insert(doc, marker, r):
    if marker == "{{RESULTS_TABLE}}":
        base.caption(doc, "Кесте 3.1 Бір тест жиынындағы модельдер сапасы")
        table(doc, ["Модель", "MAE, ₸", "RMSE, ₸", "R²"],
              [[k.upper(), fmt(v["mae_kzt"]), fmt(v["rmse_kzt"]), f'{v["r2"]:.4f}'] for k,v in r["metrics"].items()], [3.5,4.5,4.5,4])
        figure(doc, "model_comparison.png", "Сурет 3.2 Модельдердің тест қателерін салыстыру")
    elif marker == "{{TRAINING_FIGURE}}":
        figure(doc, "learning_curve.png", "Сурет 3.1 Оқыту мен валидациядағы логарифмдік мақсат қатесі")
    elif marker == "{{PREDICTIONS_FIGURE}}":
        figure(doc, "prediction_scatter.png", "Сурет 3.3 Тест хабарландырулары мен MLP болжамдары", width=14)
    elif marker == "{{DALE_FIGURE}}":
        figure(doc, "dale_area_m2.png", "Сурет 3.4 Жалпы аудан бойынша центрленген DALE әсері")
        figure(doc, "dale_year_of_construction.png", "Сурет 3.5 Салынған жыл бойынша центрленген DALE әсері")
        base.caption(doc, "Кесте 3.2 DALE интервалдарының қамтылуы")
        d = load(ART / "dale.json")["features"]
        labels = {"area_m2":"Жалпы аудан", "rooms":"Бөлме саны", "current_floor":"Қабат", "total_floors":"Үй қабаттары", "year_of_construction":"Салынған жыл"}
        table(doc, ["Белгі", "Аралық саны", "Ең аз n", "Бос аралық"], [[labels[k], len(v["counts"]), min(v["counts"]), sum(n==0 for n in v["counts"])] for k,v in d.items()], [5.5,3.5,3.5,4])
    elif marker == "{{RESULTS_DISCUSSION}}":
        for text in discussion(r): para(doc, text)
    elif marker == "{{SPLIT_TABLE}}":
        base.caption(doc, "Кесте 2.3 Деректердің тәуелсіз бөліктері")
        table(doc, ["Бөлік", "Жол", "Топ", "Мақсаты"], [[label,r["split"][key]["n"],r["split"][key]["groups"],purpose] for key,label,purpose in [("train","Оқыту","Салмақтар мен түрлендіру"),("validation","Валидация","Эпоханы таңдау"),("calibration","Калибровка","Баға аралығы"),("test","Тест","Соңғы сапа")]], [4.5,2.5,2.5,7])
    elif marker == "{{FEATURES_TABLE}}":
        base.caption(doc, "Кесте 2.1 Модельге берілетін сипаттамалар")
        meta = load(ART / "metadata.json")
        table(doc, ["Белгі", "Түрі", "Қолданылатын мәндер"], [[f["label_kk"],"Сандық" if f["type"]=="number" else "Санаттық", f'{f["min"]}–{f["max"]}' if f["type"]=="number" else f'{len(f["options"])} санат'] for f in meta["features"]], [6.5,3.5,6.5])
    elif marker == "{{DATA_CLEANING_TABLE}}":
        data = load(ROOT / "webapp/data/metadata.json")
        labels = ["«Бастап» бағаларын алып тастау","Сандық белгілердің толықтығы","Баға ауқымы","Жалпы аудан ауқымы","Бөлме саны","Қабаттардың дұрыстығы","Салынған жыл","Қайталанған хабарландыру URL","Бірдей белгілер мен баға"]
        base.caption(doc, "Кесте 2.2 Алдын ала бекітілген тазалау кезеңдері")
        table(doc, ["Ереже", "Алынған жол", "Қалған жол"], [[label,stage["excluded_rows"],stage["retained_rows"]] for label,stage in zip(labels,data["filter_stages"])], [9.5,3.5,3.5])
    elif marker == "{{WEB_SCREENSHOT}}":
        if (ART / "web_estimate.jpg").exists():
            figure(doc, "web_estimate.jpg", "Сурет 2.1 Baspana жүйесінде пәтерді бағалау")
    else:
        raise ValueError(f"Unsupported manuscript marker: {marker}")


def build(defense_document=True):
    content = load(ROOT / "manuscript_web.json")
    r = load(ART / "results.json")
    sources_by_id = {s["id"]:s for s in load(ROOT / "research_sources.json")["sources"]}
    sources_by_id.update({s["id"]:s for s in content.get("references_web",[])})
    order=content.get("references_order", sorted(sources_by_id))
    renumber={old:i+1 for i,old in enumerate(order)}
    def citations(text):
        def replace(match):
            ids=[int(n.strip()) for n in match.group(1).split(';')]
            if not all(n in renumber for n in ids):return match.group(0)
            return '['+'; '.join(str(renumber[n]) for n in ids)+']'
        return re.sub(r'\[(\d+(?:\s*;\s*\d+)*)\]',replace,text)
    doc = base.setup()
    for name in ("TOC 1","TOC 2"):
        style=doc.styles[name] if name in doc.styles else doc.styles.add_style(name,WD_STYLE_TYPE.PARAGRAPH,builtin=True)
        style.font.name="Times New Roman"
        style.font.size=Pt(12)
        style.paragraph_format.line_spacing=1.1
        style.paragraph_format.space_before=Pt(0)
        style.paragraph_format.space_after=Pt(5)
        style.paragraph_format.first_line_indent=Cm(0)
    doc.core_properties.title = "Baspana жүйесі арқылы Астана пәтерлерінің бағасын болжау"
    base.title(doc)
    for p in doc.paragraphs:
        if p.text.startswith("Пәні"):
            p.text = "Пәні  Терең оқыту"
            for run in p.runs:base.font(run)
    doc.add_heading("АҢДАТПА",1)
    abstract = content.get("abstract_kk", content.get("abstract", ""))
    for text in abstract if isinstance(abstract,list) else [abstract]: para(doc,text)
    keywords = content.get("keywords_kk",content.get("keywords",[]))
    para(doc, "Түйін сөздер: " + (", ".join(keywords) if isinstance(keywords,list) else keywords))
    doc.add_page_break()
    p=doc.add_paragraph("МАЗМҰНЫ","Title");p.alignment=WD_ALIGN_PARAGRAPH.CENTER
    p=doc.add_paragraph();p.paragraph_format.first_line_indent=Cm(0)
    field=OxmlElement("w:fldSimple");field.set(qn("w:instr"),'TOC \\o "1-2" \\h \\z \\u');p._p.append(field)
    doc.add_page_break()
    for section in content["sections"]:
        level=int(section.get("level",1))
        p=doc.add_heading(section["heading"],level)
        if level==1:p.paragraph_format.page_break_before=True
        for text in section["paragraphs"]:
            if text.startswith("{{"):insert(doc,text.strip(),r)
            else:body_paragraph(doc,citations(text))
    base.bibliography(doc,[{**sources_by_id[n],"id":renumber[n]} for n in order])
    for p in doc.paragraphs:
        if p.text == "ПАЙДАЛАНЫЛҒАН ӘДЕБИЕТТЕР":p.paragraph_format.page_break_before=True
    doc.add_page_break()
    doc.add_heading("ҚОСЫМША А ЖҮЙЕНІ ІСКЕ ҚОСУ",1)
    for text in [
        "Жұмыс істейтін жоба webapp бумасында орналасқан. Windows жүйесінде start.cmd файлын ашу жеткілікті. Бағдарлама осы компьютердегі http://127.0.0.1:8765 мекенжайын ашады. Тәуелділіктері орнатылған компьютерде есептеу үшін интернет қажет емес. Басқа компьютерге Python 3.13 орнатып, install.cmd файлын бір рет орындау керек; бұл кезеңге интернет қажет.",
        "«Бағалау» бөлімінде сегіз сипаттаманы енгізіп, есептеу батырмасын басады. «Нысандар» каталогынан пәтердің сипаттамаларын формаға көшіруге болады. Нәтижедегі баға теңгемен көрсетіледі. «Сақтау» әрекетінен кейін бағалау «Тарих» бөлімінде қалады; JSON экспорты кіріс белгілерін, болжамды, аралықты, ескертулерді және модель нұсқасын сақтайды.",
        "DALE графигі «Бағалау» және «Зерттеу» бөлімдерінде беріледі. Белгіні таңдағанда қисық пен аралықтағы бақылау саны жаңарады. «Зерттеу» бетінде бір тесттегі төрт модельдің нақты метрикалары салыстырылады. ҚАЗ және РУС батырмалары интерфейс тілін ауыстырады.",
        "Жергілікті сақталған бағалаулар .cache/baspana.sqlite файлында орналасады. Қосымша тек 127.0.0.1 мекенжайын тыңдайды. Бұл бір пайдаланушыға арналған оқу жүйесі; көп пайдаланушыға арналған бұлттық қызмет іске асырылған деп есептелмейді.",
        "Экспериментті қайта орындау командасы: python -X utf8 -m ml.train --output artifacts_rerun. Команда webapp бумасынан орындалады. Бөлек нәтиже бумасы бастапқы өлшенген нәтижелерді сақтап қалады. Оқыту бастапқы мақсат бағасының туындыларын немесе тест деректерін қолданбайды.",
    ]:para(doc,text)
    doc.add_heading("ҚОСЫМША Ә ҚАЙТАЛАНЫМДЫЛЫҚ",1)
    para(doc,f'Модель нұсқасы: {r["model_id"]}. Негізгі seed: {r["seed"]}. Оқыту / валидация / калибровка / тест: 2143 / 535 / 359 / 537. Python {r["runtime"]["python"]}, PyTorch {r["runtime"]["torch"]}, NumPy {r["runtime"]["numpy"]}, scikit-learn {r["runtime"]["sklearn"]}.')
    p=para(doc,"Тазаланған деректердің SHA-256 бақылау қосындысы",size=12);p.paragraph_format.keep_with_next=True
    p=para(doc,r["data_sha256"],size=10);p.paragraph_format.first_line_indent=Cm(0)
    para(doc,"results.json файлында орындалған тәжірибенің параметрлері, дерек пен код хештері, уақыт пен орта нұсқалары берілген. split_indices.json барлық бөліктің индекстері мен топтарын сақтайды. predictions.csv тесттің нақты және төрт модель болжаған бағаларын береді. dale.json бес сандық белгінің интервалдарын, туындыларын, жиіліктерін және центрленген әсерлерін сақтайды. Қайта орындаудың өлшенген сәйкестігі reproducibility_check.json файлында көрсетілген.")
    for p in doc.paragraphs:
        if "{{" in p.text:raise ValueError("Unresolved marker")
    output=OUT / "Курстық_жұмыс_Baspana_Астана_DALE.docx"
    doc.save(output)
    if not defense_document:
        print(json.dumps({"coursework":str(output),"paragraphs":len(doc.paragraphs),"tables":len(doc.tables)},ensure_ascii=False))
        return
    defense=load(ROOT / "defense_web_kk.json")
    notes=base.setup();notes.sections[0].different_first_page_header_footer=False
    notes.add_heading("Baspana жобасын қорғау",0)
    para(notes,"Болат Тәңірберді Байжанұлы · ЖИТ-31")
    notes.add_heading("Баяндама",1)
    speech=defense.get("speech",defense.get("speech_paragraphs",[]))
    if isinstance(speech,str):speech=speech.split("\n\n")
    for item in speech:
        if isinstance(item,str):para(notes,item)
        else:
            if item.get("heading"):notes.add_heading(item["heading"],2)
            for text in item.get("paragraphs",[item.get("text",item.get("paragraph",""))]):para(notes,text)
    if defense.get("demonstration_steps"):
        notes.add_heading("Бағдарламаны көрсету реті",1)
        for i,text in enumerate(defense["demonstration_steps"],1):para(notes,f"{i}. {text}")
    notes.add_heading("Сұрақтар мен жауаптар",1)
    for item in defense.get("questions",defense.get("qa",[])):
        p=para(notes,item["question"]);p.runs[0].bold=True;p.paragraph_format.keep_with_next=True
        para(notes,item["answer"])
    if defense.get("delivery_notes"):
        notes.add_heading("Қорғауға дайындық",1)
        for text in defense["delivery_notes"]:para(notes,text)
    notes.save(OUT / "Қорғау_Baspana_Астана_DALE.docx")
    print(json.dumps({"coursework":str(output),"paragraphs":len(doc.paragraphs),"tables":len(doc.tables)},ensure_ascii=False))


if __name__ == "__main__":build()
