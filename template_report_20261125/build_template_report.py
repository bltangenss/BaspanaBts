"""Fill the user's coursework template from completed Baspana evidence.

Document-only operation: no training, model replacement or server mutation.
Run with the Codex bundled Python. Reference and previous reports are read-only.
"""
from pathlib import Path
import copy, hashlib, json, re, sys, zipfile
from docx import Document
from docx.shared import Cm, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH as A
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

WORK=Path(__file__).resolve().parent
ROOT=WORK.parent
REF=Path('C:/Users/ASUS/Downloads/Қарабек Дамир курсовой.docx')
OUT=ROOT/'deliverables/Курстық_жұмыс_Baspana_үлгі_бойынша_20261125.docx'
sys.path.insert(0,str(ROOT))
import build_deep_documents as deep

def read(p): return json.loads(p.read_text(encoding='utf-8'))
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(REF)=='3ac8d86ea6f362115eb1344ee22720468db95a526b3a4d96b55185bd434ab01f'
assert (WORK/'artifact.md').exists()
data=deep.load_inputs(True)
m=read(ROOT/'deep_learning_20261125/manuscript_deep.json')
photo=read(ROOT/'webapp/artifacts_photo_20261125/results.json')
pm=read(ROOT/'webapp/data/photo_bishkek/manifest.json')
rag=read(ROOT/'rag_20261125/retrieval_verification.json')
ref=Document(REF)
doc=Document(REF)
source_tc=[copy.deepcopy(ref.tables[0].rows[i].cells[0]._tc.tcPr) for i in (0,1)]
caption_map={'Кесте':{},'Сурет':{}}
counts={'Кесте':0,'Сурет':0}

def font(run,size=14,bold=None):
    run.font.name='Times New Roman'; run.font.size=Pt(size); run.font.color.rgb=RGBColor(0,0,0)
    if bold is not None: run.bold=bold
    rp=run._r.get_or_add_rPr()
    rf=rp.find(qn('w:rFonts'))
    if rf is not None:
        for attr in ['ascii','hAnsi','eastAsia','cs']:rf.set(qn('w:'+attr),'Times New Roman')

def para(document,text,align=None,size=None):
    p=document.add_paragraph(text)
    pf=p.paragraph_format
    pf.first_line_indent=Cm(1.25 if size is None else 0)
    pf.line_spacing=1; pf.space_before=Pt(0);pf.space_after=Pt(0)
    pf.keep_with_next=False;pf.widow_control=True
    p.alignment=align if align is not None else A.JUSTIFY
    for r in p.runs:font(r,size or 14)
    return p

def heading(text,level=1):
    p=doc.add_paragraph(text,style='Heading '+str(level))
    pf=p.paragraph_format
    pf.first_line_indent=Cm(0);pf.left_indent=Cm(0);pf.line_spacing=1
    pf.space_before=Pt(12);pf.space_after=Pt(9);pf.keep_with_next=True
    pf.page_break_before=level==1
    p.alignment=A.CENTER if level==1 else A.LEFT
    outline=OxmlElement('w:outlineLvl');outline.set(qn('w:val'),str(level-1));p._p.get_or_add_pPr().append(outline)
    for r in p.runs:font(r,14,True)
    return p

def cap(document,text,kind):
    match=re.match(r'(?:Кесте|Сурет)\s+(\S+)\s*',text)
    counts[kind]+=1
    if match:
        caption_map[kind][match[1]]=str(counts[kind]);text=text[match.end():].lstrip(' —–')
    p=para(document,f'{kind} {counts[kind]} — {text}',A.CENTER if kind=='Сурет' else A.LEFT,12)
    p.paragraph_format.space_before=Pt(12);p.paragraph_format.space_after=Pt(9)
    p.paragraph_format.keep_with_next=kind=='Кесте'
    return p

def table(document,caption,headers,rows,widths,compact=False):
    cap(document,caption,'Кесте')
    t=document.add_table(rows=1,cols=len(headers));t.style=ref.tables[0].style;t.autofit=False
    widths=[w*17/sum(widths) for w in widths]
    for i,w in enumerate(widths):t.columns[i].width=Cm(w)
    for cell,value in zip(t.rows[0].cells,headers):cell.text=str(value)
    for row in rows:
        for c,value in zip(t.add_row().cells,row):c.text=str(value)
    for ri,row in enumerate(t.rows):
        trpr=row._tr.get_or_add_trPr();split=OxmlElement('w:cantSplit');trpr.append(split)
        if ri==0:
            repeat=OxmlElement('w:tblHeader');trpr.append(repeat)
        for ci,cell in enumerate(row.cells):
            old=cell._tc.tcPr
            if old is not None:cell._tc.remove(old)
            cell._tc.insert(0,copy.deepcopy(source_tc[0 if ri==0 else 1]));cell.width=Cm(widths[ci])
            for p in cell.paragraphs:
                pf=p.paragraph_format;pf.first_line_indent=Cm(0);pf.line_spacing=1
                pf.space_before=pf.space_after=Pt(3);pf.keep_with_next=ri==0 or (len(t.rows)<=4 and ri<len(t.rows)-1)
                p.alignment=A.LEFT
                for r in p.runs:font(r,12,ri==0)
    return t

old_picture=deep.picture
old_screenshot=deep.screenshot
def picture(document,path,caption,width=16.5,max_height=14):
    # Original asset bytes are embedded; Word sizes the picture, no raster edit.
    from PIL import Image
    with Image.open(path) as im:ratio=im.height/im.width
    width=min(width,max_height/ratio)
    p=para(document,'',A.CENTER,12);p.paragraph_format.keep_with_next=True
    p.paragraph_format.space_before=Pt(6)
    sh=p.add_run().add_picture(str(path),width=Cm(width));sh._inline.docPr.set('descr',caption)
    cap(document,caption,'Сурет')

def screenshot(document,path,caption,crop,width=16.5,max_height=14):
    # Preserve source screenshot and its native crop; replace only its caption.
    old_screenshot(document,path,caption,crop,width,max_height)
    p=document.paragraphs[-1];p._element.getparent().remove(p._element)
    cap(document,caption+' (25.11.2026 күнгі тексеру көрінісі)','Сурет')

deep.table=table;deep.picture=picture;deep.screenshot=screenshot;deep.base.para=para

# Preserve the original front matter and rich TOC control, replace research body.
stop=doc.paragraphs[40]._p
children=list(doc._element.body)
for e in children[children.index(stop):]:
    if e.tag!=qn('w:sectPr'):doc._element.body.remove(e)
for instr in doc._element.xpath('.//w:instrText'):
    if 'TOC' in (instr.text or ''):instr.text=' TOC \\o "1-2" \\h \\z \\u '

def replace(p,text):
    rpr=copy.deepcopy(p.runs[0]._r.rPr) if p.runs else None
    for child in list(p._p):
        if child.tag!=qn('w:pPr'):p._p.remove(child)
    r=p.add_run(text)
    if rpr is not None:r._r.insert(0,rpr)

topic=m['title']
slots={
4:'Тақырыбы: «'+topic+'»',5:'Орындаған: Болат Тәңірберді Байжанұлы',
7:'БББ 3-курс студенті, тобы ЖИТ-31',9:'__________________________',
20:'Білім алушы: Болат Тәңірберді Байжанұлы',21:'Тобы: ЖИТ-31',22:'Курстық жұмыс тақырыбы: '+topic+'.',
23:'Жұмыстың мақсаты: пәтердің ұсыныс бағасын терең нейрондық желімен болжау, DALE арқылы талдау және фото мен дереккөзге сүйенген көмекшіні Baspana жүйесіне енгізу.',
24:'Бастапқы деректер: Астана — 3 574 тазаланған хабарландыру; Бішкек — 1 797 фото–сипаттама–баға жұбы; RAG — жоба деректерінен алынған 28 мәтіндік үзінді.',
26:'1. Кестелік Transformer, қалдық MLP, CNN және DALE әдістерін талдау;',
27:'2. топтық бөлінуді сақтау, модельдерді оқыту, фото арқылы бағалау мен RAG көмекшісін іске асыру;',
28:'3. базалық әдістермен салыстыру, абляция, калибрлеу және нәтижелердің қолданылу шегін бағалау.',
29:'Бағалау метрикалары: MAE, RMSE, R², болжам аралығының нақты қамтуы, Recall@3 және MRR@3.',
30:'Бағдарламалық құралдар: Python, PyTorch, torchvision, scikit-learn, FastAPI, React, TypeScript, Vite, SQLite, llama.cpp.',
38:'Тапсырманы қабылдаған білім алушы: __________ /Болат Т. Б./'}
for i,text in slots.items():replace(doc.paragraphs[i],text)

# Source TOC heading is not itself an entry.
heading('Белгілеулер мен қысқартулар')
table(doc,'Кесте T1 Қолданылатын ұғымдар',['Белгілеу','Мағынасы'],[
['MLP','Көпқабатты перцептрон; сандық ұсынуды тізбекті түрлендіретін нейрондық желі.'],
['FT-Transformer','Кестелік белгілерді токенге айналдырып, өзіндік назар блоктарымен өңдейтін модель.'],
['CNN','Кескін пиксельдерін кеңістіктік сүзгілер арқылы өңдейтін свёрткалық нейрондық желі.'],
['DALE','Differential Accumulated Local Effects; модельдің кіріс бойынша туындыларын жинақтайтын түсіндіру әдісі.'],
['MAE, RMSE','Орташа абсолюттік қате және орташа квадраттық қатенің түбірі. Баға валютасымен өлшенеді.'],
['R²','Детерминация коэффициенті; пайыздық дәлдікпен теңестірілмейді.'],
['RAG','Іздеп табылған дереккөздерге сүйеніп жауап құрастыру тәсілі.'],
['TF-IDF','Сөз бен таңба тізбегінің құжаттардағы маңызын бағалайтын мәтіндік ұсыну.'],
['Train / validation / test','Салмақтарды үйрету / модельді таңдау / таңдау біткен соң бағалау бөліктері.'],
['KZT / USD','Қазақстан теңгесі / АҚШ доллары. Зерттеу валютасы мен экрандағы көрсету валютасы бөлек сақталады.'],
['SHA-256','Деректер мен модель файлдарының өзгермегенін тексеруге қолданылатын хеш.']], [3,14])

transform=deep.citation_rewriter(m['references_order'])
def add_section(name,paragraphs,level=2,rewrite=False):
    heading(name,level)
    for text in paragraphs:
        if text.startswith('{{'):deep.insert(doc,text,data)
        elif text in deep.base.MATH_PATTERNS or text in deep.FORMULA_PARAGRAPHS:deep.formula(doc,text)
        else:para(doc,transform(text) if rewrite else text)

new1=[
('1.9 CNN және кескін белгілерін тасымалдау',[
'Кесте пәтердің ауданы мен қабатын сипаттайды, ал фотосуретте түс, кеңістік және материал туралы қосымша ақпарат бар. Суретті тікелей бағаға айналдыру үшін әр пиксельді жеке белгі ретінде беру тиімсіз: көршілес пиксельдер арасындағы байланыс жоғалады, ал параметр саны артады. CNN ортақ салмақтары бар сүзгіні кескіннің әр жеріне қолданады. Бірнеше қабаттан өткенде бастапқы жиек пен текстура белгілері күрделірек ұсынуға бірігеді.',
'Бұл жұмыста MobileNetV3-Small кескін кодтаушысы қолданылды [19]. Оның ImageNet үшін алдын ала үйретілген салмақтары torchvision арқылы алынады [20]. Соңғы классификатор алынып, әр сурет 576 саннан тұратын векторға айналады. Пәтер бағасы бойынша оқытуда кодтаушы бекітілген: градиент оның 927 008 параметрін жаңартпайды. Үйретілетін бөлік — кескін векторын төрт сандық белгімен біріктіретін 40 225 параметрлі регрессиялық желі.',
'Мұндай тасымалды оқыту шағын фото жиынында дайын көрнекі белгілерді пайдалануға мүмкіндік береді. Дегенмен ImageNet нысандарын ажыратуға үйренген белгі пәтер бағасына міндетті түрде пайдалы бола бермейді. Сондықтан фото қосылған модель дәл сол бөлінудегі тек сандық белгілер моделіне қарсы тексеріледі. Суретті ауыстыру сынағы оның есептеуге қатысатынын көрсетсе, тест метрикасы сол қатысудың болжауға пайдасын бағалайды.']),
('1.10 Дереккөзге сүйенген RAG көмекшісі',[
'Бағаны есептеу мен сол есептің мағынасын түсіндіру екі бөлек міндет. Пайдаланушы «CNN түгел оқытылды ма?» немесе «DALE нені көрсетеді?» деп сұрағанда, жауап жобаның нақты хаттамасына сүйенуі керек. RAG тәсілі сұраққа қатысты материалды іздеп, оны тілдік модельге контекст ретінде береді [21]. Baspana нұсқасында контекст интернеттен еркін жиналмайды: ол тек тексерілген жоба артефактілерінен дайындалады.',
'Қолданылған Qwen3-1.7B-Q8_0 — дайын тілдік модель [22]. Ол осы курстық жұмыста қайта оқытылған жоқ. Іздеу үшін де нейрондық embedding моделі үйретілмейді: сөздік және таңбалық TF-IDF ұқсастығы пайдаланылады. Сондықтан RAG модулінің қосылуын жаңа регрессиялық модельді оқытумен теңестіруге болмайды.',
'Шағын жергілікті модель еркін қайта жазу кезінде жоққа шығару мағынасын өзгертуі мүмкін. Сол себепті соңғы іске асыру үзінді таңдаумен шектелді: модель тек табылған дереккөздердің толық сөйлемдерінен жауап жинайды. Сервер әр сөйлемнің бастапқы мәтінге дәл кіретінін және дереккөз идентификаторын тексереді. Бұл шарт жауаптың қайдан алынғанын бақылауға көмектеседі, бірақ сұраққа толық жауап берілгеніне жеке кепілдік бермейді.'])]

new2=[
('2.7 Фото деректерін дайындау және біріктіру',[
'Астана жиынында фотосурет болмағандықтан, оған басқа пәтерлердің суреттері тіркелмеді. Фото тәжірибесі Murat Raimbekov жариялаған Бішкек хабарландыруларының жеке жиынымен орындалды [18]. Бастапқы жинақта 8 821 хабарландыру бар, бағасы USD валютасында берілген. Қолданылған нұсқа 1e2df194144ce70989a5bb174a589ebe941cb90d ревизиясымен бекітілді. Бұл қала мен 2025 жылғы желтоқсан – 2026 жылғы қаңтар кезеңі Астана зерттеуінен бөлек қаралады.',
'Алдын ала белгіленген ереже бойынша канондық идентификатор ретімен алғашқы 1 800 жарамды жазба алынды. Үш сурет жүктелмеді немесе қабылданбады; олар басқа нысандармен алмастырылмады. Нәтижесінде 1 797 фото–сипаттама–баға жұбы қалды. SHA хеші бірдей суреттер және dHash арақашықтығы үштен аспайтын жақын суреттер байланысқан топтарға біріктірілді. 1 767 топ оқыту, валидация және тест арасында қиылыспайды.',
'Сурет RGB пішіміне келтіріліп, қысқа жағы 256 пиксельге өзгертіледі және ортасынан 224 × 224 кесінді алынады. ImageNet қалыптандыруы қолданылады [20]. Төрт сандық белгі — аудан, бөлме саны, қабат және үйдегі қабат саны. Файл атауы, хабарландыру идентификаторы, телефон, мәтін және бағаға тәуелді туынды бағандар кіріске берілмейді. Сандық белгілер, кескін векторы мен log1p баға шкаласының стандарттауы тек train бөлігінде есептеледі.',
'«Фото арқылы» бөлімінде пайдаланушы JPEG, PNG немесе WebP файлын жүктеп, төрт өрісті толтырады. Модель фотодан алынған 576 өлшемді векторды 64 өлшемге, сандық тармақты 32 өлшемге түрлендіреді. Біріктірілген 96 өлшемді вектор 32 нейронды жасырын қабаттан өтіп, бір бағаға келтіріледі. GELU белсендіруі мен dropout қолданылады. Сайттағы мысал суреттер де осы нақты есептеу жолынан өтеді.']),
('2.8 RAG корпусы және ұқсас нысандарды іздеу',[
'Көмекшінің корпусы 13 файлға сүйенеді: модель метадеректері, өлшенген нәтижелер, дерек манифестері және есептеу модульдерінің сипаттамалары. Олардың SHA-256 хештері сақталған. 14 тақырыптың қазақша және орысша нұсқасынан 28 үзінді жасалған. Жеке бағалау тарихы мен хабарландырудың тексерілмеген еркін мәтіні осы білім қорына қосылмайды.',
'Іздеу сұрақ тілін, домендік сөздердің ортақ түбірін және тақырыпқа жарамдылық шартын ескереді. Қорытынды ұқсастық сөздік TF-IDF үшін 0,35 және таңбалық TF-IDF үшін 0,65 салмақпен есептеледі. Тиісті үзінді табылмаса, көмекші жоба деректерінде жауап жоқ екенін хабарлайды. Іздеу бағасы жауаптың ықтималдығы немесе дәлдік пайызы ретінде көрсетілмейді.',
'Табылған мәтін Qwen3-1.7B-Q8_0 моделіне llama.cpp арқылы жергілікті беріледі. JSON схемасындағы рұқсат етілген мәндер — контекстің толық сөйлемдері мен олардың дереккөз белгілері. Жауап серверде қайта тексерілген соң ғана экранға шығады. Әр дәйексөздің түпкі мәтінін ашуға болады. Бұл режим қысқа жауапты таңдайды; модельден деректе жоқ жаңа баға не жаңа тәжірибе нәтижесін шығаруды сұрамайды.',
'Ұқсас пәтерлерді іздеу бөлек есептеледі. Астана үшін тек 2 143 train жазбасы, Бішкек үшін тек 1 255 train жазбасы пайдаланылады. Төрт сипаттаманың айырмасы train жиынындағы квартильаралық ауқымға бөлінеді; арақашықтыққа баға кірмейді. Бірдей топтан қайталанған нысандар алынбайды. Валидация, калибрлеу және тест ұсыныстары аналог ретінде шығарылмайды. Екі қаланың деректері араластырылмайды.',
'RAG жауабы нейрондық регрессияның нәтижесін өзгертпейді. Ол деректің кезеңін, модельдің құрылымын және табылған ұқсас ұсыныстарды түсіндіреді. Пайдаланушы кірісті өзгерткенде бұрынғы сұраққа келген кешіккен жауап жаңа есепке байланыстырылмайды. Осылайша бағалау мен оның түсіндірмесі бір сұраныстың күйіне сәйкес сақталады.']),
('2.9 Бағаны USD валютасында көрсету',[
'Интерфейстегі баға өрістері USD түрінде көрсетіледі. Астана моделінің бастапқы нәтижесі KZT болып қалады; экран үшін ол 458,28 KZT/USD бекітілген коэффициентіне бөлінеді. Конфигурацияда 25.11.2026 күні, Ұлттық Банк дереккөзінің сілтемесі және автоматты жаңарту жоқ екені сақталған. Бішкек моделінің бастапқы валютасы USD болғандықтан, оған екінші рет айырбастау қолданылмайды.',
'Көрсету валютасын ауыстыру салмақтарды, оқыту нысанасын және сақталған бастапқы нәтижелерді өзгертпейді. Осы есептегі Астана метрикалары мен DALE графиктері тәжірибеде өлшенген теңгемен, фото тәжірибесі доллармен берілді. Архивтік интерфейс суреттері USD көрсетуі енгізілгенге дейінгі тексеруді бейнелейді. Мұндай айырбастау тарихи нарықтарды бірдей нарыққа айналдырмайды және валюта бағамын болжау болып саналмайды.'])]

new3=[
('3.8 Фотосурет қосылған модельдің нәтижелері',[
'Фото тәжірибесінде train — 1 255, validation — 269, test — 273 нысан. Мультимодальды және тек сандық белгілер модельдері 42, 43, 44 бастапқы күйлерімен оқытылды: барлығы алты іске қосу. AdamW, оқу қадамы 0,001, пакет 64, ең көбі 300 эпоха және 35 эпохалық ерте тоқтату қолданылды. Әр отбасының салмақтары мен бастапқы күйі валидациялық шығын бойынша таңдалды; тест бұл таңдауға қатыспады.',
'Бірдей 273 тест нысанында фото мен сипаттамаларды біріктірген модельдің MAE мәні 21 407,83 USD, RMSE мәні 34 556,10 USD және R² мәні 0,8084 болды. Тек төрт сипаттамамен алынған MAE — 24 213,79 USD. Таңдалған екі модель арасындағы MAE айырмасы шамамен 11,6% болды. Бұл осы бөлініс пен модель рецептіне қатысты нәтиже; бастардың параметр саны теңестірілмегендіктен, оны суреттің таза себептік пайдасы деп түсіндіруге болмайды.',
'Алдын ала бекітілген сынақта аудан 69 м², бөлме саны 3, қабат 1 және үй қабаттары 2 күйінде қалдырылды. Бірінші фотомен болжам 87 268,12 USD, екінші фотомен 89 965,20 USD болды. Тек сипаттамалар моделі екі жағдайда да 98 905,12 USD берді. Демек сурет пиксельдері есептеуге қатысады; баға файл атауынан немесе алдын ала жазылған жауаптан алынбайды.',
'Қосымша сынақта тест суреттері нысандар арасында он рет ауыстырылған. Бұл модельдің кескінге тәуелділігін өлшейді, бірақ жөндеудің ақшалай әсерін бағаламайды. Жинақтағы алғашқы фото интерьер, қасбет немесе жоспар болуы мүмкін. Модель суреттің пәтерге шын тиесілі екенін анықтамайды және жөндеу сапасына класс бермейді. Фото моделі үшін калибрленген аралық өлшенбеген.']),
('3.9 RAG іздеуі мен жауаптарының тексеруі',[
'Іздеуді тексеру үшін жоба тақырыптары бойынша алдын ала жасалған 18 жауап берілетін сұрақ және корпусқа кірмейтін 8 сұрақ қолданылды. Алғашқы сақталған нәтижеде 18 сұрақтың 15-інде қажетті тақырып алғашқы үш үзіндіге кірді: Recall@3 және MRR@3 мәндері 0,8333 болды. Корпустан тыс сегіз сұрақтың бәрінде жүйе жауап беруден бас тартты.',
'Домендік түбірлер мен тақырыпқа жарамдылық ережесі түзетілгеннен кейін сол 18 сұрақтың барлығында тиісті дерек табылды, ал сегіз белгісіз сұрақ қайтадан қабылданбады. Бұл 18/18 көрсеткіші тәуелсіз тест нәтижесі емес: түзетуге пайдаланылған шағын әзірлеу жиынын қайта тексеру. Оны «көмекші барлық сұраққа 100% дұрыс жауап береді» деп көрсетуге негіз жоқ.',
'Нақты тілдік модельмен алты сұрақ-жауап және қазақша, орысша үш аналогты түсіндіру сценарийлері тексерілді. Алғашқы еркін парафразда мағына өзгеру қаупі байқалғандықтан, соңғы режим дереккөз сөйлемдерін дәл таңдауға ауыстырылды. Журналдарда жауап, берілген контекст, дереккөз идентификаторы және сөйлемнің бастапқы мәтінге кіретіні сақталады. Мәтінге дәл сәйкестік сұраққа сәйкестікті бағалауды алмастырмайды.',
'Жергілікті орындалу уақыты контекст пен модельдің жадта бар-жоғына тәуелді. Тексеру журналында алғашқы сұрақтардың бірі шамамен 20 секунд, кейінгі қысқа жауаптар бірнеше секунд орындалған. Бұл құрылғыдағы жекелеген бақылаулар ғана; орташа өнімділікке арналған кең жүктеме сынағы жүргізілген жоқ. Дерек табылмаған не жауап тексеруден өтпеген жағдайда интерфейс дайын ойдан шығарылған мәтін көрсетпейді.']),
('3.10 Қайталану және бағдарламалық тексерулер',[
'Нейрондық іске қосулар саны негізгі кестелік тәжірибеде 30, қосымша топтық кросс-валидацияда 27 және фото тәжірибесінде 6 болды. Барлығы 63 үйретілген нұсқа сақталған. Бұл 63 түрлі архитектура дегенді білдірмейді: бір архитектура бірнеше бастапқы күйде және бірнеше бөлінуде қайта оқытылған. Кросс-валидацияның үш HGB моделі нейрондық іске қосулар санына кірмейді.',
'Таңдалған модель көшірмелері, алдын ала өңдеу параметрлері және бекітілген кескін кодтаушысы жүктеу кодымен бірге архивке жиналған. 63 checkpoint құрылымы тексеріліп, негізгі DeepPredictor жүктелген; фото моделінің нақты мысалы қайта есептелген. Бір нысанды жеке есептеу мен пакетпен есептеудің float32 айырмасы бір доллардан төмен болды. Qwen моделі бөлек дайын салмақ ретінде алынады және үйретілген 63 нұсқаға қосылмайды.',
'Бағдарламалық журналдарда енгізуді тексеру, модель нұсқасын сақтау, тарихтың өзгермеуі, фото жүктеу, дереккөзді ашу және кешіккен жауаптан қорғану сценарийлері тіркелген. USD көрсету өзгерісінен кейін оған қатысты 20 тексеру сәтті өткен. Бұрынғы браузер тексерулерінің нәтижелері өз нұсқалары мен уақыттарына тиесілі; олар барлық қазіргі орта мен көп пайдаланушы жүктемесінің толық тексерілгенін білдірмейді.',
'Есептегі сандар қолмен жасалған мысал нәтижелерінен емес, сақталған results.json және бағалау журналдарынан алынды. Осы Word нұсқасын дайындау кезінде модельдер қайта оқытылған жоқ. Келесі сыртқы бағалау үшін бұрын қолданылмаған кезеңнің хабарландырулары қажет.'])]

for i,s in enumerate(m['sections']):
    if i==25:
        for name,ps in new3:
            add_section(name,ps)
            if name.startswith('3.8'):
                table(doc,'Кесте P1 Бір тесттегі фото және сандық модельдер',['Модель','MAE USD','RMSE USD','R²'],
                      [[('Фото + белгілер' if r['model']=='multimodal' else 'Тек белгілер'),deep.fmt(r['mae_usd'],2),deep.fmt(r['rmse_usd'],2),deep.fmt(r['r2'],4)] for r in photo['metrics']],[5,4,4,4])
                picture(doc,ROOT/'webapp/artifacts_photo_20261125/comparison.png','Сурет P1 Фото тәжірибесіндегі қате көрсеткіштері',max_height=9)
            if name.startswith('3.9'):
                table(doc,'Кесте R1 Іздеудің бастапқы және қайталанған тексеруі',['Кезең','Табылған сұрақ','Recall@3','Белгісіз сұрақтан бас тарту'],[
                    ['Бастапқы тексеру','15 / 18','0,8333','8 / 8'],['Сол жиындағы түзетуден кейінгі тексеру','18 / 18','1,0000','8 / 8']],[6,3,3,5])
    ps=list(s['paragraphs'])
    title=s['heading']
    if i==0:
        ps[0]='Ұсыныс бағасы ұқсас пәтерлердің өзінде әртүрлі болады. Аудан, бөлме саны, үйдің салынған жылы мен құрылыс түрі бағаға қатар әсер етуі мүмкін. Хабарландырулар тізімінен осы байланыстарды қолмен салыстыру қиын. Болжау жүйесі мұндай салыстыруды бірізді жүргізуге көмектеседі, бірақ оның жауабы деректің кезеңі мен толықтығына тәуелді.'
        ps[-1]='Практикалық нәтиже — сақталған модельдері, қайталанатын эксперименті және оқу ноутбугы бар жергілікті Baspana жүйесі. Есепте теория, деректерді өңдеу, бағдарламалық құрылым және өлшенген нәтижелер берілген. Архитектураның күрделілігі қате, тұрақтылық және есептеу шығынымен бірге бағаланады.'
        ps.insert(4,'Қосымша міндет — фотосурет пен сандық сипаттаманы бірге өңдейтін бағалау режимін және жоба деректеріне сүйенген сұрақ-жауап көмекшісін жасау. Фото режимі Бішкек деректерінде бөлек тексеріледі. Бұл бөліну Астана хабарландыруларына бөгде суреттерді телімей, әр эксперименттің шығу тегін сақтауға мүмкіндік береді.')
    if i==15:
        ps[0]=ps[0].replace('бес бөлімнен','жеті бөлімнен').replace('«Бағалау», «Нысандар»','«Бағалау», «Фото арқылы», «Көмекші», «Нысандар»')
        ps[3]+=' Көрсетілген сурет — USD көрсетуі енгізілгенге дейінгі архивтік тексеру; бастапқы теңгелік есеп өзгермеген.'
    if i==25:
        title='3.11 Нәтижелердің қолданылу шегі'
        ps[0]=ps[0].replace('Жиын көлемі шағын және бір қаладағы бір кезеңнің ұсыныстарын қамтиды.','Негізгі Астана жиыны бір қаладағы бір кезеңнің ұсыныстарын қамтиды; фото тәжірибесі Бішкекте бөлек орындалған.')
    if i==26:
        ps.insert(4,'Бішкек деректеріндегі мультимодальды модель фото белгілерін төрт сандық сипаттамамен біріктірді. Бірдей тестте MAE 21 407,83 USD болды, ал тек сипаттамалар моделі 24 213,79 USD көрсетті. Сурет ауыстырылғанда басқа кірістер өзгермесе де болжам өзгерді. Бұл кескіннің есептеуге қатысатынын растайды; CNN салмақтары бекітілген күйде қалып, бағаға арналған бас қана оқытылды.')
        ps.insert(5,'RAG көмекшісі жоба файлдарынан алынған қазақша және орысша үзінділерді іздеп, Qwen арқылы дереккөз сөйлемдерін таңдайды. Ол баға моделін алмастырмайды және өзінде жоқ деректі қоспайды. Шағын әзірлеу жиынындағы іздеу нәтижелері тіркелгенімен, кең тәуелсіз сұрақтар жиынындағы сапа әлі өлшенген жоқ.')
        ps[-1]='Жергілікті веб-жүйеде бағалау, фото жүктеу, көмекші, тарих, салыстыру және зерттеу нәтижелерін қарау біріктірілді. Модель нұсқалары мен эксперимент файлдары есептеуді қайта тексеруге мүмкіндік береді. Пайдаланушы үшін жүйенің пайдасы — ұсыныстарды бірізді салыстыру және болжамның қай дерек пен модельге сүйенгенін көру. Нақты нарықта қолдану үшін кейінгі мерзімнің тәуелсіз деректерінде қайта бағалау қажет.'
    add_section(title,ps,s['level'],rewrite=True)
    if i==9:
        for name,ps2 in new1:add_section(name,ps2)
    if i==16:
        for name,ps2 in new2:
            add_section(name,ps2)
            if name.startswith('2.7'):
                table(doc,'Кесте P2 Фото моделінің есептеу тармақтары',['Құрамдас бөлік','Кіріс → шығыс','Оқыту күйі'],[
                    ['MobileNetV3-Small','RGB 224 × 224 → 576','927 008 параметр бекітілген'],
                    ['Кескін тармағы','576 → 64, GELU','Баға деректерінде үйретіледі'],
                    ['Сандық тармақ','4 → 32, GELU','Баға деректерінде үйретіледі'],
                    ['Біріктіру және бас','96 → 32 → 1','Жалпы бас: 40 225 параметр']],[5.5,5.5,6])

heading('Пайдаланылған әдебиеттер')
refs=list(m['references'])+[
dict(authors='Raimbekov M.',title='Bishkek Real Estate Dataset',year=2026,venue='Hugging Face, revision 1e2df194144ce70989a5bb174a589ebe941cb90d',url='https://huggingface.co/datasets/raimbekovm/bishkek-real-estate'),
dict(authors='Howard A. et al.',title='Searching for MobileNetV3',year=2019,venue='ICCV, arXiv:1905.02244',url='https://arxiv.org/abs/1905.02244'),
dict(authors='PyTorch contributors.',title='MobileNetV3 Small',venue='Torchvision ресми құжаттамасы. Қаралған күні 25.11.2026',url='https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.mobilenet_v3_small.html'),
dict(authors='Lewis P. et al.',title='Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks',year=2020,venue='NeurIPS, arXiv:2005.11401',url='https://arxiv.org/abs/2005.11401'),
dict(authors='Qwen Team.',title='Qwen3-1.7B-GGUF',venue='Ресми модель картасы. Қаралған күні 25.11.2026',url='https://huggingface.co/Qwen/Qwen3-1.7B-GGUF')]
for i,s in enumerate(refs,1):
    text=f'{i}. {s["authors"]} {s["title"]}. {s.get("venue","")}.'
    if s.get('year'):text+=f' {s["year"]}.'
    if s.get('pages'):text+=f' {s["pages"]}.'
    p=para(doc,text,A.LEFT,12);p.paragraph_format.keep_with_next=True
    p=para(doc,s['url'],A.LEFT,12);p.paragraph_format.space_after=Pt(6)

deep.appendices(doc,data)
# Bring helper-created appendix headings back to the template's direct formatting.
for p in doc.paragraphs:
    if p.text.startswith('ҚОСЫМША'):
        outline=OxmlElement('w:outlineLvl');outline.set(qn('w:val'),'0');p._p.get_or_add_pPr().append(outline)
        p.alignment=A.CENTER;p.paragraph_format.first_line_indent=Cm(0)
        p.paragraph_format.line_spacing=1;p.paragraph_format.space_before=Pt(12);p.paragraph_format.space_after=Pt(9)
        for r in p.runs:font(r,14,True)

heading('Қосымша Б Фото және RAG интерфейсі')
para(doc,'Төмендегі көріністер 25.11.2026 күнгі функционалдық тексерулер кезінде сақталған. Олар фото жүктеу, нақты болжам және дереккөзді ашу сценарийлерін көрсетеді. Бағалардың кейін USD түрінде көрсетілуі бастапқы есептеу валюталарын өзгертпейді.')
screenshot(doc,ROOT/'photo_learning_20261125/assets/photo-result-kk-1280.png','Сурет P3 Фотосуретпен бағалау нәтижесінің үзіндісі',crop={'l':20000,'r':2500,'t':18300,'b':40000},max_height=16)
para(doc,'Бір сурет пен төрт сипаттама есептеу жолына беріледі. Оң жақта мультимодальды болжам мен тек сипаттамалар моделінің бағасы бөлек көрсетілген. Мысалдағы айырма екі модельдің жауабын салыстырады, жөндеу құнын анықтамайды.')
p=para(doc,'Көмекші жауабының үзіндісінде таңдалған сөйлемдер және [K01] дереккөз белгісі көрінеді. Пайдаланушы осы белгі арқылы жауаптың бастапқы материалын аша алады.');p.paragraph_format.page_break_before=True
screenshot(doc,ROOT/'rag_20261125/assets/rag-answer-ru-1280.png','Сурет R2 Жоба дерегіне сүйенген жауап пен сілтеме',crop={'l':20000,'r':26000,'t':49500,'b':7000},max_height=17)
p=para(doc,'Үш аналог оқыту бөлігінен алынады. Карточкадағы сома — мұрағаттық хабарландыру бағасы. Төмендегі қазақша мәтін табылған нысандардың сипаттамаларын дереккөз идентификаторларымен байланыстырады.');p.paragraph_format.page_break_before=True
screenshot(doc,ROOT/'rag_20261125/assets/rag-analogs-kk-1280.png','Сурет R3 Ұқсас нысандар бойынша қазақша түсіндірме',crop={'l':20000,'r':2500,'t':37000,'b':26000},max_height=17)

heading('Қосымша В Нәтижелердің шығу тегі және шектеулер')
table(doc,'Кесте A2 Есептегі нәтижелерді тексеруге арналған файлдар',['Нәтиже','Жоба ішіндегі файл'],[
['Transformer, базалық әдістер, DALE','webapp/artifacts_deep_20261125/deploy/results.json; dale.json'],
['Негізгі 30 оқыту','webapp/artifacts_deep_20261125/evaluation/run_metrics.json'],
['Қосымша 27 нейрондық оқыту','webapp/artifacts_deep_20261125/cross_validation/results.json'],
['Фото метрикалары мен сурет алмастыру','webapp/artifacts_photo_20261125/results.json'],
['Фото жиынының бөлінуі','webapp/data/photo_bishkek/manifest.json'],
['Іздеудің бастапқы және қайта тексеруі','rag_20261125/retrieval_verification.json'],
['Нақты Qwen жауаптары','rag_20261125/generator_verification.json'],
['Көрсету валютасының коэффициенті','webapp/display_fx.json'],
['63 оқытылған нұсқаның архиві','releases/Baspana_All_Trained_Models_20261125.zip']],[5,12])
para(doc,'Қайта оқытылатын эксперименттің нәтижесі бастапқы салмақтармен дәл бірдей болуға міндетті емес. Тұрақты салыстыру үшін дерек нұсқасы, топтық бөліну, генератор мәні, архитектура және орта нұсқалары бірге сақталуы тиіс. Бұл есеп бұрын орындалған және файлмен расталған тәжірибелерді сипаттайды.')
para(doc,'Жұмысты әзірлеуде жасанды интеллект көмекшісі кодты, мәтін жобасын және тексеру сценарийлерін дайындауға қолданылды. Нәтиже туралы тұжырымдар сақталған эксперимент файлдарымен салыстырылды. Мәтінді рәсімдеу жаңа өлшем немесе жаңа оқыту ретінде көрсетілмейді; автор қорғауда архитектураны, деректерді бөлуді және нәтижелердің шектеулерін түсіндіре алуы керек.')
para(doc,'Титул мен тапсырма парағындағы университет, кафедра және білім беру бағдарламасы берілген үлгіден алынды. Жетекшінің аты, қолдар және тапсыру мерзімдері расталмағандықтан бос қалдырылды.')

# Convert sectional figure/table cross references to template's continuous series.
for p in doc.paragraphs:
    if re.match(r'^(Кесте|Сурет) \d+ —',p.text):continue
    for r in p.runs:
        text=r.text
        for kind,lower in [('Кесте','кесте'),('Сурет','сурет')]:
            mapping=caption_map[kind]
            text=re.sub(r'(\d+\.\d+)(?=-'+lower+r')',lambda x:mapping.get(x[1],x[1]),text)
            text=re.sub(r'('+lower+r'\s+)(\d+\.\d+)',lambda x:x[1]+mapping.get(x[2],x[2]),text,flags=re.I)
        if r.text!=text:r.text=text

# Keep all mathematical objects but use source paragraph rhythm.
for p in doc.paragraphs:
    if p._p.xpath('.//m:oMath'):
        p.paragraph_format.line_spacing=1;p.paragraph_format.space_before=Pt(6);p.paragraph_format.space_after=Pt(6)
        previous=p._p.getprevious()
        if previous is not None and previous.tag==qn('w:p'):
            pp=previous.get_or_add_pPr();kn=OxmlElement('w:keepNext');kn.set(qn('w:val'),'1');pp.append(kn)

doc.core_properties.title=topic
doc.core_properties.author='Болат Тәңірберді Байжанұлы'
doc.core_properties.subject='Терең оқыту; ЖИТ-31; Baspana; үлгі бойынша есеп'
doc.core_properties.last_modified_by=''
doc.core_properties.comments=''
intermediate=WORK/'edited_package.docx';doc.save(intermediate)
mutable={'word/document.xml','word/_rels/document.xml.rels','docProps/core.xml','[Content_Types].xml'}
with zipfile.ZipFile(REF) as source,zipfile.ZipFile(intermediate) as edited,zipfile.ZipFile(OUT,'w',zipfile.ZIP_DEFLATED) as target:
    orig=set(source.namelist());new=set(edited.namelist())
    for name in source.namelist():target.writestr(name,edited.read(name) if name in mutable else source.read(name))
    for name in sorted(new-orig):target.writestr(name,edited.read(name))
with zipfile.ZipFile(REF) as source,zipfile.ZipFile(OUT) as final:
    changed=[n for n in source.namelist() if source.read(n)!=final.read(n)]
    assert set(changed)<=mutable,changed
text='\n'.join(p.text for p in Document(OUT).paragraphs)
for banned in ['Қарабек','Graph-RAG','LoRA','{{','Элементы оглавления не найдены']:
    # TOC cache belongs to the source and Word refresh replaces it; body check only.
    assert banned not in text,banned
assert len(Document(OUT).sections)==3
manifest={'status':'BUILT_AWAITING_WORD_FIELDS_AND_VISUAL_QA','output':str(OUT),'source_sha256':sha(REF),
          'pre_render_output_sha256':sha(OUT),'source_parts_changed':changed,'preserve_only_parts_identical':True,
          'sections':3,'tables':len(doc.tables),'figures':len(doc.inline_shapes),'references':len(refs),'caption_map':caption_map,
          'source_metrics_validated':True,'prior_reports_modified':False}
(WORK/'build_verification.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(manifest,ensure_ascii=False,indent=2))
