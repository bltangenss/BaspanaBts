"""Build an evidence-driven Kazakh photo/CNN addendum, preserving prior reports."""
from pathlib import Path
import json
from docx import Document
from docx.shared import Cm, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

ROOT=Path(__file__).resolve().parent
ART=ROOT/'webapp/artifacts_photo_20261125'
WORK=ROOT/'photo_learning_20261125'
def read(p): return json.loads(p.read_text(encoding='utf-8'))

def main():
    meta=read(ART/'metadata.json'); result=read(ART/'results.json')
    data=read(ROOT/'webapp/data/photo_bishkek/manifest.json')
    protocol=read(ART/'protocol.json')
    document=Document(); section=document.sections[0]
    section.page_width=Cm(21);section.page_height=Cm(29.7)
    section.top_margin=section.bottom_margin=Cm(2);section.left_margin=Cm(3);section.right_margin=Cm(1.5)
    for name in ['Normal','Title','Heading 1','Heading 2']:
        style=document.styles[name];style.font.name='Times New Roman';style.font.color.rgb=RGBColor(0,0,0)
        style.font.size=Pt(14 if name=='Normal' else 16)
    normal=document.styles['Normal'].paragraph_format
    normal.line_spacing=1.5;normal.space_after=Pt(6)
    footer=section.footer.paragraphs[0];footer.alignment=WD_ALIGN_PARAGRAPH.CENTER
    field=OxmlElement('w:fldSimple');field.set(qn('w:instr'),'PAGE');footer._p.append(field)
    def p(text): document.add_paragraph(text)
    def h(text): document.add_heading(text,level=1)
    def table(headers,rows):
        tab=document.add_table(rows=1,cols=len(headers));tab.autofit=False
        for i,value in enumerate(headers):tab.rows[0].cells[i].text=str(value)
        for row in rows:
            for cell,value in zip(tab.add_row().cells,row):cell.text=str(value)
        for ri,row in enumerate(tab.rows):
            for cell in row.cells:
                prop=cell._tc.get_or_add_tcPr();borders=OxmlElement('w:tcBorders')
                for edge in ['top','left','bottom','right']:
                    e=OxmlElement('w:'+edge);e.set(qn('w:val'),'single');e.set(qn('w:sz'),'4');e.set(qn('w:color'),'D9D9D9');borders.append(e)
                prop.append(borders)
                if ri==0:
                    shade=OxmlElement('w:shd');shade.set(qn('w:fill'),'E8EEF5');prop.append(shade)
                for paragraph in cell.paragraphs:
                    paragraph.paragraph_format.line_spacing=1
                    paragraph.paragraph_format.space_after=Pt(5)
                    paragraph.paragraph_format.space_before=Pt(5)
                    for run in paragraph.runs:run.font.size=Pt(11);run.bold=ri==0
        return tab
    h('Baspana: фотосурет бойынша бағаны болжау')
    p('Курстық жұмысқа қосымша · Болат Тәңірберді Байжанұлы · ЖИТ-31 · 25.11.2026')
    h('1. Мақсат және деректер')
    p('Қосымша тәжірибенің мақсаты — фотосуреттің пиксельдері баға болжамына нақты қатысатын модель құру. Пайдаланушы нысанның бір суретін жүктеп, ауданын, бөлме санын, қабатын және үйдегі қабат санын енгізеді. Нәтиже екі дерек түрінен бірге есептеледі.')
    p('Астанаға арналған бастапқы CSV-де фотосурет жоқ. Сондықтан оны бөтен суреттермен жасанды түрде толықтырмадық. Жаңа режим Бішкектегі пәтер хабарландыруларымен оқытылды; нәтиже USD валютасында беріледі. Астанаға арналған Transformer мен DALE тәжірибесі бөлек сақталды.')
    p(f"Дереккөзі — Murat Raimbekov жариялаған Bishkek Real Estate Dataset [1]. Бастапқы жинақта 8 821 жол бар; осы тәжірибеге {data['rows']} тексерілген фото–сипаттама–баға жұбы қабылданды. Баға мәміле құны емес, хабарландырудағы сұралған сома. Автор жинақты CC-BY-4.0 деп белгілеген.")
    p('Іріктеу ережесі нәтижелерге дейін бекітілді: жарамды жазбалардың канондық ID бойынша алғашқы 1 800-і алынды. Жүктелмеген немесе бұзылған суреттер есепке тіркеледі. Бағаға қатысты туынды бағандар, мекенжайлар, телефондар және сипаттама мәтіні модель кірісіне берілмейді.')
    split=data['split_counts']
    p(f"Нақты бөлініс: train — {split['train']}, validation — {split['validation']}, test — {split['test']} нысан. Қайталану топтарының саны — {data['groups']}. Қабылданбаған сурет саны — {len(data['download_failures'])}; оларды басқа бағалы объектілермен алмастырмадық.")
    document.add_page_break()
    h('2. CNN және мультимодальды модель')
    p('Кескін тармағында MobileNetV3-Small қолданылды [2, 3]. Бұл — терең свёрткалық желі. ImageNet-те алдын ала үйретілген классификациялық бас алынып, 576 өлшемді кескін векторы пайдаланылды. CNN салмақтары осы тәжірибеде бекітілген: пәтер бағасына қайта үйретілгені — регрессиялық бас. Бұл айырмашылық интерфейсте де көрсетілген.')
    p('Сурет RGB пішіміне келтіріліп, қысқа жағы 256 пиксельге өзгертіледі; ортасынан 224 × 224 кесінді алынады. ImageNet қалыптандыруы қолданылады. Файл атауы, оның ID-і және жүктеу реті болжам кірісіне кірмейді.')
    table(['Тармақ','Есептеу'],[['Сурет','MobileNetV3 → 576 → Linear 64 → GELU'],['Сипаттамалар','4 белгі → Linear 32 → GELU'],['Біріктіру','64 + 32 → Linear 32 → GELU → Linear 1'],['Баға','Оқытуда стандартталған log1p → кері expm1 → USD']])
    p('Сандық белгілер, кескін векторлары және log1p мақсат шкаласы тек train бөлігімен стандартталады. Бірдей сурет хештері және dHash арақашықтығы үштен аспайтын суреттер байланысқан топтарға біріктіріледі. Топтар train, validation және test арасында бөлінбейді. Бұл тәсіл барлық ықтимал қайталануды толық жояды деген кепілдік бермейді.')
    p('Фото мен сипаттамаларды біріктіретін модель және тек төрт сипаттамамен жұмыс істейтін бақылау моделі үш бастапқы күймен оқытылды: 42, 43, 44. AdamW, learning rate 0,001, batch 64, ең көбі 300 эпоха және 35 эпохалық ерте тоқтау қолданылды. Эпоха мен бастапқы күй validation шығыны бойынша таңдалады. Test таңдау аяқталғаннан кейін ғана бағаланады.')
    document.add_page_break()
    h('3. Нақты нәтижелер')
    p(f"Төмендегі көрсеткіштер бірдей {result['test_n']} тест нысанында есептелді. Әр отбасы үшін validation арқылы таңдалған бір модель көрсетілген; бұл үш іске қосудың орташа мәні емес.")
    table(['Модель','MAE, USD','RMSE, USD','R²'],[[('Фото + белгілер' if x['model']=='multimodal' else 'Тек белгілер'),f"{x['mae_usd']:,.0f}",f"{x['rmse_usd']:,.0f}",f"{x['r2']:.3f}"] for x in result['metrics']])
    a,b=result['metrics'][:2]
    p('Осы бөліністе фотосуретті қосу MAE көрсеткішін '+('азайтты.' if a['mae_usd']<b['mae_usd'] else 'азайтпады.')+' Бұл қорытынды осы дерек пен оқыту конфигурациясына ғана қатысты. Екі бастың параметр саны әртүрлі; сондықтан салыстыруды тек суреттің жеке себептік әсері деп түсіндіруге болмайды.')
    if (ART/'comparison.png').exists():document.add_picture(str(ART/'comparison.png'),width=Cm(16))
    swap=result['fixed_fields_photo_swap'];values=swap['prices_usd']
    p(f"Төрт сандық белгі өзгеріссіз қалдырылып, алдын ала бекітілген екі тест суреті ауыстырылды. Бірінші суретпен болжам {values[0]:,.0f} USD, екіншісімен {values[1]:,.0f} USD болды. Айырма {swap['absolute_change_usd']:,.0f} USD. Бұл суреттің есептеуге қатысатынын көрсетеді; жөндеу жұмысының ақшалай құнын анықтамайды.")
    p('Қосымша тексеруде тест суреттері нысандар арасында он рет кездейсоқ ауыстырылады. Оның нәтижелері results.json ішінде сақталған. Мұндай тексеру модельдің суретке тәуелділігін сипаттайды; дәлдіктің жақсаруы мен себептік әсер туралы бөлек тұжырым қажет.')
    document.add_page_break()
    h('4. Сайтта көрсету және қорғау')
    p('«Фото арқылы» бөлімінде Бішкек пен USD белгісі көрсетіледі. JPEG, PNG немесе WebP файлын таңдаңыз, төрт сипаттаманы енгізіп, есептеуді іске қосыңыз. Мысал суреттер де сол жүктеу жолымен нақты модельге беріледі. Фото тарих базасына сақталмайды; есептеу осы компьютерде орындалады.')
    p('Қорғауда алдымен бір суретпен болжам жасаңыз. Содан кейін төрт өрісті өзгертпей екінші суретті жүктеңіз. Мультимодальды болжам өзгеретінін, ал тек сипаттамалар моделінің бағасы сол күйінде қалатынын көрсетіңіз. Осылайша сурет файл атауына немесе алдын ала жазылған бағаға байланыстырылмағанын түсіндіруге болады.')
    p('Бұл жүйе бөлменің жағдайын белгіленген кластарға бөлетін модель емес. Жинақтың алғашқы суреті интерьер, ғимарат көрінісі немесе жоспар болуы мүмкін. Сурет бағаланатын пәтерге тиесілі екенін модель тексермейді. Қала, уақыт немесе түсіру жағдайы өзгерсе, қате өсуі мүмкін. Калибрленген болжам аралығы бұл қосымша модель үшін өлшенген жоқ және интерфейсте ойдан көрсетілмейді.')
    p('DALE бастапқы Астана моделінің сандық белгілеріне арналған түсіндірмесі болып қалады. Фотосуретті алмастырғандағы баға айырмасын DALE немесе жеке нысанның себептік бағалық үлесі деп атауға болмайды.')
    h('Дереккөздер')
    for text in ['[1] Raimbekov M. Bishkek Real Estate Dataset. https://huggingface.co/datasets/raimbekovm/bishkek-real-estate (revision 1e2df194144ce70989a5bb174a589ebe941cb90d).','[2] Howard A. et al. Searching for MobileNetV3. ICCV, 2019. https://arxiv.org/abs/1905.02244.','[3] PyTorch contributors. Torchvision MobileNetV3-Small: architecture and preprocessing. https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.mobilenet_v3_small.html. Орнатылған torchvision: 0.25.0.']:
        paragraph=document.add_paragraph(text)
        paragraph.paragraph_format.line_spacing=1
        for run in paragraph.runs:run.font.size=Pt(10)
    output=ROOT/'deliverables/Қосымша_CNN_Фото_Baspana_20261125.docx'
    document.save(output)
    print(output)

if __name__=='__main__':main()
