from pathlib import Path
from zipfile import ZipFile
from lxml import etree as E
from pypdf import PdfReader
from docx import Document
import hashlib, importlib.util, json, re, shutil, sys

W=Path(__file__).resolve().parent;R=W.parent
REF=Path('C:/Users/ASUS/Downloads/Қарабек Дамир курсовой.docx')
OUT=R/'deliverables/Курстық_жұмыс_Baspana_үлгі_бойынша_20261125.docx'
PDF=next((W/'final_render_v3').glob('*.pdf'))
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
ns={'w':'http://schemas.openxmlformats.org/wordprocessingml/2006/main','m':'http://schemas.openxmlformats.org/officeDocument/2006/math'}
checks=[]
def check(name,condition,detail=None):
    checks.append({'check':name,'status':'PASS' if condition else 'FAIL','detail':detail})
def normalize(s):return re.sub(r'\s+','',s).replace('\u00ad','')
with ZipFile(REF) as a,ZipFile(OUT) as b:
    xml=E.fromstring(b.read('word/document.xml'));before=E.fromstring(a.read('word/document.xml'))
    changed=[n for n in a.namelist() if n not in b.namelist() or a.read(n)!=b.read(n)]
    check('preserve_only_package_parts_identical',set(changed)<={'word/document.xml','word/_rels/document.xml.rels','docProps/core.xml','[Content_Types].xml'},changed)
    sa=before.xpath('.//w:sectPr',namespaces=ns);sb=xml.xpath('.//w:sectPr',namespaces=ns)
    check('three_source_sections_unchanged',len(sa)==len(sb)==3 and all(E.tostring(x)==E.tostring(y) for x,y in zip(sa,sb)))
    alltext=' '.join(xml.xpath('.//w:t/text()',namespaces=ns))
    check('old_author_and_unresolved_content_absent',all(x not in alltext for x in ['Қарабек','Graph-RAG','LoRA','{{','Элементы оглавления не найдены','Ошибка!']))
    check('author_and_approved_topic_present','Болат Тәңірберді Байжанұлы' in alltext and 'Терең оқыту және DALE алгоритмі негізінде жылжымайтын мүлік бағасын болжау жүйесін әзірлеу' in alltext)
    toc=xml.xpath('.//w:sdt[.//w:instrText[contains(text(),"TOC")]]',namespaces=ns)[0]
    pdf=PdfReader(PDF);texts=[normalize(p.extract_text()) for p in pdf.pages]
    entries=[]
    for p in toc.xpath('.//w:p',namespaces=ns):
        parts=p.xpath('.//w:t/text()',namespaces=ns)
        if parts and parts[-1].isdigit():
            page=int(parts[-1]);label=''.join(parts[:-1]).strip()
            entries.append({'heading':label,'page':page,'found':0<page<=len(texts) and normalize(label) in texts[page-1]})
    check('cached_toc_entries_match_final_pages',len(entries)==41 and all(e['found'] for e in entries),entries)
    d=Document(OUT)
    tc=[int(re.match(r'Кесте (\d+) —',p.text)[1]) for p in d.paragraphs if re.match(r'Кесте (\d+) —',p.text)]
    fc=[int(re.match(r'Сурет (\d+) —',p.text)[1]) for p in d.paragraphs if re.match(r'Сурет (\d+) —',p.text)]
    check('tables_and_figures_sequential',tc==list(range(1,19)) and fc==list(range(1,16)),{'tables':tc,'figures':fc})
    check('all_figures_and_native_equations_retained',len(d.inline_shapes)==15 and len(xml.xpath('.//m:oMath',namespaces=ns))>=15,{'figures':len(d.inline_shapes),'equations':len(xml.xpath('.//m:oMath',namespaces=ns))})
    check('main_experiment_appendix_has_thirty_runs',len(d.tables[-2].rows)==31,len(d.tables[-2].rows))
    check('all_pdf_pages_rendered',len(pdf.pages)==50 and len(list((W/'final_render_v3').glob('page-*.png')))==50)
    citations={int(n) for p in d.paragraphs for g in re.findall(r'\[(\d+(?:;\s*\d+)*)\]',p.text) for n in g.split(';')}
    check('all_twenty_two_sources_cited',citations==set(range(1,23)),sorted(citations))
check('reference_file_untouched',sha(REF)=='3ac8d86ea6f362115eb1344ee22720468db95a526b3a4d96b55185bd434ab01f')
pres=json.loads((W/'package_preservation.json').read_text(encoding='utf-8'))
check('read_only_render_did_not_modify_docx',sha(OUT)==pres['output_sha256'])
state={'status':'PASS' if all(x['status']=='PASS' for x in checks) else 'FAIL','checks':checks,'pages':50,'output':str(OUT),'sha256':sha(OUT),'pdf_internal_qa_only':str(PDF),'models_retrained':False,'app_tests_run_in_this_document_task':False}
(W/'release_verification.json').write_text(json.dumps(state,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({k:v for k,v in state.items() if k!='checks'},ensure_ascii=False))
print('CHECKS',[(x['check'],x['status']) for x in checks])
if state['status']!='PASS':sys.exit(1)

# Canonical visual diff uses the already completed Word + canonical rasterizer output.
# Only the render callback is adapted, because this Windows bundle has no LibreOffice.
script=Path('C:/Users/ASUS/.codex/plugins/cache/openai-primary-runtime/documents/26.1123.11515/skills/documents/scripts/render_and_diff.py')
spec=importlib.util.spec_from_file_location('diff',script);diff=importlib.util.module_from_spec(spec);spec.loader.exec_module(diff)
def cached_render(unused,docx,out):
    src=W/('reference_render' if Path(docx)==REF else 'final_render_v3')
    shutil.copytree(src,out)
diff._run_render=cached_render
dest=W/'template_fidelity_final'
if not dest.exists():
    sys.argv=[str(script),str(REF),str(OUT),'--outdir',str(dest)];diff.main()
