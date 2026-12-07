"""Transplant Word-refreshed TOC and bookmarks without Word's package rewrites."""
from pathlib import Path
import copy, hashlib, json, shutil, zipfile
from lxml import etree as E
W=Path(__file__).resolve().parent;R=W.parent
REF=Path('C:/Users/ASUS/Downloads/Қарабек Дамир курсовой.docx')
OUT=R/'deliverables/Курстық_жұмыс_Baspana_үлгі_бойынша_20261125.docx'
saved=W/'word_refreshed_v2.docx';shutil.copy2(OUT,saved)
ns={'w':'http://schemas.openxmlformats.org/wordprocessingml/2006/main'};k='{'+ns['w']+'}'
with zipfile.ZipFile(REF) as source,zipfile.ZipFile(W/'edited_package.docx') as pre,zipfile.ZipFile(saved) as refreshed:
    before=E.fromstring(pre.read('word/document.xml'));after=E.fromstring(refreshed.read('word/document.xml'))
    old_control=before.xpath('.//w:sdt[.//w:instrText[contains(text(),"TOC")]]',namespaces=ns)[0]
    new_control=copy.deepcopy(after.xpath('.//w:sdt[.//w:instrText[contains(text(),"TOC")]]',namespaces=ns)[0])
    def styles(z):
        result={}
        for s in E.fromstring(z.read('word/styles.xml')).findall('w:style',ns):
            name=s.find('w:name',ns)
            if name is not None:result[s.get(k+'styleId')]=name.get(k+'val').lower()
        return result
    original_names={v:i for i,v in styles(source).items()};word_names=styles(refreshed)
    for tag in ['pStyle','rStyle','tblStyle']:
        for e in new_control.xpath('.//w:'+tag,namespaces=ns):
            name=word_names[e.get(k+'val')]
            assert name in original_names,name
            e.set(k+'val',original_names[name])
    old_control.getparent().replace(old_control,new_control)
    def text(p):return ''.join(p.xpath('.//w:t/text()',namespaces=ns))
    candidates={text(p):p for p in before.xpath('./w:body/w:p',namespaces=ns)}
    bookmarks=[]
    for p in after.xpath('./w:body/w:p',namespaces=ns):
        marks=p.xpath('./w:bookmarkStart[starts-with(@w:name,"_Toc")]',namespaces=ns)
        if not marks:continue
        dest=candidates[text(p)]
        for start in marks:
            end=p.xpath('./w:bookmarkEnd[@w:id="'+start.get(k+'id')+'"]',namespaces=ns)
            assert len(end)==1
            pos=1 if len(dest) and dest[0].tag==k+'pPr' else 0
            dest.insert(pos,copy.deepcopy(start));dest.append(copy.deepcopy(end[0]));bookmarks.append(start.get(k+'name'))
    links=new_control.xpath('.//w:hyperlink/@w:anchor',namespaces=ns)
    assert set(links)<=set(bookmarks),(set(links)-set(bookmarks))
    mutable={'word/document.xml','word/_rels/document.xml.rels','docProps/core.xml','[Content_Types].xml'}
    with zipfile.ZipFile(OUT,'w',zipfile.ZIP_DEFLATED) as result:
        for name in source.namelist():
            content=E.tostring(before,xml_declaration=True,encoding='UTF-8',standalone=True) if name=='word/document.xml' else pre.read(name) if name in mutable else source.read(name)
            result.writestr(name,content)
        for name in sorted(set(pre.namelist())-set(source.namelist())):result.writestr(name,pre.read(name))
with zipfile.ZipFile(REF) as a,zipfile.ZipFile(OUT) as b:
    changed=[n for n in a.namelist() if a.read(n)!=b.read(n)]
    assert set(changed)<=mutable
    state={'status':'PRESERVE_ONLY_PARTS_IDENTICAL','changed_parts':changed,'refreshed_toc_links':len(links),
           'heading_bookmarks':len(bookmarks),'source_sha256':hashlib.sha256(REF.read_bytes()).hexdigest(),
           'output_sha256':hashlib.sha256(OUT.read_bytes()).hexdigest()}
    (W/'package_preservation.json').write_text(json.dumps(state,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(state,ensure_ascii=False))
