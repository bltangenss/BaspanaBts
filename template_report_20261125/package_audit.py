from pathlib import Path
from zipfile import ZipFile
from lxml import etree as E
import hashlib
R=Path(__file__).resolve().parent.parent
ns={'w':'http://schemas.openxmlformats.org/wordprocessingml/2006/main','r':'http://schemas.openxmlformats.org/package/2006/relationships'}
k='{'+ns['w']+'}'
a=ZipFile(R/'template_report_20261125/edited_package.docx')
b=ZipFile(R/'deliverables/Курстық_жұмыс_Baspana_үлгі_бойынша_20261125.docx')
sa=E.fromstring(a.read('word/styles.xml'));sb=E.fromstring(b.read('word/styles.xml'))
old={s.get(k+'styleId'):s for s in sa.findall('w:style',ns)}
for s in sb.findall('w:style',ns):
    if s.get(k+'styleId') not in old:print('NEWSTYLE',s.get(k+'styleId'),E.tostring(s,encoding='unicode')[:500])
print('STYLES_USED',set(E.fromstring(b.read('word/document.xml')).xpath('.//w:pStyle/@w:val',namespaces=ns)))
hashes={hashlib.sha256(a.read(n)).hexdigest():n for n in a.namelist() if n.startswith('word/media/')}
for r in E.fromstring(b.read('word/_rels/document.xml.rels')):
    if r.get('Type').endswith('/image'):
        p='word/'+r.get('Target');h=hashlib.sha256(b.read(p)).hexdigest()
        print('IMG',r.get('Id'),p,hashes.get(h,'UNMATCHED'))
    else:print('REL',r.attrib)
