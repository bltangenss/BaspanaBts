from pathlib import Path
import json
from docx import Document
from lxml import etree
R=Path(__file__).resolve().parent.parent
d=Document('C:/Users/ASUS/Downloads/Қарабек Дамир курсовой.docx')
for i,p in enumerate(d.paragraphs):
    if p._p.xpath('.//w:sectPr') or i<43:
        print(i,repr(p.text), 'SECTION' if p._p.xpath('.//w:sectPr') else '')
print('TABLE PROPS',etree.tostring(d.tables[0]._tbl,encoding='unicode')[:5000])
m=json.loads((R/'deep_learning_20261125/manuscript_deep.json').read_text(encoding='utf-8'))
for i in [0,14,15,16,25,26]:
    print('SECTION',i,m['sections'][i]['heading'])
    for s in m['sections'][i]['paragraphs']:print(s)
print('REF ORDER',m['references_order'])
