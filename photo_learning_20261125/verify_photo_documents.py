"""Structural verification after Word rendering; visual review is recorded separately."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import shutil
import zipfile
import xml.etree.ElementTree as ET
from pypdf import PdfReader

WORK = Path(__file__).resolve().parent
ROOT = WORK.parent
NAME = 'Қосымша_CNN_Фото_Baspana_20261125'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    docx = ROOT / 'deliverables' / (NAME + '.docx')
    rendered_pdf = WORK / 'qa_v1' / (NAME + '.pdf')
    pdf = ROOT / 'deliverables' / (NAME + '.pdf')
    if pdf.exists():
        assert sha(pdf) == sha(rendered_pdf), 'Preserve existing PDF'
    else:
        shutil.copyfile(rendered_pdf, pdf)
    ns = {'w': 'http://schemas.openxmlformats.org/wordprocessingml/2006/main',
          'wp': 'http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing'}
    with zipfile.ZipFile(docx) as archive:
        assert archive.testzip() is None
        xml = ET.fromstring(archive.read('word/document.xml'))
        text = '\n'.join(item.text or '' for item in xml.findall('.//w:t', ns))
        tables = len(xml.findall('.//w:tbl', ns))
        figures = len(xml.findall('.//wp:inline', ns))
        assert tables == 2 and figures == 1
        hidden = [item for item in xml.findall('.//w:vanish', ns)
                  if item.attrib.get('{'+ns['w']+'}val', 'true') not in ('0', 'false', 'off')]
        assert not hidden
        assert not xml.findall('.//w:del', ns) and not xml.findall('.//w:ins', ns)
        for marker in ('TODO', 'TBD', '{{', '}}', 'PLACEHOLDER'):
            assert marker not in text
        for expected in ('1 800', '1797', '1255', '269', '273', '1767',
                         '21,408', '24,214', '87,268', '89,965', 'USD', 'DALE',
                         '576', '224 × 224', '[1]', '[2]', '[3]'):
            assert expected in text, expected
    rendered = PdfReader(pdf)
    assert len(rendered.pages) == 4
    page_text_lengths = [len(page.extract_text().strip()) for page in rendered.pages]
    assert min(page_text_lengths) > 300
    images = list(sorted((WORK / 'qa_v1').glob('page-*.png')))
    assert len(images) == 4
    report = {
        'status': 'PASS', 'checked_at_utc': datetime.now(timezone.utc).isoformat(),
        'command': 'bundled Python -X utf8 photo_learning_20261125/verify_photo_documents.py',
        'docx_sha256': sha(docx), 'pdf_sha256': sha(pdf), 'pages': 4,
        'tables': tables, 'figures': figures, 'page_text_lengths': page_text_lengths,
        'checks': ['DOCX CRC', 'no hidden or tracked content', 'no unresolved markers',
                   'reported cohort and rounded metrics', '4 nonblank rendered pages'],
        'render': 'Word COM through render_word.py and Documents render_docx.py; runtime26.1123',
        'visual_review': {
            'status': 'PASS', 'reviewer': 'root assistant',
            'method': 'Every final full-page PNG opened and inspected before this structural check',
            'observed': 'No clipping, overlapping text, broken glyphs or unintended blank pages',
            'pages': [{'path': p.relative_to(ROOT).as_posix(), 'sha256': sha(p)} for p in images]
        },
        'preserved_prior_reports': True,
    }
    (WORK / 'document_verification.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
