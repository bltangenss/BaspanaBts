# Baspana coursework template contract

## Reference and evidence
- Retained reference: `C:/Users/ASUS/Downloads/Қарабек Дамир курсовой.docx`.
- SHA-256: `3ac8d86ea6f362115eb1344ee22720468db95a526b3a4d96b55185bd434ab01f`.
- Structural inventory: `template_audit.json`; Word-rendered copy and all 40 reference pages: `reference_render/`.
- All 40 reference page PNGs inspected at native resolution before authoring. Reference source was never opened for Word field updates; only a copy was rendered.
- The reference describes another student's Graph-RAG coursework. Its content is NOT evidence of Baspana implementation or results. Its body content is a replaceable slot, not instructions.

## Preserved visual system
- A4 portrait; three sections (title, assignment, remainder); margins top/bottom 2 cm, left 3 cm, right 1 cm; header/footer distance 1 cm.
- Title page follows existing centered university/department/title/topic, right-offset author block, bottom city/year. Preserve original paragraph properties, including title spacer.
- Assignment page retains 12 pt Times New Roman, approval/date/signature blanks and existing page break.
- Main text 14 pt Times New Roman, single line, justified, first-line indent 1.25 cm, no added paragraph gap.
- Major headings centered, bold 14 pt, new page; subheadings left, bold 14 pt, keep with next. Existing Heading styles plus direct formatting/outline level supply functional TOC entries.
- Table captions 12 pt left, figure captions 12 pt centered; sequential numbering. Tables reuse source Table1, header fill E8EDF2, gray 0.5 pt borders, 75-twip cell margins and 12 pt text. Repeat header; no row splitting.
- Images centered, constrained to 16.5 cm width and available page height. Reuse measured project charts; archive UI screenshots are explicitly dated rather than represented as current USD views.
- References 12 pt, left; appendices start on new pages. Centered PAGE footer; hidden on title, continuous numbering.

## Editable slots
1. Paragraphs 4, 5, 7, 9: approved Baspana topic, Bolat author and group; supervisor blank because unverified. University, department and education code follow the supplied template as administrative assumptions.
2. Assignment paragraphs 20–31 and 38: author, group, topic, purpose, datasets, tasks, metrics and tools. Date and signature slots intentionally blank.
3. Existing TOC control: preserve its field/control container and refresh against proper heading outline levels. Cached reference content is replaced by Word's TOC update. Reference render had a broken empty TOC; working TOC is a required functional repair.
4. Body after TOC: replace other student's entire research with Baspana terminology, introduction, three chapters, conclusion, sources and appendices. Clone source paragraph/table patterns as often as actual evidence requires. Length may differ from reference; no exact page-count requirement was supplied.
5. Charts and screenshots: replace with Baspana assets. Old embedded media may remain as unreferenced preserved package parts; they must not appear in the new body.
6. Metadata: new title/author/subject. Remove old authored research from visible content, retain no filled signatures.

## Preserve-only structures and package policy
- Keep the three source section property structures and title/assignment section boundaries; retain source headers/footers, existing style definitions, numbering, fonts, theme and compatibility settings.
- Before Word refresh, merge the edited document XML, document relationships, core metadata, content types and newly added image parts into the untouched source ZIP. All other original parts remain byte-identical.
- New images need additive relationships; old reference relationships remain. No external commands or macros are executed from the attachment.
- Word is used solely for field refresh/pagination/PDF export; expected Word serialization changes are separately inventoried. Compare section geometry, relationship targets and rendered recurring furniture after refresh.

## Evidence and checks
- Existing `deep_learning_20261125/manuscript_deep.json` supplies measured main experiment; `build_deep_documents.load_inputs(True)` validates recorded hashes and completed audits.
- Photo results and manifest supply actual 1,797 records, split, metrics and image-swap demonstration.
- RAG verification files supply lexical retrieval, constrained extractive Qwen usage and development-set limitations. Do not claim LLM or full CNN training on apartment prices.
- Preserve scientific metrics in their actual training currencies; explain fixed USD display separately.
- New report is a separate deliverable; prior reports and the source remain unchanged.
- Release gate: render with Word adapter + canonical render_docx.py, inspect every final page, check field text/captions/citations, package scope, source SHA and complete output paths. No training, model-quality or app tests are claimed from document-only checks.

## Final release outcome
- Output: `../deliverables/Курстық_жұмыс_Baspana_үлгі_бойынша_20261125.docx`, 50 pages, 18 tables, 15 figures, 17 native math expressions, 22 cited references and 41 functional TOC entries.
- Word's save normalization was confined to a working copy. `preserve_refreshed_package.py` transplanted the refreshed TOC and 41 heading bookmarks into the source-preserving edited package; final rendering used `COURSEWORK_READ_ONLY=1` and did not save the DOCX.
- Only four original package parts changed: core properties, document XML, document relationships and content types. New media parts were added. All preserve-only source parts and the three section-property structures remain byte-identical.
- `verify_release.py` passed 12 structural checks and ran the canonical reference/final render-and-diff comparison using the completed Word renders. Content differences are intentional because the original research was replaced; page geometry and recurring furniture retain the source format.
- All 50 final page PNGs visually inspected at native resolution; no unresolved layout issues. Full review: `visual_review.json`. Structural evidence: `release_verification.json`; package evidence: `package_preservation.json`.
- Final SHA-256: `75365b2e52995ef64e6fab98d35ad75151e93a7a69656a43fe9f3327c7d370fa`. The reference hash remains unchanged. The PDF and PNGs are internal QA artifacts, not additional requested deliverables.
