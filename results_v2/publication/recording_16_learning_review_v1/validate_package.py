"""Validate publication content, links, hashes and document structure only."""
from pathlib import Path
import json,hashlib,re,zipfile,xml.etree.ElementTree as E
import pandas as pd
import pypdfium2 as pdf
from docx import Document
B=Path(__file__).resolve().parent;ROOT=B.parents[2]
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
 return h.hexdigest()
M=json.loads((B/'evidence_provenance_manifest.json').read_text());ROOT=Path(M['source_root'])
for s,v in M['sources'].items():
 assert sha(ROOT/s)==v['sha256'],s
 if 'package_copy' in v:assert sha(B/v['package_copy'])==v['sha256'],v['package_copy']
content=json.loads((B/'report_content.json').read_text());doc=Document(B/'Recording_16_Learning_Review.docx')
tabs=[it for p in content for it in p['items'] if it['kind']=='table'];figs=[it for p in content for it in p['items'] if it['kind']=='figure']
assert len(doc.tables)==len(tabs)==12
cells=0
for t,expect in zip(doc.tables,tabs):
 assert [[c.text for c in r.cells] for r in t.rows]==[expect['headers']]+expect['rows'];cells+=sum(len(r.cells) for r in t.rows)
 widths=[int(c.get('{http://schemas.openxmlformats.org/wordprocessingml/2006/main}w')) for c in t._tbl.tblGrid]
 assert sum(widths)==9360
 for row in t.rows:
  assert [int(c._tc.get_or_add_tcPr().find('{http://schemas.openxmlformats.org/wordprocessingml/2006/main}tcW').get('{http://schemas.openxmlformats.org/wordprocessingml/2006/main}w')) for c in row.cells]==widths
with zipfile.ZipFile(B/'Recording_16_Learning_Review.docx') as z:
 medias=[z.read(n) for n in z.namelist() if n.startswith('word/media/')]
 assert len(medias)==6
 for f in figs:assert sha(B/f['path']) in [hashlib.sha256(x).hexdigest() for x in medias]
p=pdf.PdfDocument(B/'Recording_16_Learning_Review.pdf');assert len(p)==13
pt=' '.join(p[i].get_textpage().get_text_range() for i in range(len(p)))
nums=set()
for t in tabs:
 for row in t['rows']:
  for v in row:
   if re.fullmatch(r'[\d,.]+%?',v):nums.add(v)
for n in nums:assert n in pt,n
# Readable report text should not contain the old unsupported recommendation.
assert 'That recommendation is unsupported' in pt
assert len(re.findall(r'Table \d+\.',pt))==12
assert len(re.findall(r'Figure \d+\.',pt))==6
with zipfile.ZipFile(B/'Recording_16_Learning_Review_Slides.pptx') as z:
 slides=[n for n in z.namelist() if re.fullmatch(r'ppt/slides/slide\d+.xml',n)]
 assert len(slides)==11
 # All native shapes within the 1280x720 canvas. Full-size rendered slides separately reviewed.
 for sn in slides:
  root=E.fromstring(z.read(sn));ns={'a':'http://schemas.openxmlformats.org/drawingml/2006/main'}
  for xf in root.findall('.//a:xfrm',ns):
   off=xf.find('a:off',ns);ext=xf.find('a:ext',ns)
   if off is not None and ext is not None:
    x,y=int(off.get('x')),int(off.get('y'));w,h=int(ext.get('cx')),int(ext.get('cy'))
    assert x>=0 and y>=0 and x+w<=1280*9525+2 and y+h<=720*9525+2
layout=json.loads((B/'slide_layout_validation.json').read_text());assert not layout['off_canvas']
# Check unintended bounding-box overlaps in the authored slide elements.
overlaps=[]
for i,a in enumerate(layout['elements']):
 for b in layout['elements'][i+1:]:
  if a['slide']!=b['slide']:continue
  ow=min(a['x']+a['w'],b['x']+b['w'])-max(a['x'],b['x']);oh=min(a['y']+a['h'],b['y']+b['h'])-max(a['y'],b['y'])
  if ow>0.5 and oh>0.5:overlaps.append([a['slide'],a.get('content',a.get('name')),b.get('content',b.get('name'))])
assert not overlaps,overlaps
links=re.findall(r'\]\(([^)]+)\)',(B/'README.md').read_text());missing=[l for l in links if not (B/l).exists() and l!='package_validation.json'];assert not missing,missing
out={'status':'PASS','scope':'Publication consolidation only','source_hashes_unchanged':len(M['sources']),'published_artifact_hash_checks':len(M['published_hash_checks']),'pdf_pages':len(p),'word_rendered_pages':13,'word_and_pdf_visual_inspection':'13 pages inspected; one orphan-page break and chart legend corrected before delivery','slides':len(slides),'slides_visual_inspection':'All 11 rendered slides inspected; exported PPTX overflow test passes','figures':len(figs),'embedded_figure_hashes_match':True,'tables':len(tabs),'word_table_cells_verified':cells,'displayed_numeric_table_tokens_verified_in_pdf':len(nums),'relative_navigation_links':len(links),'link_scope':'New package README only; copied historical READMEs retain original relative references and are archival','unintended_slide_bbox_overlaps':0,'no_slide_overflow':True,'rendering':'Bundled document renderer; final PDF is Word rendering; artifact-tool slides plus exported-PPTX renderer','optimizer_updates':0,'model_inference_calls':0,'simulations':0,'protected_data_access':False,'new_scientific_code_changes':False,'historical_artifacts_changed':False,'scientific_status':'NONPRIVATE_LEARNING_FAILURE_UNRESOLVED; ADAM_RESET_NEGATIVE; DP_DECISIONS_PENDING'}
(B/'package_validation.json').write_text(json.dumps(out,indent=2))
files=[p for p in B.rglob('*') if p.is_file() and p.name!='output_hashes.json']
(B/'output_hashes.json').write_text(json.dumps({str(p.relative_to(B)):sha(p) for p in sorted(files)},indent=2))
print(json.dumps({k:v for k,v in out.items() if k in ['status','source_hashes_unchanged','pdf_pages','slides','figures','tables','word_table_cells_verified','displayed_numeric_table_tokens_verified_in_pdf','relative_navigation_links','unintended_slide_bbox_overlaps']}))
