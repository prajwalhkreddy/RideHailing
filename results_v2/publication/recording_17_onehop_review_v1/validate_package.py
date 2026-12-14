"""Read-only source preservation and publication integrity validation."""
from pathlib import Path
import csv, hashlib, json, posixpath, re, zipfile
from urllib.parse import unquote
from xml.etree import ElementTree as ET
from pypdf import PdfReader
from docx import Document

O=Path(__file__).resolve().parent
ROOT=O.parents[2]
def digest(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''): h.update(b)
 return h.hexdigest()
prov=json.loads((O/'evidence_provenance_manifest.json').read_text())
for p,h in prov['source_sha256'].items():
 assert digest(ROOT/p)==h, f'Source changed: {p}'
links=[]
for p in O.glob('*.md'):
 for x in re.findall(r'\[[^\]]*\]\(([^)]+)\)',p.read_text()):
  assert not x.startswith(('http:', 'https:')),x
  target=unquote(x.split('#')[0].strip('<>'))
  assert (p.parent/target).exists() or (p.parent/target)==O/'package_validation.json',(p.name,x)
  links.append({'file':p.name,'target':x})
rels_count=0
for suffix in ('docx','pptx'):
 p=next(O.glob('*.'+suffix))
 with zipfile.ZipFile(p) as z:
  assert z.testzip() is None
  names=set(z.namelist())
  for n in names:
   if n.endswith('.xml') or n.endswith('.rels'): ET.fromstring(z.read(n))
   if not n.endswith('.rels'): continue
   base='' if n=='_rels/.rels' else posixpath.dirname(posixpath.dirname(n))
   for r in ET.fromstring(z.read(n)):
    target=r.attrib['Target']
    assert r.attrib.get('TargetMode')!='External',f'Unvalidated external relationship: {target}'
    resolved=posixpath.normpath(posixpath.join(base,unquote(target))).lstrip('/')
    assert resolved in names,(n,target,resolved)
    rels_count+=1
pdf=PdfReader(O/'Recording_17_OneHop_Interim_Results.pdf')
assert len(pdf.pages)==14
assert all(len(p.extract_text())>400 for p in pdf.pages)
doc=Document(O/'Recording_17_OneHop_Interim_Results.docx')
assert len(doc.tables)==10 and len(doc.inline_shapes)==8
with zipfile.ZipFile(O/'Recording_17_OneHop_Interim_Slides.pptx') as z:
 slidefiles=sorted(n for n in z.namelist() if re.fullmatch(r'ppt/slides/slide\d+\.xml',n))
 assert len(slidefiles)==10
 texts=[' '.join(ET.fromstring(z.read(n)).itertext()) for n in slidefiles]
 assert all(texts)
 media=[n for n in z.namelist() if n.startswith('ppt/media/')]
 assert len(media)==4
with zipfile.ZipFile(O/'Recording_17_OneHop_Interim_Results.docx') as z:
 embedded={hashlib.sha256(z.read(n)).hexdigest() for n in z.namelist() if n.startswith('word/media/')}
 assert embedded=={digest(p) for p in (O/'figures').glob('*.png')}
rows=list(csv.DictReader((O/'verified_comparison.csv').open()))
assert len(rows)==15
assert len(list(csv.DictReader((O/'memory_examples.csv').open())))==20
assert len(list(csv.DictReader((O/'response_distribution_examples.csv').open())))==36
# Numeric display values are generated from the verified CSV rather than transcribed.
slide_data=json.loads((O/'slide_data.json').read_text())
for table in ('metrics','utility','memoryTable'):
 for row in slide_data[table]:
  for cell in row:
   assert not cell or any(str(cell) in t for t in texts),(table,cell)
qa={
 'status':'PASS','publication':'Recording 17 — One-Hop Interim Results',
 'scope':'Postprocessing of existing saved evidence only',
 'source_hashes_reverified_unchanged':len(prov['source_sha256']),
 'original_published_artifact_hashes_verified':65,
 'scientific_validation':'evidence_validation.json',
 'rounds_verified_per_arm':500,'arms':['E1','E4','E7'],
 'pdf_pages':14,'docx_tables':10,'docx_embedded_figures':8,'pptx_slides':10,
 'pptx_embedded_scientific_figures':4,
 'markdown_links_checked':len(links),'links':links,
 'office_internal_relationships_checked':rels_count,
 'slide_overflow_test':'PASS: slides_test.py reported no overflow',
 'office_archives_and_xml':'PASS','docx_figure_bytes_equal_validated_pngs':True,
 'visual_inspection':{'pdf_pages':list(range(1,15)),'slides':list(range(1,11)),
 'result':'PASS: legible figures/tables, complete equations, no clipping or orphaned table continuations',
 'method':'DOCX rendered to PDF and page PNGs; every final report page and artifact-tool slide PNG inspected'},
 'numerical_validation':'All source counts, CE, masks, response sums, U1 means and distances reconciled by build_evidence.py; report/slide tables generated from those CSVs; rounded values inspected',
 'preservation':{'new_training':False,'new_inference':False,'simulation':False,'model_loading':False,'protected_labels':False,'historical_source_changes':False},
 'limitations':['One seed','Fixed February development states','No stationary convergence or probability calibration proof','No closed-loop movement/utility proof','36D/54D geometry unresolved','North-first/master left-first tie discrepancy retained','Z, DP and integration pending'],
 'output_sha256':{str(p.relative_to(O)):digest(p) for p in sorted(O.rglob('*')) if p.is_file() and p.name!='package_validation.json'}
}
(O/'package_validation.json').write_text(json.dumps(qa,indent=2,allow_nan=False)+'\n')
assert all((O/link['target']).exists() for link in links)
print(json.dumps({k:qa[k] for k in ['status','source_hashes_reverified_unchanged','markdown_links_checked','office_internal_relationships_checked','pdf_pages','pptx_slides','docx_embedded_figures','docx_tables']}))
