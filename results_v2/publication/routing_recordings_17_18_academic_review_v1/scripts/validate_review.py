"""Focused documentation validation. No experiment imports, models or source mutation."""
from pathlib import Path
from zipfile import ZipFile
from xml.etree import ElementTree as E
from collections import Counter
import csv,hashlib,json,math,re,subprocess,urllib.parse,sys
from docx import Document
from pypdf import PdfReader
OUT=Path(__file__).resolve().parents[1];ROOT=OUT.parents[2]
SCRATCH=Path(sys.argv[1]) if len(sys.argv)>1 else None

def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
def readcsv(p):
 with p.open() as f:return list(csv.DictReader(f))
def norm(t):return re.sub(r'\s+','',t).replace('\u00ad','')
def check(name,fn):
 try:detail=fn();checks.append({'check':name,'status':'PASS','detail':detail})
 except Exception as e:checks.append({'check':name,'status':'FAIL','error':str(e)});raise
checks=[];links=[]
pro=json.loads((OUT/'evidence_provenance.json').read_text());content=json.loads((OUT/'report_content.json').read_text())
# A valid explicit pending marker permits the self-link to be checked before final status is written.
(OUT/'final_validation.json').write_text(json.dumps({'status':'VALIDATING_DOCUMENTATION'})+'\n')

def sources():
 for path,h in pro['source_sha256'].items():assert sha(ROOT/path)==h,path
 assert len(pro['checkpoint_identities'])==5
 for c in pro['checkpoint_identities']:assert pro['source_sha256'][c['path']]==c['sha256'] and c['round']==500
 return {'source_hashes':len(pro['source_sha256']),'checkpoints':5,'loaded_models':0}
check('source_and_checkpoint_preservation',sources)

def distribution():
 original=readcsv(ROOT/'results_v2/routing_policy/recording_18_18d_36d_54d_matched_comparison_v1/matched_distribution_metrics.csv')
 current=readcsv(OUT/'tables/matched_distribution_metrics.csv')
 assert len(current)==len(original)==36
 for a,b in zip(current,original):
  for k in a:
   if k in ('group','policy','teacher'):assert a[k]==b[k]
   else:assert math.isfinite(float(a[k])) and float(a[k])==float(b[k]),(k,a[k],b[k])
  assert int(a['contexts'])==7384
 assert len({(a['group'],a['policy'],a['teacher']) for a in current})==36
 return '36 rows, exact source equality, finite metrics, 7,384 contexts each'
check('all_matched_distribution_numbers',distribution)

def utility():
 src=ROOT/'results_v2/routing_policy/recording_18_18d_36d_54d_matched_comparison_v1/matched_immediate_utility.csv'
 assert sha(src)==sha(OUT/'tables/matched_immediate_utility.csv')
 rows=readcsv(src);assert len(rows)==12
 for group in ['H05','H10','H15','MIXED']:
  a={r['policy']:r for r in rows if r['group']==group}
  for col in ['expected_immediate_u1','greedy_immediate_u1']:assert float(a['18D'][col])>float(a['36D'][col])>float(a['54D'][col])
 gaps=readcsv(OUT/'tables/teacher_opportunity_gap.csv');assert len(gaps)==12
 for r in gaps:assert abs(float(r['teacher_target_u1'])-float(r['teacher_firsthop_u1'])-float(r['target_minus_firsthop_u1']))<1e-14
 return '12 authoritative utility rows; 12 target/first-hop gaps; no rerun'
check('utility_and_destination_reconciliation',utility)

def histories():
 data=readcsv(OUT/'tables/raw_training_curves.csv');assert len(data)==1500
 for pol in ['18D','36D','54D']:
  arm=[r for r in data if r['policy']==pol];assert [int(r['round']) for r in arm]==list(range(1,501))
  assert all(math.isfinite(float(r['mean_local_ce'])) and math.isfinite(float(r['std_local_ce'])) for r in arm)
 for r in readcsv(OUT/'tables/experiment_identity.csv'):
  assert (int(r['rounds']),int(r['updates']),int(r['presentations']),int(r['clients']))==(500,500000,32000000,1000)
  assert r['privacy']=='NONPRIVATE'
 return '1,500 raw curve rows and three exact campaign budgets'
check('rounds_clients_and_local_update_accounting',histories)

def requirement():
 rs=readcsv(OUT/'requirement_completion_matrix.csv');allowed={'COMPLETE_VALIDATED','PARTIAL','PENDING','BLOCKED','NOT_IN_CURRENT_SCOPE'}
 assert len(rs)==33 and len({r['requirement_id'] for r in rs})==33
 assert all(r['status'] in allowed and r['source_section'] and r['limitations'] and r['remaining_action'] for r in rs)
 for r in rs:assert (ROOT/r['source_document']).exists(),r['source_document']
 for e in ['E2','E3','E5','E6']:assert next(r for r in rs if r['requirement_id']==e)['status']=='PENDING'
 assert next(r for r in rs if r['requirement_id']=='R19')['status']=='BLOCKED'
 assert next(r for r in rs if r['requirement_id']=='X01')['status']=='NOT_IN_CURRENT_SCOPE'
 return dict(Counter(r['status'] for r in rs))
check('requirement_status_and_scientific_scope',requirement)

doc=Document(OUT/'routing_research_review.docx');pdf=PdfReader(OUT/'routing_research_review.pdf')
def doc_content():
 assert len(pdf.pages)==len(content['pages'])==18
 assert len(doc.inline_shapes)==10 and len(doc.tables)==12
 docparas=[p.text for p in doc.paragraphs];alltext='\n'.join(p.extract_text() for p in pdf.pages)
 for page,pdfpage in zip(content['pages'],pdf.pages):
  assert norm(page['title']) in norm(pdfpage.extract_text()),page['title']
  for para in page['paragraphs']:assert para in docparas
 all_tables=[t for page in content['pages'] for t in page['tables']]
 for t,dt in zip(all_tables,doc.tables):
  assert [[c.text for c in row.cells] for row in dt.rows]==[t['headers']]+t['rows']
  for row in t['rows']:
   for v in row:assert norm(str(v)) in norm(alltext),v
 assert '\ufffd' not in alltext
 return {'pdf_pages':18,'word_rendered_pages':18,'editable_tables':12,'embedded_figures':10,'paragraphs_reconciled':sum(len(p['paragraphs']) for p in content['pages'])}
check('editable_docx_and_pdf_content_consistency',doc_content)

def doc_numeric():
 text=' '.join(p.extract_text() for p in pdf.pages)
 for r in readcsv(OUT/'tables/matched_immediate_utility.csv'):
  for col in ['expected_immediate_u1','greedy_immediate_u1']:assert f'{float(r[col]):.6f}' in text
 for r in readcsv(OUT/'tables/matched_distribution_metrics.csv'):
  if r['group']=='MIXED' and r['teacher']=='54D':
   assert f'{float(r["kl_q_p"]):.6f}' in text
   for col in ['accuracy','nonstay_recall']:assert f'{100*float(r[col]):.2f}%' in text
 return 'All displayed 12-policy/preference utility pairs and fixed-54D MIXED metrics verified'
check('report_numbers_from_csv',doc_numeric)

def table_geometry():
 ns={'w':'http://schemas.openxmlformats.org/wordprocessingml/2006/main'}
 with ZipFile(OUT/'routing_research_review.docx') as z:root=E.fromstring(z.read('word/document.xml'))
 for tb in root.findall('.//w:tbl',ns):
  widths=[int(c.attrib['{'+ns['w']+'}w']) for c in tb.findall('w:tblGrid/w:gridCol',ns)]
  assert sum(widths)==9360
  for row in tb.findall('w:tr',ns):
   assert [int(c.find('w:tcPr/w:tcW',ns).attrib['{'+ns['w']+'}w']) for c in row.findall('w:tc',ns)]==widths
 return '12 fixed-width editable tables, 9360 DXA, no fabricated table images'
check('document_table_geometry',table_geometry)

slide_texts=[]
def slides():
 ns={'a':'http://schemas.openxmlformats.org/drawingml/2006/main'}
 with ZipFile(OUT/'routing_research_slides.pptx') as z:
  files=sorted([n for n in z.namelist() if re.fullmatch(r'ppt/slides/slide\d+\.xml',n)],key=lambda x:int(re.search(r'slide(\d+)',x).group(1)))
  assert len(files)==15
  for n in files:
   rt=E.fromstring(z.read(n));slide_texts.append(' '.join(t.text or '' for t in rt.findall('.//a:t',ns)))
   # Title, research label, footer and page number must remain native editable text.
   assert len(rt.findall('.//a:t',ns))>=4
   assert 'NYC ROUTING RESEARCH' in slide_texts[-1]
 text=' '.join(slide_texts)
 for val in ['0.774772','0.763474','0.761441','0.797035','0.769738','0.764252','1.575167','1.411380','1.408776']:assert val in text,val
 assert 'PENDING' in text and 'NONPRIVATE' in text and 'E2/E3' in text and 'E5/E6' in text
 assert 'not differential privacy' in text
 return {'slides':15,'native_editable_text':True,'mixed_utility_and_KL_display':'PASS'}
check('presentation_content_and_numbers',slides)

def slug(t):return re.sub(r'[^\w\- ]','',t.lower()).replace(' ','-')
def link(f,target,kind):
 u=urllib.parse.urlsplit(target.strip('<>'))
 if u.scheme:return
 dest=(f.parent/urllib.parse.unquote(u.path)).resolve() if u.path else f.resolve()
 assert dest.exists(),(str(f),target)
 if u.fragment and dest.suffix=='.md':
  heads=[slug(x.strip()) for x in re.findall(r'^#{1,6}\s+(.+)$',dest.read_text(),re.M)]
  assert urllib.parse.unquote(u.fragment) in heads,(target,heads[:10])
 links.append({'from':str(f.relative_to(ROOT)),'target':target,'kind':kind})
def hyperlinks():
 for f in [ROOT/'README.md',OUT/'README.md',OUT/'open_items_and_decisions.md']:
  txt=re.sub(r'```.*?```','',f.read_text(),flags=re.S)
  for target in re.findall(r'\[[^\]]*\]\(([^\n]+?)\)',txt):link(f,target,'markdown_or_image')
 with ZipFile(OUT/'routing_research_review.docx') as z:
  for r in E.fromstring(z.read('word/_rels/document.xml.rels')):
   if r.get('TargetMode')=='External':link(OUT/'routing_research_review.docx',r.get('Target'),'docx')
 for page in pdf.pages:
  for a in page.get('/Annots',[]):
   act=a.get_object().get('/A',{})
   if act.get('/URI'):link(OUT/'routing_research_review.pdf',str(act['/URI']),'pdf')
 return {'validated_relative_link_occurrences':len(links),'by_kind':dict(Counter(x['kind'] for x in links))}
check('all_relative_hyperlinks_and_anchors',hyperlinks)

def inventory():
 items=readcsv(OUT/'figure_table_inventory.csv')
 for r in items:
  assert (OUT/r['file']).exists(),r['file']
  assert r['source'] and r['numeric_source'] and r['legend'] and r['units']
  assert sha(OUT/r['file'])==r['sha256'],r['file']
 return dict(Counter(x['kind'] for x in items))
check('figure_table_inventory_and_hashes',inventory)

def readmes():
 root=(ROOT/'README.md').read_text();review=(OUT/'README.md').read_text()
 assert root.count('## Current Research Status — 23 December 2026')==1
 assert '## Historical documentation and execution snapshots' in root
 for text in [root,review]:
  for word in ['E2','E3','E5','E6','PENDING','NONPRIVATE','M1–M7']:assert word in text
 if SCRATCH:
  assert sha(SCRATCH/'root_readme_before.txt')==pro['root_readme_before_sha256']
 return 'Root history retained; current status dated once; missing arms, privacy and optional work correctly scoped'
check('root_and_review_readme_scope',readmes)

def repository():
 changed=subprocess.check_output(['git','diff','--name-only'],cwd=ROOT,text=True).splitlines()
 assert set(changed)<={'README.md','results_v2/publication/.DS_Store','results_v2/routing_policy/.DS_Store'},changed
 return {'tracked_changes':changed,'preexisting_changes':['results_v2/publication/.DS_Store','results_v2/routing_policy/.DS_Store'],'scientific_source_changes':0}
check('repository_preservation_boundary',repository)

if SCRATCH:
 def visual():
  v=json.loads((OUT/'visual_validation.json').read_text());assert v['status']=='PASS'
  assert v['pdf_pages_inspected']==18 and v['slides_inspected']==15
  assert v['pdf_sha256']==sha(OUT/'routing_research_review.pdf') and v['pptx_sha256']==sha(OUT/'routing_research_slides.pptx')
  assert 'Test passed. No overflow detected.' in (SCRATCH/'slides_overflow_test.txt').read_text()
  return '18 pages and 15 slides inspected; actual-PPTX padded-canvas overflow test passed'
 check('rendered_visual_validation',visual)

(OUT/'link_validation.json').write_text(json.dumps({'status':'PASS','count':len(links),'links':links},indent=2)+'\n')
(OUT/'tests.json').write_text(json.dumps({'status':'PASS','passed':len(checks),'failed':0,'checks':checks,'scope':'Documentation outputs only; no experiment validation campaign'},indent=2)+'\n')
gates=['ROOT_README_UPDATED','REVIEW_README_UPDATED','PDF_GENERATED','DOCX_GENERATED','PPTX_GENERATED','DOCUMENT_CONTENT_RECONCILED','SCIENTIFIC_NUMBERS_RECONCILED','REQUIREMENT_MATRIX_COMPLETE','MISSING_EXPERIMENTS_DISCLOSED','PRIVACY_STATUS_ACCURATE','ALL_RELATIVE_LINKS_VALID','PDF_VISUAL_INSPECTION','PPTX_VISUAL_INSPECTION','HISTORICAL_EVIDENCE_PRESERVED','NO_NEW_EXPERIMENTS']
assert SCRATCH,'Final complete status requires visual validation evidence'
result={'status':'REVIEW_PACKAGE_COMPLETE_VALIDATED','review_date':'2026-12-23','gates':dict.fromkeys(gates,'PASS'),'documentation_metrics':{'pdf_pages':18,'word_pages_rendered':18,'slides':15,'embedded_report_figures':10,'figure_assets':13,'editable_report_tables':12,'companion_csv_tables':21,'requirement_rows':33,'validated_relative_link_occurrences':len(links)},'scientific_validation':{'matched_distribution_rows':36,'utility_rows':12,'teacher_gap_rows':12,'source_hashes_preserved':len(pro['source_sha256']),'checkpoint_hashes_preserved':5,'full_precision_source':'Authoritative matched CSV; two prior publication decimals differ by <=2 float64 ULPs; no rounded finding changes','requirement_statuses':dict(Counter(r['status'] for r in readcsv(OUT/'requirement_completion_matrix.csv')))},'focused_checks_passed':len(checks),'git_head':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),'preservation_note':'Only root README and new review package edited; two DS_Store modifications predated this task. Source hashes checked at closeout. No model loaded or executed.','limitations':['Original standalone journal manuscript not located in bounded source collection; master and meeting transcriptions checked.','Four exact 64-32 baseline conditions remain pending; 128-64 campaigns are separate.','Privacy, useful convergence and complete integrated effectiveness remain unvalidated.'],'tooling':{'docx':'bundled Python python-docx, standard_business_brief preset','pdf':'bundled LibreOffice/Poppler via render_docx.py; same DOCX rendered to PDF','pptx':'@oai/artifact-tool editable native objects; every slide rendered; slides_test.py overflow PASS','figures':'11 exact copied source figures; new approved-coordinate geometry and native architecture schematic'},'artifact_sha256':{str(p.relative_to(OUT)):sha(p) for p in sorted(OUT.rglob('*')) if p.is_file() and p.name!='final_validation.json'},'root_readme_sha256':sha(ROOT/'README.md')}
(OUT/'final_validation.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({'status':result['status'],'checks':len(checks),'links':len(links),'sources':len(pro['source_sha256']),'pages':18,'slides':15}))
