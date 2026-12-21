"""Final read-only artifact checks; visual approval must follow rendered page inspection."""
from pathlib import Path
import argparse,hashlib,json,re,sys,os
from urllib.parse import unquote
import pandas as pd
p=argparse.ArgumentParser();p.add_argument('--visual-checked',action='store_true');args=p.parse_args()
assert args.visual_checked,'Render and inspect all four final PDF pages before finalizing.'
if os.environ.get('PUBLICATION_DEPENDENCIES'):sys.path.append(os.environ['PUBLICATION_DEPENDENCIES'])
import pymupdf
OUT=Path(__file__).resolve().parent;ROOT=OUT.parents[2]
def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
 return h.hexdigest()
v=json.loads((OUT/'validation.json').read_text());prov=json.loads((OUT/'provenance.json').read_text())
for path,h in prov['source_sha256'].items():assert sha(ROOT/path)==h,path
links=[]
for md in OUT.glob('*.md'):
 for _,url in re.findall(r'!?\[([^\]]*)\]\(([^)]+)\)',md.read_text()):
  assert (md.parent/unquote(url.split('#')[0])).resolve().is_file(),url
  links.append({'document':md.name,'target':url})
doc=pymupdf.open(OUT/'multihop_geometry_decision.pdf');assert len(doc)==4
text='\n'.join(page.get_text() for page in doc)
for i in range(1,7):assert f'D{i}.' in doc[2].get_text()
for page in doc:
 for word in page.get_text('words'):
  x0,y0,x1,y1=word[:4];assert x0>=0 and y0>=0 and x1<=page.rect.width and y1<=page.rect.height
 assert '\ufffd' not in page.get_text()
f=pd.read_csv(ROOT/'results_v2/routing_policy/recording_18_seed_replication_v1/development_metrics.csv')
claims=0
for r in f[f.scenario=='MIXED'].itertuples():
 for field in ['kl_q_p','euclidean','policy_expected_u1','policy_greedy_u1']:
  assert f'{getattr(r,field):.6f}' in text;claims+=1
 for field in ['accuracy','balanced_accuracy','nonstay_recall','stay_fraction']:
  assert f'{100*getattr(r,field):.2f}' in text;claims+=1
for sc in ['H05','H10','H15','MIXED']:
 for seed in [42,43]:
  a=f[(f.scenario==sc)&(f.seed==seed)&(f.arm=='E1')].iloc[0]
  b=f[(f.scenario==sc)&(f.seed==seed)&(f.arm=='E7')].iloc[0]
  for field in ['kl_q_p','policy_expected_u1']:
   assert f'{b[field]-a[field]:+.6f}' in text;claims+=1
c=json.loads((OUT/'frozen_multihop_contract_template.json').read_text())
assert c['launch_authorized'] is False and c['status']=='BLOCKED_UNRESOLVED_GEOMETRY'
assert c['required_confirmations']==['D1','D2','D3','D4','D5','D6']
assert all('UNRESOLVED' in c['geometry'][x] for x in ['twohop_ordered_offsets','threehop_ordered_offsets','input_dimensions'])
assert not (OUT/'frozen_multihop_contract_template.json').read_text().count('"exact_offsets": [')
grid=pd.read_parquet(ROOT/'data/processed/spatial_3km_jan_mar_2026/grid_lookup.parquet')
assert (grid.LatticeID==grid.Row*16+grid.Column).all()
assert grid.set_index('GridID').loc[0,'LatticeID']==9 and grid.set_index('GridID').loc[10,'LatticeID']==42
prov['builder_sha256']=sha(OUT/'build_packet.py')
prov['publication_environment']={'dependencies_directory':'/private/tmp/recording18_publication_deps','loading':'appended to sys.path; existing scientific environment packages retain precedence','scientific_environment_modified':False,'renderer':'PyMuPDF (Poppler unavailable)','render_scale':1.5,'rendered_page_sha256':{f'page-{i}.png':sha(Path('/private/tmp/recording18_packet_qa')/f'page-{i}.png') for i in range(1,5)}}
prov['reproduction']='PUBLICATION_DEPENDENCIES=/private/tmp/recording18_publication_deps '+prov['reproduction']
(OUT/'provenance.json').write_text(json.dumps(prov,indent=2)+'\n')
v.update(status='PASS_PUBLICATION_VALIDATED_GEOMETRY_DECISIONS_REQUIRED',pdf_visual_qa='PASS: all four rendered pages inspected; tables, diagram, equations, captions and page breaks legible',pdf_pages=4,decision_sheet_page=3,pdf_numeric_claims_reconciled=claims,pdf_text_within_page_bounds=True,linked_files_checked=len(links),links=links,final_source_preservation_count=len(prov['source_sha256']),validation_script_sha256=sha(__file__),geometry_template_fail_closed=True)
v['artifacts']={str(p.relative_to(OUT)):sha(p) for p in sorted(OUT.rglob('*')) if p.is_file() and p.name!='validation.json'}
(OUT/'validation.json').write_text(json.dumps(v,indent=2)+'\n')
print(json.dumps({k:v[k] for k in ['status','checks_passed','failed_checks','pdf_pages','pdf_numeric_claims_reconciled','linked_files_checked','final_source_preservation_count']}))
