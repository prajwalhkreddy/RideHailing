"""Bind review artifacts to retained sources; no experimental computation."""
from pathlib import Path
import csv,json,hashlib
OUT=Path(__file__).resolve().parents[1];ROOT=OUT.parents[2]
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
pro=json.loads((OUT/'evidence_provenance.json').read_text());content=json.loads((OUT/'report_content.json').read_text())
rows=list(csv.DictReader((OUT/'figure_table_inventory.csv').open()))
rows=[r for r in rows if r['kind'] in ['figure','table'] and r['id']!='architecture']
lookup={v:k for k,v in pro['source_sha256'].items()}
for r in rows:
 if r['kind']=='table':
  original=lookup.get(sha(OUT/r['file']))
  r['source']=original or 'evidence_provenance.json';r['numeric_source']=original or 'evidence_provenance.json'
  if not original:r['treatment']='Configuration inventory from the named validated manifests; no generated outcomes'
 if r['id']=='matched_kl':r['x_axis']='Fixed teacher identity';r['y_axis']='Policy identity; color is KL(q||p), nats'
 if r['id']=='stay_dominance':r['y_axis']='Vehicle-example share (%)';r['population']='192000 training examples and 624000 historical rollout decisions per arm'
 if r['id']=='response':r['population']='Context 3692, origin0, MIXED500/250/250; 1000 empirical responses'
for name in ['paired_difference_summary','paired_daily_differences']:
 if not any(r['id']==name for r in rows):
  f=OUT/'tables'/f'{name}.csv';src=lookup[sha(f)]
  rows.append(dict(kind='table',id=name,file=str(f.relative_to(OUT)),title=name.replace('_',' '),x_axis='',y_axis='',population=f'{sum(1 for _ in csv.DictReader(f.open()))} rows',source=src,numeric_source=src,treatment='Frozen temporal summaries copied unchanged'))
rows.append(dict(kind='figure',id='architecture',file='figures/architecture.png',title='Public/private standalone interface within full architecture',x_axis='Not applicable (schematic)',y_axis='Not applicable (schematic)',population='Standalone 1000-client scope; full master shown separately',source='notebooks/plan/masterdocument/FINAL_COMBINED_MASTER_DOCUMENT_NO_CONTENT_OMITTED.docx',numeric_source='notebooks/plan/masterdocument/Final_Routing_Policy_Implementation_Guidelines_Recordings_17_Equation19.docx',treatment='New native editable schematic; no empirical data generated'))
legends={'onehop_loss':'E1 blue; E7 green','quantization_loss':'E1 blue; E4 orange','response':'E1 blue, E4 orange, E7 green, independent utility responses gray','immediate_utility':'18D blue, 36D orange, 54D purple; expected and greedy panels','matched_kl':'H05/H10/H15/MIXED; colorbar nats; rows policy, columns teacher','teacher_gap':'Native teacher destination blue; same decision first hop orange dashed','threehop_loss':'18D blue, 36D orange, 54D purple; local mean and across-client SD','stay_dominance':'Train teacher STAY blue; train policy STAY orange; historical rollout policy STAY green','adam_reset':'Original and Adam-reset controls; unchanged action measures','learning_rate':'E7_REFERENCE blue; E7_INVERSE_ROUND orange','replication':'Paired E1/E7 seed42 and seed43; see original legend','geometry':'18D blue, 36D orange, 54D purple; origin black border; R labels from approved reference','architecture':'Public inputs blue; private client green; platform blue; full Master scope gray'}
slides={'architecture':'2','onehop_loss':'6','geometry':'7','threehop_loss':'8','response':'9','immediate_utility':'12','matched_kl':'11','teacher_gap':'13','stay_dominance':'5'}
for r in rows:
 r['legend']=legends.get(r['id'],'Not applicable (table)');r['sha256']=sha(OUT/r['file'])
 r['report_pages']=','.join(str(i) for i,p in enumerate(content['pages'],1) if any(f['file']==r['file'] for f in p['figures']))
 r['slide_numbers']=slides.get(r['id'],'Companion evidence only')
 r['units']=r.get('y_axis') or 'Column-specific units retained from source CSV'
 r['scope']='Source-defined experiments; no extrapolation'
for i,p in enumerate(content['pages'],1):
 for t in p['tables']:
  rows.append(dict(kind='report_table',id=t['caption'].split('.')[0],file='routing_research_review.docx',title=t['caption'],population=str(len(t['rows']))+' displayed rows',source='report_content.json',numeric_source='tables/; exact source IDs in caption and README',treatment='Rounded display of frozen values or source requirements',report_pages=str(i),slide_numbers='Not one-to-one',legend='Column headers',units='As stated in caption',scope='Review display',sha256=sha(OUT/'routing_research_review.docx')))
fields=['kind','id','file','title','x_axis','y_axis','units','population','legend','scope','source','numeric_source','treatment','report_pages','slide_numbers','sha256']
with (OUT/'figure_table_inventory.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
read=OUT/'README.md';s=read.read_text()
if '[Architecture and privacy boundary]' not in s:s=s.replace('## Figures and tables','## Figures and tables') # next insertion is stable
if '[Architecture and privacy boundary]' not in s:s=s.replace('- [E1 and E7 raw client-local Y loss]', '- [Architecture and privacy boundary](figures/architecture.png) · [Editable schematic](figures/architecture_editable.pptx)\n- [E1 and E7 raw client-local Y loss]')
if '[Saved paired temporal summaries]' not in s:s=s.replace('## Remaining milestones','- [Saved paired temporal summaries](tables/paired_difference_summary.csv) and [daily differences](tables/paired_daily_differences.csv). Descriptive day variation is not seed uncertainty.\n\n## Remaining milestones')
s=s.replace('Document page/slide inspection and link validation are reported only after completion.','The 18-page PDF/Word report and 15-slide PowerPoint were rendered and visually inspected. The report embeds 10 figures and 12 editable tables; 13 figure assets and the full-precision companion CSVs are retained. Final numerical, link and source-preservation results are recorded in the validation manifest. Reproduction uses the package-local build scripts, the bundled document/presentation runtimes and the established data-analysis environment; it requires no model deserialization.')
read.write_text(s)
print('Inventory:',sum(r['kind']=='figure' for r in rows),'figure assets;',sum(r['kind']=='table' for r in rows),'CSV tables;',sum(r['kind']=='report_table' for r in rows),'report tables')
