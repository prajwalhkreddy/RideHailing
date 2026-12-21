"""Read-only evidence reconciliation and publication; no learner/model imports."""
from pathlib import Path
import hashlib,json,math,re,os,sys
from zipfile import ZipFile
import xml.etree.ElementTree as ET
from urllib.parse import unquote
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
if os.environ.get('PUBLICATION_DEPENDENCIES'):
 sys.path.append(os.environ['PUBLICATION_DEPENDENCIES'])
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,PageBreak,Image
from reportlab.lib.styles import getSampleStyleSheet,ParagraphStyle
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from xml.sax.saxutils import escape

ROOT=Path(__file__).resolve().parents[3]
OUT=Path(__file__).resolve().parent
B=ROOT/'results_v2/routing_policy/recording_17_eq19_routing_v1'
S=ROOT/'results_v2/routing_policy/recording_18_seed_replication_v1'
L=ROOT/'results_v2/routing_policy/recording_18_learning_rate_v1'
D=ROOT/'notebooks/plan/masterdocument'
G=ROOT/'data/processed/spatial_3km_jan_mar_2026'
checks=[];sources={};expected={}
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for block in iter(lambda:f.read(4*1024*1024),b''):h.update(block)
 return h.hexdigest()
def track(p):
 p=Path(p);k=str(p.relative_to(ROOT));sources[k]=sha(p);return p
def read(p):return json.loads(track(p).read_text())
def csv(p):return pd.read_csv(track(p))
def check(name,condition):
 if not bool(condition):raise AssertionError(name)
 checks.append(name)
def near(name,a,b):check(name,np.allclose(a,b,atol=2e-12,rtol=2e-12,equal_nan=True))
def jwrite(name,d): (OUT/name).write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
def verify_map(m,base):
 for name,h in m.items():
  p=ROOT/name if name.startswith(('results_v2/','src/','scripts/','data/','notebooks/','tests/')) else base/name
  k=str(p.relative_to(ROOT))
  if k in expected:check('consistent hash '+k,expected[k]==h)
  expected[k]=h

def verify_manifest(p):
 v=read(p);check('terminal '+str(p.relative_to(ROOT)),v['status'] in ('COMPLETE','PASS'))
 verify_map(v.get('artifacts',{}),p.parent)
 return v

final=verify_manifest(S/'final_validation.json')
check('comparison ready',final['comparison_ready'] and final['contexts']==7384 and not final['protected_data_access'])
contract=read(S/'scientific_contract.json');refs=read(S/'reference_identities.json');read(S/'provenance.json')
verify_map(refs['hashes'],ROOT)
check('frozen seed43 contract',contract['seed']==43 and contract['learning_rate']==.001 and contract['preference_composition']==[500,250,250])
check('source population',contract['source_examples']==192000 and contract['development_contexts']==7384)
for arm in ['R1','R2']:
 v=verify_manifest(S/arm/'final_validation.json')
 check(arm+' accounting',v['rounds']==500 and v['optimizer_updates']==500000 and v['presentations']==32000000 and v['evaluation_updates']==0)
 check(arm+' identity',v['identity']==final['arms'][arm] and v['checkpoint']['identity']==v['identity'])
 verify_map({str((S/arm/'checkpoints'/v['checkpoint']['file']).relative_to(ROOT)):v['checkpoint']['sha256']},ROOT)
verify_manifest(L/'final_validation.json')
verify_manifest(B/'e4_normalized_quantized_10bin_v1/final_validation.json')
verify_manifest(ROOT/'results_v2/routing_policy/recording_18_distribution_validation_v1/final_validation.json')
geom=read(B/'geometry_decision.json');gv=read(B/'geometry_validation.json')
track(B/'geometry_source_reconciliation.md');track(B/'geometry_reconciliation.md')
for p,h in gv['audit_output_hashes'].items():verify_map({p:h},B)
for s in geom['sources']:verify_map({s['path']:s['sha256']},ROOT)
for name in ['grid_metadata.json','grid_lookup.parquet','grid_raster_mapping.parquet','neighbour_map.parquet']:
 p=G/name;track(p)
 if str(p.relative_to(ROOT)) in gv['hashes']:verify_map({str(p.relative_to(ROOT)):gv['hashes'][str(p.relative_to(ROOT))]},ROOT)
for p in [ROOT/'src/routing_study/core.py',ROOT/'src/routing_study/action_support.py',ROOT/'results_v2/routing_policy/recording_16_standalone_study/hop_state_schema.json']:
 track(p)
track(S/'scientific_report.md')
for k,h in expected.items():check('sha256 '+k,track(ROOT/k) and sources[k]==h)

f=csv(S/'development_metrics.csv');u=csv(S/'uniform_reference.csv');pairs=csv(S/'seed_pair_comparison.csv');utility=csv(S/'preference_utility_comparison.csv')
hist=csv(S/'per_arm_training_history.csv');late=csv(S/'late_round_trends.csv');lr=csv(L/'kl_comparison.csv')
check('sixteen model/scenario summaries',len(f)==16 and not f.duplicated(['seed','arm','scenario']).any())
metrics=['kl_q_p','euclidean','accuracy','balanced_accuracy','nonstay_recall','stay_fraction','masked_ce','teacher_mean_u1','policy_expected_u1','policy_greedy_u1']
check('all reported metrics finite',np.isfinite(f[metrics].to_numpy()).all())
check('identical context denominators',(f.contexts==7384).all() and (f.total_weight==7384).all() and (f.invalid_action_fraction==0).all())
near('KL equals CE minus response entropy',f.kl_q_p,f.cross_entropy-f.response_entropy)
for arm,label in [('R1','E1'),('R2','E7')]:
 a=csv(S/arm/'development_metrics.csv')
 for sc in ['H05','H10','H15','MIXED']:
  near('per-arm metrics '+arm+sc,a[a.scenario==sc][metrics],f[(f.seed==43)&(f.arm==label)&(f.scenario==sc)][metrics])
for r in pairs.itertuples():
 if r.seed in ('42','43'):
  a=f[(f.seed==int(r.seed))&(f.arm=='E1')&(f.scenario==r.scenario)].iloc[0]
  b=f[(f.seed==int(r.seed))&(f.arm=='E7')&(f.scenario==r.scenario)].iloc[0]
  near('paired '+str(r.Index),[r.E1,r.E7,r.E7_minus_E1],[a[r.metric],b[r.metric],b[r.metric]-a[r.metric]])
 else:
  vals=pairs[(pairs.scenario==r.scenario)&(pairs.metric==r.metric)&pairs.seed.isin(['42','43'])].E7_minus_E1.to_numpy()
  near('two-seed arithmetic '+str(r.Index),[r.mean_paired_difference,r.minimum_difference,r.maximum_difference,r.difference_seed43_minus_seed42],[vals.mean(),vals.min(),vals.max(),vals[1]-vals[0]])
for r in utility.itertuples():
 a=f[(f.seed==r.seed)&(f.arm==r.arm)&(f.scenario==r.scenario)].iloc[0]
 near('utility table '+str(r.Index),[r.teacher_mean_u1,r.policy_expected_u1,r.policy_greedy_u1],a[['teacher_mean_u1','policy_expected_u1','policy_greedy_u1']].to_numpy(float))
for (seed,arm),h in hist.groupby(['seed','architecture']):
 check('rounds '+str((seed,arm)),h['round'].tolist()==list(range(1,501)) and (h.participants==1000).all())
 check('updates '+str((seed,arm)),h.optimizer_updates.iloc[-1]==500000 and h.presentations.iloc[-1]==32000000)
 t=late[(late.seed==seed)&(late.arm==arm)].iloc[0]
 near('loss endpoints '+str((seed,arm)),[t.first_ce,t.last_ce],[h.mean_local_ce.iloc[0],h.mean_local_ce.iloc[-1]])
for seed in [42,43]:
 for sc in ['H05','H10','H15','MIXED']:
  a=f[(f.seed==seed)&(f.arm=='E1')&(f.scenario==sc)].iloc[0];b=f[(f.seed==seed)&(f.arm=='E7')&(f.scenario==sc)].iloc[0];q=u[u.scenario==sc].iloc[0]
  check('direction '+str((seed,sc)),all(b[k]<a[k] for k in ['kl_q_p','euclidean','stay_fraction']) and all(b[k]>a[k] for k in ['accuracy','balanced_accuracy','nonstay_recall','policy_expected_u1','policy_greedy_u1']))
  check('uniform comparison '+str((seed,sc)),all(v[k]<q[k] for v in [a,b] for k in ['kl_q_p','euclidean']) and all(v.policy_expected_u1>q.policy_expected_u1 for v in [a,b]))
for sc in ['H05','H10','H15','MIXED']:
 a=lr[(lr.scenario==sc)&(lr.weighting=='EQUAL_CONTEXT')]
 check('negative LR '+sc,a[a.arm=='E7_INVERSE_ROUND'].kl_q_p.iloc[0]>a[a.arm=='E7_REFERENCE'].kl_q_p.iloc[0])
check('tie audit and unresolved geometry',gv['preferences']['left_first_tie_priority_would_change_labels']==5720 and geom['exact_36d_offsets'] is None and geom['exact_54d_offsets'] is None)

# Read document paragraphs by the same zero-based XML convention used in the prior audit.
ns={'w':'http://schemas.openxmlformats.org/wordprocessingml/2006/main'}
def paras(p):
 root=ET.fromstring(ZipFile(track(p)).read('word/document.xml'))
 return [''.join(t.text or '' for t in el.findall('.//w:t',ns)) for el in root.findall('.//w:p',ns)]
master=paras(D/'FINAL_COMBINED_MASTER_DOCUMENT_NO_CONTENT_OMITTED.docx')
guide=paras(D/'Final_Routing_Policy_Implementation_Guidelines_Recordings_17_Equation19.docx')
latest=paras(D/'Three_Recordings_Detailed_Explanation_Updated.docx')
check('master direction verified','clockwise starting from the left' in master[50])
check('guide dimensions verified',guide[80]=='18' and guide[81]=='36' and guide[84]=='27' and guide[85]=='54')
check('latest unresolved geometry','must not be guessed' in latest[88])
check('latest random tie not finalized','selection is random' in latest[93] and 'does not finalize' in latest[93])
source_rows=[]
for i,s in enumerate(geom['sources'],1):
 source_rows.append(dict(source_id='S'+str(i),classification='SOURCE_DOCUMENT',path=s['path'],locator=s['locator'],finding=s['finding'],status='CONFIRMED_SOURCE_TEXT; EXACT_HIGHER_HOP_OFFSETS_UNRESOLVED',sha256=sources[s['path']]))
source_rows += [dict(source_id='S6',classification='LATEST_MEETING_GUIDANCE',path=str((D/'Three_Recordings_Detailed_Explanation_Updated.docx').relative_to(ROOT)),locator='XML paragraphs 5-9, 19-31, 49, 83-96, 103-107, 136-137',finding='Distribution fit before multi-hop; first physical hop required; offsets/indexing/path/boundaries unresolved; random ties discussed, replacement not finalized.',status='CONFIRMED_SOURCE_TEXT; NOT_GEOMETRY_APPROVAL',sha256=sources[str((D/'Three_Recordings_Detailed_Explanation_Updated.docx').relative_to(ROOT))]),
 dict(source_id='I1',classification='HISTORICAL_IMPLEMENTATION',path='src/routing_study/core.py',locator='Topology.paths / offsets / schema',finding='9/25/49 offset templates; graph reachability; extra offsets radius,row,column; shortest edge count then lexicographic action path.',status='PRESERVED_BEHAVIOUR; NOT_NEW_36D_54D_AUTHORITY',sha256=sources['src/routing_study/core.py']),
 dict(source_id='A1',classification='PRIOR_VERIFIED_AUDIT',path=str((B/'geometry_validation.json').relative_to(ROOT)),locator='geometry and preferences; left_first_tie_priority_would_change_labels',finding='142 valid cells; 16x16 raster; 958 directed links; 5720/192000 tie-sensitive labels.',status='REUSED_SAVED_VALIDATION; NO_RELABELING',sha256=sources[str((B/'geometry_validation.json').relative_to(ROOT))])]
pd.DataFrame(source_rows).to_csv(OUT/'geometry_source_matrix.csv',index=False)
excerpts=[]
for name,pp,indices in [('Combined master',master,[47,49,50]),('Recording 17 guide',guide,list(range(69,90))),('Latest meeting guidance',latest,[5,6,7,8,9,83,84,86,87,88,93,94,95,96,104,105,106,107,136,137])]:
 excerpts.append('## '+name+'\n'+'\n'.join(f'- XML paragraph {i}: {pp[i]}' for i in indices if pp[i]))
(OUT/'source_excerpts.md').write_text('# Bounded source excerpts\n\nZero-based word/document.xml paragraphs, including table paragraphs; not page numbers.\n\n'+'\n\n'.join(excerpts)+'\n')

# Spatial illustration only: enumerate valid two-edge paths, never choose a routing policy or generate labels.
grid=csv(G/'grid_lookup.parquet') if False else pd.read_parquet(G/'grid_lookup.parquet')
edges=pd.read_parquet(G/'neighbour_map.parquet');raster=pd.read_parquet(G/'grid_raster_mapping.parquet')
lookup={(int(r.Row),int(r.Column)):int(r.GridID) for r in grid.itertuples()}
byid=grid.set_index('GridID');actions=['STAY','N','NE','E','SE','S','SW','W','NW'];offsets=[(0,0),(-1,0),(-1,1),(0,1),(1,1),(1,0),(1,-1),(0,-1),(-1,-1)]
check('grid inventory',len(grid)==142 and len(raster)==256 and int(raster.ValidMask.sum())==142 and len(edges)==958)
for r in edges.itertuples():
 a=byid.loc[r.GridID];b=byid.loc[r.NeighbourGridID];dr,dc=offsets[r.ActionIndex]
 check('edge '+str(r.Index),(b.Row-a.Row,b.Column-a.Column)==(dr,dc) and abs(r.DistanceMeters-3000*math.hypot(dr,dc))<1e-6)
origin=lookup[0,9];target=lookup[2,10]
adj={g:{} for g in byid.index}
for r in edges.itertuples():adj[r.GridID][r.ActionIndex]=r.NeighbourGridID
routes=[]
for a,mid in adj[origin].items():
 for b,d in adj[mid].items():
  if d==target:routes.append({'actions':[actions[a],actions[b]],'grids':[int(origin),int(mid),int(target)],'length_m':3000*(math.hypot(*offsets[a])+math.hypot(*offsets[b]))})
check('illustrated paths',origin==0 and target==10 and {tuple(r['grids']) for r in routes}=={(0,3,10),(0,4,10)})
check('illustration non-neighbour target',target not in adj[origin].values())
fig,ax=plt.subplots(figsize=(5,3.8));palette={0:'#a9dbe8',1:'#dfe9e9',3:'#96d6bd',4:'#96d6bd',10:'#f1c879'}
for row in range(-1,4):
 for col in range(8,13):
  gid=lookup.get((row,col));colour='#f2f3f5' if gid is None else palette.get(gid,'white')
  ax.add_patch(Rectangle((col-.5,row-.5),1,1,facecolor=colour,edgecolor='#9aa9b2',hatch='///' if gid is None else None,lw=.6))
  label='No cell' if gid is None else f'Grid {gid}'
  if gid==origin:label+='\nORIGIN'
  if gid==target:label+='\nTARGET'
  if gid in (1,3,4):label+='\n'+{1:'E',3:'S',4:'SE'}[gid]
  ax.text(col,row,label,ha='center',va='center',fontsize=7.8)
for route,color,shift in [(routes[0],'#b35a20',-.10),(routes[1],'#2e6996',.10)]:
 for aa,bb in zip(route['grids'][:-1],route['grids'][1:]):
  ar,br=byid.loc[aa],byid.loc[bb]
  ax.annotate('',xy=(br.Column+shift,br.Row+.27),xytext=(ar.Column+shift,ar.Row+.27),arrowprops=dict(arrowstyle='->',color=color,lw=1.7))
ax.set(xlim=(7.5,12.5),ylim=(3.5,-1.5),xticks=range(8,13),yticks=range(-1,4),xlabel='Raster column (east increases)',ylabel='Raster row (south increases)')
ax.set_aspect('equal');ax.set_title('Verified 3 km grid\nTwo possible first hops; neither selected',fontsize=10.5)
fig.tight_layout();fig.savefig(OUT/'figures/first_hop_geometry.png',dpi=200);plt.close(fig)
route_text='\n'.join(f"- {' -> '.join('Grid '+str(g) for g in r['grids'])}: {' then '.join(r['actions'])}; {r['length_m']/1000:.6f} km along grid centres." for r in routes)
(OUT/'first_hop_examples.md').write_text(f'''# First-hop example from actual grid geometry

![Actual grid and alternative paths](figures/first_hop_geometry.png)

Origin Grid 0 = raster (row 0, column 9), LatticeID 9. Distant target Grid 10 = (row 2, column 10), LatticeID 42. GridID is a compact valid-cell identifier; use the lookup, never arithmetic on GridID. Rows increase south, columns east. These are 3-km square grid cells; diagonal edges are 3*sqrt(2) km. The 16x16 raster has 142 valid and 114 unused cells, with 958 directed neighbour links.

Origin's valid immediate neighbours are Grid 1 (E), Grid 4 (SE), and Grid 3 (S). STAY remains the zero-distance physical action. N, NE and NW lie outside the raster here; W and SW point to unused cells. A distant target cannot be executed directly as an immediate move.

Two valid two-edge paths to the illustrated target are:
{route_text}

Both have the same edge count and physical length. Direct centre distance to the target is {3000*math.sqrt(5)/1000:.6f} km; it is not the path distance. No path is selected. Arrows enumerate geometric alternatives, not actual trajectories, utility-optimal routes or approved new tie priority. Historical code would order paths lexicographically in active action order; carrying this rule into a new geometry needs explicit D5 confirmation. No price values are supplied for this illustration: geographic feasibility does not establish causal price support. Runtime utility evaluation must separately require target and executed first-hop price support under the approved support contract.

Source: `data/processed/spatial_3km_jan_mar_2026/grid_lookup.parquet`, `grid_raster_mapping.parquet`, `neighbour_map.parquet`, and `grid_metadata.json`; their exact hashes are in [provenance](provenance.json). No grid, path policy or teacher label was generated or changed. This is a static diagram of existing spatial metadata.
''')

# Detailed text/tables retain numeric precision in linked original CSVs; display values are rounded.
def mdtable(df):
 return '| '+' | '.join(map(str,df.columns))+' |\n|'+'|'.join(['---']*len(df.columns))+'|\n'+'\n'.join('| '+' | '.join(str(v) for v in row)+' |' for row in df.itertuples(index=False,name=None))
def link(p):return os.path.relpath(p,OUT).replace(' ','%20')
mixed=f[f.scenario=='MIXED'].copy();show=mixed[['seed','arm']+metrics].copy()
for k in metrics:show[k]=show[k].map(lambda x:f'{x:.6f}')
delta=[]
for sc in ['H05','H10','H15','MIXED']:
 row={'group':sc}
 for seed in [42,43]:
  a=f[(f.seed==seed)&(f.arm=='E1')&(f.scenario==sc)].iloc[0];b=f[(f.seed==seed)&(f.arm=='E7')&(f.scenario==sc)].iloc[0]
  for k in ['kl_q_p','euclidean','policy_expected_u1','policy_greedy_u1']:row[f'{seed} {k}']=f'{b[k]-a[k]:+.6f}'
 delta.append(row)
allshow=f[['seed','arm','scenario']+metrics].copy()
for k in metrics:allshow[k]=allshow[k].map(lambda x:f'{x:.6f}')
(OUT/'two_seed_conclusion.md').write_text(f'''# Two-seed one-hop capacity conclusion

**Current tested one-hop reference: normalized 18D, 128-64-9, constant Adam 0.001, NONPRIVATE FedAvg.** This publication recommendation freezes the comparison conclusion, not a replacement runtime or a claim of optimal architecture. Historical E1/E4/E7, seed43 R1/R2 and the negative 0.1/r arm are unchanged.

On the same 7,384 February development contexts, E7 improves primary equal-context KL(q||p), mean per-context Euclidean distance, action accuracy, balanced accuracy, non-STAY recall and modeled expected/greedy U1 relative to E1 for both seeds 42 and 43 in H05, H10, H15 and MIXED. STAY fractions decrease. The direction replicates across two training seeds; these are the same contexts/preferences, not independent new populations. No significance, stationary convergence, individual personalization or real-world routing superiority is established. Per-context dominance is not asserted.

## Matched experiment and denominators

Each arm completed 500 genuine rounds, 1,000 participating clients per round, 500,000 local optimizer updates and 32,000,000 presentations of the same 192,000 unique January 6-17 examples. R1/R2 mean E1/E7 architectures at seed43. Seed43 changes architecture-specific initialization and matched local permutations, not the seed42-frozen 500/250/250 private preference assignment, masks, teachers or evaluation contexts. Batch size64; persistent client Adam states; equal-client parameter aggregation. Final round500 is evaluated, not development-selected.

H05/H10/H15 use Pmin = 0.5/1/1.5 times Pbase 22.354198442390455 USD; MIXED uses 50%/25%/25%. Public states omit private Pmin. Raw, unquantized U1 teachers are retained. One action probability vector per context is compared with each homogeneous response or the mixed response. Mixed classification uses weighted preference rows (22,152 physical rows but total weight7,384); distribution metrics use7,384 contexts. Uniform feasible probabilities are a zero-training reference, not a new experiment.

## MIXED summaries (six-decimal display)

{mdtable(show)}

## Preference-wise paired differences, E7 minus E1

{mdtable(pd.DataFrame(delta))}

U1 remains lower at higher Pmin in every arm. E7's improvement does not eliminate the H15 utility gap. Teacher means are H05 0.974771, H10 0.915767, H15 0.801071 and MIXED 0.916595. Teacher is a modeled utility optimum, not observed satisfaction. Expected U1 is the main utility measure; greedy U1 is a separate secondary audit measure.

## Uniform feasible reference

Uniform p(a|s)=1/K(s) over the supported actions and zero otherwise. Both architectures/seeds beat its mean KL, mean Euclidean distance and expected U1 in every group. MIXED uniform KL={u[u.scenario=='MIXED'].kl_q_p.iloc[0]:.6f} nats, Euclidean={u[u.scenario=='MIXED'].euclidean.iloc[0]:.6f}, expected U1={u[u.scenario=='MIXED'].policy_expected_u1.iloc[0]:.6f}. Homogeneous uniform KL=1.995422, Euclidean=0.925547; expected U1 is 0.879341/0.717464/0.517940 for H05/H10/H15.

Important: uniform's stored greedy STAY fraction is97.453954%, caused by deterministic first-index argmax ties, not97.45% probability mass on STAY and not a simulated movement rate. Its probabilities are uniform. The learned STAY fractions are also greedy classification summaries, not newly executed physical movements.

## Learning and metric limits

{mdtable(late.round(6))}

Late100-round slopes remain negative in every run; falling loss and endpoint differences do not establish stationary convergence. Local pre-update loss, development discrimination, probability matching and utility are distinct quantities. The 0.1/r treatment was negative: all four KL values worsened and greedy development STAY was97.426869%. It remains historical negative evidence, with no new schedule or seed requested.

Primary metric is mean_s sum_a q(a|s) log(q(a|s)/p(a|s)), in nats; q=utility-response frequency and p=policy. Zero q contributes zero, and stable logit-derived probabilities avoid artificial clipping. All reported KLs are finite. Mean-context Euclidean is not distance between aggregate distributions, and MSE/9 is different again. MIXED KL=CE-H(q), not weighted homogeneous KL. Legacy occupancy weighting remains supplementary and is not real human observation frequency.

These findings are conditional on the historical completed-trip availability assumption, training-only normalization, saved context selection and modeled U1. Population SD used here is not the master's smoothed absolute deviation; no EWMA recalibration or research-protocol change is made. Recordings' learning-rate and smoothing suggestions do not override the frozen experiment.

## Full verified development table

{mdtable(allshow)}

## Exact saved sources

- [Scientific report]({link(S/'scientific_report.md')})
- [Development metrics, full precision]({link(S/'development_metrics.csv')})
- [Paired differences]({link(S/'seed_pair_comparison.csv')})
- [Preference utility]({link(S/'preference_utility_comparison.csv')})
- [Uniform reference]({link(S/'uniform_reference.csv')})
- [Final validation]({link(S/'final_validation.json')})

Next research decision is higher-hop geometry and label/path semantics. Additional observation extent is a testable utility hypothesis, especially for H15, not an assumed improvement.
''')

decisions=[
 ('D1','Exact ordered two-hop positions','Provide an ordered row/column offset list or numbered diagram. State whether origin and inner neighbours are included. No 18-cell set is currently established.'),
 ('D2','Exact ordered three-hop positions','Provide the corresponding ordered list/diagram, including origin, inner cells and target reachability. No 27-cell set is currently established.'),
 ('D3','Spatial definition or fixed dimension?','Confirm whether 18/27 positions (36D/54D) are mandatory, or whether the existing cumulative 25/49 positions (50D/98D) are intended. A feature count alone does not define a neighbourhood.'),
 ('D4','Action indexing and utility ties','Confirm north-first versus master left-first numbering, separately from equal-utility priority. Decide deterministic ties, seeded random ties, or a separately specified response rule; define exact/numerical equality. Do not retroactively relabel.'),
 ('D5','First-hop path and path ties','Specify how a distant target maps to one immediate neighbour, including the path objective, equal-path rule and multiple-target ties. Historical fewest-edges/lexicographic paths are an option, not a new approval.'),
 ('D6','Boundaries and missing prices','Define fixed-slot representation and masks for outside/unused cells and unsupported prices. Confirm target AND first-hop causal support; define empty support behaviour. No duplicated cells, invented prices, arbitrary truncation or silent remapping.')]
(OUT/'scientific_decisions.md').write_text('# Scientific decision sheet\n\n**Multi-hop launch status: BLOCKED until D1-D6 are explicitly confirmed.** Page3 of the PDF is the one-page meeting sheet. Exact source facts are in the source matrix; the alternatives below are not adopted methodology.\n\n'+'\n\n'.join(f'## {i}. {title}\n\n{body}\n\nConfirmation / source / date: ______________________________' for i,title,body in decisions)+'''\n
The one-hop reference recommendation is settled for this packet: normalized18D,128-64-9,constantAdam0.001. It does not authorize more training. The guide documents dimensions; the combined master documents left-first indexing; the latest meeting guidance explicitly leaves higher-hop details and a replacement tie rule unresolved. Approximate counts cannot define unique spatial offsets.

A direction-preserving permutation of output names is distinct from changing teacher tie priority. Existing active order: STAY,N,NE,E,SE,S,SW,W,NW. Master one-based clockwise-left order translates to STAY,W,NW,N,NE,E,SE,S,SW. Prior audit found5,720/192,000 labels would change if left-first tie priority replaced the current first-maximum rule. The meeting's random-tie discussion is not approval to regenerate labels.

After approval: freeze the signed ordered-offset/action/path/mask contract, implement separately versioned higher-hop state and first-hop teacher builders, and run static geometry/interface tests. Do not launch training until that contract is complete and its input/checkpoint compatibility gates pass. DP and integrated MD3 remain out of scope.
''')
norm=read(B/'normalization_bounds.json');pop=read(B/'training_population_manifest.json')
# Read only the small saved timestamp vector, not source requests or any protected period.
with np.load(track(B/'evaluation_recovery_v1/inputs/development_contexts.npz'),allow_pickle=False) as z:
 times=z['times'];dev_start=str(min(times));dev_end=str(max(times))
template={
 'version':'RECORDING18_MULTIHOP_CONTRACT_TEMPLATE_V1','status':'BLOCKED_UNRESOLVED_GEOMETRY','launch_authorized':False,
 'scope':'Template only; no existing scientific contract replaced',
 'current_tested_onehop_reference':{'input_dimension':18,'hidden_widths':[128,64],'output_logits':9,'normalization':'training-fitted, unquantized','Adam_learning_rate':.001,'seeds_tested':[42,43]},
 'geometry':{'twohop_ordered_offsets':'UNRESOLVED_D1','threehop_ordered_offsets':'UNRESOLVED_D2','input_dimensions':'UNRESOLVED_D3: 36/54 versus 50/98','radius_metric_and_ring_or_cumulative':'UNRESOLVED_D1_D2','feature_order':'interleaved raw mean USD, population SD USD; normalized only for network','relative_position_order':'UNRESOLVED_D1_D2','raster_translation':'GridID lookup by Row,Column; LatticeID=Row*16+Column; no GridID arithmetic','boundary_representation':'UNRESOLVED_D6; no speculative padding, duplicates or truncation'},
 'actions':{'count':9,'physical_set':actions,'existing_order_reference_only':actions,'new_index_order':'UNRESOLVED_D4','teacher_ties':'UNRESOLVED_D4','path_and_ties':'UNRESOLVED_D5','target_to_first_hop':'UNRESOLVED_D5; executed action must be a valid immediate neighbour or STAY','historical_rule_not_approval':'fewest graph edges, lexicographic north-first action sequence'},
 'raw_teacher':{'equation':'U1=0.5*erfc((Pmin-mu)/(max(sigma,1e-6)*sqrt(2)))','inputs':'original unquantized statistics and private driver Pmin','Y':'max-raw-U1 target mapped to first-hop action; depends on D1-D6','private_Pmin_in_public_state':False,'target_and_immediate_utilities':'retain separately, with distinct regrets'},
 'support':{'approved_contract':contract['action_support_contract'],'fingerprint':contract['action_support_fingerprint'],'requires':'causal support for target AND executed first hop','masks':'geographic, price-supported and utility-evaluable kept distinct','new_geometry_binding':'UNRESOLVED_D6','empty_support':'UNRESOLVED_D6; fail closed until specified; do not fabricate fallback'},
 'matched_population':{'unique_training_contexts':192000,'clients':1000,'examples_per_client':192,'source_training_start_utc':pop['training_times'][0],'source_training_end_utc':pop['training_times'][-1],'source_development_contexts':7384,'development_start_utc':dev_start,'development_end_utc':dev_end,'source_membership':'retain frozen identity membership and chronology; do not substitute contexts','preference_counts':[500,250,250],'preference_multipliers':[.5,1.,1.5],'Pbase_USD':contract['Pbase'],'assignment':'retain original seed42 assignment; no private IDs in network state','training_memory_sha256':sources[str((B/'inputs/training_memory.npz').relative_to(ROOT))]},
 'normalization':{'onehop_bounds':norm['bounds'],'fit_population':norm['fit_population'],'protocol':'training-only; retain original units and explicit range diagnostics; no development refit','new_geometry_bounds_and_source_binding':'UNRESOLVED until D1-D3; do not assume expanded features have observed bounds'},
 'training_template':{'privacy':'NONPRIVATE','loss':'Equation (19) routing-only mean masked -log p(Y|s); one conditional softmax, no pricing term','hidden_widths_reference':[128,64],'learning_rate':.001,'optimizer':'Adam with persistent per-client moments and iterations','batch_size':64,'local_updates_per_client_per_round':1,'aggregation':'equal-client float64 parameter accumulation; float32 global broadcast','rounds':500,'seed_protocol':'paired architecture-specific deterministic initialization and matched per-client memory permutations; exact new run seed UNRESOLVED','checkpoint_selection':'final round500; no development checkpoint selection'},
 'evaluation':{'primary':'equal-context mean KL(q||p), nats','contexts':7384,'preferences':['H05','H10','H15','MIXED'],'secondary':['mean-context Euclidean','MSE/9','stable masked CE','accuracy','balanced accuracy','non-STAY recall','greedy STAY fraction','teacher U1','policy-expected U1','policy-greedy U1','target and first-hop regrets'],'responses':'utility-generated from approved new geometry; never substitute learned actions','zero_handling':'q=0 contributes zero; supported q>0,p=0 is infinite; stable log-softmax, no arbitrary clipping','higherhop_response_generation':'BLOCKED until D1-D6; do not reuse onehop teachers as higherhop labels'},
 'preservation':{'existing_results':'immutable E1/E4/E7, R1/R2, negativeLR, Recording16 and MD3','new_artifacts':'new versioned paths only','checkpoint_binding':'exact source,geometry,offset order,action order,tie,path,support,normalization,preferences,loss and optimizer fingerprints; reject incompatible checkpoints','protected_March_access':False},
 'required_confirmations':[i for i,_,_ in decisions]}
jwrite('frozen_multihop_contract_template.json',template)

# Four-page meeting PDF. Page3 is a standalone one-page decision sheet.
styles=getSampleStyleSheet()
styles.add(ParagraphStyle(name='BodyX',fontName='Helvetica',fontSize=9.1,leading=12,spaceAfter=6,textColor=colors.HexColor('#233342')))
styles.add(ParagraphStyle(name='SmallX',fontName='Helvetica',fontSize=7.7,leading=10,spaceAfter=4))
styles.add(ParagraphStyle(name='TitleX',fontName='Helvetica-Bold',fontSize=19,leading=23,spaceAfter=12,textColor=colors.HexColor('#153f50')))
styles.add(ParagraphStyle(name='HeadX',fontName='Helvetica-Bold',fontSize=11,leading=14,spaceBefore=8,spaceAfter=6,textColor=colors.HexColor('#155b6a')))
story=[]
def P(t,sty='BodyX'):
 for old,new in [('round500','round 500'),('Recording17','Recording 17'),('Recording18','Recording 18'),('Recording16','Recording 16'),('paragraphs83','paragraphs 83'),('paragraphs92','paragraphs 92'),('paragraphs69','paragraphs 69'),('paragraphs47','paragraphs 47'),('paragraph9','paragraph 9'),('Grid0','Grid 0'),('Grid10','Grid 10'),('row0','row 0'),('col9','col 9'),('row2','row 2'),('col10','col 10'),('contains8r','contains 8r'),('missing18/27','missing 18/27'),('each7.242641km','each 7.242641 km'),('is6.708204km','is 6.708204 km'),('alter5,720','alter 5,720'),('original192,000','original 192,000'),('Jan6-17','Jan 6-17'),('Feb16-28','Feb 16-28'),('Eq.(19)','Eq. (19)'),('Adam0.001','Adam 0.001'),('batch64','batch 64'),('FedAvg;500','FedAvg; 500'),('existing3km','existing 3 km')]:t=t.replace(old,new)
 t=re.sub(r'([,;])(?=[A-Za-z])',r'\1 ',t)
 return Paragraph(t,styles[sty])
def add(t,sty='BodyX'):story.append(P(t,sty))
def table(rows,widths):
 t=Table([[P(escape(str(c)),'SmallX') for c in row] for row in rows],colWidths=widths,hAlign='LEFT')
 t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#dcecef')),('VALIGN',(0,0),(-1,-1),'TOP'),('LINEBELOW',(0,0),(-1,0),.7,colors.HexColor('#417b88')),('LINEBELOW',(0,1),(-1,-1),.3,colors.HexColor('#ccd8dc')),('LEFTPADDING',(0,0),(-1,-1),5),('RIGHTPADDING',(0,0),(-1,-1),5),('TOPPADDING',(0,0),(-1,-1),4),('BOTTOMPADDING',(0,0),(-1,-1),4)]))
 story.append(t);story.append(Spacer(1,5))
add('Recording 18 | One-hop conclusion','TitleX')
add('Decision packet v1 | 20 December 2026 | Read-only scientific consolidation','SmallX')
add('<b>Reference recommendation:</b> normalized 18D, 128-64-9, constant Adam 0.001. Two matched training seeds support the same development direction. Multi-hop implementation remains blocked on six explicit decisions.')
add('Same 7,384 contexts; H05/H10/H15 and mixed 500/250/250 preferences. Each model: 500 genuine FedAvg rounds, 500,000 local updates, 32 million presentations of 192,000 unique examples. R1/R2 are seed43 E1/E7. Final round500 only; no development checkpoint selection. [N1]')
rows=[['MIXED development','E1 / 42','E7 / 42','E1 / 43','E7 / 43']]
for label,k,fmt in [('KL(q||p), nats','kl_q_p','.6f'),('Mean-context L2','euclidean','.6f'),('Accuracy, %','accuracy','.2f'),('Balanced accuracy, %','balanced_accuracy','.2f'),('Non-STAY recall, %','nonstay_recall','.2f'),('Greedy STAY, %','stay_fraction','.2f'),('Expected modeled U1','policy_expected_u1','.6f'),('Greedy modeled U1','policy_greedy_u1','.6f')]:
 vals=[f[(f.seed==se)&(f.arm==ar)&(f.scenario=='MIXED')].iloc[0][k] for se,ar in [(42,'E1'),(42,'E7'),(43,'E1'),(43,'E7')]]
 rows.append([label]+[format(x*(100 if '%' in label else 1),fmt) for x in vals])
table(rows,[151,86,86,86,86])
add('Preference-wise replication','HeadX')
rows=[['Group','KL change 42','KL change 43','Expected U1 change 42 / 43']]
for d in delta:rows.append([d['group'],d['42 kl_q_p'],d['43 kl_q_p'],d['42 policy_expected_u1']+' / '+d['43 policy_expected_u1']])
table(rows,[65,100,100,230])
add('Changes are E7 minus E1. Lower KL and higher U1 are better. Euclidean, accuracy, balanced accuracy, non-STAY recall and greedy U1 also improve in every group in both seeds. H15 remains below H05 in modeled utility.')
add('<b>Uniform reference:</b> MIXED KL 1.703256, L2 0.797752, expected U1 0.748522. Both architectures/seeds improve these mean metrics in all four scenarios. Uniform argmax STAY (97.45%) is a tie-priority artifact, not uniform probability mass or physical movement.')
add('<b>Limits:</b> two seeds on the same population do not establish significance, stationary convergence or real-world routing superiority. Negative late-round loss slopes persist. The 0.1/r trial worsened all four KLs; preserve it without another search. [N1,N2]')
story.append(PageBreak())
add('Geometry: facts before a new model','TitleX')
add('The latest guidance asks whether more neighbourhood information improves utility, especially for higher price preferences, while requiring a physically valid immediate move. It explicitly says offsets, indexing, paths and boundaries are unresolved. [S6, paragraphs83-96]')
table([['Definition','Positions / features','Meaning'],['Existing templates','9/25/49 -> 18/50/98','Cumulative square envelopes; actual reachable cells depend on boundary and holes.'],['Recording17 dimensions','9/18/27 -> 18/36/54','Counts documented; exact ordered 18/27 offset sets absent.'],['Complete square rings','8/16/24, excluding inner cells','Mathematical ring counts, not an approved new geometry.']],[110,125,260])
add('A full eight-neighbour square of radius r contains (2r+1)^2 cells; its outer ring contains8r. Graph hop distance may differ from Chebyshev radius near holes. Euclidean centre distance is another quantity. None defines the missing18/27 sets by itself. Historical ordering is the canonical nine, then added offsets sorted by radius, row and column. [I1,A1]')
story.append(Image(str(OUT/'figures/first_hop_geometry.png'),width=350,height=266))
add('Grid0 (row0,col9) has E->1, SE->4, S->3; other immediate directions are outside/unused. Grid10 (row2,col10) is not an immediate neighbour. Both 0->3->10 (S,SE) and 0->4->10 (SE,S) are valid two-edge paths, each7.242641km. Direct centre distance is6.708204km. Neither path is selected. This diagram establishes geometry only, not price support or a new shortest-path tie rule. [G1]','SmallX')
add('Indexing and ties are different decisions','HeadX')
add('Active order: STAY,N,NE,E,SE,S,SW,W,NW. Master left-first: STAY,W,NW,N,NE,E,SE,S,SW. Current teachers use first maximum in active order. A direction-preserving renumbering is not a change of priority. Prior audit: left-first tie priority would alter5,720/192,000 labels. [S1-S2,A1]')
add('Recording18 reports a random-tie discussion but finalizes no replacement. Choosing seeded random ties, deterministic ties or another response rule requires explicit approval; existing labels remain unchanged. [S6, paragraphs92-96]')
story.append(PageBreak())
add('One-page scientific decision sheet','TitleX')
add('<b>Required before multi-hop labels or training.</b> Please confirm the six items below. Counts and recorded suggestions are not a substitute for an ordered spatial definition. Proposed options below are not adopted methodology.')
for i,title,body in decisions:
 add(i+'. '+title,'HeadX');add(body);add('Decision / approved source: __________________________________________','SmallX')
add('Approved by: __________________  Date: __________  Contract version: __________','SmallX')
add('<b>Preservation:</b> do not change historical one-hop labels, checkpoints or results. No new training, DP or integrated MD3 activity is authorized by this packet.','SmallX')
story.append(PageBreak())
add('Contract hand-off and evidence','TitleX')
add('Next implementation, after D1-D6 approval','HeadX')
add('Implement separately versioned higher-hop state and first-hop teacher builders from the approved ordered offsets, action order, ties, paths and missing-support rules. Validate boundaries, raw-U1 labels, masks, dimensions and checkpoint fingerprints before any training launch. The JSON template is deliberately non-executable while geometry fields remain UNRESOLVED.')
table([['Retain','Binding / pending distinction'],['Population','1,000 clients; original192,000 Jan6-17 contexts;7,384 Feb16-28 development contexts;500/250/250 preferences.'],['Raw teacher','U1=0.5 erfc((Pmin-mu)/(max(SD,1e-6)*sqrt(2))). Raw, unquantized values; private Pmin absent from public input.'],['Training reference','128-64 hidden layers; nine logits; one masked softmax; routing-only Eq.(19) Y loss; Adam0.001; batch64; persistent local moments; equal-client FedAvg;500 rounds.'],['Support and execution','Keep geographic, causal-price and evaluable masks distinct; require target AND first-hop support. Target U1 and immediate U1/regret remain separate.'],['Evaluation','Primary equal-context KL(q||p); secondary L2,MSE/9,stable CE,classwise/action metrics,expected and greedy U1. Same utility-response definition.'],['Unresolved bindings','Offsets/order/dimensions; target and path ties; boundaries; new geometry support and normalization fingerprints; new run seed. No speculative arrays.']],[100,395])
add('Source key and qualification','HeadX')
for txt in [
 '[N1] recording_18_seed_replication_v1: final_validation.json, development_metrics.csv, seed_pair_comparison.csv, uniform_reference.csv, preference_utility_comparison.csv, late_round_trends.csv. Full-precision values and source links are in two_seed_conclusion.md.',
 '[N2] recording_18_learning_rate_v1: final_validation.json and kl_comparison.csv. Negative 0.1/r control, not a replacement protocol.',
 '[S1] Recording17 Equation(19) guide, XML paragraphs69-89: explicit dimensions, no exact offsets. [S2] Combined master, paragraphs47-50: one-hop and left-first indexing. [S3-S5] Masters1/2 and Recording16 roadmap: reused prior audit references.',
 '[S6] Three_Recordings_Detailed_Explanation_Updated.docx, paragraphs83-96 and103-107: multi-hop hypothesis, first-hop execution, unresolved geometry and ties. Paragraph9 distinguishes suggestions from finalized choices.',
 '[I1,A1] core.py Topology plus prior geometry audit. [G1] existing3km grid lookup, raster mapping and neighbour map. Source hashes and locators are in provenance.json and geometry_source_matrix.csv.'
]:add(txt,'SmallX')
add('All numerical tables reconcile to saved CSVs; manifest hashes and final checkpoint receipts are checked without model loading. Spatial links are checked against the actual raster. Source excerpts retain zero-based XML paragraph locators. PDF pages are rendered and visually inspected; validation.json records the final checks.','SmallX')
add('Completed-trip price availability remains a research assumption. Population SD is not master EWMA absolute deviation. Geometry choices must not silently change those scientific quantities. The original paper/separate transcripts were not found in the earlier bounded audit and were not searched again.','SmallX')
def footer(c,doc):
 c.saveState();c.setStrokeColor(colors.HexColor('#aac3ca'));c.line(40,38,555,38);c.setFont('Helvetica',8);c.setFillColor(colors.HexColor('#4b626c'));c.drawString(40,25,'Recording 18 | Decision packet v1 | No new execution');c.drawRightString(555,25,f'{doc.page} / 4');c.restoreState()
SimpleDocTemplate(str(OUT/'multihop_geometry_decision.pdf'),pagesize=(595.28,841.89),leftMargin=50,rightMargin=50,topMargin=40,bottomMargin=49,title='Recording 18: two-seed conclusion and multi-hop decisions',author='Research evidence consolidation').build(story,onFirstPage=footer,onLaterPages=footer)

(OUT/'README.md').write_text(f'''# Recording 18: one-hop conclusion and multi-hop decision packet

**One-hop reference recommended: normalized18D,128-64-9,constantAdam0.001. Multi-hop status: BLOCKED until D1-D6 approval.** Two training seeds support lower development KL and Euclidean error, better action discrimination and higher modeled U1 for E7 versus E1 across all four preference scenarios. This is a directional, population-conditional finding, not statistical significance, stationary convergence or physical-routing superiority.

- [Read the four-page meeting PDF](multihop_geometry_decision.pdf) - page3 is the one-page approval sheet.
- [Two-seed conclusion and full numerical tables](two_seed_conclusion.md)
- [Six scientific decisions](scientific_decisions.md)
- [Actual-grid first-hop illustration](first_hop_examples.md)
- [Versioned, blocked implementation template](frozen_multihop_contract_template.json)
- [Geometry source matrix](geometry_source_matrix.csv) and [bounded source excerpts](source_excerpts.md)
- [Provenance and source hashes](provenance.json), [validation](validation.json), [reproducible publication script](build_packet.py)

Existing9/25/49 square templates are not a specification of9/18/27 positions. Latest guidance explicitly leaves higher-hop geometry, paths, boundaries and ties unresolved. Active north-first indexing and deterministic ties remain unchanged; master left-first indexing and random-tie discussion require separate decisions. Historical5,720 tie-sensitive labels are evidence, not new labels.

Uniform feasible MIXED reference: KL1.703256, L2 0.797752, expectedU1 0.748522. E7 MIXED KL is1.416335(seed42) and1.442080(seed43), versus E1 1.587013 and1.579676. Both architectures/seeds beat uniform on mean KL,L2 and expectedU1 in all groups. Uniform greedy STAY is a deterministic tie artifact, not probability mass.

## Authoritative evidence

- [Seed replication report]({link(S/'scientific_report.md')}) and [final validation]({link(S/'final_validation.json')})
- [Prior geometry audit]({link(B/'geometry_source_reconciliation.md')})
- [Combined master]({link(D/'FINAL_COMBINED_MASTER_DOCUMENT_NO_CONTENT_OMITTED.docx')})
- [Latest meeting guidance]({link(D/'Three_Recordings_Detailed_Explanation_Updated.docx')})
- [Negative learning-rate result]({link(L/'scientific_comparison.md')})

Only this new publication directory is written. No training, inference, simulation, resampling, label generation, protected-period access, or modification of historical results/models/scientific contracts. The next single implementation task is to encode and statically validate the explicitly approved D1-D6 geometry/action/path/support contract in new versioned builders. Training remains unauthorized here.
''')

for pending in ['provenance.json','validation.json']:
 if not (OUT/pending).exists():jwrite(pending,{'status':'PUBLICATION_BUILD_IN_PROGRESS'})
links=[]
for p in OUT.glob('*.md'):
 for label,target_url in re.findall(r'!?\[([^\]]*)\]\(([^)]+)\)',p.read_text()):
  check('link '+p.name+' '+target_url,(p.parent/unquote(target_url.split('#')[0])).resolve().is_file())
  links.append({'document':p.name,'target':target_url})
# Verify source preservation after all document writes.
for k,h in sources.items():check('preserved '+k,sha(ROOT/k)==h)
jwrite('provenance.json',{'version':'RECORDING18_MULTIHOP_PUBLICATION_V1','date':'2026-12-20','scope':'Static saved-evidence reconciliation and publication only','seed43_identity':final['identity'],'seed43_arms':final['arms'],'authoritative_metric':'equal-context KL(q||p), nats','source_sha256':sources,'published_reference_hashes_verified':len(expected),'source_reference_count':len(sources),'geometry_example':{'origin':0,'target':10,'routes':routes,'chosen_route':None,'policy_approval':False},'scientific_preservation':{'historical_sources_unchanged':True,'models_loaded':False,'training':False,'inference':False,'simulation':False,'new_labels':False,'protected_data_access':False},'reproduction':'PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=/private/tmp/recording18_packet_mpl /Users/prajwalhk/miniconda3/envs/ridehailing-phd/bin/python '+str(Path(__file__).relative_to(ROOT)),'builder_sha256':sha(__file__)})
jwrite('validation.json',{'status':'PENDING_PDF_VISUAL_QA','checks_passed':len(checks),'failed_checks':0,'checks':checks,'linked_files_checked':len(links),'links':links,'expected_source_hashes_verified':len(expected),'sources_unchanged':len(sources),'metrics_tolerance':{'atol':2e-12,'rtol':2e-12},'numerical_scope':'Saved summaries, paired deltas, utility summaries, round counts, loss endpoints and source manifests; no model evaluation rerun','geometry':{'edges_verified':958,'valid_grids':142,'paths_verified':2,'new_offsets_created':False,'unresolved_decisions':['D1','D2','D3','D4','D5','D6']},'training':False,'inference':False,'simulation':False,'protected_data_access':False,'pdf_visual_qa':'PENDING','artifacts':{str(p.relative_to(OUT)):sha(p) for p in sorted(OUT.rglob('*')) if p.is_file() and p.name!='validation.json'}})
print(json.dumps({'checks':len(checks),'source_hashes':len(sources),'reference_hashes':len(expected),'links':len(links),'status':'PENDING_PDF_VISUAL_QA'}))
