"""Documentation-only consolidation of frozen CSV/JSON evidence; no model imports."""
from pathlib import Path
import csv,hashlib,json,shutil,subprocess
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[4]; OUT=Path(__file__).resolve().parents[1]
RP=ROOT/'results_v2/routing_policy'; PUB=ROOT/'results_v2/publication'
ONE=PUB/'recording_17_onehop_review_v1'; THREE=PUB/'recording_18_three_hop_comparison_v1'
MATCH=RP/'recording_18_18d_36d_54d_matched_comparison_v1'
SOURCES={}; EXPECTED={}; inventory=[]
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
def source(p):
 p=Path(p);key=str(p.relative_to(ROOT));h=sha(p)
 if key in EXPECTED:assert h==EXPECTED[key],key
 SOURCES[key]=h;return p
def js(p):return json.loads(source(p).read_text())
def table(p,name=None):
 source(p);d=pd.read_csv(p,float_precision='round_trip')
 if name:shutil.copyfile(p,OUT/'tables'/name)
 return d
def savej(name,v):(OUT/name).write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')
for p,k in [(ONE/'evidence_provenance_manifest.json','source_sha256'),(THREE/'provenance.json','source_hashes')]:EXPECTED.update(js(p)[k])
for base,fname in [(ONE,'package_validation.json'),(THREE,'final_validation.json')]:
 d=js(base/fname)
 for k,v in d.get('artifacts',d.get('artifact_hashes',{})).items():
  if isinstance(v,str) and len(v)==64:EXPECTED[str((base/k).relative_to(ROOT))]=v
master=ROOT/'notebooks/plan/masterdocument'
authorities=['FINAL_COMBINED_MASTER_DOCUMENT_NO_CONTENT_OMITTED.docx','Final_Routing_Policy_Implementation_Guidelines_Recordings_17_Equation19.docx','Three_Recordings_Detailed_Explanation_Updated.docx','Final_Implementation_Decisions_Six_Pending_Questions.docx']
for a in authorities:source(master/a)
# Reconcile all 36 saved results directly, without re-evaluating a model.
d=table(THREE/'tables/matched_distribution_metrics.csv','matched_distribution_metrics.csv')
original=table(MATCH/'matched_distribution_metrics.csv')
pd.testing.assert_frame_equal(d,original[d.columns],check_exact=True)
assert (original.invalid_greedy_actions==0).all()
assert len(d)==36 and (d.contexts==7384).all() and not d[['group','policy','teacher']].duplicated().any()
prior_u=table(THREE/'tables/matched_immediate_utility.csv')
u=table(MATCH/'matched_immediate_utility.csv','matched_immediate_utility.csv')
utility_serialization_delta=float(np.max(np.abs(prior_u.select_dtypes('number').values-u.select_dtypes('number').values)))
pd.testing.assert_frame_equal(prior_u,u,check_exact=False,rtol=0,atol=4e-16)
gap=table(THREE/'tables/teacher_opportunity_gap.csv','teacher_opportunity_gap.csv')
assert len(u)==len(gap)==12
for g in ['H05','H10','H15','MIXED']:
 x=u[u.group==g].set_index('policy')
 assert x.loc['18D','expected_immediate_u1']>x.loc['36D','expected_immediate_u1']>x.loc['54D','expected_immediate_u1']
 assert x.loc['18D','greedy_immediate_u1']>x.loc['36D','greedy_immediate_u1']>x.loc['54D','greedy_immediate_u1']
for pol in ['18D','36D','54D']:
 for col in ['expected_immediate_u1','greedy_immediate_u1']:
  a=u[u.policy==pol].set_index('group')[col]
  assert abs(a.MIXED-(.5*a.H05+.25*a.H10+.25*a.H15))<1e-14
for col in ['teacher_target_u1','teacher_firsthop_u1']:
 assert np.isfinite(gap[col]).all()
assert np.max(np.abs(gap.teacher_target_u1-gap.teacher_firsthop_u1-gap.target_minus_firsthop_u1))<1e-14
train=table(THREE/'tables/training_diagnostics.csv','training_diagnostics.csv')
raw=table(THREE/'tables/raw_training_curves.csv','raw_training_curves.csv')
ident=table(THREE/'tables/experiment_identity.csv','experiment_identity.csv')
assert (ident['rounds']==500).all() and (ident.updates==500000).all() and (ident.presentations==32000000).all()
one=table(ONE/'verified_comparison.csv','onehop_metrics.csv')
mem=table(ONE/'memory_examples.csv','memory_examples.csv')
responses=table(ONE/'response_distribution_examples.csv','response_distribution_examples.csv')
assert len(mem)==20
for r in responses.to_dict('records'):
 p=np.array([r[f'predicted_{i}'] for i in range(9)]);q=np.array([r[f'empirical_{i}'] for i in range(9)])
 assert abs(p.sum()-1)<1e-12 and abs(q.sum()-1)<1e-12
 assert abs(np.linalg.norm(p-q)-r['euclidean_distance'])<1e-12
lr=table(RP/'recording_18_learning_rate_v1/kl_comparison.csv','learning_rate_kl.csv')
table(RP/'recording_18_learning_rate_v1/action_metric_comparison.csv','learning_rate_actions.csv')
table(RP/'recording_18_learning_rate_v1/preference_utility_comparison.csv','learning_rate_utility.csv')
seed=table(RP/'recording_18_seed_replication_v1/seed_pair_comparison.csv','seed_pair_comparison.csv')
for a in ['recording_18_learning_rate_v1','recording_18_seed_replication_v1']:
 js(RP/a/'final_validation.json');source(RP/a/'scientific_contract.json')
source(RP/'recording_17_eq19_routing_v1/normalization_bounds.json')
source(RP/'recording_17_eq19_routing_v1/e4_normalized_quantized_10bin_v1/frozen_experiment_contract.json')
# Version-matched completed campaigns and checkpoint identities, hashing only.
arms={
 'E1':RP/'recording_17_eq19_routing_v1',
 'E4':RP/'recording_17_eq19_routing_v1/e4_normalized_quantized_10bin_v1',
 'E7':RP/'recording_17_eq19_routing_v1/e7_normalized_capacity_128_64_v1',
 '36D':RP/'recording_18_multihop_36d_campaign_v1',
 '54D':RP/'recording_18_multihop_54d_campaign_v1'}
completed=[];checkpoint_records=[]
for name,folder in arms.items():
 f=folder/('evaluation_recovery_v1/final_validation.json' if name=='E1' else 'final_validation.json');v=js(f)
 assert v.get('rounds',v.get('completed_rounds'))==500 and v['optimizer_updates']==500000
 if 'presentations' in v:assert v['presentations']==32000000
 else:
  history=table(folder/'aggregation_history.csv')
  assert len(history)==500 and history.presentations.iloc[-1]==32000000 and (history.participants==1000).all()
 pointer=js(folder/'checkpoints/current.json');payload=folder/'checkpoints'/pointer['file']
 assert sha(source(payload))==pointer['sha256']
 checkpoint_records.append(dict(arm=name,path=str(payload.relative_to(ROOT)),sha256=pointer['sha256'],round=pointer['round']))
 if name in ['36D','54D']:assert js(folder/'approved_contract.json')['status']=='APPROVED'
 else:source(folder/('scientific_contract.json' if name=='E1' else 'frozen_experiment_contract.json'))
 completed.append(dict(experiment=name,hops=1 if name.startswith('E') else int(name[:2])//18,input_dimension=18 if name.startswith('E') else int(name[:2]),architecture='64-32-9' if name in ['E1','E4'] else '128-64-9',preprocessing='Normalized + ten-bin midpoints' if name=='E4' else 'Normalized',rounds=500,local_updates=500000,presentations=32000000,status='COMPLETE_VALIDATED',evidence=str(f.relative_to(ROOT))))
# Bounded inventory: only the current Recording17/18 study directories; no model execution.
scan=[]
for path in [RP/'recording_17_eq19_routing_v1', *[p for p in RP.iterdir() if p.is_dir() and p.name.startswith('recording_18_')]]:
 for f in path.rglob('final_validation.json'):
  if not any(x in f.parts for x in ['pilot','development_attempts','preflight_revisions']):scan.append(str(f.relative_to(ROOT)))
for name,dim,quant in [('E2',36,False),('E3',54,False),('E5',36,True),('E6',54,True)]:
 completed.append(dict(experiment=name,hops=dim//18,input_dimension=dim,architecture='64-32-9',preprocessing='Normalized + quantized' if quant else 'Normalized',rounds=0,local_updates=0,presentations=0,status='PENDING',evidence='No matching validated campaign found in bounded Recording17/18 evidence inventory'))
pd.DataFrame(completed).to_csv(OUT/'tables/experiment_matrix.csv',index=False)
# Additional original summaries used for historical and integrated scope.
for n in ['original_frozen_performance.csv','corrected_development.csv','adam_reset_development.csv','training_fit.csv']:
 table(PUB/'recording_16_learning_review_v1/tables'/n,'recording16_'+n)
source(PUB/'recording_16_learning_review_v1/README.md')
ew=js(RP/'recording_18_ewma_validation_v1/validation.json');js(RP/'recording_18_ewma_validation_v1/saved_evidence_validation.json')
table(RP/'recording_18_ewma_validation_v1/saved_evidence_comparison.csv','ewma_saved_grid_comparison.csv')
source(PUB/'corrected_md3_two_episode_meeting_review/v1/README.md');js(PUB/'corrected_md3_two_episode_meeting_review/v1/validation.json')
source(PUB/'md3_fifty_episode_analysis/README.md')
geo=js(RP/'recording_18_multihop_contract_v1/scientific_contract.json')
savej('tables/geometry_membership.json',{k:geo[k] for k in ['ordered_reference_ids','ordered_offsets','geometry_identity','feature_order','action_order']})
# Reuse validated scientific graphics exactly.
figs=[('onehop_loss',ONE/'figures/loss_E1_E7.png','E1 and E7 raw client-local Y loss','FedAvg round','Mean client-local CE (nats)','500 rounds; 1000 clients/round',ONE/'sources/E7/aggregation_history.csv'),
 ('quantization_loss',ONE/'figures/loss_E1_E4.png','E1 and E4 raw client-local Y loss','FedAvg round','Mean client-local CE (nats)','500 rounds; 1000 clients/round',ONE/'sources/E4/aggregation_history.csv'),
 ('response',ONE/'figures/response_context_3692.png','Nine-action model versus utility response','North-first action','Probability / response frequency','Context 3692; 1000 responses/scenario',ONE/'response_distribution_examples.csv'),
 ('immediate_utility',THREE/'figures/immediate_utility.png','Preference-wise immediate U1','Preference group','Modeled U1 (dimensionless)','7384 contexts per policy/group',THREE/'tables/matched_immediate_utility.csv'),
 ('matched_kl',THREE/'figures/matched_kl.png','All 36 fixed-teacher comparisons','Policy and teacher identity','Mean KL(q||p), nats','7384 contexts per combination',THREE/'tables/matched_distribution_metrics.csv'),
 ('teacher_gap',THREE/'figures/teacher_horizon_gap.png','Native teacher destination and first-hop U1','Teacher / preference','Modeled U1 (dimensionless)','7384 contexts per teacher/group',THREE/'tables/teacher_opportunity_gap.csv'),
 ('threehop_loss',THREE/'figures/raw_learning_curves.png','Raw local loss and client variation','Actual FedAvg round','Mean and SD of client-local CE (nats)','500 rounds; 1000 clients/round',THREE/'tables/raw_training_curves.csv'),
 ('stay_dominance',PUB/'recording_16_learning_review_v1/figures/stay_dominance.png','Recording16 STAY dominance','Hop condition','Decision fraction','624000 frozen decisions per historical arm',PUB/'recording_16_learning_review_v1/tables/original_frozen_performance.csv'),
 ('adam_reset',PUB/'recording_16_learning_review_v1/figures/adam_reset_negative.png','Negative Adam-reset action result','Original versus reset control','Action metrics','Saved fixed training/development populations',PUB/'recording_16_learning_review_v1/tables/adam_reset_development.csv'),
 ('learning_rate',RP/'recording_18_learning_rate_v1/figures/kl_q_p.png','Controlled inverse-round learning rate','Preference group','Mean KL(q||p), nats','7384 contexts per arm/group',RP/'recording_18_learning_rate_v1/kl_comparison.csv'),
 ('replication',RP/'recording_18_seed_replication_v1/figures/kl_q_p.png','Paired one-hop capacity replication','Preference group / seed','Mean KL(q||p), nats','7384 contexts per arm/group; two seeds',RP/'recording_18_seed_replication_v1/development_metrics.csv')]
for name,path,title,x,y,n,data in figs:
 source(path);source(data);dest=OUT/'figures'/f'{name}.png';shutil.copyfile(path,dest)
 inventory.append(dict(kind='figure',id=name,file=str(dest.relative_to(OUT)),title=title,x_axis=x,y_axis=y,population=n,source=str(path.relative_to(ROOT)),numeric_source=str(data.relative_to(ROOT)),treatment='Exact copy of validated source figure'))
# Spatial reference is a scientific plot of the approved coordinates, not inferred geometry.
fig,axs=plt.subplots(1,3,figsize=(12,4),layout='constrained')
colors=['#1f77b4','#ff7f0e','#9467bd']
for i,(ax,key) in enumerate(zip(axs,['1','2','3'])):
 arr=np.array(geo['ordered_offsets'][key]);ids=geo['ordered_reference_ids'][key]
 ax.scatter(arr[:,1],arr[:,0],s=550,marker='s',c=colors[i],alpha=.18,edgecolor=colors[i])
 for (r,c),rid in zip(arr,ids):ax.text(c,r,rid,ha='center',va='center',fontsize=9)
 ax.scatter([0],[0],s=650,marker='s',facecolor='none',edgecolor='black',linewidth=1.7)
 ax.set(xlim=(-3.6,3.6),ylim=(3.6,-3.6),xticks=range(-3,4),yticks=range(-3,4),xlabel='Relative column (cells)',ylabel='Relative row (cells)',title=f'{int(key)*18}D: {len(arr)} positions')
 ax.set_aspect('equal');ax.grid(alpha=.2)
fig.savefig(OUT/'figures/geometry.png',dpi=200,bbox_inches='tight',pad_inches=.15);plt.close(fig)
inventory.append(dict(kind='figure',id='geometry',file='figures/geometry.png',title='Approved nested observation memberships',x_axis='Relative column (3-km cells)',y_axis='Relative row (3-km cells)',population='9/18/27 positions; 142 valid origin grid topology',source=str((RP/'recording_18_multihop_contract_v1/scientific_contract.json').relative_to(ROOT)),numeric_source='tables/geometry_membership.json',treatment='Coordinate plot of confirmed arrays; conventions from approved campaign contracts'))
for f in sorted((OUT/'tables').glob('*.csv')):inventory.append(dict(kind='table',id=f.stem,file=str(f.relative_to(OUT)),title=f.stem.replace('_',' '),x_axis='',y_axis='',population=str(len(pd.read_csv(f)))+' rows',source='',numeric_source='',treatment='Frozen table copied verbatim or explicit configuration inventory'))
pd.DataFrame(inventory).to_csv(OUT/'figure_table_inventory.csv',index=False)
savej('numeric_validation.json',dict(status='PASS',matched_results=36,source_numeric_discrepancy=0,utility_rows=12,prior_publication_utility_serialization_delta=utility_serialization_delta,utility_precision_note='Prior MIXED publication arithmetic differs by at most two float64 ULPs; authoritative matched-source decimals retained here. Tolerance 4e-16, no scientific or six-decimal display effect.',teacher_gap_rows=12,response_examples=36,memory_examples=20,completed_main_arms=5,rounds_per_arm=500,updates_per_arm=500000,presentations_per_arm=32000000,training=False,inference=False,new_teacher_labels=False))
savej('evidence_provenance.json',dict(review_date='2026-12-23',source_sha256=SOURCES,checkpoint_identities=checkpoint_records,bounded_campaign_manifest_inventory=scan,missing_conditions=['E2:36D64-32normalized','E3:54D64-32normalized','E5:36D64-32quantized','E6:54D64-32quantized'],original_manuscript='Standalone original journal not located in bounded root/notebooks/plan source search; equations checked against actual combined master and Recording17/18 transcriptions; no substitute paper used',scope='Documentation only; all historical sources preserved',root_readme_before_sha256=sha(ROOT/'README.md')))
print('Verified 36 matched results, 12 utilities, 12 teacher gaps; sources',len(SOURCES),'figures',len(figs)+1)
