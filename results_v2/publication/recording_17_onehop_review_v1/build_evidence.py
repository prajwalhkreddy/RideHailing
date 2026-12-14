"""Read-only scientific consolidation: saved arrays/CSVs, no model imports or inference."""
from pathlib import Path
import hashlib,json,gzip,shutil,os,zipfile,xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[3];OUT=Path(__file__).resolve().parent
B=ROOT/'results_v2/routing_policy/recording_17_eq19_routing_v1'
ARMS={'E1':B,'E4':B/'e4_normalized_quantized_10bin_v1','E7':B/'e7_normalized_capacity_128_64_v1'}
EVAL={'E1':B/'evaluation_recovery_v1/attempt_001',**{a:p for a,p in ARMS.items() if a!='E1'}}
ACTIONS=['STAY','N','NE','E','SE','S','SW','W','NW'];GROUPS=['H05','H10','H15','MIXED']
colors={'E1':'#28639B','E4':'#CB7930','E7':'#16816A'}
(OUT/'figures').mkdir(exist_ok=True);(OUT/'sources').mkdir(exist_ok=True)
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
 return h.hexdigest()
def js(p,v):Path(p).write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')
def load(p):return json.loads(Path(p).read_text())
def rel(p):return str(Path(p).relative_to(ROOT))
hashes={};checks={};contracts={};ids={};histories={};responses={};rows=[];roundrows=[];late=[];confusions=[];baserecords=[]
def bind(p,h=None):
 p=Path(p);actual=sha(p)
 if h is not None:assert actual==h,('HASH',str(p),actual,h)
 if rel(p) in hashes:assert hashes[rel(p)]==actual
 hashes[rel(p)]=actual
 return actual
with np.load(B/'inputs/training_memory.npz',allow_pickle=False) as f:memory={k:f[k] for k in f.files}
with np.load(B/'evaluation_recovery_v1/inputs/development_contexts.npz',allow_pickle=False) as f:dev={k:f[k] for k in f.files}
assert memory['x'].shape==(192,1000,18) and dev['x'].shape==(7384,18)
assert np.unique(memory['preference_multipliers'],return_counts=True)[1].tolist()==[500,250,250]
assert dev['times'].dtype.kind=='U' and all(str(t).startswith('2026-02-') for t in dev['times'])
np.testing.assert_array_equal(memory['pmin'],memory['preference_multipliers']*22.354198442390455)
for p in [B/'inputs/training_memory.npz',B/'evaluation_recovery_v1/inputs/development_contexts.npz',B/'local_memory_examples.csv',B/'local_memory_validation.json',B/'training_population_manifest.json',B/'manual_example_validation.json',B/'normalization_bounds.json',B/'geometry_decision.json',B/'requirements_traceability.md']:bind(p)
pre=load(B/'evaluation_recovery_v1/preflight_validation.json')
for category in ['source_hashes','code_hashes']:
 for p,h in pre[category].items():bind(ROOT/p,h)
for arm,d in ARMS.items():
 final=load(d/'final_validation.json');c=load(d/('scientific_contract.json' if arm=='E1' else 'frozen_experiment_contract.json'))
 identity=hashlib.sha256(json.dumps(c,sort_keys=True,allow_nan=False,separators=(',',':')).encode()).hexdigest()
 assert final['status']=='COMPLETE' and final['identity']==identity and final['rounds']==500 and final['optimizer_updates']==500000 and final['frozen_state_unchanged']
 assert final['development_contexts']==7384 and final['protected_data_access']==False
 ids[arm]=identity;contracts[arm]=c
 for name in ['final_validation.json','source_identity.json','status.json','initialization.json']:bind(d/name)
 bind(d/('scientific_contract.json' if arm=='E1' else 'frozen_experiment_contract.json'))
 bind(d/'source_identity.json',c['source_identity_sha256'])
 for p,h in load(d/'source_identity.json')['hashes'].items():bind(ROOT/p,h)
 for p,h in final['artifacts'].items():bind(ROOT/p,h)
 pointer=load(d/'checkpoints/current.json');assert pointer==final['checkpoint'] and pointer['round']==500 and pointer['identity']==identity
 bind(d/'checkpoints/current.json');bind(d/'checkpoints'/pointer['file'],pointer['sha256'])
 (OUT/'sources'/arm).mkdir(exist_ok=True)
 for name in ['evaluation_metrics.csv','preference_utility_summary.csv','aggregate_response_comparison.csv','action_confusion.csv']:
  bind(EVAL[arm]/name);shutil.copyfile(EVAL[arm]/name,OUT/'sources'/arm/name)
 h=pd.read_csv(d/'aggregation_history.csv',float_precision='round_trip');histories[arm]=h;bind(d/'aggregation_history.csv');shutil.copyfile(d/'aggregation_history.csv',OUT/'sources'/arm/'aggregation_history.csv')
 assert h['round'].tolist()==list(range(1,501)) and h.optimizer_updates.iloc[-1]==500000 and h.presentations.iloc[-1]==32000000
 assert len(list((d/'rounds').glob('round_*.json.gz')))==500
 for n in range(1,501):
  p=d/'rounds'/f'round_{n:04d}.json.gz';bind(p);r=json.loads(gzip.decompress(p.read_bytes()));cr=pd.DataFrame(r['clients']);rec=r['record']
  assert r['identity']==identity and rec['round']==n and rec['optimizer_updates']==n*1000 and rec['presentations']==n*64000
  assert cr.client_id.tolist()==list(range(1000)) and (cr.examples==64).all() and np.isfinite(cr.select_dtypes('number')).all().all()
  assert (cr[[f'class_{k}_count' for k in range(9)]].sum(axis=1)==64).all()
  np.testing.assert_allclose(cr.local_ce.mean(),h.mean_local_ce.iloc[n-1],rtol=1e-14)
  np.testing.assert_allclose(cr.local_ce.std(ddof=0),h.std_local_ce.iloc[n-1],rtol=1e-14)
  schedule=hashlib.sha256(np.array(r['batch_indices'],dtype=np.int64).tobytes()).hexdigest()
  if arm=='E1':baserecords.append(schedule)
  else:assert schedule==baserecords[n-1]
  roundrows.append(dict(arm=arm,round=n,mean_local_ce=cr.local_ce.mean(),std_client_ce=cr.local_ce.std(ddof=0),p10_client_ce=cr.local_ce.quantile(.1),median_client_ce=cr.local_ce.median(),p90_client_ce=cr.local_ce.quantile(.9),min_client_ce=cr.local_ce.min(),max_client_ce=cr.local_ce.max()))
 tail=h.mean_local_ce.iloc[-50:].to_numpy();x=np.arange(451,501)
 late.append(dict(arm=arm,first_loss=h.mean_local_ce.iloc[0],last_loss=h.mean_local_ce.iloc[-1],mean_451_500=tail.mean(),sd_451_500=tail.std(),min_451_500=tail.min(),max_451_500=tail.max(),slope_per_round_451_500=np.polyfit(x,tail,1)[0],mean_401_450=h.mean_local_ce.iloc[400:450].mean(),late_mean_change=tail.mean()-h.mean_local_ce.iloc[400:450].mean(),mean_client_sd_451_500=h.std_local_ce.iloc[-50:].mean()))
 metrics=pd.read_csv(EVAL[arm]/'evaluation_metrics.csv',float_precision='round_trip');utility=pd.read_csv(EVAL[arm]/'preference_utility_summary.csv',float_precision='round_trip');aggregate=pd.read_csv(EVAL[arm]/'aggregate_response_comparison.csv',float_precision='round_trip')
 assert set(metrics.population)==set(['TRAIN']+GROUPS) and np.isfinite(metrics.select_dtypes('number')).all().all()
 resp=pd.read_csv(EVAL[arm]/'response_distributions.csv',float_precision='round_trip');responses[arm]=resp
 bind(EVAL[arm]/'response_distributions.csv');assert len(resp)==7384*4
 for group,g in resp.groupby('group',sort=False):
  assert g.context.tolist()==list(range(7384)) and (g.responses==1000).all()
  np.testing.assert_array_equal(g.origin,dev['origins']);np.testing.assert_array_equal(g.timestamp.astype(str),dev['times'])
  probabilities=g[[f'predicted_{i}' for i in range(9)]].to_numpy();frequencies=g[[f'empirical_{i}' for i in range(9)]].to_numpy();counts=g[[f'response_count_{i}' for i in range(9)]].to_numpy()
  assert np.isfinite(probabilities).all() and (probabilities>=0).all() and (probabilities[~dev['masks']]==0).all()
  np.testing.assert_allclose(probabilities.sum(1),1,rtol=0,atol=2e-15);np.testing.assert_array_equal(counts.sum(1),np.full(7384,1000));np.testing.assert_array_equal(frequencies,counts/1000)
  expect=np.zeros((7384,9),int)
  weights={'H05':[1000,0,0],'H10':[0,1000,0],'H15':[0,0,1000],'MIXED':[500,250,250]}[group]
  for col,w in enumerate(weights):expect[np.arange(7384),dev['y'][:,col]]+=w
  np.testing.assert_array_equal(counts,expect)
  distance=np.linalg.norm(probabilities-frequencies,axis=1);np.testing.assert_allclose(distance,g.euclidean_distance,rtol=1e-14,atol=1e-15)
  ag=aggregate.loc[aggregate.group==group].iloc[0];u=utility.loc[utility.group==group].iloc[0]
  np.testing.assert_allclose(distance.mean(),ag.mean_context_distance,rtol=1e-14)
  np.testing.assert_allclose(np.linalg.norm(probabilities.mean(0)-frequencies.mean(0)),ag.distance_between_aggregate_distributions,rtol=1e-14)
  for key in ['teacher_mean_u1','policy_expected_u1','policy_greedy_u1','euclidean_distance']:np.testing.assert_allclose(g[key].mean(),u[key],rtol=1e-14)
  if arm!='E1':
   base=responses['E1'];bb=base.loc[base.group==group]
   np.testing.assert_array_equal(counts,bb[[f'response_count_{i}' for i in range(9)]])
   np.testing.assert_array_equal(g.teacher_mean_u1,bb.teacher_mean_u1)
 for population in ['TRAIN']+GROUPS:
  row=metrics.loc[metrics.population==population].iloc[0].to_dict();row.update(arm=arm,parameters=11273 if arm=='E7' else 3593,rounds=500,clients=1000)
  if population!='TRAIN':
   row.update(utility.loc[utility.group==population].iloc[0].drop('group').to_dict());row['distance_between_aggregate_distributions']=float(aggregate.loc[aggregate.group==population,'distance_between_aggregate_distributions'].iloc[0]);row['vehicles_per_context']=1000
  rows.append(row)
 # Reconcile metrics from saved logits only. No checkpoint/model loading, forward passes or teacher regeneration.
 for population in ['TRAIN']+GROUPS:
  file=EVAL[arm]/('training_outputs.npz' if population=='TRAIN' else 'development_outputs.npz')
  bind(file)
  with np.load(file,allow_pickle=False) as f:z=f['logits'].astype(float);labels=f['labels'];m=f['masks']
  if population=='TRAIN':np.testing.assert_array_equal(labels,memory['y'].ravel());np.testing.assert_array_equal(m,memory['masks'].reshape(-1,9))
  else:np.testing.assert_array_equal(labels,dev['y']);np.testing.assert_array_equal(m,dev['masks'])
  if population=='MIXED':z=np.repeat(z,3,axis=0);m=np.repeat(m,3,axis=0);y=labels.ravel();w=np.tile([.5,.25,.25],7384)
  else:y=labels if population=='TRAIN' else labels[:,GROUPS.index(population)];w=np.ones(len(y))
  zm=np.where(m,z,-np.inf);pred=zm.argmax(1);mx=zm.max(1);ce=mx+np.log(np.exp(zm-mx[:,None]).sum(1))-zm[np.arange(len(y)),y]
  assert np.isfinite(ce).all() and np.take_along_axis(m,y[:,None],1).all()
  mr=metrics.loc[metrics.population==population].iloc[0];assert w.sum()==mr.N
  np.testing.assert_allclose(np.average(ce,weights=w),mr.masked_ce,rtol=1e-13)
  np.testing.assert_allclose(np.average(pred==y,weights=w),mr.accuracy,rtol=1e-14)
 checks[arm]=dict(status='PASS',identity=identity,checkpoint_sha256=pointer['sha256'],rounds=500,clients_per_round=1000,local_updates=500000,presentations=32000000,original_examples=192000,development_contexts=7384,published_artifacts_verified=len(final['artifacts']),same_schedule=True,finite_metrics=True,counts_masks_probabilities_and_ce_reconciled=True)
 print(arm,'validated',flush=True)
# All scientific fields except authorized treatments must match E1.
for arm in ['E4','E7']:
 for k,v in contracts['E1'].items():
  if k not in ['version','source_identity_sha256', 'input' if arm=='E4' else 'hidden']:assert contracts[arm][k]==v,(arm,k)
pd.DataFrame(rows).to_csv(OUT/'verified_comparison.csv',index=False)
pd.DataFrame(roundrows).to_csv(OUT/'client_loss_variation.csv',index=False);pd.DataFrame(late).to_csv(OUT/'late_round_diagnostics.csv',index=False)
comparison=pd.DataFrame(rows);deltas=[]
for arm in ['E4','E7']:
 for group in ['TRAIN']+GROUPS:
  aa=comparison[(comparison.arm==arm)&(comparison.population==group)].iloc[0];bb=comparison[(comparison.arm=='E1')&(comparison.population==group)].iloc[0]
  for metric in ['accuracy','balanced_accuracy','nonstay_recall','stay_fraction','masked_ce','euclidean_distance','policy_expected_u1','policy_greedy_u1']:
   if pd.notna(aa.get(metric)):deltas.append(dict(arm=arm,population=group,metric=metric,E1=bb[metric],value=aa[metric],difference=aa[metric]-bb[metric],percentage_point_difference=(aa[metric]-bb[metric])*100 if metric in ['accuracy','balanced_accuracy','nonstay_recall','stay_fraction'] else None))
pd.DataFrame(deltas).to_csv(OUT/'verified_differences.csv',index=False)
# Genuine recorded examples, copied rather than synthesized.
examples=pd.read_csv(B/'local_memory_examples.csv',float_precision='round_trip')
with np.load(ARMS['E4']/'inputs/quantized_states.npz',allow_pickle=False) as f:qx=f['training_x']
bind(ARMS['E4']/'inputs/quantized_states.npz')
mem=[]
for _,r in examples.iterrows():
 i=int(r.source_slot)-1;j=int(r.client_id);raw=np.array(json.loads(r.raw_state),float).reshape(9,2)
 np.testing.assert_array_equal(raw,memory['raw'][i,j]);np.testing.assert_array_equal(np.array(json.loads(r.normalized_state),np.float32),memory['x'][i,j])
 assert r.chosen_y_zero_based==memory['y'][i,j] and r.pmin==memory['pmin'][j]
 np.testing.assert_allclose(r[[f'utility_{a}' for a in range(9)]].to_numpy(float),memory['utilities'][i,j],rtol=1e-14,equal_nan=True)
 v=r.to_dict();v['legacy_illustrative_quantized_state']=v.pop('quantized_state');v['legacy_illustrative_bin_indices']=v.pop('quantization_bin_indices')
 v['E4_model_state']=json.dumps(qx[i,j].tolist());v['E1_E7_model_state']=v['normalized_state'];v['teacher_first_hop_action']=ACTIONS[int(r.chosen_y_zero_based)]
 v['source_context_index']=i;v['source_client_index']=j;v['selection_semantics']='Recorded utility teacher, not model-greedy action';mem.append(v)
pd.DataFrame(mem).to_csv(OUT/'memory_examples.csv',index=False)
# Same fixed representative context indices already used by E4/E7 export.
sel=[0,3692,7383];selected=[];contexts=[]
for j in sel:
 contexts.append(dict(context=j,timestamp=str(dev['times'][j]),origin=int(dev['origins'][j]),raw_state=json.dumps(np.where(np.isfinite(dev['raw'][j]),dev['raw'][j],np.nan).reshape(-1).tolist()),feasible_mask=json.dumps(dev['masks'][j].tolist()),candidate_grids=json.dumps(dev['grids'][j].tolist()),normalized_state=json.dumps(dev['x'][j].tolist()),teacher_H05=int(dev['y'][j,0]),teacher_H10=int(dev['y'][j,1]),teacher_H15=int(dev['y'][j,2])))
for arm,frame in responses.items():
 for r in frame[frame.context.isin(sel)].to_dict('records'):
  r['arm']=arm;r['preference_counts']={'H05':'1000/0/0','H10':'0/1000/0','H15':'0/0/1000','MIXED':'500/250/250'}[r['group']];selected.append(r)
pd.DataFrame(selected).to_csv(OUT/'response_distribution_examples.csv',index=False)
# JSON-encoded missing raw statistics use null, never invented zero.
for r in contexts:r['raw_state']=r['raw_state'].replace('NaN','null')
pd.DataFrame(contexts).to_csv(OUT/'fixed_context_examples.csv',index=False)
# Requirement evidence extracted from authoritative guide (text nodes indexed for traceability).
guide=ROOT/'notebooks/plan/masterdocument/Final_Routing_Policy_Implementation_Guidelines_Recordings_17_Equation19.docx';bind(guide)
with zipfile.ZipFile(guide) as z:xml=ET.fromstring(z.read('word/document.xml'))
texts=[''.join(t.itertext()) for t in xml.findall('.//{http://schemas.openxmlformats.org/wordprocessingml/2006/main}t')]
requirements=[('R1','Normalized 1/2/3-hop loss curves','PARTIAL','E1 one-hop complete; E2/E3 blocked by unspecified18/27 offset sets',383),('R2','Quantized 1/2/3-hop loss curves','PARTIAL','E4 one-hop complete; E5/E6 blocked by the same geometry decision',386),('R3','128-64 capacity comparison','COMPLETE','E7 matched one-hop versus E1; one seed only',246),('R4','Per-client Equation19 evidence,500 rounds','COMPLETE','1500 committed rounds;500000 updates per arm; local Y-only loss',250),('R5','Nine probabilities versus raw-utility responses','COMPLETE','7384 identical contexts,1000 responses each,4 preference scenarios',389),('R6','Local memory and utility examples','COMPLETE','20 saved examples; recorded raw utilities,inputs,Y,masks,next grid',392),('R7','Homogeneous and mixed preference evaluations','COMPLETE','H05/H10/H15 and500/250/250 MIXED frozen tests; no separate homogeneous training arms',395),('R8','Stable useful convergence','NOT DEMONSTRATED','Descriptive late-round diagnostics only; no predeclared stationarity or usefulness criterion',254),('R9','Full Equation19 including charging Z','PENDING','Routing-only Y objective; Z and OR term intentionally omitted',12),('R10','Privacy and integrated pricing learning','PENDING','No DP, integrated DQN or MD3 changes in these standalone arms',452),('R11','Authoritative indexing and higher-hop geometry','BLOCKED','North-first retained; master left-first discrepancy;5720 altered tie labels under alternative priority',449)]
pd.DataFrame([dict(id=a,requirement=b,status=c,evidence_or_gap=d,guide_text_node=i,guide_excerpt=texts[i]) for a,b,c,d,i in requirements]).to_csv(OUT/'requirement_completion.csv',index=False)
# Figures from verified saved CSVs only.
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
label='Mean client-local Equation (19) loss\n(routing-only Y objective)'
for other in ['E4','E7']:
 fig,ax=plt.subplots(figsize=(9,4))
 for a in ['E1',other]:ax.plot(histories[a]['round'],histories[a].mean_local_ce,label=a,color=colors[a],lw=1.1)
 ax.set(xlabel='Actual FedAvg communication round',ylabel=label);ax.legend();fig.tight_layout();fig.savefig(OUT/'figures'/f'loss_E1_{other}.png',dpi=180);plt.close(fig)
v=pd.DataFrame(roundrows);fig,axes=plt.subplots(1,2,figsize=(10,3.7))
for a in ARMS:
 vv=v[v.arm==a];axes[0].plot(vv['round'],vv.std_client_ce,label=a,color=colors[a]);axes[1].plot(histories[a]['round'].iloc[-50:],histories[a].mean_local_ce.iloc[-50:],color=colors[a],label=a,lw=1)
axes[0].set(xlabel='FedAvg round',ylabel='Across-client local CE standard deviation');axes[1].set(xlabel='FedAvg round451-500',ylabel=label);axes[0].legend();fig.tight_layout();fig.savefig(OUT/'figures'/'variation_and_late_rounds.png',dpi=180);plt.close(fig)
for j in sel:
 fig,ax=plt.subplots(figsize=(9,3.8));xx=np.arange(9)
 for pos,a in enumerate(ARMS):
  r=responses[a].query('context==@j and group=="MIXED"').iloc[0];ax.bar(xx+(pos-1.5)*.19,[r[f'predicted_{k}'] for k in range(9)],.19,label=a,color=colors[a])
 r=responses['E1'].query('context==@j and group=="MIXED"').iloc[0];ax.bar(xx+1.5*.19,[r[f'empirical_{k}'] for k in range(9)],.19,label='Utility responses',color='#444444')
 ax.set(xticks=xx,xticklabels=ACTIONS,ylabel='Probability / response frequency',ylim=(0,1.05),title=f'Context{j}; origin{int(r.origin)}; MIXED500/250/250;1000 valid responses');ax.legend(ncol=4);fig.tight_layout();fig.savefig(OUT/'figures'/f'response_context_{j}.png',dpi=180);plt.close(fig)
fig,axes=plt.subplots(1,2,figsize=(10,3.8));xx=np.arange(4)
for k,a in enumerate(ARMS):
 rr=comparison[(comparison.arm==a)&(comparison.population!='TRAIN')].set_index('population').loc[GROUPS]
 axes[0].bar(xx+(k-1)*.24,rr.euclidean_distance,.24,label=a,color=colors[a]);axes[1].bar(xx+(k-1)*.24,rr.policy_expected_u1,.24,label=a,color=colors[a])
for ax in axes:ax.set(xticks=xx,xticklabels=GROUPS);ax.legend()
axes[0].set(ylabel='Mean per-state Euclidean distance');axes[1].set(ylabel='Policy-expected modeled U1',ylim=(0,1));fig.tight_layout();fig.savefig(OUT/'figures'/'distance_and_utility.png',dpi=180);plt.close(fig)
fig,axes=plt.subplots(1,2,figsize=(10,3.8))
for ax,pop in zip(axes,['TRAIN','MIXED']):
 rr=comparison[comparison.population==pop].set_index('arm').loc[list(ARMS)];xx=np.arange(3)
 ax.bar(xx-.18,rr.accuracy*100,.36,label='Accuracy',color='#28639B');ax.bar(xx+.18,rr.balanced_accuracy*100,.36,label='Balanced accuracy',color='#16816A');ax.set(xticks=xx,xticklabels=list(ARMS),title=pop,ylabel='Percent',ylim=(0,80));ax.legend()
fig.tight_layout();fig.savefig(OUT/'figures'/'action_metrics.png',dpi=180);plt.close(fig)
# Exact provenance of all sources checked, plus copied small source tables.
js(OUT/'evidence_provenance_manifest.json',dict(title='Recording17 - One-Hop Interim Results',source_sha256=hashes,arms=checks,action_order=ACTIONS,guide=rel(guide),read_only_scientific_consolidation=True,no_model_loading=True,new_inference=0,new_optimizer_updates=0,protected_label_access=False))
js(OUT/'evidence_validation.json',dict(status='PASS',arms=checks,original_examples=192000,memory_examples=len(mem),representative_context_ids=sel,response_example_rows=len(selected),all_saved_numeric_metrics_reconciled=True,exact_shared_sampling=True,source_files_verified=len(hashes),published_artifacts_verified=sum(x['published_artifacts_verified'] for x in checks.values()),limitations=['One seed','Fixed February contexts','No stationary convergence test','No closed-loop physical utility evidence','36D/54D unresolved','North-first/master left-first discrepancy retained']))
print(pd.DataFrame(late).to_string(index=False));print('SOURCE_FILES',len(hashes));print(comparison[comparison.population=='MIXED'][['arm','accuracy','balanced_accuracy','masked_ce','euclidean_distance','policy_expected_u1','policy_greedy_u1']].to_string(index=False))
