"""Recording 18: bounded saved-evidence postprocessing. Never imports a model."""
from pathlib import Path
import csv, hashlib, json, sys, zipfile, xml.etree.ElementTree as ET
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.routing_study.distribution_validation import (
    ACTIONS, CONTRACT, masked_log_softmax, distribution_metrics, summarize)
OUT=ROOT/'results_v2/routing_policy/recording_18_distribution_validation_v1'
B=ROOT/'results_v2/routing_policy/recording_17_eq19_routing_v1'
REVIEW=ROOT/'results_v2/publication/recording_17_onehop_review_v1'
OLD=ROOT/'results_v2/routing_policy/recording_16_standalone_study'
ARMS={'E1':B,'E4':B/'e4_normalized_quantized_10bin_v1','E7':B/'e7_normalized_capacity_128_64_v1'}
EVAL={**ARMS,'E1':B/'evaluation_recovery_v1/attempt_001'}
GROUPS=['H05','H10','H15','MIXED']
SHARES={'H05':[1000,0,0],'H10':[0,1000,0],'H15':[0,0,1000],'MIXED':[500,250,250]}
HASHES={}
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for block in iter(lambda:f.read(1048576),b''):h.update(block)
 return h.hexdigest()
def rel(p):return str(Path(p).relative_to(ROOT))
def bind(p,expected=None):
 p=Path(p);h=sha(p)
 if expected is not None and h!=expected:raise ValueError('Source hash mismatch: '+rel(p))
 if rel(p) in HASHES and HASHES[rel(p)]!=h:raise ValueError('Source mutated: '+rel(p))
 HASHES[rel(p)]=h;return h

def load(p):
 bind(p);return json.loads(Path(p).read_text())
def js(p,x):Path(p).write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def table(p):bind(p);return pd.read_csv(p,float_precision='round_trip')
def archive(p):
 bind(p)
 with np.load(p,allow_pickle=False) as z:return {k:z[k] for k in z.files}
def equal(a,b):np.testing.assert_array_equal(a,b)
def close(a,b):np.testing.assert_allclose(a,b,rtol=1e-12,atol=1e-12)

def sources():
 prior=load(REVIEW/'evidence_provenance_manifest.json')
 for p,h in prior['source_sha256'].items():bind(ROOT/p,h)
 publication=load(REVIEW/'package_validation.json')
 assert publication['status']=='PASS'
 for p,h in publication['output_sha256'].items():bind(REVIEW/p,h)
 docs={}
 for name in ['Three_Recordings_Detailed_Explanation_Updated.docx','FINAL_COMBINED_MASTER_DOCUMENT_NO_CONTENT_OMITTED.docx','MASTER DOCUMENT1.docx','MASTER DOCUMENT2.docx','Recording_16_16_2_Implementation_Roadmap.docx','Final_Routing_Policy_Implementation_Guidelines_Recordings_17_Equation19.docx']:
  path=ROOT/'notebooks/plan/masterdocument'/name;bind(path)
  with zipfile.ZipFile(path) as z:root=ET.fromstring(z.read('word/document.xml'))
  docs[name]=[''.join(p.itertext()) for p in root.findall('.//{http://schemas.openxmlformats.org/wordprocessingml/2006/main}p')]
 identities={}
 for arm,path in ARMS.items():
  final=load(path/'final_validation.json')
  contract=load(path/('scientific_contract.json' if arm=='E1' else 'frozen_experiment_contract.json'))
  identity=hashlib.sha256(json.dumps(contract,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
  assert final['status']=='COMPLETE' and final['identity']==identity and final['rounds']==500
  assert final['optimizer_updates']==500000
  if 'presentations' in final: assert final['presentations']==32000000
  assert final['development_contexts']==7384 and not final['protected_data_access']
  assert contract['actions']==list(ACTIONS) and contract['clients']==1000 and contract['privacy']=='NONPRIVATE'
  source=load(path/'source_identity.json');bind(path/'source_identity.json',contract['source_identity_sha256'])
  for p,h in source['hashes'].items():bind(ROOT/p,h)
  for p,h in final['artifacts'].items():bind(ROOT/p,h)
  pointer=load(path/'checkpoints/current.json');assert pointer==final['checkpoint']
  bind(path/'checkpoints'/pointer['file'],pointer['sha256'])
  history=table(path/'aggregation_history.csv');equal(history['round'],np.arange(1,501))
  assert len(list((path/'rounds').glob('round_*.json.gz')))==500
  assert history.optimizer_updates.iloc[-1]==500000 and history.presentations.iloc[-1]==32000000
  identities[arm]={'experiment_identity':identity,'checkpoint':pointer,'rounds':500,'original_examples':192000,'development_contexts':7384,'contract':contract}
 return docs,identities


def occupancy(dev,identities):
 """Exact saved historical one-hop origin counts; not human-observed weights."""
 base=OLD/'stay_dominance_diagnosis_v1';prov=load(base/'provenance.json');art=load(base/'artifact_manifest.json')
 occpath=base/'evaluation_grid_occupancy.csv';bind(occpath,art['artifacts'][occpath.name])
 occ=table(occpath);occ=occ[(occ.hop==1)&(occ.split=='EVALUATION')]
 run=OLD/'action_support_v1/activation_v1/comparison_campaign_v1/hop1'
 config=load(run/'frozen_configuration.json');assert config['action_support_fingerprint']==identities['E1']['contract']['action_support_fingerprint']
 bind(ROOT/config['topology'],prov['source_hashes'][config['topology']])
 bundle=archive(ROOT/config['bundle']);bind(ROOT/config['bundle'],config['bundle_sha256'])
 t=pd.to_datetime(bundle['times'].astype(str),utc=True)
 cutoff=pd.to_datetime(bundle['observation_cutoffs'].astype(str),utc=True)
 assert (cutoff<=t).all() and t.max()<pd.Timestamp('2026-03-01T05:00Z')
 assert set(dev['origins'])==set(range(142))
 configured=pd.to_datetime(config['evaluation_times'],utc=True)
 context_times=pd.to_datetime(dev['times'],utc=True)
 assert pd.to_datetime(config['training_times'],utc=True).max()<context_times.min()
 assert pd.Timestamp(config['normalization_fit_end'])<context_times.min()
 lookup={stamp:i for i,stamp in enumerate(configured)}
 counts={};rows=[];matched_sources=[]
 for stamp in context_times.unique():
  j=lookup[stamp];path=run/'evaluation'/f'slot_{j:04d}.csv'
  bind(path,prov['source_hashes'][rel(path)]);f=table(path).sort_values('vehicle_id')
  equal(f.vehicle_id,np.arange(1000));assert (pd.to_datetime(f.timestamp,utc=True)==stamp).all()
  assert f.origin.between(0,141).all() and (f.action_support_fingerprint==config['action_support_fingerprint']).all()
  prefs=f.preference.to_numpy();values,n=np.unique(prefs,return_counts=True)
  close(values,np.array([.5,1.,1.5])*identities['E1']['contract']['Pbase']);equal(n,[500,250,250])
  c=np.bincount(f.origin.to_numpy(int),minlength=142)
  old=occ[occ.slot==j+1].sort_values('grid');equal(old.grid,np.arange(142));equal(old['count'],c)
  counts[stamp]=c;matched_sources.append(rel(path))
 for i,(stamp,origin) in enumerate(zip(context_times,dev['origins'])):
  rows.append({'context':i,'timestamp':str(dev['times'][i]),'origin':int(origin),'vehicle_count':int(counts[stamp][origin]),'historical_slot':lookup[stamp]+1})
 frame=pd.DataFrame(rows);assert len(frame)==7384 and len(counts)==52 and frame.vehicle_count.sum()==52000
 frame.to_csv(OUT/'vehicle_context_weights.csv',index=False)
 evidence={'status':'VALID_SAVED_POLICY_DEPENDENT_OCCUPANCY','primary':'EQUAL_CONTEXT','secondary':'LEGACY_RECORDING16_HOP1_VEHICLE_FREQUENCY',
 'human_or_NYC_observed_occupancy':False,'meaning':'Actual saved decision-time simulated vehicle-origin counts from historical Recording16 hop1 frozen evaluation, before its next action; not regenerated.',
 'normalization_fit_end':config['normalization_fit_end'],'historical_training_end':config['training_times'][-1],
 'population':'52 exact UTC decision times x 142 same grid identifiers','contexts':7384,'matched_vehicle_observations':52000,
 'zero_occupancy_contexts':int((frame.vehicle_count==0).sum()),'missing_contexts':0,'positive_contexts':int((frame.vehicle_count>0).sum()),
 'min_count':int(frame.vehicle_count.min()),'max_count':int(frame.vehicle_count.max()),'constant_weights':bool(frame.vehicle_count.nunique()==1),
 'zero_handling':'Explicit zeros from complete 1000-vehicle rosters, never filled missing observations; zero weight excluded only from the secondary weighted estimand.',
 'preference_handling':'Same spatial weights applied to all four hypothetical preference scenarios; not preference-specific occupancy estimates.',
 'causal_boundaries':'Original saved frozen-policy trajectory, same causal pre-decision price bundle/cutoffs and topology; all selected timestamps February16–28 UTC. Policy-dependent retrospective comparison, not an independent prospective population sample.',
 'limitations':['No real-world vehicle occupancy evidence located in the bounded study sources.','Weights depend on an older STAY-dominated policy, not on E1/E4/E7 trajectories.','Do not infer deployment-frequency, human-response or causal-superiority claims.'],
 'rejected_weights':['1000 utility responses/context are a constant scenario population, not occupancy.','January training-memory origins do not match February timestamps.','Fare observation counts are trips, not vehicle occupancy.'],
 'occupancy_csv':rel(occpath),'original_saved_sources':matched_sources,'source_definition':rel(base/'analyze.py')+' lines 87–95',
 'grid_identity':config['topology'],'price_bundle':config['bundle'],'observation_cutoffs_valid':True}
 bind(base/'analyze.py',prov['analysis_sha256'])
 js(OUT/'context_weighting_evidence.json',evidence)
 return frame.vehicle_count.to_numpy(),evidence


def main():
 OUT.mkdir(exist_ok=True,parents=True)
 docs,identities=sources()
 dev=archive(B/'evaluation_recovery_v1/inputs/development_contexts.npz')
 assert dev['x'].shape==(7384,18) and dev['masks'].shape==(7384,9)
 times=pd.to_datetime(dev['times'],utc=True)
 assert len(times.unique())==52 and times.min()==pd.Timestamp('2026-02-16T05:00Z') and times.max()==pd.Timestamp('2026-02-28T23:00Z')
 assert not pd.MultiIndex.from_arrays([times,dev['origins']]).duplicated().any()
 memory=archive(B/'inputs/training_memory.npz')
 equal(np.unique(memory['preference_multipliers'],return_counts=True)[1],[500,250,250])
 assert memory['x'].shape==(192,1000,18)
 source_context=table(OLD/'frozen_generalization_diagnosis_v1/development_outputs_hop1.csv')
 equal(pd.to_datetime(source_context.timestamp,utc=True),times);equal(source_context.origin,dev['origins'])
 del memory
 weights,we=occupancy(dev,identities)
 allrows=[];summaries=[];reconciliation=[];representatives=[];data={};baseq={};checks=[]
 for arm,path in EVAL.items():
  saved=archive(path/'development_outputs.npz');equal(saved['masks'],dev['masks']);equal(saved['labels'],dev['y'])
  assert saved['logits'].shape==(7384,9) and np.isfinite(saved['logits']).all()
  lp=masked_log_softmax(saved['logits'],dev['masks']);p=np.exp(lp);close(p,saved['probabilities'])
  responses=table(path/'response_distributions.csv');assert len(responses)==7384*4
  original=table(path/'aggregate_response_comparison.csv');ce=table(path/'evaluation_metrics.csv')
  for group in GROUPS:
   g=responses[responses.group==group];equal(g.context,np.arange(7384));equal(g.origin,dev['origins']);equal(g.timestamp,dev['times'])
   equal(g.responses,np.full(7384,1000))
   counts=g[[f'response_count_{k}' for k in range(9)]].to_numpy()
   assert np.issubdtype(counts.dtype,np.integer) and (counts>=0).all();equal(counts.sum(1),np.full(7384,1000))
   q=g[[f'empirical_{k}' for k in range(9)]].to_numpy();equal(q,counts/1000)
   close(g[[f'predicted_{k}' for k in range(9)]].to_numpy(),p)
   if arm=='E1':baseq[group]=q
   else:equal(q,baseq[group])
   if group!='MIXED':
    assert (q.max(1)==1).all()
    equal(q.argmax(1),dev['y'][:,GROUPS.index(group)])
   r=distribution_metrics(q,lp,dev['masks'])
   if not np.isfinite(r['kl_q_p']).all():raise ValueError('Actual saved-logit KL nonfinite: stop before publishing; no clipping permitted')
   close(r['euclidean'],g.euclidean_distance)
   ag=original[original.group==group].iloc[0];baseline=summarize(q,lp,dev['masks'])
   close(baseline['euclidean'],ag.mean_context_distance);close(baseline['aggregate_euclidean'],ag.distance_between_aggregate_distributions)
   close(baseline['cross_entropy'],ce[ce.population==group].iloc[0].masked_ce)
   if group!='MIXED':close(r['kl_q_p'],r['cross_entropy'])
   data[arm,group]=(q,p,lp,r)
   frame=pd.DataFrame({'arm':arm,'scenario':group,'context':np.arange(7384),'timestamp':dev['times'],'origin':dev['origins'],
      'response_count':1000,'feasible_actions':dev['masks'].sum(1),'historical_vehicle_count':weights,**r})
   frame['metric_status']='FINITE';allrows.append(frame)
   for weighting,w in [('EQUAL_CONTEXT',None),('LEGACY_RECORDING16_HOP1_VEHICLE_FREQUENCY',weights)]:
    stats=summarize(q,lp,dev['masks'],w)
    row=dict(arm=arm,scenario=group,weighting=weighting,preference_counts='/'.join(map(str,SHARES[group])),**stats)
    if w is None:
     row.update({f'kl_{name}':float(np.quantile(r['kl_q_p'],v,method='inverted_cdf')) for name,v in [('p05',.05),('p50',.5),('p95',.95),('p99',.99)]})
     row.update(kl_min=float(r['kl_q_p'].min()),kl_max=float(r['kl_q_p'].max()),kl_sd=float(r['kl_q_p'].std()))
    summaries.append(row)
   reconciliation.append({'arm':arm,'scenario':group,'recomputed_mean_euclidean':baseline['euclidean'],'published_mean_euclidean':float(ag.mean_context_distance),'mean_difference':baseline['euclidean']-ag.mean_context_distance,'recomputed_aggregate_euclidean':baseline['aggregate_euclidean'],'published_aggregate_euclidean':float(ag.distance_between_aggregate_distributions),'aggregate_difference':baseline['aggregate_euclidean']-ag.distance_between_aggregate_distributions,'mse_equals_mean_l2_squared_over_9':bool(np.allclose(r['mse_per_action'],r['euclidean']**2/9,rtol=1e-12,atol=1e-15))})
   for j in [0,3692,7383]:
    for a,name in enumerate(ACTIONS):
     representatives.append({'arm':arm,'scenario':group,'context':j,'timestamp':dev['times'][j],'origin':int(dev['origins'][j]),'action_index':a,'action':name,'feasible':bool(dev['masks'][j,a]),'candidate_grid':int(dev['grids'][j,a]),'model_probability':p[j,a],'model_log_probability':lp[j,a],'raw_utility_response_count':int(counts[j,a]),'empirical_frequency':q[j,a],'total_responses':1000,'private_preference_counts':'/'.join(map(str,SHARES[group])),'context_kl':r['kl_q_p'][j],'context_euclidean':r['euclidean'][j],'zero_response_reason':'INFEASIBLE_ACTION' if not dev['masks'][j,a] else ('NO_TEACHER_SELECTED_THIS_FEASIBLE_ACTION' if counts[j,a]==0 else 'POSITIVE_RESPONSE_COUNT'),'raw_18d_state':json.dumps(dev['raw'][j].reshape(-1).tolist()).replace('NaN','null')})
  close(baseq['MIXED'],.5*baseq['H05']+.25*baseq['H10']+.25*baseq['H15'])
  mixed=data[arm,'MIXED'][3]
  mixce=sum(w*data[arm,gg][3]['cross_entropy'] for w,gg in zip([.5,.25,.25],GROUPS[:3]))
  close(mixed['cross_entropy'],mixce);close(mixed['kl_q_p'],mixce-mixed['response_entropy'])
  checks.append({'arm':arm,'same_masks_labels_and_probabilities':True,'directed_kl_finite':True,'minimum_kl':float(min(data[arm,gg][3]['kl_q_p'].min() for gg in GROUPS)),
    'numerical_underflow_actions':int(data[arm,'MIXED'][3]['numerical_underflow_actions'].sum()),'true_zero_response_actions':int(mixed['true_zero_response_actions'].sum()),'mixed_ce_minus_entropy_identity':True,'onehot_kl_ce_identity':True})
  print(arm+' saved distributions reconciled',flush=True)
 per=pd.concat(allrows,ignore_index=True);summary=pd.DataFrame(summaries)
 per.to_csv(OUT/'per_context_metrics.csv',index=False);summary.to_csv(OUT/'preference_group_comparison.csv',index=False)
 pd.DataFrame(reconciliation).to_csv(OUT/'euclidean_reconciliation.csv',index=False)
 pd.DataFrame(representatives).to_csv(OUT/'representative_response_examples.csv',index=False)
 comparisons=[]
 for group in GROUPS:
  for weighting in summary.weighting.unique():
   ss=summary[(summary.scenario==group)&(summary.weighting==weighting)].set_index('arm')
   for metric in ['kl_q_p','euclidean','mse_per_action','aggregate_euclidean']:
    rank=' < '.join(ss.sort_values(metric).index)
    comparisons.append({'scenario':group,'weighting':weighting,'metric':metric,'E1':ss.at['E1',metric],'E4':ss.at['E4',metric],'E7':ss.at['E7',metric],'E7_minus_E1':ss.at['E7',metric]-ss.at['E1',metric],'E4_minus_E1':ss.at['E4',metric]-ss.at['E1',metric],'ascending_ranking':rank})
 pd.DataFrame(comparisons).to_csv(OUT/'metric_comparison.csv',index=False)
 pairs=[]
 for group in GROUPS:
  for arm in ['E4','E7']:
   for metric in ['kl_q_p','euclidean','mse_per_action']:
    delta=data[arm,group][3][metric]-data['E1',group][3][metric]
    pairs.append({'arm':arm,'reference':'E1','scenario':group,'metric':metric,'contexts':7384,'better_count':int((delta< -1e-12).sum()),'equal_within_tolerance':int((abs(delta)<=1e-12).sum()),'worse_count':int((delta>1e-12).sum()),'mean_difference':float(delta.mean()),'min_difference':float(delta.min()),'max_difference':float(delta.max()),'tolerance':1e-12})
 pd.DataFrame(pairs).to_csv(OUT/'paired_context_comparison.csv',index=False)
 js(OUT/'source_identity.json',{'metric_contract':CONTRACT,'master_authority':'FINAL_COMBINED_MASTER_DOCUMENT_NO_CONTENT_OMITTED.docx','meeting_source':'Three_Recordings_Detailed_Explanation_Updated.docx','action_order':ACTIONS,'arms':identities,'development_context_sha256':HASHES[rel(B/'evaluation_recovery_v1/inputs/development_contexts.npz')],'first_utc':str(dev['times'][0]),'last_utc':str(dev['times'][-1]),'contexts':7384,'source_examples':192000,'model_loading':False,'new_inference':False})
 js(OUT/'metric_definitions.json',{'contract':CONTRACT,'proposal_status':'KL is proposed research metric, not finalized by the meeting','q':'Saved raw-U1 teacher-response counts / 1000','p':'Stable masked log-softmax of saved logits; saved probability arrays independently reconciled','action_order':ACTIONS,'context_population':'Same 7384 February16–28 fixed contexts, 52 UTC times x142 origins','preference_scenarios':SHARES,'primary_weighting':'Equal contexts (1/7384)','secondary_weighting':'Historical Recording16 one-hop vehicle-count /52000; separate policy-dependent estimand','metrics':{'kl_q_p':{'definition':'sum_a:q_a>0 q_a*(ln(q_a)-ln(p_a))','unit':'nats','denominator':'Mean over 7384 contexts; no division by 9'},'euclidean':{'definition':'mean_context sqrt(sum_9_actions (p-q)^2)','unit':'dimensionless','denominator':'7384 contexts'},'aggregate_euclidean':{'definition':'L2 norm(mean_context p - mean_context q)','unit':'dimensionless','denominator':'7384 in each mean, then one norm'},'mse_per_action':{'definition':'sum_context sum_9_actions (p-q)^2 / (7384*9)','unit':'squared probability','denominator':7384*9},'cross_entropy':{'definition':'-sum_a:q_a>0 q_a ln(p_a)','unit':'nats'},'response_entropy':{'definition':'-sum_a:q_a>0 q_a ln(q_a)','unit':'nats'}},'mixed_identity':'CE(MIXED)=0.5CE(H05)+0.25CE(H10)+0.25CE(H15); KL(MIXED)=CE(MIXED)-H(q_MIXED). Do not average homogeneous KL as MIXED KL.','zero_policy':'q=0 contributes 0; supported q>0 and true log_p=-inf gives +inf; infeasible q>0 fails integrity. No epsilon/smoothing/clipping. Finite log_p with exp underflow remains finite KL.','nonfinite_policy':'NaN/+inf logits rejected; actual unexpected nonfinite KL stops publication; analytical routine preserves mathematical +inf explicitly.','tolerance':1e-12,'quantiles':'Empirical inverse CDF (inverted_cdf), equal context only','csv_nonfinite_representation':'Representative masked log-probabilities use -inf (exact mask zero); metric CSVs must be finite for this dataset.'})
 from scripts.recording18_distribution_report import publish
 publish(OUT,ROOT,docs,summary,per,pd.DataFrame(pairs),pd.DataFrame(representatives),we)
 for p,h in HASHES.items():assert sha(ROOT/p)==h,('MUTATED',p)
 js(OUT/'provenance.json',{'source_sha256':HASHES,'analysis_files':{rel(p):sha(p) for p in [Path(__file__),ROOT/'scripts/recording18_distribution_report.py',ROOT/'src/routing_study/distribution_validation.py',ROOT/'tests/test_recording18_distribution_validation.py']},'source_files_preserved':len(HASHES),'training':False,'inference':False,'simulation':False,'protected_label_access':False,'new_teacher_response_generation':False,'statistics':'Deterministic reductions of saved arrays/CSVs only'})
 js(OUT/'calculation_validation.json',{'status':'PASS','contexts_per_arm_scenario':7384,'per_context_rows':len(per),'scenarios':GROUPS,'arms':checks,'source_hashes_preserved':len(HASHES),'occupancy_weighting':we['status'],'original_euclidean_reconciled':True,'nine_action_mse_reconciled':True,'nonfinite_kl_contexts':int((~np.isfinite(per.kl_q_p)).sum()),'no_inference_or_training':True})
 print(summary[summary.weighting=='EQUAL_CONTEXT'][['arm','scenario','kl_q_p','euclidean','mse_per_action']].to_string(index=False))

if __name__=='__main__':main()
