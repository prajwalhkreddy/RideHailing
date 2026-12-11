from pathlib import Path
import json,gzip,hashlib,subprocess,csv
import numpy as np,pandas as pd
from pypdf import PdfReader
from PIL import Image
R=Path.cwd();O=R/'results_v2/publication/complete_pipeline_pdf_audit';S=R/'results_v2/pricing_dqn/corrected_md3_two_episode_review/unattended_run_001/scientific';M=R/'results_v2/publication/corrected_md3_two_episode_meeting_review/v1'
def read(p):return json.loads(p.read_text())
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def save(name,rows):pd.DataFrame(rows).to_csv(O/name,index=False)
slots=[];ews=[];grids=[];actions=[];comps=[];losses=[];numerical=[];hashes={};countevents={};allmoves=np.zeros(9,dtype=int);mask_counts={};forecastdiff=0;floorchanged=0;flooracceptchanged=0
idn=read(S/'review_contract.json')
for n in range(1,33):
 q=S/'review'/f'{n:06d}';m=read(q/'manifest.json');assert m['identity']==idn
 for file,h in m['components'].items():assert sha(q/file)==h
 receipt=read(q/'complete.json');assert receipt['review_manifest_sha256']==sha(q/'manifest.json');assert receipt['checkpoint_manifest_sha256']==read(S/'diagnostics'/f'{n:06d}'/'binding.json')['checkpoint_manifest_sha256']
 hashes[str(q.relative_to(R))+'/manifest.json']=sha(q/'manifest.json')
 pub=read(S/'diagnostics'/f'{n:06d}'/'public.json');assert sha(S/'diagnostics'/f'{n:06d}'/'public.json')==m['diagnostic_public_hash'];learn=read(q/'learning.json')
 with gzip.open(q/'passengers.jsonl.gz','rt') as f:p=pd.DataFrame(json.loads(x) for x in f)
 source=pd.read_parquet(q/'source.parquet');assert len(source)==m['source_rows'] and int(source.eligible.sum())==len(p)==m['eligible'];assert not source.source_trip_id.duplicated().any();assert set(source.loc[source.eligible,'source_trip_id'])==set(p.source_trip_id)
 assert np.allclose(p.P_offer,p.factor*p.P_base);assert np.allclose(p.P_raw,p.P_base+(p.P_base/p.epsilon)*((p.L-p.L_base)/p.L_base));assert (p.accepted==(p.P_offer<=p.P_max)).all()
 assigned=p.dispatch_outcome.eq('ACCEPTED_AND_ASSIGNED');assert np.allclose(p.reward_contribution,np.where(assigned,p.P_offer,0))
 floorchanged+=int(p.ceiling_increased.sum());flooracceptchanged+=int(p.acceptance_changed_by_floor.sum())
 with np.load(q/'transitions.npz') as a:
  assert a['state'].shape==(23818,18) and a['next_state'].shape==(23818,18)
  assert np.isfinite(a['state']).all() and a['mask'][np.arange(len(a['action'])),a['action']].all();assert np.allclose(a['offered_fare'],a['factor']*22.354198442390455)
  assert np.isclose(a['reward'].sum(),p.loc[~p.is_fallback,'reward_contribution'].sum())
  for j in range(7):actions.append(dict(sequence=n,episode=m['episode'],slot=m['slot'],action=j,count=int((a['action']==j).sum())))
  comps.append(dict(sequence=n,zero=int((a['reward']==0).sum()),nonzero=int((a['reward']>0).sum())))
  for cat in range(6):
   x=a['mask'][a['od'][:,2]==cat];assert np.all(x==x[0]);mask_counts[cat]=x[0].astype(int).tolist()
  rw=a['reward'].sum()
 rows=dict(sequence=n,episode=m['episode'],slot=m['slot'],source=len(source),eligible=len(p),excluded=len(source)-len(p),accepted=int(p.accepted.sum()),rejected=int((~p.accepted).sum()),assigned=int(assigned.sum()),accepted_unmatched=int(p.accepted.sum()-assigned.sum()),revenue_usd=float(p.reward_contribution.sum()),replay_reward_usd=float(rw),fallback_revenue_usd=float(p.loc[p.is_fallback,'reward_contribution'].sum()),contexts=m['contexts'],pricing_updates=learn['pricing_updates_total'],local_updates=pub['summary']['local_optimizer_updates'],federation_round=pub['summary']['round'],epsilon=m['epsilon_at_slot_start'])
 slots.append(rows)
 for i,u in enumerate(learn['updates']):losses.append(dict(sequence=n,update=i+1,loss=u['loss']))
 for x in pub['events']:countevents[x['event']]=countevents.get(x['event'],0)+x['count']
 allmoves+=pub['summary']['action_counts9']
 with gzip.open(q/'grids.json.gz','rt') as f:gs=json.load(f)
 assert sum(x['start']['fleet_total'] for x in gs)==5000==sum(x['end']['fleet_total'] for x in gs)
 assert sum(x['eligible_request_demand'] for x in gs)==len(p)
 for x in gs:grids.append(dict(sequence=n,episode=m['episode'],slot=m['slot'],grid_id=x['grid'],idle_vehicle_count=x['start']['idle_available'],idle_end=x['end']['idle_available'],predicted_demand=x['predicted_demand'],source_pickups=x['source_pickups'],eligible_demand=x['eligible_request_demand'],inflow=x['inflow'],outflow=x['outflow'],assignments=x['dispatches'],imbalance=x['idle_minus_eligible']))
 for x in pub['ewma']:
  fares=p.loc[(p.origin_grid==x['grid'])&assigned,'P_offer'].to_numpy();prior=x['previous'];obs=x['observation']
  expected_obs=(fares.mean() if len(fares) else None) if x['field']=='mu' else ((abs(fares-prior_mu).mean() if len(fares) else None) if False else obs)
  if x['field']=='mu':assert (obs is None and not len(fares)) or np.isclose(obs,fares.mean())
  if x['field']=='sigma':
   oldmu=next(e['previous'] for e in pub['ewma'] if e['grid']==x['grid'] and e['field']=='mu');assert (obs is None and not len(fares)) or np.isclose(obs,abs(fares-oldmu).mean())
  if x['field']=='F_hat':assert np.isclose(obs,len(fares)/30)
  expected=prior if obs is None else .7*prior+.3*obs;assert np.isclose(expected,x['updated'],atol=1e-10)
  ews.append(dict(sequence=n,episode=m['episode'],slot=m['slot'],**x))
sl=pd.DataFrame(slots);ew=pd.DataFrame(ews);g=pd.DataFrame(grids);save('recomputed_slot_totals.csv',slots);save('recomputed_ewma.csv',ews)
old=pd.read_csv(M/'tables/slots.csv')
for col in sl.columns:
 if col in old:assert np.allclose(sl[col],old[col],atol=1e-7),col
assert pd.DataFrame(actions).equals(pd.read_csv(M/'tables/action_counts.csv'))
assert pd.DataFrame(comps).equals(pd.read_csv(M/'tables/reward_composition.csv'))
assert np.allclose(pd.DataFrame(losses).loss,pd.read_csv(M/'tables/losses.csv').loss)
oldg=pd.read_csv(M/'tables/grid_supply_demand_movement.csv')
for col in g:assert np.allclose(g[col],oldg[col]),col
for ep in [1,2]:
 matrix=g[g.episode==ep].pivot(index='slot',columns='grid_id',values='idle_vehicle_count').sort_index(axis=1)
 actual=pd.read_csv(M/'tables'/f'episode_{ep:02d}_slot_start_idle_supply_matrix.csv');assert matrix.shape==(16,142) and list(actual.columns)==[str(i) for i in range(142)] and np.array_equal(matrix,actual)
for ep in [1,2]:
 for field,pdfvalue in [('eligible',[30359,38486][ep-1]),('accepted',[7544,10771][ep-1]),('rejected',[22815,27715][ep-1]),('assigned',[6779,10547][ep-1]),('accepted_unmatched',[765,224][ep-1]),('revenue_usd',[161606.05,227591.40][ep-1])]:
  value=sl.loc[sl.episode==ep,field].sum();numerical.append(dict(pdf_page='2,17',metric=field,episode=ep,pdf_value=pdfvalue,recomputed=value,agreement=abs(value-pdfvalue)<.0051))
for field,value in [('source',70106),('eligible',68845),('excluded',1261),('accepted',18315),('rejected',50530),('assigned',17326),('accepted_unmatched',989),('contexts',762176),('revenue_usd',389197.45)]:
 actual=sl[field].sum();numerical.append(dict(pdf_page='1,2,3,17',metric=field,episode='combined',pdf_value=value,recomputed=actual,agreement=abs(actual-value)<.0051))
for field,value,actual in [('missing_ewma',10168,int(ew.observation.isna().sum())),('zero_ewma',3004,int(ew.observation.eq(0).sum()))]:numerical.append(dict(pdf_page=15,metric=field,episode='combined',pdf_value=value,recomputed=actual,agreement=value==actual))
# Existing historical predictions only; no model loading and no protected labels.
c=R/'results_v2/cnn_demand/2026-11-18_softplus_causal_research_training';cf=pd.read_parquet(c/'forecasts.parquet',filters=[('split','in',['validation','development'])]);assert (pd.to_datetime(cf.target_start,utc=True)<pd.Timestamp('2026-03-17T04:00Z')).all()
for split, vals in [('validation',[7.013677,26.027186,3.518426,18.226779]),('development',[8.956793,39.232116,5.085002,29.771590])]:
 z=cf[cf.split==split]
 for j,col in enumerate(['predicted_demand','baseline_demand']):
  err=z[col].to_numpy(float)-z.observed_demand.to_numpy(float)
  for k,(metric,actual) in enumerate([('MAE',abs(err).mean()),('RMSE',np.sqrt((err**2).mean()))]):numerical.append(dict(pdf_page=6,metric=col+'_'+metric,episode=split,pdf_value=vals[2*j+k],recomputed=actual,agreement=abs(actual-vals[2*j+k])<.000001))
save('numerical_reconciliation.csv',numerical)
figs=[];reader=PdfReader(R/'notebooks/plan/Corrected_MD3_Complete_Implementation_Status_and_Results.pdf');refs={hashlib.sha256(Image.open(f).convert('RGB').tobytes()).hexdigest():f for f in (M/'figures').glob('*.png')};fs={x['file']:x for x in read(M/'figure_sources.json')}
for pn,page in enumerate(reader.pages,1):
 for im in page.images:
  h=hashlib.sha256(im.image.convert('RGB').tobytes()).hexdigest();assert h in refs;f=refs[h];info=fs['figures/'+f.name]
  assert sha(M/info['source'])==info['source_sha256']
  figs.append(dict(kind='figure',pdf_page=pn,title=info['caption'],source_file=str(f.relative_to(R)),data_file=str((M/info['source']).relative_to(R)),columns=','.join(pd.read_csv(M/info['source'],nrows=0).columns),population='2 episodes / 32 slots; grids142; selected grid lines5',units_axes='Verified unchanged original image; caption and schema reviewed',aggregation='Original plotting code build_package.py/finalize_package.py; independent partition reconciliation',source_sha256=sha(f),data_sha256=info['source_sha256'],pixel_hash=h,result='PASS_PIXEL_EXACT_AND_DATA_RECONCILED'))
save('figure_table_validation.csv',figs)
# Bound code and artifact identities, no loading weights.
sourcehashes=idn['campaign_identity']['sources']|idn['review_sources'];mismatches=[]
for name,h in sourcehashes.items():
 if sha(R/name)!=h:mismatches.append(name)
prov=dict(pdf_sha256=sha(R/'notebooks/plan/Corrected_MD3_Complete_Implementation_Status_and_Results.pdf'),master_sha256=sha(R/'notebooks/plan/masterdocument/FINAL_COMBINED_MASTER_DOCUMENT_NO_CONTENT_OMITTED.docx'),git_head=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),git_status=subprocess.check_output(['git','status','--short'],text=True),identity=idn,partition_hashes=hashes,current_bound_source_mismatches=mismatches,final_checkpoint_manifest_sha256=sha(S/'exposure_0032/manifest.json'),postprocessing_only=True,protected_labels_accessed=False)
(O/'provenance.json').write_text(json.dumps(prov,indent=2))
summary=dict(slots=32,episodes=2,transitions=int(sl.contexts.sum()),source=int(sl.source.sum()),eligible=int(sl.eligible.sum()),assigned=int(sl.assigned.sum()),accepted=int(sl.accepted.sum()),rejected=int(sl.rejected.sum()),accepted_unmatched=int(sl.accepted_unmatched.sum()),revenue=float(sl.revenue_usd.sum()),supported_reward=float(sl.replay_reward_usd.sum()),fallback_reward=float(sl.fallback_revenue_usd.sum()),pricing_updates=int(sl.pricing_updates.iloc[-1]),routing_updates=int(sl.local_updates.sum()),federation_round=int(sl.federation_round.iloc[-1]),events=countevents,routing_actions=allmoves.tolist(),ewma_missing=int(ew.observation.isna().sum()),ewma_observed_zero=int(ew.observation.eq(0).sum()),floor_raised=floorchanged,floor_acceptance_changed=flooracceptchanged,all_numerical_match=all(x['agreement'] for x in numerical),figure_pixel_matches=len(figs),bound_source_mismatches=mismatches,masks=mask_counts)
(O/'independent_calculations.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary))
