"""One four-slot MD3 acceptance and temporary checkpoint branch; no updates."""
import sys,json,time,tempfile,resource
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pandas as pd,numpy as np
from src.pricing.distance_pricing import *
from src.simulation.distance_pricing_runtime import DistancePricingRuntime
from src.simulation.distance_pricing_checkpoint import save,load,boundary
from src.routing.research_hierarchy import DriverHierarchy
from src.simulation.master_od_contract import utc
from src.demand.persistence_weather import select_weather,contract,fingerprint
from src.demand.causal_timing import CHANNELS,timing
from src.simulation.utc_od_inputs import BASELINE
from src.simulation.v3_checkpoint_codec import encode
OLD=Path('results_v2/simulation/2026-11-17_prospective_utility_acceptance')
CAL='results_v2/simulation/2026-11-17_prospective_acceptance_v1/sampling_contract.json'
BASE=Path('data/processed/spatial_3km_jan_mar_2026')
def setup():
 info=json.loads((OLD/'information_contract.json').read_text());means=pd.read_csv(OLD/'january_historical_average.csv')
 targets=pd.date_range(utc('2026-03-12'),periods=5,freq='30min')
 weather=pd.read_parquet(BASE/'weather_jan_mar_2026.parquet',filters=[('Datetime','>=',pd.Timestamp('2026-03-11')),('Datetime','<',pd.Timestamp('2026-03-12 07:00'))])
 wc=contract(120);selected=select_weather(weather,targets,wc);frames={};realized={};decision={}
 for t,row in zip(targets,selected.to_dict('records')):
  local=t.tz_convert('America/New_York');f=means[means.period==local.hour*2+local.minute//30][['Grid_ID','predicted_demand']].copy()
  for key in list(timing(t))+['observation_time','assumed_available_at']:f[key]=row[key]
  frames[str(t)]=f;decision[str(t)]={k:str(v) if isinstance(v,pd.Timestamp) else v for k,v in row.items()}
  w=pd.read_parquet(BASE/'demand_master_jan_mar_2026.parquet',columns=['WeatherCode'],filters=[('TimeSlot','==',local.tz_localize(None))]);assert w.WeatherCode.nunique()==1;realized[str(t)]=int(w.WeatherCode.iloc[0])
 provenance=json.loads((OLD/'fallback_run_config.json').read_text())['forecast']
 inputs=dict(forecast_protocol=BASELINE,baseline_provenance=provenance,weather_contract=wc,checkpoint_metadata=dict(version=BASELINE,weather_contract_sha256=fingerprint(wc)),channels=list(CHANNELS),grid_ids=list(range(142)),forecasts=frames,realized_weather=realized,popularity={int(k):v for k,v in json.loads((OLD/'january_popularity.json').read_text()).items()},popularity_available_at=utc('2026-02-01'))
 return inputs,info,decision

def digest(r):
 data=dict(audit=r.audit,states=r.states,fleet=r.engine.fleet,passengers=r.engine.passengers,missions=r.engine.missions,operational=r.engine.operational.state_for(r.engine.timestamp),replay=list(r.learner.replay),learner_rng=r.learner.rng.bit_generator.state,sampler_rng=r.provider.rng.bit_generator.state,fallback_rng=r.provider.fallback.rng.bit_generator.state)
 return __import__('hashlib').sha256(json.dumps(encode(data),sort_keys=True).encode()).hexdigest()

def main():
 inputs,info,decision=setup();support=json.loads(Path(info['artifacts']['od_support']['path']).read_text())
 r=DistancePricingRuntime(start='2026-03-12',routing_checkpoint=str(OLD/'routing_contract.json'),research_routing=True,information_contract=info,seed=42,utc_inputs=inputs,od_support=support,sensitivity_contract=CAL,fallback_contract={'version':'VALID_UNSEEN_OD_REFERENCE_PRICE_V1','factor':1.0},ev_share=.1,driver_hierarchy=DriverHierarchy(mode="UTILITY",seed=42,updates_enabled=False,aggregation="EQUAL_PARTICIPATING_CLIENT_V1"),decision_weather=decision)
 metrics=[];checks=[]
 with tempfile.TemporaryDirectory(prefix='md3_acceptance_') as tmp:
  for slot in range(4):
   start=time.perf_counter();rows=r.run_slot();boundary(r)
   assert all(not x['acceptance_changed_by_floor'] for x in rows)
   assert all((x['dispatch_outcome']=='ACCEPTED_AND_ASSIGNED')==(x['eligible_candidate_count']>0 and x['accepted']) for x in rows)
   assert np.isclose(sum(x['reward_contribution'] for x in rows),r.system_revenue)
   assert all(np.isfinite(v.energy_level) and v.energy_level>=0 for v in r.engine.fleet.vehicles)
   checks.append(digest(r));recent=r.slot_audit[-len(r.states):]
   metrics.append(dict(slot=slot+1,requests=len(rows),accepted=sum(x['accepted'] for x in rows),assigned=sum(x['dispatch_outcome']=='ACCEPTED_AND_ASSIGNED' for x in rows),revenue=r.system_revenue,contexts=len(r.states),zero_request_contexts=sum(x['generated']==0 for x in recent),zero_reward_transitions=sum(x['learning_reward']==0 for x in recent),replay_size=len(r.learner.replay),ceiling_increased=sum(x['ceiling_increased'] for x in rows),fallback_requests=sum(x['is_fallback'] for x in rows),seconds=time.perf_counter()-start))
   pd.DataFrame(metrics).to_csv(OUT/'slot_summary.csv',index=False);pd.DataFrame(r.audit).to_csv(OUT/'passenger_evidence.csv',index=False)
   print('completed slot',slot+1,flush=True)
   if slot==1:save(r,Path(tmp)/'checkpoint')
  resumed=load(Path(tmp)/'checkpoint')
  for i in range(2,4):
   resumed.run_slot();assert digest(resumed)==checks[i];print('resume matched',i+1,flush=True)
 assert r.learner.training_steps==0
 a=pd.DataFrame(r.audit);pd.DataFrame(r.demand_audit).to_csv(OUT/'request_reconciliation.csv',index=False);pd.DataFrame(r.fallback_audit).to_csv(OUT/'fallback_accounting.csv',index=False)
 a.groupby(['distance_category','sensitivity_condition','fallback_level'],dropna=False).size().rename('N').to_csv(OUT/'sampling_fallback_counts.csv')
 a.groupby(['dispatch_outcome','no_available_idle_vehicle','waiting_time_expiry']).agg(N=('request_id','size'),driver_price_ineligible_candidates=('driver_price_ineligible_count','sum'),ev_ineligible_candidates=('ev_constraint_count','sum')).to_csv(OUT/'rejection_causes.csv')
 result=dict(status='FOUR_SLOT_ACCEPTANCE_PASSED',slots=4,requests=len(a),accepted=int(a.accepted.sum()),rejected=int((~a.accepted).sum()),assigned=int(a.dispatch_outcome.eq('ACCEPTED_AND_ASSIGNED').sum()),revenue=float(a.reward_contribution.sum()),floor_increased_N=int(a.ceiling_increased.sum()),floor_increased_percent=float(100*a.ceiling_increased.mean()),supported_floor_acceptance_changes=int(a.loc[~a.is_fallback,'acceptance_changed_by_floor'].sum()),fallback_floor_acceptance_changes=int(a.loc[a.is_fallback,'acceptance_changed_by_floor'].sum()),checkpoint_resume_exact=True,digests=checks,optimizer_updates=0,fleet=5000,EV=500,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,charging_events=len(r.engine.charging_events),training_started=False)
 (OUT/'acceptance_validation.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':
 try:main()
 except Exception as e:
  (OUT/'acceptance_blocker.json').write_text(json.dumps(dict(status='BLOCKED',error=type(e).__name__,message=str(e)),indent=2));raise
