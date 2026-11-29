"""Exactly two revised development episodes, incremental evidence and bounded recovery."""
import os
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL','2')
import sys,json,time,hashlib,resource,shutil
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np,pandas as pd
from scripts import run_multi_episode_od_pilot as old
from scripts import run_full_od_development as prior
from src.simulation.distance_pricing_runtime import DistancePricingRuntime
from src.simulation.distance_pricing_checkpoint import save,load,boundary,SOURCES
from src.simulation.multi_episode_rng import advance_with_environment_rng
from src.simulation.multi_episode_od import START,episode_bounds,retain_checkpoint
from src.routing.online_provenance import OnlineHierarchy,validate
from src.routing.learning import LocalRoutingLearner
from src.simulation.information_cutoff import validate_manifest
from src.pricing.distance_pricing import OUT as CALOUT,FLOORS,sha
from src.simulation.v3_checkpoint import rng_bundle,restore_rng
OUT=Path('results_v2/publication/meeting_review_03/two_episode_comparison_v3')
MODELS=Path('models/pricing_dqn/md3_distance_two_episode_seed42_v2')
BASE=Path('results_v2/pricing_dqn/2026-11-20_multi_episode_orchestration')
def write(name,x):
 p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,indent=2,allow_nan=False,default=str)+'\n')
def prepare():
 c=json.loads((BASE/'routing_initialization.json').read_text());c['source_sha256']={p:sha(p) for p in c['source_sha256']};c['activation']='Fresh revised two-episode development; execution capped at 32 slots'
 write('routing_initialization.json',c)
 m=json.loads((BASE/'information_contract.json').read_text());m['artifacts']['routing'].update(path=str((OUT/'routing_initialization.json').resolve()),sha256=sha(OUT/'routing_initialization.json'))
 write('information_contract.json',m);validate(c);validate_manifest(m)
 write('configuration.json',dict(seed=42,episodes=2,slots_per_episode=16,fleet=5000,EV=500,architecture=[18,64,64,7],optimizer='Adam',learning_rate=.001,gamma=.99,batch_size=64,replay_capacity=100000,warmup=1000,tau=.005,updates_per_slot=8,epsilon='max(0.1,1-0.005*floor(successful_updates/10))',revised_contract_sha256=sha(CALOUT/'methodology_contract.json'),sources={p:sha(p) for p in SOURCES+['scripts/run_distance_two_episode.py']},dates=[dict(start=str(episode_bounds(i)[0]),end=str(episode_bounds(i)[1])) for i in range(2)],lineage_limitation='Development-informed methodology; not independent final evaluation'))
 return c,m

def factory(m):
 support=json.loads(Path(m['artifacts']['od_support']['path']).read_text())
 def make(start,h):
  inputs=old.inputs(m,start)
  targets=pd.date_range(start,periods=17,freq='30min')
  w=pd.read_parquet(old.old.BASE/'weather_jan_mar_2026.parquet',filters=[('Datetime','>=',start.tz_convert('UTC').tz_localize(None)-pd.Timedelta(days=1)),('Datetime','<',start.tz_convert('UTC').tz_localize(None)+pd.Timedelta(hours=9))])
  selected=old.select_weather(w,targets,old.contract(120));decision={str(t):row for t,row in zip(targets,selected.to_dict('records'))}
  return DistancePricingRuntime(start=start,routing_checkpoint=m['artifacts']['routing']['path'],research_routing=True,information_contract=m,seed=42,utc_inputs=inputs,od_support=support,sensitivity_contract=m['artifacts']['sensitivity']['path'],fallback_contract=old.old.POLICY,driver_hierarchy=h,ev_share=.1,multi_episode=True,decision_weather=decision)
 return make

def digest(r):
 # Stream hashes rather than duplicate giant encoded snapshots.
 h=r.engine.driver_hierarchy;s=h.snapshot();clients={str(k):prior.hash_value(v) for k,v in sorted(s.pop('locals').items())}
 return dict(hierarchy=prior.hash_value(s),locals=prior.hash_value(clients),rng=prior.hash_value(rng_bundle()),pricing=prior.weight_hash(r.learner.online.get_weights()),target=prior.weight_hash(r.learner.target.get_weights()),optimizer=prior.hash_value([v.numpy() for v in r.learner.online.optimizer.variables]),replay=prior.hash_value(list(r.learner.replay)),identities=prior.hash_value(list(r.learner.identities)),states=prior.hash_value(r.states),audit=prior.hash_value(r.audit),fleet=prior.hash_value(r.engine.fleet),charging=prior.hash_value(r.engine.charging),passengers=prior.hash_value(r.engine.passengers),missions=prior.hash_value(r.engine.missions),provider=prior.hash_value((r.provider.rng.bit_generator.state,r.provider.fallback.rng.bit_generator.state,r.learner.rng.bit_generator.state)))

def step(r):
 prior.LEARNING.clear();t=time.perf_counter();eps=r.learner.epsilon;rows=r.run_slot();boundary(r)
 ep=getattr(r,'episode_offset',0)//16+1
 for x in rows:x.update(episode=ep,slot_index=r.slots,observed_valid_Pmin=FLOORS[x['distance_category']] if x['distance_category']<6 else None,P_bounded=x['P_max'])
 pd.DataFrame(rows).to_csv(OUT/'data'/f'episode{ep:02d}_slot{r.slots:02d}.csv',index=False)
 write('physical_progress.json',dict(episode=ep,slot=r.slots,pricing_updates=r.learner.training_steps,requests=len(rows),revenue=r.system_revenue))
 n=len(r.states);recent=r.slot_audit[-n:];loss=[];batches=[]
 for _ in range(8):
  loss.append(r.learner.train_step());batches.append(r.learner.last_update_diagnostics.copy())
 assert all(np.isfinite(loss))
 assert all(x[4]==(r.slots==16) for x in list(r.learner.replay)[-n:])
 assert np.isclose(sum(x['reward_contribution'] for x in rows),r.system_revenue)
 assert all(not x['acceptance_changed_by_floor'] for x in rows)
 assert len(r.engine.fleet.vehicles)==5000 and sum(v.is_ev for v in r.engine.fleet.vehicles)==500
 assert all(np.isfinite(v.energy_level) and 0<=v.energy_level<=r.engine.energy.battery_capacity_kwh for v in r.engine.fleet.vehicles)
 expected=json.loads((BASE/f'episode{getattr(r,"episode_offset",0)//16+1}_request_reconciliation.json').read_text())['demand'][r.slots-1]
 for k in ['order_hash','eligible_rows','source_rows','excluded_invalid_trip_rows']:assert r.demand_audit[-1][k]==expected[k],('request population',k)
 ep=getattr(r,'episode_offset',0)//16+1
 for x in rows:x.update(episode=ep,slot_index=r.slots,observed_valid_Pmin=FLOORS[x['distance_category']] if x['distance_category']<6 else None,P_bounded=x['P_max'])
 ages=[(r.engine.timestamp-pd.Timestamp(x[0])).total_seconds()/1800 for x in r.learner.identities]
 total=(getattr(r,'episode_offset',0)+r.slots)*n
 metric=dict(episode=ep,slot=r.slots,utc=str(r.engine.timestamp-pd.Timedelta(minutes=30)),requests=len(rows),accepted=sum(x['accepted'] for x in rows),assigned=sum(x['dispatch_outcome']=='ACCEPTED_AND_ASSIGNED' for x in rows),revenue=r.system_revenue,supported_reward=r.environment_reward,fallback_revenue=r.system_revenue-r.environment_reward,epsilon_before=eps,epsilon_after=r.learner.epsilon,optimizer_updates=r.learner.training_steps,loss_mean=float(np.mean(loss)),gradient_mean=float(np.mean([x['gradient_norm'] for x in batches])),minibatch_positive_rewards=[x['positive_reward_count'] for x in batches],routing_updates=sum(x[1] for x in prior.LEARNING),federation_round=r.engine.driver_hierarchy.round,global_version=r.engine.driver_hierarchy.global_version,charging_events=len(r.engine.charging_events),contexts=n,zero_request_contexts=sum(x['generated']==0 for x in recent),zero_reward_contexts=sum(x['learning_reward']==0 for x in recent),positive_reward_contexts=sum(x['learning_reward']>0 for x in recent),rejected_request_contexts=sum(x['rejected']>0 for x in recent),unmatched_contexts=sum(x['accepted_unmatched']>0 for x in recent),replay_size=len(r.learner.replay),evicted=total-len(r.learner.replay),age_quantiles=np.quantile(ages,[0,.5,.9,1]).tolist(),seconds=time.perf_counter()-t,RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,free_disk_bytes=shutil.disk_usage('.').free)
 if metric['RSS_bytes']>16*1024**3:raise RuntimeError('Memory guard 16 GiB')
 return rows,metric

def main():
 if (OUT/'slot_metrics.json').exists():raise FileExistsError('Prior run exists; no silent overwrite')
 c,m=prepare();make=factory(m)
 prior.initialize_experiment_rng(42);LocalRoutingLearner.train_for_slot=prior.observed_train
 r=make(START,OnlineHierarchy(c,updates_enabled=True));assert len(r.states)==23818
 metrics=[];began=time.perf_counter()
 for ep in range(2):
  if ep:
   r=advance_with_environment_rng(r,make);write('episode2_reset.json',r.reset_evidence);initial=digest(r)
  for slot in range(16):
   rows,d=step(r);metrics.append(d)
   pd.DataFrame(rows).to_csv(OUT/'data'/f'episode{ep+1:02d}_slot{slot+1:02d}.csv',index=False)
   write('slot_metrics.json',metrics);write('status.json',dict(status='RUNNING',completed_slots=len(metrics)))
   print(json.dumps({k:d[k] for k in ['episode','slot','requests','accepted','assigned','revenue','seconds']}),flush=True)
   if slot%4==3:retain_checkpoint(r,MODELS,writer=save)
   if ep==1 and slot==0:
    expected=digest(r);saved_rng=rng_bundle()
    check=load(MODELS/'milestone');check=advance_with_environment_rng(check,make)
    assert digest(check)==initial,'Cross-episode reset mismatch'
    other_rows,other=step(check)
    assert digest(check)==expected,'Cross-episode next-slot mismatch'
    assert other['loss_mean']==d['loss_mean'] and other['minibatch_positive_rewards']==d['minibatch_positive_rewards']
    del check;restore_rng(saved_rng)
    write('recovery_validation.json',dict(status='PASS',cross_episode_exact=True,next_slot_exact=True,extra_slots=1))
  if ep==0:retain_checkpoint(r,MODELS,role='milestone',writer=save)
 assert sum(d['requests'] for d in metrics)==68845
 write('status.json',dict(status='COMPLETE',completed_slots=32,episodes=2,optimizer_updates=r.learner.training_steps,routing_updates=sum(x['routing_updates'] for x in metrics),seconds=time.perf_counter()-began,checkpoint_bytes=sum(p.stat().st_size for p in MODELS.rglob('*') if p.is_file())))
if __name__=='__main__':
 try:main()
 except Exception as e:
  import traceback
  write('blocker.json',dict(type=type(e).__name__,message=str(e),traceback=traceback.format_exc()));raise
