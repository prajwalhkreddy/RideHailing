"""Authorized cumulative episodes 3–50; no automatic evaluation or repair loops."""
import os,sys
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL','2')
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import argparse,json,time,resource,hashlib
import numpy as np,pandas as pd
from src.simulation.continuation_storage import atomic_json,size,check_space,lock,publish,file_hash,json_native,report_json
from src.simulation.multipass_checkpoint import load,save,boundary,SOURCES
from src.simulation.multi_episode_rng import advance_with_environment_rng
from src.routing.multipass_exposure import bounds,VERSION
from scripts.run_distance_two_episode import factory,prior
from src.routing.learning import LocalRoutingLearner
SOURCE=Path('models/pricing_dqn/md3_distance_two_episode_seed42_v2/latest_episode02_slot16').resolve()
DEFAULT=Path('results_v2/pricing_dqn/2026-11-26_md3_episode03_ep50_continuation')
MODELS=Path('models/pricing_dqn/md3_episode03_ep50_seed42')

def activate_civil_policy(r):
 from src.simulation.civil_timestamp_policy import VERSION as CIVIL
 if r.demand_state.get('civil_time_policy') not in (None,CIVIL):raise ValueError('Incompatible checkpoint civil-time policy')
 r.demand_state['civil_time_policy']=CIVIL

def persist_exclusions(r,out,report,ep,slot,seq):
 from src.simulation.civil_timestamp_policy import VERSION as CIVIL
 manifest=json.loads((DEFAULT/'civil_time_policy/policy_manifest.json').read_text())
 audit=[dict(row,source_dataset=manifest['source_dataset'],source_sha256=manifest['source_sha256'],episode=ep,slot=slot,exposure_sequence=seq) for row in report.get('civil_timestamp_exclusions',[])]
 path=out/'exclusions'/f'episode{ep:02d}_slot{slot:02d}.json'
 path.parent.mkdir(exist_ok=True)
 atomic_json(path,dict(policy=CIVIL,source_rows=report['source_rows'],eligible_rows=report['eligible_rows'],excluded_existing_trip_rows=report.get('excluded_existing_trip_rows',report['excluded_invalid_trip_rows']),excluded_invalid_civil_timestamp_rows=len(audit),records=audit))
 r.continuation_evidence.append(dict(path=str(path.relative_to(out)),sha256=file_hash(path),rows=len(audit),exposure_sequence=seq))

def parser():
 p=argparse.ArgumentParser();p.add_argument('--source-checkpoint',type=Path,default=SOURCE);p.add_argument('--output',type=Path,default=DEFAULT);p.add_argument('--target-episode',type=int,default=50);p.add_argument('--resume',action='store_true');p.add_argument('--preflight',action='store_true');return p

def restore(args):
 if args.target_episode!=50:raise ValueError('Only approved cumulative target 50')
 p=args.source_checkpoint.resolve()
 if args.resume:
  index=json.loads((MODELS/'recovery.json').read_text());p=MODELS/index['current']
 r=load(p,migrate=p==SOURCE)
 from src.simulation.civil_timestamp_policy import VERSION as CIVIL
 manifest=json.loads((DEFAULT/'civil_time_policy/policy_manifest.json').read_text())
 if manifest['version']!=CIVIL or file_hash(manifest['source_dataset'])!=manifest['source_sha256']:raise ValueError('Changed civil-time source policy')
 activate_civil_policy(r)
 if not hasattr(r,'replay_exposure_ids'):
  origin=pd.Timestamp('2026-03-01T05:00Z')
  r.replay_exposure_ids=[int((pd.Timestamp(v[0])-origin).total_seconds()/1800) for v in r.learner.identities]
  if any(not 0<=v<32 for v in r.replay_exposure_ids):raise ValueError('Unsupported original replay exposure')
 if len(r.replay_exposure_ids)!=len(r.learner.replay):raise ValueError('Replay exposure alignment')
 if not hasattr(r,'continuation_metrics'):r.continuation_metrics=[];r.continuation_evidence=[]
 for entry in r.continuation_evidence:
  f=args.output/entry['path']
  if not f.exists() or file_hash(f)!=entry['sha256']:raise ValueError('Committed passenger evidence mismatch')
 return r

def metric_step(r,out):
 prior.LEARNING.clear();began=time.monotonic();before=r.learner.training_steps
 h=r.engine.driver_hierarchy;round_before=h.round
 oldprob={g:r.engine.current_states.routing.get(g,r.engine.timestamp).copy() for g in range(142)}
 movement=[];cycles=[];route=r.engine.routing;charging=r.engine.charging
 move=route.start_next_hop;charge=charging.advance_mini_slot
 def observed_move(vehicle,decision,**kwargs):
  distance=route.candidates(vehicle.current_grid)[decision.action_index][1]
  result=move(vehicle,decision,**kwargs)
  movement.append((decision.branch,int(decision.action_index),float(distance),float(route.config.cost(distance))))
  return result
 def observed_charge(*args,**kwargs):
  before=set(charging.vehicle_station);result=charge(*args,**kwargs)
  cycles.extend(before-set(charging.vehicle_station));return result
 route.start_next_hop=observed_move;charging.advance_mini_slot=observed_charge
 try:rows=r.run_slot()
 finally:
  del route.start_next_hop;del charging.advance_mini_slot
 boundary(r)
 routing_change=float(np.linalg.norm(np.stack([r.engine.current_states.routing.get(g,r.engine.timestamp)-oldprob[g] for g in range(142)])))
 ep=r.episode_offset//16+1;slot=r.slots;seq=r.episode_offset+slot-1
 r.replay_exposure_ids=(r.replay_exposure_ids+[seq]*len(r.states))[-r.learner.config.replay_capacity:]
 if h.round!=seq+1 or h.round!=round_before+1:raise ValueError('Federation progression mismatch')
 ids=[str(x['source_trip_id']) for x in rows]
 if len(ids)!=len(set(ids)):raise ValueError('Duplicate source identity within exposure')
 for x in rows:x.update(episode=ep,slot_index=slot,exposure_sequence=seq,training_pass=1 if ep<=35 else 2,original_historical_window=ep if ep<=35 else ep-35)
 loss=[];diag=[]
 for _ in range(8):
  v=r.learner.train_step()
  if v is not None:loss.append(v);diag.append(r.learner.last_update_diagnostics.copy())
 if not np.isfinite(loss).all() or r.learner.training_steps-before!=len(loss):raise ValueError('Pricing update accounting')
 revenue=sum(x['reward_contribution'] for x in rows)
 if not np.isclose(revenue,r.system_revenue) or not np.isclose(r.environment_reward,sum(x['reward_contribution'] for x in rows if not x['is_fallback'])):raise ValueError('Reward mismatch')
 if any(x['acceptance_changed_by_floor'] for x in rows):raise ValueError('Floor changed acceptance')
 if len(r.engine.fleet.vehicles)!=5000 or sum(v.is_ev for v in r.engine.fleet.vehicles)!=500:raise ValueError('Fleet conservation')
 if any(not np.isfinite(v.energy_level) or v.energy_level<0 or v.energy_level>r.engine.energy.battery_capacity_kwh for v in r.engine.fleet.vehicles):raise ValueError('Energy invariant')
 report=r.demand_audit[-1];n=len(rows)
 if report['eligible_rows']!=n or report['source_rows']!=n+report['excluded_invalid_trip_rows']:raise ValueError('Request reconciliation')
 retained=r.slot_audit[-len(r.states):]
 rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
 if rss>16*1024**3:raise RuntimeError('RSS exceeded preserved 16 GiB safety limit')
 d=dict(episode=ep,slot=slot,exposure_sequence=seq,training_pass=1 if ep<=35 else 2,historical_start=str(r.engine.timestamp-pd.Timedelta(minutes=30)),source_rows=report['source_rows'],eligible=n,excluded=report['excluded_invalid_trip_rows'],accepted=sum(x['accepted'] for x in rows),assigned=sum(x['dispatch_outcome']=='ACCEPTED_AND_ASSIGNED' for x in rows),gross_revenue=revenue,supported_reward=r.environment_reward,fallback_revenue=revenue-r.environment_reward,optimizer_updates=r.learner.training_steps,slot_optimizer_updates=len(loss),epsilon=r.learner.epsilon,loss_mean=float(np.mean(loss)) if loss else None,gradient_mean=float(np.mean([v['gradient_norm'] for v in diag])) if diag else None,positive_reward_batch_counts=[v['positive_reward_count'] for v in diag],replay_occupancy=len(r.learner.replay),evictions=(seq+1)*len(r.states)-len(r.learner.replay),zero_request_contexts=sum(x['generated']==0 for x in retained),zero_reward_contexts=sum(x['learning_reward']==0 for x in retained),rejected_contexts=sum(x['rejected']>0 for x in retained),unmatched_contexts=sum(x['accepted_unmatched']>0 for x in retained),local_updates=sum(x[1] for x in prior.LEARNING),federation_round=h.round,global_version=h.global_version,charging_events=len(r.engine.charging_events),reposition_cost=sum(x[3] for x in movement if x[0]!='CHARGING'),charging_navigation_cost=sum(x[3] for x in movement if x[0]=='CHARGING'),reposition_cost_units='normalized utility cost of executed next hops',movement_action_counts=np.bincount([x[1] for x in movement],minlength=9).tolist(),completed_charging_cycles=len(cycles),charging_active=len(r.engine.charging.vehicle_station),routing_probability_L2_change=routing_change,seconds=time.monotonic()-began,RSS_bytes=rss)
 d['rejected']=n-d['accepted'];d['accepted_unmatched']=d['accepted']-d['assigned']
 d.update(acceptance_rate=d['accepted']/n if n else 0,dispatch_rate=d['assigned']/n if n else 0,mean_offer=float(np.mean([x['P_offer'] for x in rows])) if n else None,mean_assigned_price=revenue/d['assigned'] if d['assigned'] else None,below_1_5_requests=sum(x['L']<1.5 for x in rows),below_1_5_assignments=sum(x['L']<1.5 and x['dispatch_outcome']=='ACCEPTED_AND_ASSIGNED' for x in rows),floor_increased=sum(x['ceiling_increased'] for x in rows),local_participants=len(prior.LEARNING),price_ineligible_candidates=sum(x['driver_price_ineligible_count'] for x in rows),ev_ineligible_candidates=sum(x['ev_constraint_count'] for x in rows),distance_outcomes={str(c):dict(requests=sum(x['distance_category']==c for x in rows),accepted=sum(x['distance_category']==c and x['accepted'] for x in rows),assigned=sum(x['distance_category']==c and x['dispatch_outcome']=='ACCEPTED_AND_ASSIGNED' for x in rows),revenue=sum(x['reward_contribution'] for x in rows if x['distance_category']==c)) for c in range(7)})
 folder=out/'passengers'/f'episode={ep:02d}';folder.mkdir(parents=True,exist_ok=True);path=folder/f'slot{slot:02d}.parquet';tmp=folder/f'.slot{slot:02d}.tmp.parquet'
 pd.DataFrame(rows).to_parquet(tmp,index=False,compression='zstd')
 with tmp.open('rb') as durable:os.fsync(durable.fileno())
 os.replace(tmp,path)
 fd=os.open(folder,os.O_RDONLY)
 try:os.fsync(fd)
 finally:os.close(fd)
 r.continuation_metrics.append(d);r.continuation_evidence.append(dict(path=str(path.relative_to(out)),sha256=file_hash(path),rows=n,exposure_sequence=seq))
 persist_exclusions(r,out,report,ep,slot,seq)
 return d

def report_slot(metrics):
 print(report_json(metrics),flush=True)

def record_failure(out,error):
 import traceback
 trace=traceback.format_exc()
 (out/'failure_traceback.txt').write_text(trace)
 marker=dict(status='FAILED',error_type=type(error).__name__,reason=str(error),traceback=trace)
 atomic_json(out/'continuation_failure.json',marker)
 status_path=out/'live_status.json'
 status=json.loads(status_path.read_text()) if status_path.exists() else {}
 status.update(status='FAILED',error_type=type(error).__name__,reason=str(error))
 atomic_json(status_path,status)

def committed(r,out,path):
 metrics=json_native(r.continuation_metrics)
 pd.DataFrame(metrics).to_csv(out/'slot_metrics.csv',index=False)
 if metrics:
  f=pd.DataFrame(metrics);f.groupby('episode')[['eligible','accepted','rejected','assigned','accepted_unmatched','gross_revenue','local_updates']].sum().to_csv(out/'episode_metrics.csv')
 atomic_json(out/'live_status.json',dict(status='RUNNING',last_committed_episode=r.episode_offset//16+1,last_committed_slot=r.slots,optimizer_updates=r.learner.training_steps,epsilon=r.learner.epsilon,latest_valid_checkpoint=str(path.resolve()),updated_at=pd.Timestamp.now(tz='UTC').isoformat()))

def main():
 args=parser().parse_args();out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
 held=lock(out/'continuation.lock')
 free=check_space(out,initial=True)
 if not args.preflight:atomic_json(out/'pid.json',dict(training_pid=os.getpid(),parent_pid=os.getppid(),status='RESTORING'))
 if not args.preflight and (out/'completion.json').exists():raise ValueError('Run already completed')
 if not args.preflight and (MODELS/'recovery.json').exists() and not args.resume:raise ValueError('Existing run requires --resume')
 r=restore(args);make=factory(r.information_contract)
 if args.preflight:
  from scripts.validate_md3_recovery import verify_recovery
  r=verify_recovery(r,make,out,MODELS)
  original=r.learner;h=r.engine.driver_hierarchy
  r=advance_with_environment_rng(r,make)
  if r.episode_offset!=32 or r.slots!=0 or r.learner is not original or r.engine.driver_hierarchy is not h or len(r.states)!=23818 or r.learner.epsilon!=.875:raise ValueError('Episode3 preflight continuity')
  atomic_json(out/'runtime_preflight.json',dict(status='PASS',next_episode=3,updates=r.learner.training_steps,epsilon=r.learner.epsilon,contexts=len(r.states),federation_round=h.round,free_bytes=free,source_checkpoint=str(SOURCE)))
  print('PASS: actual Episode2 restore and physical reset to Episode3; no simulation or optimizer updates',flush=True);return
 atomic_json(out/'pid.json',dict(training_pid=os.getpid(),parent_pid=os.getppid(),started_at=pd.Timestamp.now(tz='UTC').isoformat()))
 LocalRoutingLearner.train_for_slot=prior.observed_train
 committed(r,out,(MODELS/json.loads((MODELS/'recovery.json').read_text())['current']) if args.resume else args.source_checkpoint)
 print('STARTED: checkpoint restored; continuation authorized',flush=True)
 while True:
  ep=r.episode_offset//16+1
  if r.slots==16:
   if ep==50:break
   metrics=r.continuation_metrics;evidence=r.continuation_evidence;exposures=r.replay_exposure_ids
   r=advance_with_environment_rng(r,make);r.continuation_metrics=metrics;r.continuation_evidence=evidence;r.replay_exposure_ids=exposures;activate_civil_policy(r)
  check_space(out,allocation=size(MODELS)+size(out))
  d=metric_step(r,out)
  if r.slots%4==0:
   path=publish(r,MODELS,save);committed(r,out,path)
   if r.slots==16 and r.episode_offset//16+1 in (10,20,30,40,50):
    milestone=MODELS/f'milestone_episode{r.episode_offset//16+1:02d}';milestone.mkdir(exist_ok=False)
    r.learner.online.save(milestone/'pricing.keras');np.savez_compressed(milestone/'routing.npz',**{f'w{i}':w for i,w in enumerate(r.engine.driver_hierarchy._global.get_weights())});atomic_json(milestone/'manifest.json',dict(exposure_round=r.engine.driver_hierarchy.round,source_checkpoint=str(path),privacy='NONPRIVATE',contract=VERSION))
  report_slot(d)
 atomic_json(out/'completion.json',dict(status='COMPLETE',episodes=50,slots=800,optimizer_updates=r.learner.training_steps,final_checkpoint=str(path.resolve())))
 status=json.loads((out/'live_status.json').read_text());status['status']='COMPLETE';atomic_json(out/'live_status.json',status)

if __name__=='__main__':
 try:main()
 except Exception as e:
  args=parser().parse_args();args.output.mkdir(parents=True,exist_ok=True)
  try:record_failure(args.output,e)
  except Exception as reporting_error:print('Failure marker could not be written: '+repr(reporting_error),file=sys.stderr)
  raise
