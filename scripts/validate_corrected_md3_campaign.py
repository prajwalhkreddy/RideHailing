"""One 20-vehicle real-data episode, boundary replay and one frozen eval slot."""
import os,sys
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL','3')
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import json,gc,shutil,time
from src.simulation import corrected_md3_campaign as c
from src.simulation.continuation_storage import atomic_json
from src.routing.online_provenance import SOURCES,validate
from src.simulation.information_cutoff import validate_manifest
from scripts.run_distance_two_episode import digest
from src.simulation.v3_checkpoint import rng_bundle,restore_rng
OUT=Path('results_v2/pricing_dqn/corrected_md3_campaign_adapter')

def main():
 run=OUT/'fixture_002'
 if run.exists():raise FileExistsError('Preserve existing fixture')
 run.mkdir()
 base=Path('results_v2/pricing_dqn/2026-11-20_multi_episode_orchestration')
 routing=json.loads((base/'routing_initialization.json').read_text())
 routing['source_sha256']={p:c.file_hash(p) for p in SOURCES};routing['activation']='Corrected campaign bounded 20-vehicle orchestration fixture; not full campaign'
 atomic_json(run/'routing_initialization.json',routing);validate(routing)
 info=json.loads((base/'information_contract.json').read_text())
 info['artifacts']['routing'].update(path=str((run/'routing_initialization.json').resolve()),sha256=c.file_hash(run/'routing_initialization.json'))
 atomic_json(run/'information_contract.json',info);validate_manifest(info)
 make=c.runtime_factory(info,fleet_size=20)
 r=c.fresh(make,routing,'CORRECTED_MD3_ADAPTER_FIXTURE_V1');first=digest(r)
 del r;gc.collect()
 r=c.fresh(make,routing,'CORRECTED_MD3_ADAPTER_FIXTURE_V1');assert digest(r)==first
 store=c.Commits(run/'state','CORRECTED_MD3_ADAPTER_FIXTURE_V1');store.attach(r)
 metrics=[]
 for slot in range(16):
  start=time.monotonic();rows,losses,cp=c.train_slot(r,store,milestone=slot==15)
  metric=dict(slot=slot+1,requests=len(rows),assigned=sum(x['dispatch_outcome']=='ACCEPTED_AND_ASSIGNED' for x in rows),optimizer_updates=r.learner.training_steps,local_updates=sum(x.gradient_updates for x in r.engine.driver_hierarchy._locals.values()),seconds=time.monotonic()-start,resource=json.loads((run/'state/resource_latest.json').read_text()))
  metrics.append(metric);atomic_json(run/'slot_metrics.json',metrics)
  print(json.dumps({k:metric[k] for k in ['slot','requests','optimizer_updates','seconds']}),flush=True)
 expected=digest(r);del r;gc.collect()
 r=store.recover();assert digest(r)==expected
 atomic_json(OUT/'state_restore_validation.json',dict(status='PASS',fresh_repeat_exact=True,episode_boundary_restore_exact=True,slots=16,fixture_fleet=20,optimizer_updates=r.learner.training_steps))
 # Boundary reset is independently repeated from the same committed full state.
 r=c.advance(r,make,store);reset=digest(r)
 rows=r.run_slot();losses=[r.learner.train_step() for _ in range(8)];following=digest(r)
 # Do not commit this branch; preserve its diagnostic stage before repeat.
 stage=run/'state/diagnostics/.stage_000017';os.rename(stage,run/'discarded_repeat_stage_000017')
 del r;gc.collect();r=store.recover();r=c.advance(r,make,store);assert digest(r)==reset
 rows=r.run_slot();again=[r.learner.train_step() for _ in range(8)];assert again==losses;assert digest(r)==following
 # Crash after complete payload publication but before pointer advancement.
 def fault(name):
  if name=='published':raise RuntimeError('Injected crash after publication')
 try:store.commit(r,fault=fault)
 except RuntimeError as e:
  if 'Injected' not in str(e):raise
 assert store.roles()['sequence']==16
 del r;gc.collect();r=store.recover();assert store.roles()['sequence']==17;assert digest(r)==following
 atomic_json(OUT/'slot_commit_recovery_validation.json',dict(status='PASS',cross_episode_reset_exact=True,next_slot_updates_exact=True,post_publication_crash_recovered=True,authoritative_sequence=17))
 before=digest(r)
 with c.evaluation(r,c.WINDOWS[0],make) as (e,step):
  rows=step();assert not e.learner.replay and e.learner.training_steps==0 and not e.engine.driver_hierarchy._memory
  assert all(row['valid_action_mask'][row['selected_action']] for row in rows if row['selected_action'] is not None and row['valid_action_mask'] is not None)
  result=dict(status='PASS',slots=1,requests=len(rows),state_dimension=18,replay_size=0,optimizer_updates=0,window=c.WINDOWS[0],fixture_fleet=20)
 assert digest(r)==before;result['training_state_rng_unchanged']=True
 atomic_json(OUT/'masked_evaluation_validation.json',result)
 atomic_json(OUT/'resource_measurements.json',dict(status='MEASURED_SMALL_FIXTURE_NOT_5000_VEHICLE_BOUND',slots=metrics,retained_bytes=c.size(run/'state'),copy_amplification='No full payload copies; retained role aliases plus one writer staging generation',peak_RSS_bytes=c.guard(run)))
 print('PASS bounded campaign adapter fixture',flush=True)

if __name__=='__main__':
 try:main()
 except Exception:
  import traceback
  atomic_json(OUT/'fixture_failure_002.json',dict(status='FAILED',traceback=traceback.format_exc()));raise
