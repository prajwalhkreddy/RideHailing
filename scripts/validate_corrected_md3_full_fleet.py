"""One full-fleet resource slot and checkpoint restore; not a campaign launcher."""
import os,sys
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL','3')
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import json,gc,shutil,time,threading
from src.simulation import corrected_md3_campaign as c
from src.simulation.continuation_storage import atomic_json
from src.routing.online_provenance import SOURCES,validate
from src.simulation.information_cutoff import validate_manifest
from scripts.run_distance_two_episode import digest
OUT=Path('results_v2/pricing_dqn/corrected_md3_campaign_adapter')
def main():
 run=OUT/'full_fleet_resource_001'
 if run.exists():raise FileExistsError('Preserve prior measurement')
 run.mkdir();free_before=shutil.disk_usage(run).free;c.guard(run,12*c.GIB)
 base=Path('results_v2/pricing_dqn/2026-11-20_multi_episode_orchestration')
 routing=json.loads((base/'routing_initialization.json').read_text());routing['source_sha256']={p:c.file_hash(p) for p in SOURCES};routing['activation']='One-slot 5000-vehicle resource validation only'
 atomic_json(run/'routing_initialization.json',routing);validate(routing)
 info=json.loads((base/'information_contract.json').read_text());info['artifacts']['routing'].update(path=str((run/'routing_initialization.json').resolve()),sha256=c.file_hash(run/'routing_initialization.json'))
 atomic_json(run/'information_contract.json',info);validate_manifest(info)
 make=c.runtime_factory(info,fleet_size=5000);r=c.fresh(make,routing,'CORRECTED_MD3_FULL_FLEET_RESOURCE_V1')
 assert len(r.engine.fleet.vehicles)==5000 and sum(v.is_ev for v in r.engine.fleet.vehicles)==500
 store=c.Commits(run/'state','CORRECTED_MD3_FULL_FLEET_RESOURCE_V1');store.attach(r)
 peak={'staging_bytes':0,'run_bytes':0};stop=threading.Event()
 def sample():
  while not stop.wait(.5):
   try:
    peak['staging_bytes']=max(peak['staging_bytes'],sum(c.size(p) for p in store.root.glob('.distance_*')))
    peak['run_bytes']=max(peak['run_bytes'],c.size(store.root))
   except FileNotFoundError:pass
 thread=threading.Thread(target=sample,daemon=True);thread.start()
 try:rows,losses,cp=c.train_slot(r,store,milestone=True)
 finally:stop.set();thread.join()
 print('Full-fleet slot committed; restoring checkpoint',flush=True)
 expected=digest(r);del r;gc.collect();start=time.monotonic();r=store.recover();restore_seconds=time.monotonic()-start
 assert digest(r)==expected
 roles=store.roles();roles['best']=roles['latest'];roles['previous']=roles['latest'];atomic_json(store.pointer,roles);store._retire()
 # Role aliases for retention measurement only, not a scientifically selected best model.
 before=digest(r)
 with c.evaluation(r,c.WINDOWS[0],make) as (ev,step):
  erows=step();assert not ev.learner.replay and ev.learner.training_steps==0 and not ev.engine.driver_hierarchy._locals
  assert all(x['valid_action_mask'][x['selected_action']] for x in erows if x['valid_action_mask'] is not None and x['selected_action'] is not None)
 assert digest(r)==before
 measured=json.loads((store.root/'resource_latest.json').read_text())
 result=dict(status='PASS_BOUNDED_FIRST_SLOT',fleet=5000,EV=500,slots=1,requests=len(rows),pricing_updates=r.learner.training_steps,local_updates=sum(x.gradient_updates for x in r.engine.driver_hierarchy._locals.values()),restore_seconds=restore_seconds,restore_exact=True,peak_RSS_bytes=c.guard(run),diagnostic_bytes=c.size(store.root/'diagnostics'),free_before_bytes=free_before,free_after_bytes=shutil.disk_usage(run).free,checkpoint_bytes=c.size(cp),write_seconds=measured['write_seconds'],sampled_peaks=peak,retained_role_bytes=c.size(store.root),role_aliases=roles,one_frozen_evaluation_slot_requests=len(erows),frozen_evaluation_training_state_rng_unchanged=True,limitation='First-slot full-fleet checkpoint, not saturated replay/private memory or four distinct large role generations; role aliases are resource fixtures, not checkpoint selection evidence.')
 roles=store.roles();roles.update(previous=None,best=None);atomic_json(store.pointer,roles)
 result.update(resource_test_aliases_removed=True,authoritative_final_roles=roles,staging_sampling_interval_seconds=.5)
 atomic_json(OUT/'full_fleet_resource_validation.json',result);print(json.dumps(result),flush=True)
if __name__=='__main__':
 try:main()
 except Exception:
  import traceback
  atomic_json(OUT/'full_fleet_resource_validation.json',dict(status='FAILED',traceback=traceback.format_exc()));raise
