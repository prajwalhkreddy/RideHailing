import unittest,tempfile,warnings
from pathlib import Path
from types import SimpleNamespace
import pandas as pd
from src.routing.multipass_exposure import bounds,slot_bounds,MultipassHierarchy
from src.simulation.continuation_storage import check_space,GIB,lock,atomic_json
class ExposureTests(unittest.TestCase):
 def test_schedule(self):
  self.assertEqual(bounds(35)[1],pd.Timestamp('2026-03-12T21:00Z'))
  for e in range(36,51):self.assertEqual(bounds(e),bounds(e-35))
  for i in range(800):self.assertLessEqual(slot_bounds(i)[1],bounds(35)[1])
  for e in [0,51]:
   with self.assertRaises(ValueError):bounds(e)
 def test_memory(self):
  h=object.__new__(MultipassHierarchy);h.round=560;h.global_version=560
  h._memory={1:[SimpleNamespace(slot_id=559)]};h._event_times={1:[slot_bounds(559)[1]]}
  h.validate_memory()
  h._memory[1][0].slot_id=560
  with self.assertRaises(ValueError):h.validate_memory()
 def test_revisit(self):
  h=object.__new__(MultipassHierarchy);h.round=560;h.global_version=560;h.exposure_episode=35;h._memory={};h._event_times={};h.available_at=h.experience_cutoff=bounds(35)[1]
  h.activate_episode(36);h.validate_episode_start(bounds(1)[0]);self.assertEqual(h.round,560)
  with self.assertRaises(ValueError):h.activate_episode(36)
 def test_wrong_memory_timestamp(self):
  h=object.__new__(MultipassHierarchy);h.round=561;h.global_version=561
  h._memory={1:[SimpleNamespace(slot_id=560)]};h._event_times={1:[pd.Timestamp('2026-03-17T05:00Z')]}
  with self.assertRaises(ValueError):h.validate_memory()
 def test_soft_budget_and_physical(self):
  with warnings.catch_warnings(record=True) as w:
   check_space('.',allocation=31*GIB,free=100*GIB);self.assertEqual(len(w),1)
  with self.assertRaises(RuntimeError):check_space('.',free=49*GIB)
  with self.assertRaises(RuntimeError):check_space('.',required=10*GIB,free=59*GIB)
  with self.assertRaises(RuntimeError):check_space('.',initial=True,free=74*GIB)
 def test_lock_atomic(self):
  with tempfile.TemporaryDirectory() as d:
   f=lock(Path(d)/'lock')
   try:
    with self.assertRaises(RuntimeError):lock(Path(d)/'lock')
    atomic_json(Path(d)/'status.json',{'slot':4});self.assertIn('4',(Path(d)/'status.json').read_text())
   finally:f.close()
 def test_real_local_update_and_resume(self):
  import json,numpy as np
  from src.routing.online_provenance import OnlineHierarchy
  from src.routing.learning import LocalPolicyObservation
  from src.simulation.v3_checkpoint_codec import encode
  c=json.loads(Path('results_v2/publication/meeting_review_03/two_episode_comparison_v3/routing_initialization.json').read_text())
  h=OnlineHierarchy(c,updates_enabled=True);h.round=32;h.global_version=32;h.available_at=h.experience_cutoff=h.last_end=bounds(2)[1]
  h=MultipassHierarchy.migrate(h);h.activate_episode(3)
  def update(x):
   a,b=slot_bounds(x.round)
   x.record(0,LocalPolicyObservation(np.ones(169,dtype=np.float32),0,np.ones(9,dtype=bool),slot_id=x.round),event_time=b)
   x.finish_slot(a,b)
  update(h);other=MultipassHierarchy.restore(h.snapshot())
  self.assertEqual(encode(h.snapshot()),encode(other.snapshot()))
  update(h);update(other)
  self.assertEqual(encode(h.snapshot()),encode(other.snapshot()))
  self.assertEqual(h._locals[0].gradient_updates,2)
  bad=h.snapshot();bad['exposure_version']='wrong'
  with self.assertRaises(ValueError):MultipassHierarchy.restore(bad)
  # First-pass states remain chronologically valid; revisited timestamps do not.
  h.round=560;h.global_version=560;h.exposure_episode=35;h.available_at=h.experience_cutoff=bounds(35)[1];h.activate_episode(36)
  with self.assertRaises(ValueError):OnlineHierarchy.restore(h.snapshot())
 def test_atomic_retention_failure(self):
  import json
  from unittest.mock import patch
  from src.simulation.continuation_storage import publish,file_hash
  with tempfile.TemporaryDirectory() as d:
   root=Path(d);r=SimpleNamespace(episode_offset=32,slots=4,engine=SimpleNamespace(driver_hierarchy=SimpleNamespace(round=36)))
   def writer(runtime,path):
    path.mkdir();(path/'data').write_text(str(runtime.slots));atomic_json(path/'manifest.json',{'components':{'data':file_hash(path/'data')}})
   with patch('src.simulation.continuation_storage.check_space'):
    a=publish(r,root,writer);r.slots=8;r.engine.driver_hierarchy.round=40;b=publish(r,root,writer)
    before=(root/'recovery.json').read_bytes()
    r.slots=12;r.engine.driver_hierarchy.round=44
    with self.assertRaises(RuntimeError):publish(r,root,lambda *_:(_ for _ in ()).throw(RuntimeError('write failed')))
    self.assertEqual(before,(root/'recovery.json').read_bytes());self.assertTrue(a.exists());self.assertTrue(b.exists())
    c=publish(r,root,writer);self.assertFalse(a.exists());self.assertTrue(b.exists());self.assertTrue(c.exists())
if __name__=='__main__':unittest.main()

class ContinuationCLI(unittest.TestCase):
 def test_resume_and_evidence_hash_guard(self):
  import json
  from unittest.mock import patch
  from scripts import continue_md3_training as c
  with tempfile.TemporaryDirectory() as d:
   root=Path(d);models=root/'models';models.mkdir();f=root/'rows.parquet';f.write_bytes(b'committed')
   (models/'recovery.json').write_text(json.dumps({'current':'exposure_0036'}))
   r=SimpleNamespace(demand_state={},replay_exposure_ids=[35],learner=SimpleNamespace(replay=[1]),continuation_metrics=[],continuation_evidence=[dict(path='rows.parquet',sha256=c.file_hash(f))])
   args=c.parser().parse_args(['--resume','--output',str(root)])
   with patch.object(c,'MODELS',models),patch.object(c,'load',return_value=r) as loader:
    self.assertIs(c.restore(args),r);self.assertEqual(loader.call_args.args[0],models/'exposure_0036')
    f.write_bytes(b'corrupt')
    with self.assertRaises(ValueError):c.restore(args)
 def test_target_reject(self):
  from scripts import continue_md3_training as c
  with self.assertRaises(ValueError):c.restore(c.parser().parse_args(['--target-episode','51']))
 def test_full_physical_reset_at_second_pass(self):
  import copy,numpy as np
  from src.simulation.multi_episode_od import advance_episode
  h=object.__new__(MultipassHierarchy);h.round=h.global_version=560;h.exposure_episode=35;h._memory={};h._event_times={};h.available_at=h.experience_cutoff=bounds(35)[1]
  profiles=pd.DataFrame({'id':[0]});states={(0,1,0):np.ones(18,dtype=np.float32)}
  def engine(t):return SimpleNamespace(timestamp=t,driver_hierarchy=h,fleet=SimpleNamespace(vehicles=[SimpleNamespace(vehicle_id=0,is_ev=True)]),profiles=profiles.copy(),passengers={},missions={},charging=SimpleNamespace(vehicle_station={}))
  learner=SimpleNamespace(contract={},training_steps=4480,epsilon=.1,replay=['preserved'])
  r=SimpleNamespace(multi_episode=True,slots=16,episode_offset=544,evaluation_mode=False,engine=engine(bounds(35)[1]),learner=learner,provider=object(),slot_audit=[],revised_contract={},states=states,action_masks=np.ones((6,7),bool))
  def make(start,hierarchy):return SimpleNamespace(engine=engine(start),pairs=((0,1),),revised_contract={},build_states=lambda:copy.deepcopy(states),action_masks=r.action_masks.copy())
  out=advance_episode(r,make)
  self.assertEqual(out.engine.timestamp,bounds(1)[0]);self.assertEqual(out.episode_offset,560)
  self.assertIs(out.learner,learner);self.assertEqual(out.engine.driver_hierarchy.round,560)
  self.assertEqual(out.learner.replay,['preserved'])
