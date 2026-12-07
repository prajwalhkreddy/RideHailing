import json,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from src.simulation import corrected_md3_campaign as c
from src.simulation import corrected_md3_evaluation as e

class SchedulerTests(unittest.TestCase):
 def setup_run(self,t,episode=7):
  store=c.Commits(t,'scheduler-test');cp=Path(t)/f'exposure_{episode*16:04d}';cp.mkdir();(cp/'manifest.json').write_text('{"components":{}}')
  c.atomic_json(store.pointer,dict(sequence=episode*16,latest=cp.name,previous=None,milestone=None,best=None))
  return store,SimpleNamespace(episode_offset=(episode-1)*16,slots=16)
 def window(self,r,start,f):return dict(start=start,slots=16,pricing_updates=0,routing_updates=0,replay_size=0,system_revenue=12.,supported_reward=10.,fallback_revenue=2.)
 def test_approved_boundaries_and_duplicate(self):
  for ep in e.EPISODES:
   with self.subTest(ep=ep),tempfile.TemporaryDirectory() as t:
    s,r=self.setup_run(t,ep)
    with patch.object(e,'require_complete'):
     result=e.evaluate(s,r,None,window_runner=self.window)
     again=e.evaluate(s,r,None,window_runner=lambda *a:self.fail('duplicate execution'))
    self.assertEqual(result,again);self.assertEqual(s.roles()['selection']['episode'],ep)
    self.assertEqual(result['score'],12.)
 def test_nonmilestone_rejected(self):
  for ep in (1,6,8,48):
   with tempfile.TemporaryDirectory() as t:
    s,r=self.setup_run(t,ep)
    with self.assertRaisesRegex(ValueError,'boundary'):e.evaluate(s,r,None)
 def test_gate_missing_failed_and_complete(self):
  with tempfile.TemporaryDirectory() as t:
   s,r=self.setup_run(t)
   with self.assertRaisesRegex(ValueError,'NOT_STARTED'):e.require_complete(s)
   e.evaluate(s,r,None,window_runner=self.window);e.require_complete(s)
   p=Path(t)/'evaluations/episode_07/result.json';p.write_text('{}')
   with self.assertRaisesRegex(ValueError,'receipt'):e.require_complete(s)
 def test_interruption_rerun_and_lineage(self):
  for boundary in ('window','result','selection'):
   with self.subTest(boundary=boundary),tempfile.TemporaryDirectory() as t:
    s,r=self.setup_run(t)
    def fault(where):
     if where==boundary:raise RuntimeError('interrupted')
    with self.assertRaises(RuntimeError):e.evaluate(s,r,None,window_runner=self.window,fault=fault)
    with self.assertRaises(ValueError):e.require_complete(s)
    result=e.evaluate(s,r,None,window_runner=self.window);self.assertEqual(result['attempt'],2);e.require_complete(s)
    (Path(t)/s.roles()['latest']/'manifest.json').write_text('{"components":{},"changed":true}')
    with self.assertRaisesRegex(ValueError,'lineage'):e.evaluate(s,r,None,window_runner=self.window)
 def test_incomplete_nonfinite_and_missing(self):
  rows=[self.window(None,x,None) for x in e.PROTOCOL['windows']]
  with self.assertRaises(ValueError):e.validate_windows(rows[:2])
  for field,value in [('slots',15),('system_revenue',float('nan')),('pricing_updates',1),('routing_updates',1),('replay_size',1)]:
   bad=[dict(x) for x in rows];bad[0][field]=value
   with self.assertRaises(ValueError):e.validate_windows(bad)
  del rows[0]['system_revenue']
  with self.assertRaises(KeyError):e.validate_windows(rows)
 def test_earliest_tie(self):
  with tempfile.TemporaryDirectory() as t:
   s,r=self.setup_run(t);e.evaluate(s,r,None,window_runner=self.window)
   old=s.roles();cp=Path(t)/'exposure_0224';cp.mkdir();(cp/'manifest.json').write_text('{"components":{}}')
   c.atomic_json(s.pointer,dict(old,sequence=224,latest=cp.name,previous=old['latest']))
   r.episode_offset=208;e.evaluate(s,r,None,window_runner=self.window)
   self.assertEqual(s.roles()['selection']['episode'],7)
 def test_windows_local_and_protection(self):
  import pandas as pd
  self.assertEqual([pd.Timestamp(x).tz_convert('America/New_York').strftime('%m-%d %H:%M') for x in e.PROTOCOL['windows']],['03-13 00:00','03-14 08:00','03-15 16:00'])
  for day in (16,17,31):
   with self.assertRaises(ValueError):
    with c.evaluation(None,f'2026-03-{day}T04:00Z',None):pass

class FrozenInterfaceTests(unittest.TestCase):
 def test_greedy_mask_no_learning_and_rng_restore(self):
  import numpy as np
  import pandas as pd
  class Net:
   def get_weights(self):return [np.array([2.])]
   def set_weights(self,x):self.weights=x
  h=SimpleNamespace(parameters={},aggregation='equal',_global=Net(),provenance={},global_version=9)
  training=SimpleNamespace(engine=SimpleNamespace(driver_hierarchy=h),learner=SimpleNamespace(online=Net(),target=Net()))
  calls=[];mask=np.array([True,False,True,False,False,False,False]);state=np.arange(18.)
  def select(states,masks,explore):
   self.assertFalse(explore);np.testing.assert_array_equal(masks[0],mask);self.assertEqual(len(states[0]),18);calls.append('greedy');return [2]
  def factory(t,frozen,evaluation_mode):
   self.assertTrue(evaluation_mode);self.assertFalse(frozen.updates_enabled);self.assertEqual(frozen.global_version,9)
   np.random.random()
   out=SimpleNamespace(slots=0,states={(0,1,0):state},action_masks=[mask],learner=SimpleNamespace(online=Net(),target=Net(),select_actions=select))
   def slot(policy):self.assertEqual(policy((0,1,0),state),2);out.slots+=1;return []
   out.run_slot=slot;return out
  frozen=lambda **kwargs:SimpleNamespace(_global=Net(),updates_enabled=False)
  rng=np.random.get_state()
  with patch.object(c,'FrozenRouting',side_effect=frozen):
   with c.evaluation(training,e.PROTOCOL['windows'][0],factory) as (runtime,step):
    step();self.assertIsNone(runtime.learner.store('ignored'))
    with self.assertRaisesRegex(ValueError,'forbids'):runtime.learner.train_step()
  self.assertEqual(calls,['greedy']);np.testing.assert_array_equal(np.random.get_state()[1],rng[1]);self.assertEqual(np.random.get_state()[2:],rng[2:])
