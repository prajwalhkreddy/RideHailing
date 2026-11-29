"""Bounded reset/restorer regressions; no real-data simulation."""
import unittest,copy
from types import SimpleNamespace as NS
from unittest.mock import patch
import numpy as np,pandas as pd
from src.simulation.multi_episode_od import advance_episode,START
from src.simulation.distance_pricing_checkpoint import restore_hierarchy
from src.routing.online_provenance import OnlineHierarchy
from tests.test_online_routing_provenance import contract,record,synthetic_update
from src.routing.learning import LocalRoutingLearner
from src.simulation.v3_checkpoint_codec import encode
from src.rl.distance_pricing_dqn import masked_targets
class Integration(unittest.TestCase):
 def test_revised_reset(self):
  end=START+pd.Timedelta(hours=8);h=NS(round=16,_memory={});profiles=pd.DataFrame({'id':[1]})
  def engine():return NS(timestamp=end,driver_hierarchy=h,fleet=NS(vehicles=[NS(vehicle_id=1,is_ev=True)]),profiles=profiles.copy(),passengers={},missions={},charging=NS(vehicle_station={}))
  states={(0,1,c):np.ones(18,dtype=np.float32) for c in range(6)}
  learner=NS(contract={},training_steps=128,epsilon=.94,replay=[1],online=object(),target=object())
  r=NS(multi_episode=True,slots=16,evaluation_mode=False,engine=engine(),learner=learner,provider=object(),slot_audit=[],revised_contract={},states=states,action_masks=np.ones((6,7),bool))
  new=NS(engine=engine(),pairs=((0,1),),revised_contract={},build_states=lambda:copy.deepcopy(states),action_masks=r.action_masks.copy())
  with patch('src.pricing.od_contract.od_states',side_effect=AssertionError('Legacy builder called')):out=advance_episode(r,lambda start,h:new)
  self.assertEqual(set(out.states),set(states));self.assertTrue(all(v.shape==(18,) for v in out.states.values()))
  self.assertIs(out.learner,learner);self.assertIs(out.provider,r.provider);self.assertIs(out.engine.driver_hierarchy,h)
  self.assertEqual(out.episode_offset,16);self.assertEqual(out.learner.training_steps,128)
 def test_online_restore_and_continuation(self):
  c=contract()
  import hashlib
  from pathlib import Path
  c['source_sha256']={p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in c['source_sha256']}
  h=OnlineHierarchy(c,updates_enabled=True);t=pd.Timestamp(h.provenance['experiment_start'])
  with patch.object(LocalRoutingLearner,'train_for_slot',synthetic_update):
   record(h,0);h.finish_slot(t,t+pd.Timedelta(minutes=30))
   restored=restore_hierarchy(h.snapshot(),h.contract())
   self.assertIsInstance(restored,OnlineHierarchy);self.assertEqual(encode(h.snapshot()),encode(restored.snapshot()))
   for a in (h,restored):record(a,1);a.finish_slot(t+pd.Timedelta(minutes=30),t+pd.Timedelta(minutes=60))
   self.assertEqual(encode(h.snapshot()),encode(restored.snapshot()))
   bad=h.snapshot();bad.pop('online_provenance')
   with self.assertRaises(ValueError):restore_hierarchy(bad,h.contract())
   bad=h.snapshot();bad['experience_cutoff']=t
   with self.assertRaises(ValueError):restore_hierarchy(bad,h.contract())
 def test_real_pricing_update_dtype(self):
  from src.rl.distance_pricing_dqn import DistancePricingDQN
  from src.rl.pricing_dqn import DQNConfig
  from src.pricing.distance_pricing import masks
  d=DistancePricingDQN(42,utc_mode=True,config=DQNConfig(seed=42,batch_size=2,minimum_replay_size=2))
  state=np.array([1,1,0,1,0,0,0,0,0,0,0,0,1,3,.1,.1,0,0],np.float32)
  mask=masks()[0];action=int(np.flatnonzero(mask)[0])
  for i in range(2):d.store(state,action,10.,state,False,identity=(START,0,1,0),action_mask=mask,next_mask=mask)
  loss=d.train_step();self.assertTrue(np.isfinite(loss));self.assertEqual(d.training_steps,1)
  self.assertEqual(d.last_update_diagnostics['positive_reward_count'],2)
 def test_terminal_no_bootstrap(self):
  np.testing.assert_array_equal(masked_targets([3.],[True],np.ones((1,7))*1e6,np.ones((1,7),bool),.99),[3.])
if __name__=='__main__':unittest.main()
