import unittest,tempfile,json
from pathlib import Path
import numpy as np
from src.pricing.distance_pricing import *
from src.rl.distance_pricing_dqn import DistancePricingDQN,masked_targets
class RevisedTests(unittest.TestCase):
 def test_boundaries(self):
  self.assertEqual([category(x) for x in [0,1.5,2,5,10,20,45,75,75.1]],[0,0,1,2,3,4,5,5,6])
  for x in [-1,float('nan')]:
   with self.assertRaises(ValueError):category(x)
 def test_floor(self):
  raw,bounded=ceiling(1.5,.1);self.assertLess(raw,0);self.assertEqual(bounded,.01)
  raw,bounded=ceiling(80,1);self.assertEqual(raw,bounded)
 def test_invariance(self):
  c=load_contract();offers=np.array(c['actions'])*c['P_base']
  self.assertEqual(masks().sum(1).tolist(),[3,2,3,4,5,6])
  for cat in range(6):
   for raw in [-1e6,-1,0,.01,2.9,10,30,100,1e6]:
    np.testing.assert_array_equal(offers[masks()[cat]]<=raw,offers[masks()[cat]]<=max(raw,FLOORS[cat]))
   self.assertTrue(masks()[cat,reference_action(cat)])
 def state(self):return np.array([1,1,0,1,0,0,0,0,0,0,0,0,.2,1.8,.1,.3,-5,3],np.float32)
 def test_masked_learner(self):
  q=DistancePricingDQN(42,master_math=True,utc_mode=True);s=self.state();m=masks()[1]
  self.assertEqual(q.exploration_contract,'MASTER_UPDATE_STAIRCASE_V1');self.assertEqual(q.epsilon,1.)
  q.training_steps=10;self.assertEqual(q.epsilon,.995);q.training_steps=0
  for explore in [True,False]:
   for _ in range(20):self.assertTrue(m[q.select_action(s,m,explore)])
  with self.assertRaises(ValueError):q.select_action(s,np.zeros(7,bool))
  with self.assertRaises(ValueError):q.store(s,0,0,s,False,identity=('2026-03-12T04:00Z',0,1,1),action_mask=m,next_mask=m)
  q.store(s,1,5,s,False,identity=('2026-03-12T04:00Z',0,1,1),action_mask=m,next_mask=m)
  with tempfile.TemporaryDirectory() as tmp:
   q.save(Path(tmp)/'q');r=DistancePricingDQN.load(Path(tmp)/'q',master_math=True,utc_mode=True)
   self.assertEqual(q.select_action(s,m),r.select_action(s,m));np.testing.assert_array_equal(q.replay[0][5],r.replay[0][5])
 def test_bootstrap(self):
  np.testing.assert_allclose(masked_targets([1,2],[False,True],[[999,3,4,8,9,10,11],[1]*7],[[False,True,True,False,False,False,False],[False]*7],.5),[3,2])
  with self.assertRaises(ValueError):masked_targets([1],[False],[[0]*7],[[False]*7],.99)
 def test_local_popularity(self):
  p=pd.read_csv(OUT.parent/'tables/local_destination_popularity.csv');self.assertEqual(int(p['count'].sum()),3616239);self.assertEqual(len(p),9572);np.testing.assert_allclose(p.groupby('origin').local_probability.sum(),1)
 def test_context_support(self):
  c=pd.read_csv(OUT/'january_contexts.csv');self.assertEqual(len(c),23818);self.assertFalse(c.duplicated(['PUGridID','DOGridID','distance_category']).any());self.assertTrue((c.N>0).all())
 def test_sampling(self):
  s=DistanceSensitivity(42);t=pd.Timestamp('2026-03-12');state=s.rng.bit_generator.state
  a=[s.draw(1,t,3)['epsilon'] for _ in range(50)];s.rng.bit_generator.state=state;b=[s.draw(1,t,3)['epsilon'] for _ in range(50)];self.assertEqual(a,b)
  self.assertTrue(all(x>0 for x in a));self.assertEqual(s.draw(1,t,1)['fallback_level'],'OUTSIDE_DISTANCE_SUPPORT')
  self.assertEqual(s.draw(1,t,80)['fallback_level'],'OUTSIDE_DISTANCE_SUPPORT')
  self.assertGreater(s.draw(None,t,3)['epsilon'],0)
  self.assertGreater(s.draw(None,t,1)['epsilon'],0)
  with self.assertRaises(ValueError):s.draw(1.5,t,3)
  self.assertEqual(sum(len(s.pools[(i,'DISTANCE_POOLED')]) for i in range(6)),4519480)
if __name__=='__main__':unittest.main()
