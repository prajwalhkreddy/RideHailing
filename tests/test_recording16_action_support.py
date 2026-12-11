import unittest
import numpy as np,pandas as pd
from src.routing_study.core import Topology,Normalizer
from src.routing_study.action_support import supported_decision,frozen_evaluate
class Policy:
 def __init__(self):self.mask=None
 def state(self):return {'round':0}
 def predict(self,x,m):
  self.mask=np.array(m);return self.mask/self.mask.sum(1,keepdims=True)
class SupportTests(unittest.TestCase):
 def setUp(self):
  self.top=Topology(pd.DataFrame([(0,1,3),(1,0,7),(1,2,3),(2,1,7)],columns=['GridID','NeighbourGridID','ActionIndex']),range(3));self.norm=Normalizer([500,362.945157],'2026-02-15T23:30Z','fixture');self.a=np.array([[10.,1],[20.,1],[30.,1]])
 def test_supported_stay(self):
  a=np.ones((3,2))*10;d=supported_decision(self.top,0,1,a,10,self.norm);self.assertTrue(d['action_mask'][0]);self.assertEqual(d['label'],0)
 def test_unsupported_stay_not_physical_invalidity(self):
  self.a[0]=np.nan;d=supported_decision(self.top,0,1,self.a,20,self.norm);self.assertTrue(d['geographic_action_mask'][0]);self.assertFalse(d['causal_price_support_mask'][0]);self.assertFalse(d['action_mask'][0]);self.assertEqual(d['label'],3)
 def test_supported_remote_unsupported_first_hop(self):
  self.a[1]=np.nan;d=supported_decision(self.top,0,2,self.a,25,self.norm);self.assertEqual(d['original_best_destination'],2);self.assertEqual(d['best_destination'],0);self.assertEqual(d['label'],0);self.assertFalse(d['action_mask'][3])
 def test_supported_first_hop_unsupported_target(self):
  self.a[2]=np.nan;d=supported_decision(self.top,0,2,self.a,15,self.norm);self.assertEqual(d['best_destination'],1);self.assertTrue(d['action_mask'][3]);self.assertNotIn(2,[r['destination'] for r in d['eligible_targets']])
 def test_remote_only_no_evaluable_action(self):
  self.a[:2]=np.nan
  with self.assertRaisesRegex(ValueError,'NO_UTILITY'):supported_decision(self.top,0,2,self.a,20,self.norm)
 def test_no_supported_target(self):
  with self.assertRaises(ValueError):supported_decision(self.top,0,3,np.full((3,2),np.nan),20,self.norm)
 def test_boundary_and_consistent_loss_mask(self):
  d=supported_decision(self.top,0,2,self.a,20,self.norm);p=Policy();r=frozen_evaluate(p,self.top,0,2,self.a,20,self.norm);np.testing.assert_array_equal(p.mask[0],d['action_mask']);self.assertEqual(d['action_mask'].sum(),2);self.assertGreaterEqual(r['immediate_regret'],0);self.assertNotIn('preference',r);self.assertNotIn('pmin',r)
 def test_no_rng_mutation_and_tie_reproducibility(self):
  before=np.random.get_state();d=supported_decision(self.top,1,3,self.a,20,self.norm);after=np.random.get_state();np.testing.assert_array_equal(before[1],after[1]);self.assertEqual(before[2:],after[2:]);self.assertEqual(d['label'],supported_decision(self.top,1,3,self.a,20,self.norm)['label'])
 def test_target_not_immediate(self):
  d=supported_decision(self.top,0,2,self.a,25,self.norm);self.assertGreater(d['target_u1'],d['achieved_label_u1']);self.assertEqual(d['next_grid'],1)
if __name__=='__main__':unittest.main()
