import unittest
import numpy as np
from scripts.recording16_recovery import state_hash,FrozenPolicy
from src.routing_study.checkpoint import encode
from src.routing_study.core import fingerprint
from src.routing_study.learning import Learner

class RecoveryTests(unittest.TestCase):
 def test_streamed_hash_exact(self):
  v={7:[np.array([[1.,-0.]],np.float32),np.int64(2)],'nested':{'x':np.array([True,False])},'str':'µ','null':None}
  self.assertEqual(state_hash(v),fingerprint(encode(v)))
  with self.assertRaises(ValueError):state_hash(float('nan'))
 def test_frozen_predictor_exact_without_replay_copy(self):
  for dim in (18,50,98):
   l=Learner(dim);x=np.full((3,dim),.2,np.float32);m=np.ones((3,9),bool);m[:,8]=False
   l.memories={0:[(x[0],0,m[0])]*64}
   original=l.state();f=FrozenPolicy(original,42,'checkpoint')
   np.testing.assert_array_equal(l.predict(x,m),f.predict(x,m))
   self.assertEqual(state_hash(l.state()),state_hash(original))
   self.assertNotIn('memories',f.state());self.assertEqual(f.policy.optimizer_updates,0)
 def test_frozen_rows_equivalent_and_restart(self):
  import pandas as pd
  from src.routing_study.core import Topology,Normalizer
  from src.routing_study.frozen_protocol import frozen_rows,BOUNDS
  top=Topology(pd.DataFrame([(0,1,3),(1,0,7)],columns=['GridID','NeighbourGridID','ActionIndex']),range(2))
  n=Normalizer(BOUNDS,'2026-02-15T23:30Z','fixture');a=np.array([[10.,2.],[20.,4.]])
  for hop,dim in [(1,18),(2,50),(3,98)]:
   original=Learner(top.schema(hop)['input_dimension']);compact=original.state();new=FrozenPolicy(compact,42,'same');restarted=FrozenPolicy(compact,42,'same')
   args=(top,a,'2026-02-16T05:00Z',n,np.array([0,1]),np.array([10.,20.]),hop)
   rows,pos=frozen_rows(original,*args)
   for model in (new,restarted):
    other,nextpos=frozen_rows(model,*args);self.assertEqual(rows,other);np.testing.assert_array_equal(pos,nextpos)
 def test_no_full_state_copy_on_repeated_frozen_checks(self):
  l=Learner(98);f=FrozenPolicy(l.state(),42,'checkpoint')
  # Original frozen_rows hashes learner.state, whose full replay deepcopy drives pressure.
  # The recovery interface cannot traverse even a replay object that forbids copying.
  class Forbidden:
   def __deepcopy__(self,memo):raise AssertionError('Full replay was copied')
  f.policy.memories=Forbidden()
  for _ in range(3):self.assertEqual(fingerprint(encode(f.state())),state_hash(f.state()))
if __name__=='__main__':unittest.main()
