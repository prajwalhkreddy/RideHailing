import unittest,tempfile,json
from pathlib import Path
import numpy as np,pandas as pd
from src.routing_study.core import Topology,Normalizer
from src.routing_study.action_support import CONTRACT as SUPPORT,FINGERPRINT
from src.routing_study.frozen_protocol import fixed_normalizer,frozen_rows,finalize,CONTRACT,BOUNDS
class Fake:
 def state(self):return {'unchanged':np.array([1])}
 def predict(self,x,m):
  p=np.zeros((len(x),9));p[:,0]=1;return p
class FrozenTests(unittest.TestCase):
 def setUp(self):
  self.top=Topology(pd.DataFrame([(0,1,3),(1,0,7)],columns=['GridID','NeighbourGridID','ActionIndex']),range(2));self.norm=Normalizer(BOUNDS,'2026-02-15T23:30Z','x');self.a=np.array([[10.,2],[20.,4]])
 def test_exact_bound_and_rounded_exceedance(self):
  c=dict(input_policy=CONTRACT,normalization_bounds=BOUNDS,normalization_fit_end='2026-02-15T23:30Z',bundle_sha256='x')
  n=fixed_normalizer(c,[self.a],[]);np.testing.assert_array_equal(n.bounds,BOUNDS)
  with self.assertRaises(ValueError):fixed_normalizer(c,[np.array([[10.,362.94515722841044]])],[])
 def test_frozen_metrics_no_state_mutation(self):
  l=Fake();rows,pos=frozen_rows(l,self.top,self.a,'2026-02-16T05:00Z',self.norm,np.array([0,1]),np.array([10.,20.]),1)
  self.assertEqual(len(rows),2);np.testing.assert_array_equal(pos,[0,1]);self.assertTrue(all(r['one_hop_regret']>=0 for r in rows));self.assertEqual(l.state()['unchanged'][0],1)
 def test_unsupported_stay_fails_no_fake_utility(self):
  a=self.a.copy();a[0]=np.nan
  with self.assertRaisesRegex(ValueError,'unsupported first hop'):frozen_rows(Fake(),self.top,a,'2026-02-16T05:00Z',self.norm,np.array([0]),np.array([10.]),1)
 def test_terminal_outputs_without_training(self):
  with tempfile.TemporaryDirectory() as d:
   out=Path(d)/'hop1';out.mkdir();t=pd.Timestamp('2026-02-16T05:00Z');c=dict(action_support_contract=SUPPORT,action_support_fingerprint=FINGERPRINT,seed=42,fleet_count=4,Pbase=20,hop=1,evaluation_times=[str(t)],maximum_rss_bytes=100*1024**3,maximum_run_bytes=1024**3,comparison_identity='fixture')
   finalize(c,out,Fake(),self.top,[self.a],[t],self.norm)
   self.assertTrue((out/'evaluation_summary.csv').exists());self.assertEqual(json.loads((out/'evaluation_complete.json').read_text())['optimizer_updates'],0)
 def test_three_curve_comparison_and_peer_identity(self):
  with tempfile.TemporaryDirectory() as d:
   t=pd.Timestamp('2026-02-16T05:00Z')
   for hop in (1,2,3):
    out=Path(d)/f'hop{hop}';out.mkdir();(out/'training_metrics.csv').write_text('slot_round,mean_local_ce\n64,1.0\n')
    c=dict(action_support_contract=SUPPORT,action_support_fingerprint=FINGERPRINT,seed=42,fleet_count=4,Pbase=20,hop=hop,evaluation_times=[str(t)],maximum_rss_bytes=100*1024**3,maximum_run_bytes=1024**3,comparison_identity='fixture')
    finalize(c,out,Fake(),self.top,[self.a],[t],self.norm)
   self.assertTrue((Path(d)/'three_hop_local_ce.png').exists())
   c['comparison_identity']='wrong'
   with self.assertRaisesRegex(ValueError,'Incompatible comparison peer'):finalize(c,out,Fake(),self.top,[self.a],[t],self.norm)
if __name__=='__main__':unittest.main()
