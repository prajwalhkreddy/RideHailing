import copy,json,tempfile,unittest
from pathlib import Path
import numpy as np
import pandas as pd
from src.routing_study.core import *
from src.routing_study.checkpoint import save,load,Ownership,encode
from src.routing_study.runner import preflight,evaluate

class CoreTests(unittest.TestCase):
 def setUp(self):
  self.edges=pd.DataFrame([(0,1,3),(1,0,7),(1,2,3),(2,1,7),(2,3,3),(3,2,7)],columns=['GridID','NeighbourGridID','ActionIndex'])
  self.top=Topology(self.edges,range(4));self.norm=Normalizer([100,30],'2026-02-01T05:00Z','fixture');self.stats=np.array([[10,1],[20,1],[30,1],[40,1.]])
 def test_action_order_and_dimensions(self):
  self.assertEqual(self.top.schema(1)['input_dimension'],18)
  for h in (1,2,3):
   d=decision(self.top,0,h,self.stats,25,self.norm)
   self.assertEqual(len(d['state']),self.top.schema(h)['input_dimension']);self.assertEqual(d['label'],3);self.assertEqual(d['best_destination'],min(h,3))
   self.assertEqual(d['action_mask'].tolist(),[True,False,False,True,False,False,False,False,False])
 def test_shortest_path_ties_stay(self):
  a=np.ones((4,2))*10;d=decision(self.top,1,3,a,10,self.norm);self.assertEqual(d['label'],0)
  self.assertEqual(self.top.paths(0,3)[3],(3,3,3))
 def test_missing_not_zero(self):
  a=self.stats.copy();a[1]=np.nan;d=decision(self.top,0,2,a,25,self.norm);self.assertEqual(d['best_destination'],2);self.assertFalse(d['candidate_observation_mask'][3])
  with self.assertRaises(ValueError):decision(self.top,0,3,np.full((4,2),np.nan),25,self.norm)
 def test_no_absolute_grid_action(self):
  d=decision(self.top,0,3,self.stats,35,self.norm);self.assertEqual(d['label'],3);self.assertEqual(d['next_grid'],1)
 def test_normalization_training_only(self):
  n=Normalizer.fit([self.stats],['2026-01-02T05:00Z'],'x');np.testing.assert_array_equal(n.bounds,[40,1]);self.assertLessEqual(n.apply(self.stats).max(),1)
  with self.assertRaises(ValueError):Normalizer.fit([self.stats],['2026-02-16T05:00Z'],'x')
  with self.assertRaises(ValueError):n.apply([[41,1]])
 def test_zero_sd_scale(self):
  n=Normalizer.fit([np.zeros((4,2))],['2026-01-02T05:00Z'],'x');np.testing.assert_array_equal(n.bounds,[1,1]);self.assertTrue(np.isfinite(n.apply([[0,0]])).all())
 def frame(self):
  return pd.DataFrame(dict(pickup_utc=['2026-01-02T04:00Z']*4,dropoff_utc=['2026-01-02T04:30Z']*3+['2026-01-02T06:00Z'],origin=[0]*4,fare=[1.,3.,5.,100.],source_id=['a','b','c','d']))
 def test_population_sd_not_mad(self):
  a,n,m=price_statistics(self.frame(),'2026-01-02T05:00Z',grid_ids=range(4));self.assertEqual(a[0,0],3);self.assertAlmostEqual(a[0,1],np.sqrt(8/3));self.assertEqual(n[0],3);self.assertEqual(m['eligible'],3)
 def test_future_completion_excluded(self):
  a,n,m=price_statistics(self.frame(),'2026-01-02T05:00Z',grid_ids=range(4));self.assertEqual(m['excluded'],1);self.assertTrue(np.isnan(a[1]).all())
 def test_protected_and_naive_rejected(self):
  for t in ['2026-03-17T05:00Z','2026-03-01T05:00Z','2026-01-02']:
   with self.assertRaises(ValueError):price_statistics(self.frame(),t)
 def test_price_population_identity(self):
  f=self.frame();f.loc[3,'source_id']='a'
  with self.assertRaises(ValueError):price_statistics(f,'2026-01-02T05:00Z')
 def test_exact_u1_and_zero_sd(self):
  self.assertEqual(u1(20,20,0,sigma_floor=1e-6),.5)
  self.assertAlmostEqual(u1(21,20,1,sigma_floor=1e-6),.15865525393145707)
 def test_frozen_utility_first_hop_not_destination(self):
  m=utility_metrics(self.top,0,3,self.stats,25,3,self.norm)
  self.assertLess(m['achieved_first_hop_u1'],m['maximum_reachable_u1']);self.assertTrue(m['action_agreement'])
 def test_preference_nonidentifiability_exposed(self):
  a=np.array([[20,1],[10,10],[10,10],[10,10.]])
  low=decision(self.top,0,1,a,5,self.norm);high=decision(self.top,0,1,a,25,self.norm)
  np.testing.assert_array_equal(low['state'],high['state']);self.assertNotEqual(low['label'],high['label'])
 def test_checkpoint_pointer_and_identity(self):
  with tempfile.TemporaryDirectory() as tmp:
   s={'learner':{'slot_rounds':1},'x':np.array([.1,.2]),'rng':np.random.default_rng(42).bit_generator.state}
   save(tmp,'a',s,{'recorded':True});v=load(tmp,'a');np.testing.assert_array_equal(s['x'],v['state']['x'])
   Path(tmp,'orphan.tmp').write_text('interrupted');self.assertEqual(load(tmp,'a')['state']['learner']['slot_rounds'],1)
   with self.assertRaises(ValueError):load(tmp,'b')
   Path(tmp,'round_0001.json.gz').write_bytes(b'broken')
   with self.assertRaises(ValueError):load(tmp,'a')
 def test_exclusive_ownership(self):
  with tempfile.TemporaryDirectory() as d:
   with Ownership(Path(d)/'lock'):
    with self.assertRaises(RuntimeError):
     with Ownership(Path(d)/'lock'):pass
 def test_nonprivate_dp_fail_closed(self):
  c=dict(version=VERSION,mode='DP',ev_share=0,utilities=['U1'])
  with self.assertRaises(ValueError):preflight(c)
  c['mode']='NONPRIVATE'
  with self.assertRaises(ValueError):preflight(c)
 def test_accountant_closed_form(self):
  from src.routing.privacy import account,clip_updates
  q=account(2,3,delta=1e-5,orders=[2]);self.assertAlmostEqual(q['epsilon'],3*2/8+np.log(1e5))
  z,_=clip_updates([[3,4],[-3,-4]],bound=1);self.assertAlmostEqual(np.linalg.norm(z[0]-z[1]),2)

class LearningTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  from src.routing_study.learning import Learner
  cls.Learner=Learner
 def observations(self):
  return [dict(vehicle_id=i,state=np.full(18,.2+i*.05,np.float32),label=i+1,action_mask=np.ones(9,bool)) for i in range(2)]
 def warm(self,l):
  b=self.observations()
  for r in b:l.memories[r['vehicle_id']]=[(r['state'].copy(),r['label'],r['action_mask'].copy()) for _ in range(63)]
 def test_local_warmup_and_real_gradient(self):
  l=self.Learner(18);before=copy.deepcopy(l.global_weights);r=l.round(self.observations());self.assertEqual(r['local_optimizer_updates'],0)
  self.warm(l);r=l.round(self.observations());self.assertEqual(r['participants'],[0,1]);self.assertEqual(r['available_from_slot'],3);self.assertTrue(any(np.any(a!=b) for a,b in zip(before,l.global_weights)))
 def test_equal_client_fedavg(self):
  l=self.Learner(18);self.warm(l);l.round(self.observations());ind=[]
  for row in self.observations():
   a=self.Learner(18);self.warm(a);a.round([row]);ind.append(a.global_weights)
  for q,x,y in zip(l.global_weights,*ind):np.testing.assert_allclose(q,(x.astype(float)+y)/2,rtol=1e-7,atol=1e-8)
 def test_exact_resume(self):
  l=self.Learner(18);self.warm(l);l.round(self.observations())
  with tempfile.TemporaryDirectory() as d:
   save(d,'v',{'learner':l.state()},{});b=self.Learner(18);b.restore(load(d,'v')['state']['learner']);a=l.round(self.observations());z=b.round(self.observations());self.assertEqual(a,z)
   for x,y in zip(l.global_weights,b.global_weights):np.testing.assert_array_equal(x,y)
 def test_frozen_evaluation_no_mutations(self):
  from src.routing_study.core import Topology,Normalizer
  l=self.Learner(18);before=fingerprint(encode(l.state()))
  edges=pd.DataFrame([(0,1,3),(1,0,7)],columns=['GridID','NeighbourGridID','ActionIndex']);t=Topology(edges,range(2));n=Normalizer([50,10],'2026-01-02T05:00Z','x')
  rows=evaluate(l,t,[np.array([[10.,1],[20,1]])],[instant('2026-02-16T05:00Z')],n,np.array([0,1]),np.array([20,20]),1)
  self.assertEqual(len(rows),2);self.assertEqual(before,fingerprint(encode(l.state())))
  with self.assertRaises(ValueError):l.round(self.observations(),evaluation=True)
 def test_masked_probabilities(self):
  l=self.Learner(18);m=np.zeros((1,9),bool);m[0,[0,3]]=True;p=l.predict(np.zeros((1,18)),m);self.assertAlmostEqual(float(p.sum()),1);self.assertTrue((p[~m]==0).all())



class WorkerTests(unittest.TestCase):
 def test_worker_failure_resume_and_terminal_recovery(self):
  from unittest.mock import patch
  from src.routing_study import runner
  from src.routing_study.learning import Learner
  with tempfile.TemporaryDirectory() as tmp:
   d=Path(tmp);c=dict(hop=1,seed=42,fleet_count=2,Pbase=20,round_limit=2,minimum_free_bytes=0,maximum_run_bytes=10**8,topology='fixture',training_times=['2026-01-02T05:00Z','2026-01-02T05:30Z'])
   cp=d/'config.json';cp.write_text(json.dumps(c));out=d/'run'
   l=Learner(18);state=dict(learner=l.state(),positions=np.array([0,1]),rng=np.random.default_rng(42).bit_generator.state);save(out/'checkpoints','fixture',state,{})
   edges=pd.DataFrame([(0,1,3),(1,0,7)],columns=['GridID','NeighbourGridID','ActionIndex']);top=Topology(edges,range(2));stats=np.array([[[10.,1],[20,1]]]*2);times=list(map(instant,c['training_times']));norm=Normalizer([30,2],times[0],'fixture')
   with patch.object(runner,'preflight',return_value='fixture'),patch.object(runner,'read_bundle',return_value=(stats,times,norm)),patch.object(runner.pd,'read_parquet',return_value=edges),patch.object(runner,'Topology',return_value=top):
    with patch.object(runner,'save',side_effect=RuntimeError('injected after evidence before commit')):
     with self.assertRaises(RuntimeError):runner.run(cp,out,True)
    self.assertEqual(json.loads((out/'status.json').read_text())['state'],'FAILED');self.assertEqual(load(out/'checkpoints','fixture')['state']['learner']['slot_rounds'],0)
    runner.run(cp,out,True)
    self.assertEqual(len(list((out/'partitions').glob('round_*.json.gz'))),2);self.assertTrue(list((out/'interrupted').iterdir()))
    self.assertEqual(json.loads((out/'complete.json').read_text())['experiences'],4)
    # Crash after final checkpoint but before completion marker: rerun finalization only.
    (out/'complete.json').unlink();runner.run(cp,out,True)
    self.assertEqual(json.loads((out/'complete.json').read_text())['experiences'],4)
    with self.assertRaises(ValueError):runner.run(cp,out,True)

if __name__ == "__main__": unittest.main()
