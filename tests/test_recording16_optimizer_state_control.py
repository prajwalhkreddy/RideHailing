import copy, tempfile, unittest, pickle
from pathlib import Path
import numpy as np
from src.routing_study.learning import Learner
from src.routing_study.optimizer_state_control import ResetAdamLearner,logit_metrics,CONTRACT
from src.routing_study.checkpoint import save,load,encode
from src.routing_study.core import fingerprint

class MetricTests(unittest.TestCase):
    def test_actual_underflow_reproduced_and_corrected(self):
        p=np.array([0.],np.float32)
        self.assertEqual(np.maximum(p,np.finfo(float).tiny)[0],0)
        z=np.zeros((1,9),np.float32);z[0,1]=-10000
        m=np.zeros((1,9),bool);m[0,:2]=True
        r,cm,_,_,p,loss=logit_metrics(z,np.array([1]),m)
        self.assertEqual(loss[0],10000);self.assertEqual(p[0,1],0)
        self.assertEqual(r['masked_ce'],10000);self.assertTrue(np.isfinite(loss).all())
    def test_masked_probabilities(self):
        z=np.array([[1.,2.,100.,0,0,0,0,0,0]])
        m=np.zeros((1,9),bool);m[0,:2]=True
        r,_,_,_,p,l=logit_metrics(z,np.array([1]),m)
        self.assertAlmostEqual(l[0],np.log1p(np.exp(-1)))
        self.assertTrue((p[~m]==0).all());self.assertAlmostEqual(p.sum(),1)
    def test_invalid_teacher_and_population(self):
        z=np.zeros((1,9));m=np.zeros((1,9),bool);m[0,0]=True
        for y in [np.array([1]),np.array([-1]),np.array([9]),np.array([0.])]:
            with self.assertRaises(ValueError):logit_metrics(z,y,m)
        with self.assertRaises(ValueError):logit_metrics(z,np.array([0]),m,[0])
        with self.assertRaises(ValueError):logit_metrics(z,np.array([0]),m,[-1])
        with self.assertRaises(ValueError):logit_metrics(z,np.array([0]),np.zeros_like(m))
    def test_nonfinite_rejection(self):
        for value in [np.nan,np.inf,-np.inf]:
            z=np.zeros((1,9));z[0,1]=value
            with self.assertRaises(ValueError):logit_metrics(z,np.array([0]),np.ones((1,9),bool))
    def test_weights_and_confusion(self):
        z=np.zeros((2,9));z[:,0]=1;m=np.ones((2,9),bool)
        r,c,*_=logit_metrics(z,np.array([0,1]),m,[.25,.75])
        self.assertEqual(r['accuracy'],.25);self.assertEqual(c.sum(),1)

class OptimizerTests(unittest.TestCase):
    def rows(self):
        return [dict(vehicle_id=i,state=np.full(18,.2+i*.05,np.float32),label=i+1,action_mask=np.ones(9,bool)) for i in range(2)]
    def warm(self,l):
        for r in self.rows():l.memories[r['vehicle_id']]=[(r['state'].copy(),r['label'],r['action_mask'].copy()) for _ in range(63)]
    def test_broadcast_boundary_persistence_and_reset(self):
        for cls,expected in [(Learner,[0,0,1,1]),(ResetAdamLearner,[0,0,0,0])]:
            l=cls(18);self.warm(l);seen=[];original=l.optimizer.apply_gradients
            def traced(pairs,*a,**kw):
                seen.append(int(l.optimizer.iterations.numpy()))
                for x,y in zip(l.model.get_weights(),l.global_weights):np.testing.assert_array_equal(x,y)
                return original(pairs,*a,**kw)
            l.optimizer.apply_gradients=traced
            initial=copy.deepcopy(l.global_weights)
            for _ in range(2):
                r=l.round(self.rows());self.assertEqual(r['participants'],[0,1])
            self.assertEqual(seen,expected);self.assertEqual(len(l.memories[0]),65)
            self.assertTrue(any(np.any(x!=y) for x,y in zip(initial,l.global_weights)))
    def test_equal_client_aggregation(self):
        l=ResetAdamLearner();self.warm(l);l.round(self.rows());start=l.state()
        independent=[]
        for row in self.rows():
            a=ResetAdamLearner();a.restore(start);a.round([row]);independent.append(a.global_weights)
        l.round(self.rows())
        for actual,a,b in zip(l.global_weights,*independent):
            np.testing.assert_array_equal(actual,((a.astype(np.float64)+b)/2).astype(np.float32))
    def test_checkpoint_resume_and_rejection(self):
        l=ResetAdamLearner();self.warm(l);l.round(self.rows())
        with tempfile.TemporaryDirectory() as d:
            save(d,CONTRACT,{'learner':l.state()},{});b=ResetAdamLearner();b.restore(load(d,CONTRACT)['state']['learner'])
            x=l.round(self.rows());y=b.round(self.rows());self.assertEqual(x,y)
            # Existing JSON checkpoint encoding normalizes tuple/list containers.
            self.assertEqual(fingerprint(encode(l.state())),fingerprint(encode(b.state())))
            with self.assertRaises(ValueError):load(d,'legacy')
            with self.assertRaises(ValueError):b.restore(Learner(18).state())
            invalid=copy.deepcopy(l.state());invalid['optimizer_state_contract']='wrong'
            with self.assertRaises(ValueError):b.restore(invalid)
    def test_same_initialization_and_no_eval_mutation(self):
        a=Learner(18);b=ResetAdamLearner()
        for x,y in zip(a.global_weights,b.global_weights):np.testing.assert_array_equal(x,y)
        before=pickle.dumps(b.state(),protocol=5)
        with self.assertRaises(ValueError):b.round(self.rows(),evaluation=True)
        self.assertEqual(before,pickle.dumps(b.state(),protocol=5))
    def test_exact_chronological_batches(self):
        for cls in [Learner,ResetAdamLearner]:
            l=cls(18);seen=[];orig=l.model.call
            def call(x,*a,**kw):
                if kw.get('training'):seen.append(np.asarray(x).copy())
                return orig(x,*a,**kw)
            l.model.call=call
            for t in range(65):
                rows=self.rows()
                for r in rows:r['state']=np.full(18,t/100,np.float32)
                l.round(rows[::-1])
            self.assertEqual(l.optimizer_updates,4)
            for batch,start in zip(seen,[0,0,1,1]):np.testing.assert_array_equal(batch[:,0],np.arange(start,start+64,dtype=np.float32)/100)

class WorkerTests(unittest.TestCase):
    def test_reconstruct_metrics_from_committed_records(self):
        from scripts import recording16_optimizer_state_isolation as runner
        from unittest.mock import patch
        from types import SimpleNamespace
        import pandas as pd
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);(p/'slot_metrics.csv').write_text('interrupted')
            e=SimpleNamespace(step=1,records=[dict(slot=1,optimizer_updates=0)])
            with patch.object(runner,'OUT',p):runner.write_slot_metrics(e)
            self.assertEqual(pd.read_csv(p/'slot_metrics.csv').slot.tolist(),[1])
            e.step=2
            with patch.object(runner,'OUT',p):
                with self.assertRaises(ValueError):runner.write_slot_metrics(e)
    def test_actual_atomic_worker_recovery_and_rng(self):
        from scripts import recording16_optimizer_state_isolation as runner
        import random
        a=runner.Engine();x=np.zeros((1,1000,18),np.float32);y=np.ones((1,1000),int);m=np.ones((1,1000,9),bool)
        a.records.append(a.one(x,y,m,0))
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'checkpoints';runner.old.checkpoint(path,'test-reset-identity',a)
            expected=(random.random(),np.random.random(),a.l.tf.random.get_global_generator().uniform((2,)).numpy())
            b=runner.Engine();runner.old.restore(path,'test-reset-identity',b)
            actual=(random.random(),np.random.random(),b.l.tf.random.get_global_generator().uniform((2,)).numpy())
            self.assertEqual(expected[:2],actual[:2]);np.testing.assert_array_equal(expected[2],actual[2])
            self.assertEqual(fingerprint(encode(a.l.state())),fingerprint(encode(b.l.state())))
            with self.assertRaises(AssertionError):runner.old.restore(path,'historical-identity',b)
            pointer=path/'current.json';import json
            rec=json.loads(pointer.read_text());(path/rec['file']).write_bytes(b'corrupt')
            with self.assertRaises(AssertionError):runner.old.restore(path,'test-reset-identity',b)
    def test_finite_completeness_gate(self):
        from scripts.recording16_optimizer_state_isolation import finite_table
        with self.assertRaises(ValueError):finite_table([{'N':1,'masked_ce':float('inf')}])
        with self.assertRaises(ValueError):finite_table([])

if __name__=='__main__':unittest.main()
