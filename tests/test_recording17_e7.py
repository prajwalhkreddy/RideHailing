import copy,gzip,hashlib,json,pickle,tempfile,unittest
from pathlib import Path
import numpy as np
from src.routing_study.recording17 import FixedMemoryLearner,masked_loss,teacher,response_distribution,preference_population
from src.routing_study.optimizer_state_control import logit_metrics
from src.routing_study.checkpoint import encode
from scripts import recording17_e7 as e

class CapacityTests(unittest.TestCase):
    def learner(self,identity='e7-test'):
        return FixedMemoryLearner(identity,hidden=(128,64))

    def memory(self):
        rng=np.random.default_rng(9)
        return rng.random((192,3,18)).astype(np.float32),rng.integers(0,9,(192,3)),np.ones((192,3,9),bool)

    def test_architecture_initialization_and_logits(self):
        a=self.learner();b=self.learner()
        self.assertEqual(a.model.count_params(),11273)
        self.assertEqual([v.shape for v in a.global_weights],[(18,128),(128,),(128,64),(64,),(64,9),(9,)])
        self.assertEqual([v.activation.__name__ for v in a.model.layers],['relu','relu','linear'])
        for v,w in zip(a.global_weights,b.global_weights):np.testing.assert_array_equal(v,w)
        with self.assertRaises(ValueError):a.logits(np.zeros((1,19)))

    def test_eq19_probabilities_gradients_and_frozen_outputs(self):
        a=self.learner();x,y,m=self.memory();tf=a.tf
        masks=m[:64,0].copy();masks[:,8]=False;labels=y[:64,0]%8
        with tf.GradientTape() as tape:
            z=a.model(x[:64,0],training=True);loss,_=masked_loss(tf,z,labels.astype(np.int32),masks)
        gradients=tape.gradient(loss,a.model.trainable_variables)
        self.assertTrue(all(g is not None and np.isfinite(g.numpy()).all() for g in gradients))
        self.assertTrue(any(np.any(g.numpy()!=0) for g in gradients))
        metrics,_,_,_,p,_=logit_metrics(z.numpy(),labels,masks)
        self.assertAlmostEqual(float(loss),metrics['masked_ce'],places=6)
        self.assertTrue((p[:,8]==0).all());np.testing.assert_allclose(p.sum(1),1)
        before=pickle.dumps(a.state(),5);a.logits(x[0]);self.assertEqual(before,pickle.dumps(a.state(),5))

    def test_exact_equal_client_averaging_and_counts(self):
        a=self.learner();b=self.learner();x,y,m=self.memory();indices=b.batches(3,192);local=[]
        for i,idx in enumerate(indices):
            b.model.set_weights(b.global_weights)
            for v,w in zip(b.optimizer.variables,b.zero_optimizer):v.assign(w)
            b.step(x[idx,i],y[idx,i].astype(np.int32),m[idx,i]);local.append(b.model.get_weights())
        r,clients,actual=a.train_round(x,y,m);np.testing.assert_array_equal(indices,actual)
        for j,w in enumerate(a.global_weights):np.testing.assert_array_equal(w,(sum(v[j].astype(float) for v in local)/3).astype(np.float32))
        self.assertEqual((r['round'],r['optimizer_updates'],r['presentations']),(1,3,192))
        self.assertEqual([c['client_id'] for c in clients],[0,1,2])
        self.assertTrue(all(c['gradient_l2']>0 for c in clients))

    def test_checkpoint_repair_resume_and_rejection(self):
        a=self.learner();x,y,m=self.memory();r,clients,idx=a.train_round(x,y,m)
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);(p/'rounds').mkdir();e.runner.commit(p/'checkpoints','e7-test',a,r,clients,idx,[r])
            b=self.learner();payload=e.runner.restore(p/'checkpoints','e7-test',b)
            with e.destination(p):e.runner.write_round(payload);e.runner.write_round(payload)
            self.assertEqual(len(list((p/'rounds').glob('*.gz'))),1)
            ra,ca,ia=a.train_round(x,y,m);rb,cb,ib=b.train_round(x,y,m)
            self.assertEqual(ra,rb);self.assertEqual(ca,cb);np.testing.assert_array_equal(ia,ib)
            # Pickle memoization reflects object aliases, not numerical state identity.
            # The existing typed encoder compares every value, dtype and RNG field.
            self.assertEqual(encode(a.state()),encode(b.state()))
            self.assertTrue(all(int(v[0])==2 for v in a.optimizers.values()))
            with self.assertRaises(ValueError):e.runner.restore(p/'checkpoints','wrong',b)
            with self.assertRaises(ValueError):e.runner.restore(p/'checkpoints','e7-test',FixedMemoryLearner('e7-test'))

    def test_schedule_all_500_rounds_matches_baseline(self):
        a=self.learner()
        for n in range(1,501):
            saved=json.loads(gzip.decompress((e.B/'rounds'/f'round_{n:04d}.json.gz').read_bytes()))
            np.testing.assert_array_equal(a.batches(1000,192),saved['batch_indices'])

class EvidenceTests(unittest.TestCase):
    def test_contract_and_source_preservation(self):
        c,identity=e.verify();base=json.loads((e.B/'scientific_contract.json').read_text())
        for k,v in base.items():
            if k not in ['version','hidden','source_identity_sha256']:self.assertEqual(c[k],v)
        self.assertNotEqual(identity,c['baseline_identity']);self.assertEqual(c['hidden'],[128,64])
        self.assertEqual(c['input'],'NORMALIZED_ONLY');self.assertEqual(c['round_limit'],500)
        self.assertEqual(json.loads((e.OUT/'control_validation.json').read_text())['status'],'PASS')

    def test_exact_layout_private_fields_masks_teachers_and_units(self):
        x,y,m,dev=e.inputs();bound=json.loads((e.B/'normalization_bounds.json').read_text())
        references=json.loads((e.OUT/'source_identity.json').read_text())['scientific_array_hashes']
        with np.load(e.B/'inputs/training_memory.npz',allow_pickle=False) as f:
            for k,h in references.items():self.assertEqual(hashlib.sha256(f[k].tobytes()).hexdigest(),h)
            np.testing.assert_array_equal(x,f['x']);np.testing.assert_array_equal(y,f['y']);np.testing.assert_array_equal(m,f['masks'])
            np.testing.assert_array_equal(f['preference_multipliers'],preference_population(42))
            expected=np.nan_to_num((f['raw']/bound['bounds']).reshape(192,1000,18),nan=0).astype(np.float32)
            np.testing.assert_array_equal(x,expected)
            self.assertEqual(np.unique(f['preference_multipliers'],return_counts=True)[1].tolist(),[500,250,250])
            np.testing.assert_array_equal(f['pmin'],f['preference_multipliers']*22.354198442390455)
            for slot,client in [(0,0),(0,499),(95,750),(191,999)]:
                u,label,*_=teacher(f['raw'][slot,client],m[slot,client],f['pmin'][client])
                self.assertEqual(label,y[slot,client]);np.testing.assert_array_equal(u,f['utilities'][slot,client])
        self.assertTrue(np.take_along_axis(m,y[...,None],axis=2).all())
        self.assertEqual(dev['x'].shape,(7384,18));self.assertEqual(dev['times'].dtype.kind,'U')
        self.assertTrue((np.diff(dev['times_utc_ns'])>=0).all())
        self.assertTrue(all(t.startswith('2026-02-') for t in dev['times']))

    def test_utility_response_independence_from_network(self):
        _,_,_,d=e.inputs();a=FixedMemoryLearner('response',hidden=(128,64));before=[]
        for j in [0,3692,7383]:before.append(response_distribution(d['raw'][j],d['masks'][j],preference_population(42)*22.354198442390455))
        a.logits(d['x'][[0,3692,7383]])
        for j,old in zip([0,3692,7383],before):
            new=response_distribution(d['raw'][j],d['masks'][j],preference_population(42)*22.354198442390455)
            for aa,bb in zip(old,new):np.testing.assert_array_equal(aa,bb)
            self.assertEqual(int(new[0].sum()),1000)

    def test_actual_export_serialization_and_fail_closed(self):
        _,_,_,dev=e.inputs()
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);e.runner.csv(p/'timestamps.csv',[dict(timestamp=str(dev['times'][0]),count=1000)])
            import pandas as pd
            self.assertEqual(pd.read_csv(p/'timestamps.csv').timestamp.iloc[0],str(dev['times'][0]))
            e.runner.js(p/'status.json',dict(state='RUNNING',round=0));e.runner.js(p/'failure.json',dict(state='FAILED',message='fixture'))
            with self.assertRaises(ValueError):e.runner.js(p/'invalid.json',dict(loss=float('nan')))
            with self.assertRaises(FileNotFoundError):e.recovery.validate_outputs(p,{})

if __name__=='__main__':unittest.main()
