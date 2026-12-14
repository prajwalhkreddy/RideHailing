import json
import pickle
import hashlib
import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from src.routing_study.recording17_quantization import NormalizedMidpoints
from src.routing_study.recording17 import FixedMemoryLearner,masked_loss,teacher
from src.routing_study.optimizer_state_control import logit_metrics


class QuantizerTests(unittest.TestCase):
    def test_midpoints_edges_max_and_saturation(self):
        q=NormalizedMidpoints(np.zeros(18),np.ones(18))
        x=np.tile(np.array([-.01,0,.1,.5,1,1.1])[:,None],(1,18));m=np.ones_like(x,bool)
        out,bins,rows=q.apply(x,m)
        np.testing.assert_array_equal(bins[:,0],[0,0,1,5,9,9])
        np.testing.assert_allclose(out[:,0],[.05,.05,.15,.55,.95,.95],rtol=0,atol=3e-8)
        self.assertEqual(rows[0]['saturation_count'],2);self.assertEqual(rows[0]['normalization_above_one'],1)
        edge=q.edges[0,3];x[:3]=np.array([np.nextafter(edge,-np.inf),edge,np.nextafter(edge,np.inf)])[:,None]
        np.testing.assert_array_equal(q.apply(x,m)[1][:3,0],[2,3,3])

    def test_constants_missing_training_only_and_determinism(self):
        x=np.ones((4,18),np.float32);m=np.ones_like(x,bool);m[0,0]=False;x[0,0]=0
        q=NormalizedMidpoints.fit(x,m);np.testing.assert_array_equal(q.low,np.ones(18))
        out,bins,rows=q.apply(x,m);self.assertEqual(out[0,0],0);self.assertEqual(bins[0,0],-1)
        np.testing.assert_array_equal(out[m],x[m]);before=q.state()
        y=x*3;q.apply(y,m);self.assertEqual(before,q.state())
        np.testing.assert_array_equal(q.apply(y,m)[0],q.apply(y,m)[0])
        self.assertTrue(rows[1]['zero_range'])
        with self.assertRaises(ValueError):NormalizedMidpoints.fit(x,np.zeros_like(m))

    def test_raw_teachers_unchanged(self):
        raw=np.tile([10.,2.],(9,1));mask=np.ones(9,bool)
        before=teacher(raw,mask,12);x=(raw/20).reshape(1,18).astype(np.float32)
        q=NormalizedMidpoints.fit(np.concatenate([x,x*2]),np.ones((2,18),bool));q.apply(x,np.ones_like(x,bool))
        after=teacher(raw,mask,12);np.testing.assert_array_equal(before[0],after[0]);self.assertEqual(before[1:],after[1:])


class MatchedEvidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from scripts import recording17_e4 as e
        cls.e=e

    def test_baseline_source_identity_and_matched_contract(self):
        e=self.e;c,identity=e.verify();base=json.loads((e.B/'scientific_contract.json').read_text())
        for k in base:
            if k not in ['input','version','source_identity_sha256']:self.assertEqual(base[k],c[k])
        self.assertNotEqual(identity,c['baseline_identity'])
        self.assertEqual(json.loads((e.B/'final_validation.json').read_text())['status'],'COMPLETE')

    def test_actual_model_inputs_masks_and_all_private_arrays(self):
        e=self.e;x,y,m,dev=e.inputs();bounds=json.loads((e.OUT/'quantization_bounds.json').read_text());q=NormalizedMidpoints(bounds['low'],bounds['high'])
        sources=json.loads((e.OUT/'source_identity.json').read_text())['scientific_array_hashes']
        with np.load(e.B/'inputs/training_memory.npz',allow_pickle=False) as f:
            present=np.isfinite(f['raw']).reshape(f['x'].shape)
            np.testing.assert_array_equal(q.apply(f['x'],present)[0],x)
            np.testing.assert_array_equal(y,f['y']);np.testing.assert_array_equal(m,f['masks'])
            ref=NormalizedMidpoints.fit(f['x'],present)
            np.testing.assert_array_equal(ref.low,q.low);np.testing.assert_array_equal(ref.high,q.high)
            for k,h in sources.items():self.assertEqual(hashlib.sha256(f[k].tobytes()).hexdigest(),h)
            self.assertEqual(np.unique(f['preference_multipliers'],return_counts=True)[1].tolist(),[500,250,250])
        original=e.load_safe_archive(e.DEV)
        np.testing.assert_array_equal(q.apply(original['x'],np.isfinite(original['raw']).reshape(original['x'].shape))[0],dev['x'])
        for k in original:
            if k!='x':np.testing.assert_array_equal(original[k],dev[k])
        self.assertEqual(dev['times'].dtype.kind,'U')

    def test_fresh_weights_and_minibatch_sequence(self):
        e=self.e;_,identity=e.verify();a=FixedMemoryLearner(identity)
        h=hashlib.sha256(pickle.dumps(a.global_weights,5)).hexdigest()
        self.assertEqual(h,json.loads((e.B/'initialization.json').read_text())['weights_sha256'])
        import gzip
        for n in range(1,4):
            recorded=json.loads(gzip.decompress((e.B/'rounds'/f'round_{n:04d}.json.gz').read_bytes()))
            np.testing.assert_array_equal(a.batches(1000,192),recorded['batch_indices'])

    def test_one_softmax_stable_loss_and_finite_gradients(self):
        a=FixedMemoryLearner('e4-test');tf=a.tf
        x=np.ones((64,18),np.float32);y=np.arange(64,dtype=np.int32)%8;m=np.ones((64,9),bool);m[:,8]=False
        with tf.GradientTape() as tape:
            z=a.model(x,training=True);loss,_=masked_loss(tf,z,y,m)
        grads=tape.gradient(loss,a.model.trainable_variables)
        self.assertTrue(all(g is not None and np.isfinite(g.numpy()).all() for g in grads))
        self.assertTrue(any(np.any(g.numpy()!=0) for g in grads))
        ref=logit_metrics(z.numpy(),y,m)[0]['masked_ce'];self.assertAlmostEqual(float(loss),ref,places=6)

    def test_completeness_rejects_missing_and_nonfinite_metrics(self):
        e=self.e
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)
            with self.assertRaises(FileNotFoundError):e.recovery.validate_outputs(p,{})
            pd.DataFrame([dict(population=v,masked_ce=np.nan) for v in ['TRAIN','H05','H10','H15','MIXED']]).to_csv(p/'evaluation_metrics.csv',index=False)
            with self.assertRaises(ValueError):e.recovery.validate_outputs(p,{})


if __name__=='__main__':unittest.main()
