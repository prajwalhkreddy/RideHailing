import copy
import importlib.util
import json
import math
import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import ndtr
from src.routing_study.recording17 import (Transform,teacher,raw_context,preference_population,
    response_distribution,FixedMemoryLearner,masked_loss,action_to_code,action_to_manuscript,
    CONTRACT,SUPPORT,FINGERPRINT)
from src.routing_study.core import Topology,Normalizer,fingerprint,ACTIONS,OFFSETS
from src.routing_study.action_support import supported_decision
from src.routing_study.optimizer_state_control import logit_metrics


class ScientificTests(unittest.TestCase):
    def raw(self):
        a=np.array([[10+i,2+i/2] for i in range(9)],float)
        return a,np.ones(9,bool)

    def test_label_conversion_and_geometry(self):
        for i in range(9):self.assertEqual(action_to_code(action_to_manuscript(i)),i)
        for i in [-1,9,1.5]:
            with self.assertRaises(ValueError):action_to_manuscript(i)
        for i in [0,10,1.5]:
            with self.assertRaises(ValueError):action_to_code(i)
        self.assertEqual(ACTIONS,('STAY','N','NE','E','SE','S','SW','W','NW'))
        self.assertEqual(OFFSETS[3],(0,1))

    def test_utility_independent_reference_and_sigma_floor(self):
        a,m=self.raw();a[0,1]=0
        for p in [0.,10.,12.,30.]:
            u,y,b,s=teacher(a,m,p)
            expected=ndtr((a[:,0]-p)/np.maximum(a[:,1],1e-6))
            np.testing.assert_allclose(u,expected,atol=2e-16,rtol=1e-14)
            self.assertEqual(y,int(u.argmax()));self.assertEqual(b,u.max())
            self.assertEqual(s,sorted(u)[-2])

    def test_ties_and_missing_support(self):
        a=np.tile([10.,1.],(9,1));m=np.ones(9,bool)
        self.assertEqual(teacher(a,m,10)[1],0)
        m[0]=False;a[0]=np.nan
        self.assertEqual(teacher(a,m,10)[1],1)
        self.assertTrue(np.isnan(teacher(a,m,10)[0][0]))
        with self.assertRaises(ValueError):teacher(a,np.zeros(9,bool),10)

    def test_approved_teacher_mask_identity(self):
        edges=pd.DataFrame([(0,1,3),(1,0,7)],columns=['GridID','NeighbourGridID','ActionIndex'])
        top=Topology(edges,grid_ids=[0,1]);stats=np.array([[10.,2.],[12.,3.]])
        for p in [5,10,15]:
            a,g,geo,m=raw_context(top,0,stats);u,y,*_=teacher(a,m,p)
            old=supported_decision(top,0,1,stats,p,Normalizer([100,100],'2026-01-17T12:30Z','test'))
            np.testing.assert_array_equal(m,old['action_mask']);self.assertEqual(y,old['label'])
            self.assertEqual(u[y],old['target_u1']);self.assertEqual(g[y],old['next_grid'])
        stats[1]=np.nan;a,g,geo,m=raw_context(top,0,stats)
        self.assertTrue(geo[3]);self.assertFalse(m[3])

    def test_normalization_raw_preservation_and_exceedances(self):
        a,m=self.raw();train=np.stack([a,a*2]);t=Transform.fit(train);before=a.copy()
        x,d=t.apply(a);np.testing.assert_array_equal(a,before)
        np.testing.assert_allclose(x.reshape(9,2),a/t.bounds,rtol=1e-7)
        x,d=t.apply(a*4);self.assertGreater(x.max(),1);self.assertGreater(d['normalized_above_one'],0)
        np.testing.assert_array_equal(t.bounds,[36,12])
        with self.assertRaises(ValueError):t.apply(np.full((9,2),np.inf))

    def test_midpoint_edges_constants_missing(self):
        t=Transform([10,10],np.zeros((9,2)),np.full((9,2),10))
        a=np.full((9,2),5.);a[0]=[0,10];a[1]=[11,np.nan]
        q,d=t.apply(a,True)
        np.testing.assert_allclose(q[:4],[.05,.95,.95,0],atol=1e-7)
        self.assertEqual(d['above_training_range'],1);self.assertEqual(d['bin_indices'][1,1],-1)
        t=Transform.fit(np.full((2,9,2),3.));q,_=t.apply(np.full((9,2),3.),True)
        np.testing.assert_array_equal(q,np.ones(18))

    def test_utility_is_independent_of_transform(self):
        a,m=self.raw();original=teacher(a,m,12)
        t=Transform.fit(np.stack([a,a*2]));t.apply(a,True)
        after=teacher(a,m,12)
        np.testing.assert_array_equal(original[0],after[0]);self.assertEqual(original[1:],after[1:])

    def test_preferences_and_teacher_response_no_policy(self):
        pref=preference_population();np.testing.assert_array_equal(pref,preference_population())
        self.assertEqual(np.unique(pref,return_counts=True)[1].tolist(),[500,250,250])
        a,m=self.raw();counts,freq,labels,u=response_distribution(a,m,pref*20)
        self.assertEqual(counts.sum(),1000);self.assertAlmostEqual(freq.sum(),1)
        for i in range(1000):self.assertEqual(labels[i],teacher(a,m,pref[i]*20)[1])
        self.assertEqual(u.shape,(1000,9))

    def test_stable_ce_masks_and_underflow(self):
        z=np.zeros((2,9));z[0,1]=-10000;m=np.ones((2,9),bool);m[1,8]=False
        r,cm,_,_,p,loss=logit_metrics(z,np.array([1,2]),m)
        self.assertTrue(np.isfinite(loss).all());self.assertEqual(p[1,8],0)
        np.testing.assert_allclose(p.sum(1),1);self.assertGreater(loss[0],10000)
        with self.assertRaises(ValueError):logit_metrics(z,np.array([1,8]),m)


class LearnerTests(unittest.TestCase):
    def memory(self):
        rng=np.random.default_rng(9);x=rng.random((192,3,18)).astype(np.float32)
        y=rng.integers(0,9,(192,3));m=np.ones((192,3,9),bool)
        return x,y,m

    def test_eq19_one_hot_and_masked_gradient(self):
        l=FixedMemoryLearner('test');tf=l.tf
        z=tf.constant([[.1,.2,.3,.4,.5,.6,.7,.8,.9]],tf.float32);y=tf.constant([2]);m=tf.ones((1,9),tf.bool)
        loss,individual=masked_loss(tf,z,y,m)
        ref=tf.keras.losses.categorical_crossentropy(tf.one_hot(y,9),z,from_logits=True)
        np.testing.assert_allclose(individual.numpy(),ref.numpy(),rtol=1e-7)
        self.assertAlmostEqual(float(loss),float(tf.reduce_mean(ref)))
        with tf.GradientTape() as tape:
            tape.watch(z);loss,_=masked_loss(tf,z,y,tf.constant([[True,True,True,False,False,False,False,False,False]]))
        grad=tape.gradient(loss,z).numpy()
        self.assertTrue(np.isfinite(grad).all());self.assertTrue(np.any(grad[:,:3]!=0));self.assertTrue((grad[:,3:]==0).all())

    def test_fresh_equal_client_average_and_private_boundary(self):
        x,y,m=self.memory();a=FixedMemoryLearner('test');b=FixedMemoryLearner('test')
        for v,w in zip(a.global_weights,b.global_weights):np.testing.assert_array_equal(v,w)
        indices=b.batches(3,192);locals=[]
        for i,idx in enumerate(indices):
            b.model.set_weights(b.global_weights)
            for v,w in zip(b.optimizer.variables,b.zero_optimizer):v.assign(w)
            b.step(x[idx,i],y[idx,i].astype(np.int32),m[idx,i]);locals.append(b.model.get_weights())
        rec,rows,actual=a.train_round(x,y,m)
        np.testing.assert_array_equal(indices,actual)
        for j,w in enumerate(a.global_weights):
            expected=(sum(v[j].astype(float) for v in locals)/3).astype(np.float32)
            np.testing.assert_array_equal(w,expected)
        self.assertEqual(rec['participants'],3);self.assertEqual(rec['optimizer_updates'],3)
        self.assertTrue(all(r['gradient_l2']>0 for r in rows))
        with self.assertRaises(ValueError):a.logits(np.zeros((1,19)))

    def test_replay_multiplicities_and_checkpoint_resume(self):
        spec=importlib.util.spec_from_file_location('r17','scripts/recording17_routing_study.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
        x,y,m=self.memory();a=FixedMemoryLearner('test');r,rows,idx=a.train_round(x,y,m)
        with tempfile.TemporaryDirectory() as d:
            mod.commit(Path(d),'test',a,r,rows,idx,[r])
            b=FixedMemoryLearner('test');mod.restore(Path(d),'test',b)
            ra,ca,ia=a.train_round(x,y,m);rb,cb,ib=b.train_round(x,y,m)
            self.assertEqual(ra,rb);self.assertEqual(ca,cb);np.testing.assert_array_equal(ia,ib)
            for v,w in zip(a.global_weights,b.global_weights):np.testing.assert_array_equal(v,w)
            for i in a.optimizers:
                for v,w in zip(a.optimizers[i],b.optimizers[i]):np.testing.assert_array_equal(v,w)
            with self.assertRaises(ValueError):mod.restore(Path(d),'wrong',b)
            bad=copy.deepcopy(a.state());bad['contract']='historical'
            with self.assertRaises(ValueError):b.restore(bad)
        c=FixedMemoryLearner('test');batches=[c.batches(3,192) for _ in range(3)]
        for i in range(3):np.testing.assert_array_equal(np.sort(np.concatenate([q[i] for q in batches])),np.arange(192))

    def test_persistent_adam_and_frozen_evaluation(self):
        x,y,m=self.memory();a=FixedMemoryLearner('test')
        a.train_round(x,y,m);a.train_round(x,y,m)
        self.assertTrue(all(int(s[0])==2 for s in a.optimizers.values()))
        before=copy.deepcopy(a.state());z=a.logits(x[0]);r,*_=logit_metrics(z,y[0],m[0])
        self.assertTrue(all(np.isfinite(v) for v in r.values()))
        for v,w in zip(before['global_weights'],a.global_weights):np.testing.assert_array_equal(v,w)
        self.assertEqual(a.optimizer_updates,6)


if __name__=='__main__':unittest.main()
