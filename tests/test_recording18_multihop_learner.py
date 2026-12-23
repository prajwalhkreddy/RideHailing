"""Bounded implementation fixtures; no campaign or final development evaluation."""
import copy
import json
import pickle
import random
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from src.routing_study.core import fingerprint
from src.routing_study.checkpoint import encode
from src.routing_study.multihop_candidate import PriceSnapshot
from src.routing_study.multihop_contract import BoundMembershipBuilder,FIRST_MAX
from src.routing_study.recording17 import FixedMemoryLearner,masked_loss
from src.routing_study.recording18_multihop import (
    HISTORICAL,decision,technical_binding,memory_fingerprint,TwoHopLearner,
    FrozenTwoHopPolicy,save_checkpoint,load_checkpoint,recovery_mode,guards,sha)
from src.routing_study.recording18_multihop_evaluation import (
    utility_responses,evaluate_logits,evaluate_frozen,recover_evaluation)
from tests.test_recording18_multihop_geometry import actual_geometry

ROOT=Path(__file__).resolve().parents[1]
PRIOR=ROOT/'results_v2/routing_policy/recording_18_multihop_contract_v1'


class AdapterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c=json.loads((PRIOR/'scientific_contract.json').read_text());cls.g=actual_geometry()
        cls.builder=BoundMembershipBuilder(cls.g,cls.c,2)

    def context(self,origin=61,values=None):
        if values is None:values=np.column_stack((10+np.arange(142)/7,2+np.arange(142)/13))
        return self.builder.build(origin,PriceSnapshot(self.g.topology.ids,values,
            '2026-01-06T05:00Z','2026-01-06T05:00Z',self.c['price_source']['sha256']))

    def memory(self):
        contexts=[self.context(61),self.context(0)]
        x=np.broadcast_to(np.stack([c['state'] for c in contexts]),(192,2,36)).copy()
        m=np.broadcast_to(np.stack([c['utility_evaluable_action_mask'] for c in contexts]),(192,2,9)).copy()
        y=np.broadcast_to([decision(c,p,rule=HISTORICAL)['action'] for c,p in zip(contexts,[11.,33.])],(192,2)).copy()
        b=technical_binding(self.c,rule=HISTORICAL,memory_digest=memory_fingerprint(x,y,m),
            source_hashes={str((PRIOR/'scientific_contract.json').relative_to(ROOT)):sha(PRIOR/'scientific_contract.json')},client_ids=[10,20])
        return x,y,m,b,contexts

    def test_all_origins_order_dimensions_raw_utility_and_physical_steps(self):
        for origin in self.g.topology.ids:
            c=self.context(origin)
            self.assertEqual(c['state'].shape,(36,));self.assertEqual(len(c['layout']),18)
            self.assertEqual([(r['dr'],r['dc']) for r in c['layout']],list(map(tuple,self.c['ordered_offsets']['2'])))
            np.testing.assert_allclose(c['state'].reshape(18,2),np.nan_to_num(c['raw']/self.builder.scale.bounds),rtol=1e-7)
            for rule in (HISTORICAL,FIRST_MAX):
                d=decision(c,22.354198442390455,rule=rule)
                self.assertIn(d['next_grid'],{origin,*self.g.topology.edges[origin].values()})
                self.assertTrue(c['utility_evaluable_action_mask'][d['action']])
                self.assertLessEqual(len(d['path']),2)

    def test_explicit_rules_differ_on_equal_target_not_path(self):
        c=self.context();a,b=c['layout'][10],c['layout'][17]
        values=np.tile([0.,1.],(142,1));values[a['grid']]=[20.,1.];values[b['grid']]=[20.,1.]
        c=self.context(values=values)
        first=decision(c,20.,rule=FIRST_MAX);old=decision(c,20.,rule=HISTORICAL)
        self.assertEqual((first['action'],old['action']),(2,1))
        self.assertEqual(first['target_u1'],old['target_u1'])
        with self.assertRaises(ValueError):decision(c,20.,rule=None)

    def test_missing_price_and_empty_support_are_not_fake_zero(self):
        c=self.context(0);target=next(r for r in c['layout'] if r['reachable'] and len(r['path'])==2)
        values=np.tile([20.,5.],(142,1));values[target['next_grid']]=np.nan
        c=self.context(0,values)
        for rule in (HISTORICAL,FIRST_MAX):
            d=decision(c,20.,rule=rule)
            self.assertFalse(d['candidates'][target['position']]['eligible'])
            with self.assertRaises(ValueError):decision(self.context(values=np.full((142,2),np.nan)),20.,rule=rule)

    def test_response_independence_and_masked_logit_metrics(self):
        c=self.context();raw=utility_responses(c,rule=HISTORICAL)
        changed=copy.deepcopy(c);changed['state'][:]=777.
        np.testing.assert_array_equal(raw['labels'],utility_responses(changed,rule=HISTORICAL)['labels'])
        z=np.array([[1000.,-1000.,-2000.,-3000.,-4000.,-5000.,-6000.,-7000.,-8000.]])
        a=evaluate_logits([c],z,rule=HISTORICAL,context_ids=['fixture'],times=['2026-01-06T05:00:00Z'])
        b=evaluate_logits([c],-z,rule=HISTORICAL,context_ids=['fixture'],times=['2026-01-06T05:00:00Z'])
        for ra,rb in zip(a['rows'],b['rows']):
            for i in range(9):self.assertEqual(ra[f'empirical_{i}'],rb[f'empirical_{i}'])
            self.assertEqual(sum(ra[f'response_count_{i}'] for i in range(9)),1000)
            self.assertAlmostEqual(ra['kl_q_p'],ra['cross_entropy']-ra['response_entropy'])
        self.assertEqual({r['group'] for r in a['summaries']},{'H05','H10','H15','MIXED'})
        json.dumps(a,allow_nan=False)
        with self.assertRaises(ValueError):evaluate_logits([c],np.full((1,9),np.nan),rule=HISTORICAL,context_ids=['x'],times=['2026-01-06T05:00Z'])
        with self.assertRaises(ValueError):evaluate_logits([c],z,rule=HISTORICAL,context_ids=['x'],times=['2026-01-06'])

    def test_equal_context_primary_and_private_feature_exclusion(self):
        contexts=[self.context(0),self.context(61)];z=np.zeros((2,9))
        result=evaluate_logits(contexts,z,rule=FIRST_MAX,context_ids=['a','b'],times=['2026-01-06T05:00Z']*2)
        for s in result['summaries']:
            rows=[r for r in result['rows'] if r['group']==s['group']]
            self.assertEqual(s['contexts'],2)
            self.assertAlmostEqual(s['kl_q_p'],np.mean([r['kl_q_p'] for r in rows]))
        for c in contexts:self.assertFalse(any('pmin' in k or 'pref' in k for k in c))

    def test_sampling_identical_to_e7_for_full_client_population(self):
        a=object.__new__(TwoHopLearner);b=object.__new__(FixedMemoryLearner)
        for obj in (a,b):obj.rng=np.random.default_rng(42);obj.orders=None;obj.cursor=0
        for _ in range(5):np.testing.assert_array_equal(a.batches(1000,192),b.batches(1000,192))

    def test_resource_guards(self):
        c=dict(minimum_free_bytes=0,maximum_rss_bytes=10**15,maximum_output_bytes=1000,maximum_worker_seconds=100)
        with tempfile.TemporaryDirectory() as d:
            self.assertGreater(guards(d,c,time.monotonic())['free_bytes'],0)
            for key,value,message in [('minimum_free_bytes',10**20,'DISK'),('maximum_rss_bytes',0,'RSS'),('maximum_worker_seconds',-1,'CLOCK')]:
                with self.assertRaisesRegex(RuntimeError,message):guards(d,{**c,key:value},time.monotonic())
            Path(d,'file').write_bytes(b'x'*1001)
            with self.assertRaisesRegex(RuntimeError,'OUTPUT'):guards(d,c,time.monotonic())

    def test_full_state_recovery_and_frozen_export(self):
        x,y,m,b,contexts=self.memory();a=TwoHopLearner(b)
        initial=[v.copy() for v in a.global_weights];fresh=TwoHopLearner(b)
        self.assertEqual(a.model.count_params(),13577)
        for u,v in zip(initial,fresh.global_weights):np.testing.assert_array_equal(u,v)
        r,clients,ix=a.train_round(x,y,m)
        self.assertEqual((r['participants'],r['presentations']),(2,128))
        self.assertTrue(all(np.isfinite(row['gradient_l2']) for row in clients))
        with tempfile.TemporaryDirectory() as d:
            save_checkpoint(d,a,dict(record=r,clients=clients,indices=ix))
            mode,payload=recovery_mode(d,b,ROOT);self.assertEqual(mode,'RESUME_COMMITTED_ROUND')
            # Uncommitted work and garbage files cannot supersede durable pointer.
            Path(d,'round_9999.pkl.gz').write_bytes(b'uncommitted')
            random_value=random.random();np_value=np.random.random();tf_value=a.tf.random.get_global_generator().normal((2,)).numpy()
            expected,rows,idx=a.train_round(x,y,m);state=a.state()
            restored=TwoHopLearner(b);restored.restore(payload['state'])
            self.assertEqual(random_value,random.random());self.assertEqual(np_value,np.random.random())
            np.testing.assert_array_equal(tf_value,restored.tf.random.get_global_generator().normal((2,)).numpy())
            actual,rows2,idx2=restored.train_round(x,y,m)
            self.assertEqual(expected,actual);self.assertEqual(rows,rows2);np.testing.assert_array_equal(idx,idx2)
            self.assertEqual(fingerprint(encode(state)),fingerprint(encode(restored.state())))
            for values in restored.optimizers.values():self.assertEqual(int(values[0]),2)
            from src.routing_study.checkpoint import atomic
            def interrupted_write(path,blob):
                if Path(path).name=='current.json':raise OSError('simulated pointer interruption')
                atomic(path,blob)
            with patch('src.routing_study.recording18_multihop.atomic',interrupted_write):
                with self.assertRaises(OSError):save_checkpoint(d,restored,dict(record=actual))
            self.assertEqual(recovery_mode(d,b,ROOT)[0],'RESUME_COMMITTED_ROUND')
            orphan_hash=sha(Path(d)/'round_0002.pkl.gz')
            save_checkpoint(d,restored,dict(record=actual))
            self.assertEqual(orphan_hash,sha(Path(d)/'round_0002.pkl.gz'))
            self.assertEqual(recovery_mode(d,b,ROOT)[0],'EVALUATION_ONLY')
            with self.assertRaisesRegex(ValueError,'HARD_STOP'):restored.train_round(x,y,m)
            result=recover_evaluation(d,b,ROOT,contexts,context_ids=['a','b'],times=['2026-01-06T05:00Z']*2,output=Path(d)/'evaluation.json')
            again=recover_evaluation(d,b,ROOT,contexts,context_ids=['a','b'],times=['2026-01-06T05:00Z']*2,output=Path(d)/'evaluation.json')
            self.assertEqual(result,again)
            policy=FrozenTwoHopPolicy(restored.state(),b);self.assertFalse(hasattr(policy,'optimizer'))
            with self.assertRaisesRegex(ValueError,'Mixed'):evaluate_frozen(policy,contexts,rule=FIRST_MAX,context_ids=['a','b'],times=['2026-01-06T05:00Z']*2)

    def test_checkpoint_rejects_shapes_sources_rules_and_corruption(self):
        x,y,m,b,_=self.memory();a=TwoHopLearner(b);s=a.state()
        for key,value in [('contract','RECORDING17_ROUTING_Y_EQ19_V1'),('identity','bad')]:
            t=copy.deepcopy(s);t[key]=value
            with self.assertRaises(ValueError):a.restore(t)
        t=copy.deepcopy(s);t['global_weights'][0]=np.zeros((18,128),np.float32)
        with self.assertRaisesRegex(ValueError,'shape'):a.restore(t)
        with tempfile.TemporaryDirectory() as d:
            r=save_checkpoint(d,a,{})
            changed=copy.deepcopy(b);changed['teacher_rule']=FIRST_MAX
            with self.assertRaises(ValueError):load_checkpoint(d,changed,ROOT)
            changed=copy.deepcopy(b);changed['source_hashes'][next(iter(changed['source_hashes']))]='0'*64
            with self.assertRaisesRegex(ValueError,'Source'):load_checkpoint(d,changed,ROOT)
            Path(d,r['file']).write_bytes(b'corruption')
            with self.assertRaisesRegex(ValueError,'hash'):load_checkpoint(d,b,ROOT)
        changed=copy.deepcopy(b);changed['campaign_authorized']=True
        with self.assertRaises(ValueError):TwoHopLearner(changed)
        wrong=x.copy();wrong[0,0,0]+=.1
        with self.assertRaisesRegex(ValueError,'memory'):a.train_round(wrong,y,m)

    def test_exact_equal_client_averaging_and_finite_stable_gradients(self):
        x,y,m,b,_=self.memory();a=TwoHopLearner(b);reference=TwoHopLearner(b)
        idx=reference.batches(1000,192)[b['technical_client_ids']];locals=[]
        for i,batch in enumerate(idx):
            reference.model.set_weights(reference.global_weights)
            for var,value in zip(reference.optimizer.variables,reference.zero_optimizer):var.assign(value)
            reference.step(x[batch,i],y[batch,i].astype(np.int32),m[batch,i])
            locals.append(reference.model.get_weights())
        a.train_round(x,y,m)
        for w,u,v in zip(a.global_weights,*locals):np.testing.assert_array_equal(w,((u.astype(float)+v)/2).astype(np.float32))
        tf=a.tf;z=tf.Variable([[1000.,-1000.,3.,2.,1.,0.,-1.,-2.,-3.]],dtype=tf.float32)
        mask=np.array([[True,True,False,False,False,False,False,False,False]])
        with tf.GradientTape() as tape:loss,_=masked_loss(tf,z,np.array([1],np.int32),mask)
        gradient=tape.gradient(loss,z).numpy();self.assertEqual(float(loss),2000.)
        self.assertTrue(np.isfinite(gradient).all());np.testing.assert_array_equal(gradient[0,2:],np.zeros(7))


if __name__=='__main__':unittest.main()
