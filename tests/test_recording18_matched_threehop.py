import copy,json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from src.routing_study.matched_routing import matched_metrics,common_support,selected_teacher_utility
from src.routing_study.distribution_validation import masked_log_softmax
from src.routing_study.optimizer_state_control import logit_metrics
from src.routing_study.multihop_contract import BoundMembershipBuilder,FIRST_MAX
from src.routing_study.multihop_candidate import PriceSnapshot
from src.routing_study.recording18_multihop import HISTORICAL,decision,sha
from src.routing_study.recording18_campaign import state_digest
from src.routing_study.recording18_threehop import (ThreeHopLearner,FrozenThreeHopPolicy,technical_binding,memory_fingerprint,
    validate_binding,save,load,evaluate_frozen)
from src.routing_study.checkpoint import atomic
from tests.test_recording18_multihop_geometry import actual_geometry
ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'results_v2/routing_policy/recording_18_multihop_contract_v1/scientific_contract.json'


class MatchedTests(unittest.TestCase):
    def test_fractional_classification_matches_explicit_preference_weights(self):
        z=np.arange(27).reshape(3,9)/10;m=np.ones((3,9),bool);m[:,8]=False
        y=np.array([[1,2,3],[0,1,2],[5,5,6]]);w=np.array([.5,.25,.25]);q=np.zeros((3,9))
        for i in range(3):np.add.at(q[i],y[i],w)
        a,cm,p,r=matched_metrics(z,q,m,np.ones_like(z))
        b,bc,bp,br,*_=logit_metrics(np.repeat(z,3,0),y.ravel(),np.repeat(m,3,0),np.tile(w,3))
        for key in ['accuracy','balanced_accuracy','nonstay_recall']:self.assertAlmostEqual(a[key],b[key])
        self.assertAlmostEqual(a['cross_entropy'],b['masked_ce']);self.assertAlmostEqual(a['expected_immediate_u1'],1)
        np.testing.assert_array_equal(cm,bc);np.testing.assert_array_equal(p,bp);np.testing.assert_array_equal(r,br)

    def test_kl_entropy_and_utility_are_different_estimands(self):
        z=np.zeros((1,9));m=np.zeros((1,9),bool);m[:,:2]=True;q=np.zeros((1,9));q[0,:2]=[.5,.5]
        u=np.zeros((1,9));u[0,:2]=[0,1]
        a,*_=matched_metrics(z,q,m,u)
        self.assertAlmostEqual(a['kl_q_p'],0);self.assertAlmostEqual(a['cross_entropy'],np.log(2))
        self.assertAlmostEqual(a['response_entropy'],np.log(2));self.assertEqual(a['accuracy'],.5)
        self.assertEqual(a['expected_immediate_u1'],.5);self.assertEqual(a['greedy_immediate_u1'],0)
        self.assertEqual(a['greedy_stay_fraction'],1)

    def test_support_difference_requires_explicit_secondary(self):
        z={'a':np.zeros((2,9)),'b':np.zeros((2,9))};ma=np.zeros((2,9),bool);ma[:,:3]=True;mb=ma.copy();mb[:,2]=False
        q=np.zeros((2,9));q[:,1:3]=.5
        with self.assertRaises(ValueError):matched_metrics(z['b'],q,mb,np.ones((2,9)))
        s=common_support(z,{'teacher':q},{'a':ma,'b':mb})
        self.assertEqual(s['label'],'SECONDARY_COMMON_SUPPORT_CONDITIONAL_Q_AND_P')
        np.testing.assert_array_equal(s['retained_teacher_mass']['teacher'],[.5,.5])
        np.testing.assert_array_equal(s['teachers']['teacher'][:,1],[1,1])

    def test_nonfinite_and_invalid_mass_fail(self):
        z=np.zeros((1,9));q=np.full((1,9),1/9);m=np.ones((1,9),bool)
        for bad in [q*2,np.full((1,9),np.nan)]:
            with self.assertRaises(ValueError):matched_metrics(z,bad,m,z)
        with self.assertRaises(ValueError):matched_metrics(z,q,m,np.full((1,9),np.nan))

    def test_teacher_utility_preserves_preference_action_correlation(self):
        u=np.zeros((1,3,9));u[0,0,0]=1;u[0,1,1]=1;u[0,2,2]=1
        y=np.array([[0,1,2]]);w=np.array([.5,.25,.25])
        np.testing.assert_array_equal(selected_teacher_utility(y,u,w),[1])
        q=np.zeros((1,9));q[0,:3]=w
        independent_mean=float((q*np.einsum('g,nga->na',w,u)).sum())
        self.assertEqual(independent_mean,.375)


class ThreeHopTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c=json.loads(SOURCE.read_text());cls.g=actual_geometry();cls.builder=BoundMembershipBuilder(cls.g,cls.c,3)

    def context(self,origin=61,values=None):
        if values is None:values=np.column_stack((10+np.arange(142)/7,2+np.arange(142)/13))
        return self.builder.build(origin,PriceSnapshot(self.g.topology.ids,values,'2026-01-06T05:00Z','2026-01-06T05:00Z',self.c['price_source']['sha256']))

    def memory(self):
        contexts=[self.context(0),self.context(61),self.context(141)]
        x=np.broadcast_to(np.stack([c['state'] for c in contexts]),(192,3,54)).copy()
        m=np.broadcast_to(np.stack([c['utility_evaluable_action_mask'] for c in contexts]),(192,3,9)).copy()
        y=np.broadcast_to([decision(c,p,rule=HISTORICAL)['action'] for c,p in zip(contexts,[11.,22.,33.])],(192,3)).copy()
        b=technical_binding(self.c,{str(SOURCE.relative_to(ROOT)):sha(SOURCE)},[0,10,20],memory_fingerprint(x,y,m))
        return x,y,m,b,contexts

    def test_all142_order_boundary_private_separation_and_paths(self):
        for origin in self.g.topology.ids:
            c=self.context(origin);self.assertEqual(c['state'].shape,(54,));self.assertEqual(len(c['layout']),27)
            self.assertEqual([(r['dr'],r['dc']) for r in c['layout']],list(map(tuple,self.c['ordered_offsets']['3'])))
            np.testing.assert_allclose(c['state'].reshape(27,2),np.nan_to_num(c['raw']/self.builder.scale.bounds),rtol=1e-7)
            self.assertFalse(any('pmin' in k or 'preference' in k for k in c))
            d=decision(c,22.354198442390455,rule=HISTORICAL)
            self.assertIn(d['next_grid'],{origin,*self.g.topology.edges[origin].values()});self.assertLessEqual(len(d['path']),3)
            for r in c['layout']:
                if r['reachable']:
                    current=origin
                    for action in r['path']:current=self.g.topology.edges[current][action]
                    self.assertEqual(current,r['grid'])

    def test_historical_ties_and_causal_missing_support(self):
        c=self.context();values=np.tile([0.,1.],(142,1))
        for position in (10,17):values[c['layout'][position]['grid']]=[20.,1.]
        c=self.context(values=values)
        self.assertEqual(decision(c,20.,rule=HISTORICAL)['action'],1)
        self.assertEqual(decision(c,20.,rule=FIRST_MAX)['action'],2)
        with self.assertRaises(ValueError):decision(self.context(values=np.full((142,2),np.nan)),20.,rule=HISTORICAL)
        with self.assertRaises(ValueError):self.builder.build(61,PriceSnapshot(self.g.topology.ids,values,'2026-01-06T05:00Z','2026-01-06T05:30Z',self.c['price_source']['sha256']))

    def test_equal_aggregation_recovery_and_frozen_export(self):
        x,y,m,b,contexts=self.memory();a=ThreeHopLearner(b)
        self.assertEqual(a.model.count_params(),15881);fresh=ThreeHopLearner(b)
        self.assertEqual(state_digest(a.global_weights),state_digest(fresh.global_weights))
        sums=[np.zeros_like(v,dtype=np.float64) for v in a.global_weights];step=a.step
        def capture(*args):
            result=step(*args)
            for total,w in zip(sums,a.model.get_weights()):total+=w
            return result
        a.step=capture;r,rows,ix=a.train_round(x,y,m)
        for w,total in zip(a.global_weights,sums):np.testing.assert_array_equal(w,(total/3).astype(np.float32))
        self.assertTrue(all(np.isfinite(v['gradient_l2']) for v in rows))
        with tempfile.TemporaryDirectory() as d:
            save(d,a,dict(record=r));payload=load(d,b,ROOT)
            expected,_,_=a.train_round(x,y,m);s=a.state();fresh.restore(payload['state'])
            actual,_,_=fresh.train_round(x,y,m)
            self.assertEqual(expected,actual);self.assertEqual(state_digest(s),state_digest(fresh.state()))
            save(d,fresh,dict(record=actual));p=load(d,b,ROOT);policy=FrozenThreeHopPolicy(p['state'],b)
            self.assertFalse(hasattr(policy,'optimizer'))
            result=evaluate_frozen(policy,contexts,['a','b','c'],['2026-01-06T05:00Z']*3)
            self.assertEqual(result['updates'],0);self.assertEqual(len(result['rows']),12)
            with self.assertRaisesRegex(ValueError,'HARD_STOP'):fresh.train_round(x,y,m)
            wrong=copy.deepcopy(b);wrong['membership']='other'
            with self.assertRaises(ValueError):load(d,wrong,ROOT)
            with self.assertRaises(ValueError):fresh.restore(dict(s,contract='RECORDING18_APPROVED_36D_HISTORICAL_TEACHER_CAMPAIGN_V1'))

    def test_no_campaign_or_dimension_substitution(self):
        *_,b,_contexts=self.memory()
        for key,value in [('dimension',36),('technical_round_limit',500),('campaign_authorized',True),('seed',42),('private_features',['Pmin'])]:
            changed=copy.deepcopy(b);changed[key]=value
            with self.assertRaises(ValueError):validate_binding(changed)


if __name__=='__main__':unittest.main()
