import unittest
from pathlib import Path
import pandas as pd
import numpy as np
from src.routing_study.distribution_validation import (
    ACTIONS, masked_log_softmax, distribution_metrics, summarize)


class DistributionTests(unittest.TestCase):
    def fixture(self):
        m = np.array([[True, True] + [False] * 7])
        p = np.array([[.25, .75] + [0.] * 7])
        lp = np.full_like(p, -np.inf)
        lp[m] = np.log(p[m])
        return p, lp, m

    def test_identity_and_no_mutation(self):
        p, lp, m = self.fixture()
        before = [a.tobytes() for a in (p, lp, m)]
        r = distribution_metrics(p, lp, m)
        self.assertAlmostEqual(r['kl_q_p'][0], 0, places=14)
        self.assertAlmostEqual(r['mse_per_action'][0], 0, places=14)
        self.assertEqual(before, [a.tobytes() for a in (p, lp, m)])

    def test_direction_and_natural_units(self):
        p, lp, m = self.fixture()
        q = np.array([[.5, .5] + [0.] * 7])
        r = distribution_metrics(q, lp, m)
        expected = .5 * np.log(.5/.25) + .5 * np.log(.5/.75)
        self.assertAlmostEqual(r['kl_q_p'][0], expected, places=14)
        lq = np.full_like(q, -np.inf); lq[m] = np.log(q[m])
        self.assertNotAlmostEqual(r['kl_q_p'][0], distribution_metrics(p,lq,m)['kl_q_p'][0])

    def test_one_hot_kl_equals_ce(self):
        p, lp, m = self.fixture(); q = np.zeros_like(p); q[0,1] = 1
        r = distribution_metrics(q, lp, m)
        self.assertEqual(r['response_entropy'][0], 0)
        self.assertEqual(r['kl_q_p'][0], r['cross_entropy'][0])
        self.assertAlmostEqual(r['kl_q_p'][0], -np.log(.75))

    def test_true_zero_is_infinite_not_smoothed(self):
        p, lp, m = self.fixture(); lp[0,0] = 0; lp[0,1] = -np.inf
        r = distribution_metrics(p, lp, m)
        self.assertTrue(np.isposinf(r['kl_q_p'][0]))
        self.assertEqual(r['true_zero_response_actions'][0], 1)
        self.assertTrue(np.isposinf(summarize(p,lp,m)['kl_q_p']))
        p[0] = 0; p[0,0] = 1
        self.assertEqual(distribution_metrics(p,lp,m)['kl_q_p'][0], 0)

    def test_underflow_has_finite_logit_kl(self):
        q, _, m = self.fixture(); q[0] = 0; q[0,1] = 1
        z = np.zeros_like(q); z[0,1] = -1000
        lp = masked_log_softmax(z,m)
        r = distribution_metrics(q,lp,m)
        self.assertEqual(r['kl_q_p'][0], 1000)
        self.assertEqual(r['true_zero_response_actions'][0],0)
        self.assertEqual(r['numerical_underflow_actions'][0],1)

    def test_invalid_and_empty_masks_fail(self):
        p, lp, m = self.fixture()
        for bad in (np.zeros_like(m), m.astype(int)):
            with self.assertRaises(ValueError): distribution_metrics(p,lp,bad)
        q=p.copy();q[0,0]=0;q[0,2]=.25
        with self.assertRaises(ValueError):distribution_metrics(q,lp,m)
        bad=lp.copy();bad[0,2]=-100
        with self.assertRaises(ValueError):distribution_metrics(p,bad,m)

    def test_nonfinite_and_unnormalized_rejected(self):
        p, lp, m = self.fixture()
        for v in (np.nan,np.inf):
            bad=lp.copy();bad[0,0]=v
            with self.assertRaises(ValueError):distribution_metrics(p,bad,m)
            with self.assertRaises(ValueError):masked_log_softmax(bad,m)
        with self.assertRaises(ValueError):distribution_metrics(p*.9,lp,m)
        with self.assertRaises(ValueError):distribution_metrics(p,lp-1,m)
        with self.assertRaises(ValueError):masked_log_softmax(np.full_like(lp,-np.inf),m)

    def test_nine_action_mse_not_feasible_count(self):
        p, lp, m = self.fixture();q=np.zeros_like(p);q[0,0]=1
        r=distribution_metrics(q,lp,m)
        self.assertAlmostEqual(r['mse_per_action'][0],(.75**2+.75**2)/9)
        self.assertAlmostEqual(r['mse_per_action'][0],r['euclidean'][0]**2/9)
        self.assertEqual(ACTIONS,('STAY','N','NE','E','SE','S','SW','W','NW'))

    def test_aggregate_not_mean_distance(self):
        p, lp, m = self.fixture();lp=np.repeat(lp,2,0);m=np.repeat(m,2,0)
        q=np.array([[.5,.5]+[0.]*7,[0.,1.]+[0.]*7])
        r=summarize(q,lp,m)
        self.assertAlmostEqual(r['aggregate_euclidean'],0)
        self.assertGreater(r['euclidean'],0)
        self.assertEqual(r,summarize(q,lp,m,weights=[1,1]))
        self.assertEqual(r['kl_q_p'],summarize(q,lp,m,weights=[1000,1000])['kl_q_p'])

    def test_weight_validation(self):
        p,lp,m=self.fixture()
        for w in ([0],[-1],[np.nan],[np.inf],[1,2]):
            with self.assertRaises(ValueError):summarize(p,lp,m,w)

    def test_mixed_ce_minus_entropy_not_average_homogeneous_kl(self):
        p,lp,m=self.fixture();q1=np.zeros_like(p);q1[0,0]=1
        q2=np.zeros_like(p);q2[0,1]=1
        mixed=.5*q1+.25*q2+.25*q2
        r=distribution_metrics(mixed,lp,m)
        group_ce=.5*distribution_metrics(q1,lp,m)['kl_q_p']+.5*distribution_metrics(q2,lp,m)['kl_q_p']
        np.testing.assert_allclose(r['kl_q_p'],group_ce-r['response_entropy'],atol=1e-14)
        self.assertLess(r['kl_q_p'][0],group_ce[0])

    def test_logit_shift_invariance_and_finite_overflow_failure(self):
        p,lp,m=self.fixture()
        np.testing.assert_allclose(masked_log_softmax(lp,m),masked_log_softmax(lp+1000,m),atol=1e-13)
        z=np.zeros_like(lp);z[0,:2]=[-1e308,1e308]
        with self.assertRaises(FloatingPointError):masked_log_softmax(z,m)

    def test_zero_weight_infinite_context_not_silently_applied(self):
        q,lp,m=self.fixture();q=np.repeat(q,2,0);lp=np.repeat(lp,2,0);m=np.repeat(m,2,0)
        lp[0,:2]=[0,-np.inf]
        self.assertTrue(np.isposinf(summarize(q,lp,m)['kl_q_p']))
        r=summarize(q,lp,m,[0,1])
        self.assertAlmostEqual(r['kl_q_p'],0)
        self.assertEqual(r['infinite_kl_contexts'],1)
        self.assertEqual(r['positive_weight_contexts'],1)


class SavedDistributionTests(unittest.TestCase):
    root=Path(__file__).resolve().parents[1]
    study=root/'results_v2/routing_policy/recording_17_eq19_routing_v1'
    output=root/'results_v2/routing_policy/recording_18_distribution_validation_v1'

    def test_actual_saved_logits_and_direct_probability_formula(self):
        paths={'E1':self.study/'evaluation_recovery_v1/attempt_001',
               'E4':self.study/'e4_normalized_quantized_10bin_v1',
               'E7':self.study/'e7_normalized_capacity_128_64_v1'}
        published=pd.read_csv(self.output/'per_context_metrics.csv')
        reference={}
        for arm,path in paths.items():
            with np.load(path/'development_outputs.npz',allow_pickle=False) as z:
                lp=masked_log_softmax(z['logits'],z['masks']);m=z['masks'];p=z['probabilities']
            responses=pd.read_csv(path/'response_distributions.csv',float_precision='round_trip')
            for group,g in responses.groupby('group'):
                q=g[[f'empirical_{k}' for k in range(9)]].to_numpy()
                pos=q>0;terms=np.zeros_like(q)
                terms[pos]=q[pos]*np.log(q[pos]/p[pos])
                r=distribution_metrics(q,lp,m)
                np.testing.assert_allclose(r['kl_q_p'],terms.sum(1),atol=1e-13)
                actual=published[(published.arm==arm)&(published.scenario==group)]
                np.testing.assert_allclose(actual.kl_q_p,r['kl_q_p'],atol=1e-13)
                if arm=='E1':reference[group]=q
                else:np.testing.assert_array_equal(q,reference[group])

    def test_published_population_denominators_weights_and_no_missing(self):
        p=pd.read_csv(self.output/'per_context_metrics.csv')
        self.assertEqual(len(p),7384*4*3)
        self.assertFalse(p[['arm','scenario','context']].duplicated().any())
        self.assertTrue(np.isfinite(p[['kl_q_p','euclidean','mse_per_action']]).all().all())
        np.testing.assert_allclose(p.mse_per_action,p.euclidean**2/9,atol=1e-14)
        w=pd.read_csv(self.output/'vehicle_context_weights.csv')
        self.assertFalse(w[['timestamp','origin']].duplicated().any())
        self.assertEqual(len(w),7384);self.assertEqual(w.vehicle_count.sum(),52000)
        np.testing.assert_array_equal(w.groupby('timestamp').vehicle_count.sum(),np.full(52,1000))
        self.assertEqual(int((w.vehicle_count==0).sum()),204)


if __name__ == '__main__':
    unittest.main()
