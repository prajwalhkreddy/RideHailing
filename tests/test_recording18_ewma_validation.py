import copy
from dataclasses import asdict
import json
import unittest
from unittest.mock import patch

import numpy as np

from src.routing_study.ewma_validation import price_update, saved_slot_update
from src.simulation.research_observability import ewma_reference
from src.simulation.master_od_contract import ewma
from src.simulation.operational_state import SmoothingParameters


def record(i, price=20., outcome='ACCEPTED_AND_ASSIGNED', **kwargs):
    r = dict(request_id=i, origin_grid=0, destination_grid=i % 3,
             slot='2026-03-01T05:00Z', source_pickup='2026-03-01T05:01Z',
             accepted=outcome != 'PASSENGER_REJECTED', dispatch_outcome=outcome,
             P_offer=price, reward_contribution=price if outcome == 'ACCEPTED_AND_ASSIGNED' else 0.)
    r.update(kwargs)
    return r


def audit(rows, **kwargs):
    args = dict(grid=0, slot_start='2026-03-01T05:00Z',
                slot_end='2026-03-01T05:30Z', update_at='2026-03-01T05:30Z',
                alpha=.1, beta=.1)
    args.update(kwargs)
    return saved_slot_update(10., 2., rows, **args)


class PriceReferenceTests(unittest.TestCase):
    def test_hand_calculated_previous_mean(self):
        r = price_update(10, 2, [20, 30], alpha=.1, beta=.1)
        self.assertEqual((r.successful_dispatch_count, r.successful_dispatch_revenue), (2, 50))
        self.assertEqual((r.mean_sample, r.deviation_sample), (25., 15.))
        self.assertAlmostEqual(r.mu_new, 11.5)
        self.assertAlmostEqual(r.sigma_new, 3.3)
        self.assertNotAlmostEqual(r.sigma_new, .1*13.5+.9*2)  # wrong: new mean
        self.assertFalse(r.zero_dispatch)

    def test_multiple_destinations_successes_only(self):
        rows = [record(1, 5), record(2, 15), record(3, 40),
                record(4, 999, 'PASSENGER_REJECTED'),
                record(5, 999, 'ACCEPTED_BUT_UNMATCHED')]
        r = audit(rows)
        self.assertEqual(r.successful_dispatch_count, 3)
        self.assertEqual(r.successful_dispatch_revenue, 60)
        self.assertEqual(r.mean_sample, 20)
        self.assertAlmostEqual(r.deviation_sample, 40/3)
        self.assertAlmostEqual(r.mu_new, 11)
        self.assertAlmostEqual(r.sigma_new, 1.8+4/3)

    def test_no_success_zero_denominator(self):
        for rows in [[], [record(1, 999, 'PASSENGER_REJECTED'), record(2, 999, 'ACCEPTED_BUT_UNMATCHED')]]:
            r = audit(rows)
            self.assertEqual((r.mu_new, r.sigma_new), (10, 2))
            self.assertEqual((r.successful_dispatch_count, r.successful_dispatch_revenue), (0, 0))
            self.assertIsNone(r.mean_sample); self.assertIsNone(r.deviation_sample)
            self.assertTrue(r.zero_dispatch)
            json.dumps(asdict(r), allow_nan=False)

    def test_zero_deviation_and_single_success(self):
        r = price_update(10, 0, [10], alpha=.1, beta=.1)
        self.assertEqual((r.mu_new, r.sigma_new, r.deviation_sample), (10, 0, 0))
        r = price_update(10, 2, [0], alpha=1, beta=1)
        self.assertEqual((r.mu_new, r.sigma_new), (0, 10))

    def test_valid_coefficient_endpoints(self):
        for a in [0., .1, 1.]:
            for b in [0., .1, 1.]:
                r = price_update(10, 2, [20, 30], alpha=a, beta=b)
                self.assertAlmostEqual(r.mu_new, a*25+(1-a)*10)
                self.assertAlmostEqual(r.sigma_new, b*15+(1-b)*2)
        # The integrated parameter policy is preserved, not broadened to zero.
        with self.assertRaises(ValueError):SmoothingParameters(0, .1, .1, .1, 1e-6)

    def test_invalid_coefficients(self):
        for x in [-.01, 1.01, np.nan, np.inf, True, '0.1']:
            for field in ['alpha', 'beta']:
                args=dict(alpha=.1, beta=.1);args[field]=x
                with self.subTest(x=x,field=field), self.assertRaises(ValueError):
                    price_update(10, 2, [], **args)

    def test_invalid_measurements_and_overflow(self):
        for x in [np.nan, np.inf, -1, True, '2']:
            for values in [(x,2,[20]),(10,x,[20]),(10,2,[x])]:
                with self.subTest(x=x,values=values), self.assertRaises(ValueError):
                    price_update(*values, alpha=.1, beta=.1)
        with self.assertRaises(ValueError):price_update(10, 2, [1e308,1e308], alpha=.1, beta=.1)

    def test_reuses_existing_reference(self):
        with patch('src.routing_study.ewma_validation.ewma_reference', wraps=ewma_reference) as fn:
            price_update(10, 2, [20, 30], alpha=.1, beta=.1)
            self.assertEqual(fn.call_count, 1)

    def test_existing_master_output_unchanged(self):
        p=SmoothingParameters(.3,.3,.3,.3,.01)
        for prices in [[], [20,30], [10], [5,15,40]]:
            before=ewma([10,2,1,4],prices,None,p)
            r=price_update(10,2,prices,alpha=.3,beta=.3)
            np.testing.assert_allclose([r.mu_new,r.sigma_new],before[:2],rtol=1e-14)
            np.testing.assert_array_equal(before,ewma([10,2,1,4],prices,None,p))

    def test_deterministic_and_input_preservation(self):
        rows=[record(1),record(2,30)];original=copy.deepcopy(rows);state=np.random.get_state()
        self.assertEqual(audit(rows),audit(rows));self.assertEqual(rows,original)
        after=np.random.get_state()
        self.assertEqual(state[0],after[0]);np.testing.assert_array_equal(state[1],after[1])
        self.assertEqual(state[2:],after[2:])

    def test_sequential_updates_use_each_previous_mean(self):
        a=price_update(10,2,[20,30],alpha=.1,beta=.1)
        b=price_update(a.mu_new,a.sigma_new,[10,12],alpha=.1,beta=.1)
        self.assertAlmostEqual(b.mu_new,11.45)
        self.assertAlmostEqual(b.deviation_sample,1.)
        self.assertAlmostEqual(b.sigma_new,3.07)

    def test_abs_deviation_is_not_population_sd(self):
        r=price_update(10,2,[20,30],alpha=1,beta=1)
        self.assertEqual(r.sigma_new,15)
        self.assertEqual(np.std([20,30]),5)


class SavedOutcomeBoundaryTests(unittest.TestCase):
    def test_future_and_old_requests_rejected(self):
        for t in ['2026-03-01T05:30Z','2026-03-01T06:00Z','2026-03-01T04:59Z']:
            with self.subTest(t=t), self.assertRaises(ValueError):audit([record(1,source_pickup=t)])

    def test_incomplete_slot_or_wrong_update_rejected(self):
        for args in [dict(update_at='2026-03-01T05:29Z'),dict(update_at='2026-03-01T06:00Z'),
                     dict(slot_end='2026-03-01T06:00Z'),dict(slot_start='2026-03-01T05:01Z')]:
            with self.subTest(args=args), self.assertRaises(ValueError):audit([],**args)

    def test_explicit_timezone_and_dst_elapsed_window(self):
        with self.assertRaises(ValueError):audit([record(1,source_pickup='2026-03-01 05:01')])
        r=record(1,slot='2026-03-08T01:30:00-05:00',source_pickup='2026-03-08T01:59:00-05:00')
        a=audit([r],slot_start=r['slot'],slot_end='2026-03-08T03:00:00-04:00',update_at='2026-03-08T07:00Z')
        self.assertEqual(a.successful_dispatch_count,1)

    def test_slot_grid_and_identity(self):
        for rows in [[record(1,origin_grid=1)],[record(1,slot='2026-03-01T05:30Z')],
                     [record(1),record(1)],[record(1,request_id=None)]]:
            with self.subTest(rows=rows), self.assertRaises(ValueError):audit(rows)

    def test_reward_and_outcome_consistency(self):
        for r in [record(1,reward_contribution=19),record(1,accepted=False),
                  record(1,accepted='True'),record(1,dispatch_outcome='UNKNOWN'),
                  record(1,outcome='ACCEPTED_BUT_UNMATCHED',reward_contribution=1),
                  record(1,outcome='PASSENGER_REJECTED',accepted=True)]:
            with self.subTest(r=r), self.assertRaises(ValueError):audit([r])

    def test_original_tlc_fare_never_used(self):
        self.assertEqual(audit([record(1,observed_fare=10000)]),audit([record(1,observed_fare=None)]))


if __name__=='__main__':unittest.main()
