"""Acceptance-report guards; no optimizer or simulated slot execution."""
import copy
import unittest
from types import SimpleNamespace
import numpy as np
from scripts.validate_md3_corrected_runtime import (validate_rows, expected_pool,
    historical_control, START, END)
from src.pricing.distance_pricing import ceiling

class AcceptanceGuards(unittest.TestCase):
    def setUp(self):
        self.s=SimpleNamespace(mapping={(1,'T1'):{'time_specific_weather_group':'T1_G1'}},
            pools={(1,'T1_G1'):np.ones(5000),(1,'RAW_1'):np.ones(5000),
                   (1,'T1_POOLED'):np.ones(5000),(1,'DISTANCE_POOLED'):np.ones(5000)},
            VERSION='test',calibration_hash='test',contract={'L_base':4.616983790655043})
        raw,bounded=ceiling(3.,1.)
        self.row=dict(L=3.,T_group='T1',weather_code=1,slot=str(START),epsilon=1.,
            sensitivity_condition='1:T1_G1',sensitivity_version='test',sensitivity_hash='test',
            calibration_distance_supported=True,P_base=22.354198442390455,
            factor=.9520955711377049,P_offer=.9520955711377049*22.354198442390455,
            P_raw=raw,P_max=bounded,accepted=False,selected_action=1,distance_category=1,
            dispatch_outcome='PASSENGER_REJECTED',eligible_candidate_count=0,reward_contribution=0.)
    def test_valid_runtime_record(self):
        validate_rows(self.s,[self.row])
        self.assertEqual(self.row['pool_selection_reason'],'QUALIFIED_CLUSTER')
    def test_wrong_pool_rejected(self):
        self.row['sensitivity_condition']='1:RAW_1'
        with self.assertRaises(AssertionError):validate_rows(self.s,[self.row])
    def test_sparse_pool_fallback(self):
        self.s.pools[(1,'T1_G1')]=np.ones(4999)
        self.assertEqual(expected_pool(self.s,self.row)[1:3],('1:RAW_1','SPARSE_CLUSTER'))
    def test_reward_rejected(self):
        self.row['reward_contribution']=1.
        with self.assertRaises(AssertionError):validate_rows(self.s,[self.row])
    def test_mask_rejected(self):
        self.row['selected_action']=6
        with self.assertRaises(AssertionError):validate_rows(self.s,[self.row])
    def test_future_period_rejected(self):
        self.row['slot']='2026-03-17T04:00Z'
        with self.assertRaises(AssertionError):validate_rows(self.s,[self.row])
    def test_predeclared_interval(self):
        self.assertEqual((END-START).total_seconds(),7200)
        self.assertEqual(START.tz_convert('America/New_York').hour,0)
    def test_distance_fallback_local_clock(self):
        def select(code,t):
            self.assertIsNone(t.tz)
            self.assertEqual(t.hour,0)
            return 'GLOBAL','GLOBAL','T1'
        self.s.fallback=SimpleNamespace(select=select,calibration={'conditions':{'GLOBAL':{'values':[1.]}}})
        self.row['L']=1.
        self.assertEqual(expected_pool(self.s,self.row)[1:3],('GLOBAL','OUTSIDE_DISTANCE_SUPPORT'))

if __name__=='__main__':unittest.main()
