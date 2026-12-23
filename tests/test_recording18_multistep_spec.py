"""Static timing, source-cutoff and graph checks; no vehicle/model execution."""
import copy
import unittest
import numpy as np
import pandas as pd
from scripts.prepare_recording18_multistep_spec import (
    START, END, exact_snapshot, edge_schedule, reachable_prefixes,
    support_envelope, development_time, assert_execution_approved)


class MultistepSpecificationTests(unittest.TestCase):
    def setUp(self):
        self.t=pd.Timestamp('2026-02-16T05:00Z')
        self.times=pd.date_range(self.t,periods=4,freq='30min')
        self.edges={0:{3:(1,3000.)},1:{7:(0,3000.),3:(2,3000.)},2:{7:(1,3000.)}}
        self.graph={g:{a:d for a,(d,_) in v.items()} for g,v in self.edges.items()}

    def schedule(self,action=3,dest=1,**kwargs):
        return edge_schedule(self.edges,0,action,dest,self.t,speed_kmph=kwargs.get('speed',15.),interval_minutes=kwargs.get('interval',30.))

    def test_exact_snapshot_and_cutoff(self):
        self.assertEqual(exact_snapshot(self.times,self.times,self.times[2]),2)
        self.assertEqual(exact_snapshot(self.times,self.times-pd.Timedelta(seconds=1),self.times[2]),2)

    def test_future_cutoff_rejected(self):
        with self.assertRaisesRegex(ValueError,'Future observation'):
            exact_snapshot(self.times,self.times+pd.Timedelta(seconds=1),self.t)

    def test_intermediate_arrival_is_not_an_observation(self):
        e=self.schedule()
        self.assertEqual(e['physical_travel_minutes'],12)
        with self.assertRaisesRegex(ValueError,'EXACT_DECISION_SNAPSHOT_UNAVAILABLE'):
            exact_snapshot(self.times,self.times,e['physical_arrival'])
        self.assertEqual(exact_snapshot(self.times,self.times,e['next_decision']),1)

    def test_no_forward_fill_or_future_nearest_lookup(self):
        for minutes in (2,12,17,29,31):
            with self.subTest(minutes=minutes),self.assertRaises(ValueError):
                exact_snapshot(self.times,self.times,self.t+pd.Timedelta(minutes=minutes))

    def test_duplicate_snapshot_rejected(self):
        with self.assertRaises(ValueError):exact_snapshot([self.t,self.t],[self.t,self.t],self.t)

    def test_naive_and_missing_time_rejected(self):
        for t in ('2026-02-16 00:00',pd.NaT):
            with self.subTest(t=t),self.assertRaises(ValueError):development_time(t)

    def test_original_boundary_local_not_utc_calendar(self):
        self.assertEqual(development_time('2026-03-01T04:30Z'),END-pd.Timedelta(minutes=30))
        for t in (END,START-pd.Timedelta(seconds=1)):
            with self.assertRaises(ValueError):development_time(t)

    def test_no_action_crosses_evaluation_end(self):
        with self.assertRaises(ValueError):
            edge_schedule(self.edges,0,0,0,END-pd.Timedelta(minutes=30),speed_kmph=15,interval_minutes=30)

    def test_off_grid_action_start_rejected(self):
        with self.assertRaisesRegex(ValueError,'half-hour'):
            edge_schedule(self.edges,0,0,0,self.t+pd.Timedelta(minutes=2),speed_kmph=15,interval_minutes=30)

    def test_cardinal_arrival_hold_are_separate(self):
        e=self.schedule()
        self.assertEqual(e['physical_arrival'],self.t+pd.Timedelta(minutes=12))
        self.assertEqual(e['residual_hold_minutes'],18)
        self.assertEqual(e['next_decision'],self.t+pd.Timedelta(minutes=30))

    def test_diagonal_source_distance(self):
        edges={0:{4:(1,3000*np.sqrt(2))},1:{}}
        e=edge_schedule(edges,0,4,1,self.t,speed_kmph=15,interval_minutes=30)
        self.assertAlmostEqual(e['physical_travel_minutes'],12*np.sqrt(2))
        self.assertAlmostEqual(e['residual_hold_minutes'],30-12*np.sqrt(2))

    def test_stay_consumes_full_proposed_interval(self):
        e=self.schedule(action=0,dest=0)
        self.assertEqual(e['physical_arrival'],self.t)
        self.assertEqual(e['physical_travel_minutes'],0)
        self.assertEqual(e['residual_hold_minutes'],30)
        self.assertEqual(e['next_decision']-self.t,pd.Timedelta(minutes=30))

    def test_jump_wrong_action_and_stay_destination_rejected(self):
        for action,dest in ((3,2),(0,1),(1,1),(True,1)):
            with self.subTest(action=action,dest=dest),self.assertRaises(ValueError):self.schedule(action,dest)

    def test_invalid_speed_or_interval_fail_closed(self):
        for speed in (0,-1,float('nan'),float('inf'),1):
            with self.subTest(speed=speed),self.assertRaises(ValueError):self.schedule(speed=speed)
        with self.assertRaises(ValueError):self.schedule(interval=0)

    def test_graph_prefixes_include_stay_without_teleport(self):
        self.assertEqual(reachable_prefixes(self.graph,0),[frozenset([0,1]),frozenset([0,1,2]),frozenset([0,1,2])])

    def test_conservative_support_not_selected_by_model_or_teacher(self):
        supports=[{0:True,1:True,2:True} for _ in range(3)]
        self.assertTrue(support_envelope(self.graph,0,supports)[0])
        supports[1][2]=False
        good,missing=support_envelope(self.graph,0,supports)
        self.assertFalse(good);self.assertEqual(missing,[(),(2,),()])

    def test_no_source_mutation(self):
        before=copy.deepcopy(self.edges);times=self.times.copy()
        self.schedule();exact_snapshot(self.times,self.times,self.t)
        self.assertEqual(before,self.edges);self.assertTrue(times.equals(self.times))

    def test_proposal_cannot_authorize_execution(self):
        with self.assertRaisesRegex(ValueError,'SPECIFICATION_ONLY'):
            assert_execution_approved(dict(status='PROPOSED_NOT_APPROVED',execution_authorized=False,pending_decisions=['M2']))
        with self.assertRaises(ValueError):
            assert_execution_approved(dict(status='APPROVED',execution_authorized=True,pending_decisions=['M2']))
