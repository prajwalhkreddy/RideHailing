"""Static geometry/utility tests only; no model, rollout or training calls."""
import inspect
import math
from pathlib import Path
import unittest
import numpy as np
import pandas as pd

from src.routing_study.core import Topology, OFFSETS, ACTIONS, Normalizer
from src.routing_study.action_support import supported_decision
from src.routing_study.multihop_candidate import (
    CandidateGeometry, historical_templates, PriceSnapshot, FrozenScale,
    public_state, candidate_teacher, require_training_approval)

ROOT = Path(__file__).resolve().parents[1]
SPATIAL = ROOT/'data/processed/spatial_3km_jan_mar_2026'


def actual_geometry():
    edges = pd.read_parquet(SPATIAL/'neighbour_map.parquet')
    raster = pd.read_parquet(SPATIAL/'grid_raster_mapping.parquet')
    top = Topology(edges, sorted(raster.loc[raster.ValidMask, 'GridID'].astype(int)))
    return CandidateGeometry(top, raster, shape=(16, 16), cell_size_m=3000,
                             templates=historical_templates(top))


def snapshot(geometry, values=None, **kwargs):
    if values is None:
        values = np.tile([20., 5.], (len(geometry.topology.ids), 1))
    args = dict(grid_ids=geometry.topology.ids, statistics=values,
                decision_time='2026-01-06T05:00Z', observation_cutoff='2026-01-06T05:00Z',
                source_sha256='a'*64)
    args.update(kwargs)
    return PriceSnapshot(**args)


def fixture_geometry(templates, coordinates, edges, shape):
    top = Topology(pd.DataFrame(edges, columns=['GridID', 'NeighbourGridID', 'ActionIndex']), sorted(coordinates))
    cells = {v: k for k, v in coordinates.items()}
    raster = pd.DataFrame([dict(Row=r, Column=c, LatticeID=r*shape[1]+c,
                               GridID=cells.get((r, c)), ValidMask=(r, c) in cells)
                           for r in range(shape[0]) for c in range(shape[1])])
    raster['GridID'] = raster.GridID.astype('Int64')
    return CandidateGeometry(top, raster, shape=shape, cell_size_m=3000, templates=templates)


class GeometryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.geo = actual_geometry()
        cls.scale = FrozenScale((100., 50.), '2026-01-17T12:30Z', 'b'*64)

    def context(self, origin=0, h=2, values=None, geo=None):
        geo = geo or self.geo
        return public_state(geo, origin, h, snapshot(geo, values), self.scale)

    def line(self):
        return fixture_geometry(self.geo.templates, {10:(0,0), 50:(0,1), 90:(0,2), 99:(0,3)},
                                [(10,50,3),(50,10,7),(50,90,3),(90,50,7),(90,99,3),(99,90,7)], (1,4))

    def test_exact_historical_offsets(self):
        ring2 = ((-2,-2),(-2,-1),(-2,0),(-2,1),(-2,2),(-1,-2),(-1,2),(0,-2),(0,2),
                 (1,-2),(1,2),(2,-2),(2,-1),(2,0),(2,1),(2,2))
        ring3 = ((-3,-3),(-3,-2),(-3,-1),(-3,0),(-3,1),(-3,2),(-3,3),(-2,-3),(-2,3),
                 (-1,-3),(-1,3),(0,-3),(0,3),(1,-3),(1,3),(2,-3),(2,3),
                 (3,-3),(3,-2),(3,-1),(3,0),(3,1),(3,2),(3,3))
        self.assertEqual(self.geo.templates[2], tuple(OFFSETS)+ring2)
        self.assertEqual(self.geo.templates[3], tuple(OFFSETS)+ring2+ring3)
        for h in (1,2,3):
            self.assertEqual(list(self.geo.templates[h]), self.geo.topology.offsets(h))

    def test_dimensions_and_nine_actions(self):
        for h, dim in [(1,18),(2,50),(3,98)]:
            c = self.context(h=h)
            self.assertEqual(c['state'].shape, (dim,))
            self.assertEqual(c['utility_evaluable_action_mask'].shape, (9,))
            self.assertEqual(len(c['layout']), dim//2)
        self.assertEqual(ACTIONS, ('STAY','N','NE','E','SE','S','SW','W','NW'))

    def test_all_origins_boundaries_and_graph(self):
        for origin in self.geo.topology.ids:
            for h in (1,2,3):
                layout = self.geo.layout(origin,h)
                seen = {r['grid'] for r in layout if r['reachable']}
                # Independent unweighted reachability; no geometric short-cuts.
                reached, frontier = {origin}, {origin}
                for _ in range(h):
                    frontier = {d for g in frontier for d in self.geo.topology.edges[g].values()} - reached
                    reached |= frontier
                self.assertEqual(seen,reached)
                grids = [r['grid'] for r in layout if r['exists']]
                self.assertEqual(len(grids),len(set(grids)))
                for r in layout:
                    if r['exists']:
                        self.assertEqual(self.geo.coordinates[r['grid']], (r['row'],r['column']))
                    if r['reachable']:
                        self.assertLessEqual(len(r['path']),h)
                        self.assertIn(r['next_grid'], {origin,*self.geo.topology.edges[origin].values()})

    def test_grid0_grid10_alternative_paths(self):
        r = next(r for r in self.geo.layout(0,2) if r['grid']==10)
        self.assertEqual(r['path'],(4,5))
        self.assertEqual((r['first_action'],r['next_grid']),(4,4))
        top = self.geo.topology
        self.assertEqual(top.edges[top.edges[0][5]][4],10)
        self.assertAlmostEqual(r['path_distance_m'],3000*(math.sqrt(2)+1))
        self.assertEqual(self.geo.coordinates[0], (0,9))
        self.assertEqual(self.geo.coordinates[10], (2,10))

    def test_adjacent_two_and_three_edge_paths(self):
        geo=self.line(); values=np.array([[10,5],[20,5],[30,5],[40,5.]])
        for h,target in [(1,50),(2,90),(3,99)]:
            d=candidate_teacher(self.context(10,h,values,geo),30)
            self.assertEqual(d['target_grid'],target)
            self.assertEqual(d['next_grid'],50)
            self.assertEqual(d['path'],(3,)*h)
            self.assertEqual(d['candidate_label'],3)

    def test_disconnected_existing_cell_not_observed(self):
        geo=fixture_geometry(self.geo.templates,{10:(0,0),50:(0,1),90:(0,2)},[(10,50,3),(50,10,7)],(1,3))
        c=self.context(10,2,geo=geo)
        r=next(r for r in c['layout'] if r['grid']==90)
        self.assertTrue(r['exists']);self.assertTrue(r['price_supported'])
        self.assertFalse(r['reachable']);self.assertFalse(r['observed'])
        self.assertTrue(np.isnan(c['raw'][r['position']]).all())
        self.assertNotEqual(candidate_teacher(c,20)['target_grid'],90)

    def test_missing_zero_and_outside_distinct(self):
        values=np.tile([20.,5.],(142,1));values[0]=[0,0];values[1]=np.nan
        c=self.context(values=values)
        self.assertTrue(c['candidate_observation_mask'][0])
        np.testing.assert_array_equal(c['raw'][0],[0,0])
        for a,reason in [(1,'OUTSIDE_RASTER'),(7,'UNUSED_CELL')]:
            self.assertEqual(c['layout'][a]['reason'],reason)
            self.assertTrue(np.isnan(c['raw'][a]).all())
        self.assertTrue(c['geographic_action_mask'][3]);self.assertFalse(c['causal_price_support_mask'][3])
        self.assertFalse(c['utility_evaluable_action_mask'][3])
        np.testing.assert_array_equal(c['state'][6:8],[0,0])

    def test_no_rerouting_for_unsupported_lexicographic_first_hop(self):
        v=np.tile([10.,5.],(142,1));v[10]=[30,5];v[4]=np.nan
        c=self.context(values=v); d=candidate_teacher(c,20)
        t=next(r for r in d['candidates'] if r['grid']==10)
        self.assertTrue(t['price_supported']);self.assertFalse(t['eligible_target'])
        self.assertEqual(t['path'],(4,5))  # S,SE exists but is not silently substituted.
        self.assertIsNone(t['first_hop_u1']);self.assertNotEqual(d['target_grid'],10)
        self.assertTrue(c['utility_evaluable_action_mask'][5])

    def test_supported_first_hop_missing_target(self):
        v=np.tile([20.,5.],(142,1));v[10]=np.nan
        d=candidate_teacher(self.context(values=v),20)
        t=next(r for r in d['candidates'] if r['grid']==10)
        self.assertFalse(t['eligible_target']);self.assertIsNone(t['target_u1'])
        self.assertIsNotNone(t['first_hop_u1'])

    def test_empty_support_fails_closed(self):
        c=self.context(values=np.full((142,2),np.nan))
        self.assertFalse(c['utility_evaluable_action_mask'].any())
        with self.assertRaisesRegex(ValueError,'NO_UTILITY_EVALUABLE_ACTION'):candidate_teacher(c,20)

    def test_exact_target_and_path_ties(self):
        v=np.tile([20.,5.],(142,1))
        self.assertEqual(candidate_teacher(self.context(values=v),20)['candidate_label'],0)
        v[0]=np.nan
        self.assertEqual(candidate_teacher(self.context(values=v),20)['candidate_label'],3)  # E before SE/S
        geo=self.line();v=np.array([[0,5],[0,5],[20,5],[20,5.]])
        self.assertEqual(candidate_teacher(self.context(10,3,v,geo),20)['target_grid'],90)

    def test_full_precision_not_rounded_tie(self):
        geo=self.line();v=np.array([[20.,5.],[20.+1e-10,5.],[0,5],[0,5]])
        d=candidate_teacher(self.context(10,1,v,geo),20)
        self.assertEqual(d['candidate_label'],3)

    def test_u1_raw_sd_and_zero_floor(self):
        geo=self.line();v=np.array([[20.,0.],[21,1],[22,2],[23,3]])
        d=candidate_teacher(self.context(10,3,v,geo),21)
        for r in d['candidates']:
            if r['observed']:
                mu,sd=v[geo.topology.ids.index(r['grid'])]
                expected=.5*math.erfc((21-mu)/max(sd,1e-6)/math.sqrt(2))
                self.assertEqual(r['target_u1'],expected)
        self.assertEqual(candidate_teacher(self.context(10,1,v,geo),20)['candidates'][0]['target_u1'],.5)

    def test_target_immediate_and_regret_separation(self):
        geo=self.line();v=np.array([[24.,5.],[10,5],[30,5],[40,5]])
        d=candidate_teacher(self.context(10,3,v,geo),20)
        self.assertGreater(d['target_u1'],d['executed_first_hop_u1'])
        self.assertGreater(d['immediate_regret'],0)
        self.assertEqual(d['target_regret'],0)
        self.assertAlmostEqual(d['target_minus_immediate_gap'],d['target_u1']-d['executed_first_hop_u1'])

    def test_no_private_feature_and_no_input_mutation(self):
        geo=self.line();v=np.array([[20,1],[10,10],[10,10],[10,10.]])
        before=v.copy();c=self.context(10,2,v,geo);x=c['state'].copy()
        low,high=candidate_teacher(c,5),candidate_teacher(c,25)
        self.assertNotEqual(low['candidate_label'],high['candidate_label'])
        np.testing.assert_array_equal(c['state'],x);np.testing.assert_array_equal(v,before)
        self.assertNotIn('pmin',inspect.signature(public_state).parameters)
        self.assertFalse(any('pref' in k or 'pmin' in k for k in c))

    def test_determinism_rng_and_source_identity(self):
        before=np.random.get_state();a=self.context();b=self.context()
        np.testing.assert_array_equal(a['state'],b['state']);self.assertEqual(a['source_identity'],b['source_identity'])
        self.assertEqual(candidate_teacher(a,20),candidate_teacher(b,20))
        after=np.random.get_state();np.testing.assert_array_equal(before[1],after[1]);self.assertEqual(before[2:],after[2:])

    def test_historical_supported_decision_equivalence(self):
        v=np.tile([20.,5.],(142,1));v[:,0]+=np.arange(142)/20
        norm=Normalizer(self.scale.bounds,self.scale.fit_end,'static-fixture')
        for origin in (0,10,61,141):
            for h in (1,2,3):
                c=self.context(origin,h,v);d=candidate_teacher(c,20)
                old=supported_decision(self.geo.topology,origin,h,v,20,norm)
                np.testing.assert_array_equal(c['state'],old['state'])
                np.testing.assert_array_equal(c['utility_evaluable_action_mask'],old['action_mask'])
                self.assertEqual((d['candidate_label'],d['target_grid'],d['next_grid']),
                                 (old['label'],old['best_destination'],old['next_grid']))
                self.assertEqual(d['target_u1'],old['target_u1'])

    def test_out_of_range_no_clip_or_refit(self):
        v=np.tile([200.,100.],(142,1));c=self.context(values=v)
        self.assertGreater(c['state'].max(),1);self.assertGreater(c['normalized_above_one'],0)
        self.assertEqual(self.scale.bounds,(100.,50.))
        self.assertEqual(candidate_teacher(c,200)['target_u1'],.5)

    def test_invalid_and_future_price_inputs(self):
        for v in (np.inf,-1.):
            a=np.tile([20.,5.],(142,1));a[0,0]=v
            with self.assertRaises(ValueError):snapshot(self.geo,a)
        a=np.tile([20.,5.],(142,1));a[0,0]=np.nan
        with self.assertRaises(ValueError):snapshot(self.geo,a)
        for kw in [dict(observation_cutoff='2026-01-06T05:01Z'),dict(decision_time='2026-03-17T05:00Z'),
                   dict(decision_time='2026-01-06'),dict(source_sha256='unknown')]:
            with self.assertRaises(ValueError):snapshot(self.geo,**kw)
        with self.assertRaises(ValueError):FrozenScale((100,10),'2026-02-16T05:00Z','b'*64)

    def test_grid_order_and_geometry_identity_rejection(self):
        p=snapshot(self.geo,grid_ids=tuple(reversed(self.geo.topology.ids)))
        with self.assertRaisesRegex(ValueError,'row order'):public_state(self.geo,0,2,p,self.scale)
        r=pd.read_parquet(SPATIAL/'grid_raster_mapping.parquet')
        r.loc[r.GridID==1,'GridID']=0
        with self.assertRaisesRegex(ValueError,'Duplicate grid'):CandidateGeometry(self.geo.topology,r,shape=(16,16),cell_size_m=3000,templates=self.geo.templates)
        bad=dict(self.geo.templates);bad[2]=bad[2][::-1]
        with self.assertRaisesRegex(ValueError,'offset'):CandidateGeometry(self.geo.topology,r,shape=(16,16),cell_size_m=3000,templates=bad)

    def test_wrong_direction_edge_rejected(self):
        with self.assertRaisesRegex(ValueError,'direction'):
            fixture_geometry(self.geo.templates,{0:(0,0),1:(0,1)},[(0,1,5),(1,0,1)],(1,2))

    def test_training_gate_and_unsupported_dimension(self):
        with self.assertRaisesRegex(ValueError,'D1-D6'):require_training_approval()
        for h in (0,4,18,27,36,54,True,2.5):
            with self.assertRaises(ValueError):self.geo.layout(0,h)


if __name__ == '__main__':
    unittest.main()
