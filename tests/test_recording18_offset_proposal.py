"""Static coverage and builder tests; never call a teacher or a learner."""
import inspect
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile
import numpy as np
import pandas as pd

from src.routing_study.offset_proposal import (
    read_prefix, january_times, unique_contexts, measure, choose, proposal_arrays, load_january)
from src.routing_study.multihop_dimensions import OffsetSpecification, PathRule, ConfigurableBuilder
from src.routing_study.multihop_candidate import FrozenScale
from tests.test_recording18_multihop_geometry import actual_geometry, snapshot

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'results_v2/routing_policy/recording_18_multihop_offset_proposal_v1'


class ProposalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.geo = actual_geometry()
        cls.plan = json.loads((OUT/'selection_plan.json').read_text())
        cls.contract = json.loads((OUT/'proposal_contract.json').read_text())
        cls.scale = FrozenScale((145.,166.36326585217066), '2026-01-17T12:30Z', 'a'*64)
        cls.rule = PathRule('HISTORICAL_FEWEST_EDGES_LEXICOGRAPHIC', 'PROPOSED_NOT_APPROVED')

    def build(self, h, g, values=None):
        spec = OffsetSpecification(h, self.contract['ordered_offsets'][str(h)], 'PROPOSED_NOT_APPROVED')
        return ConfigurableBuilder(self.geo,spec,path_rule=self.rule).build(g,snapshot(self.geo,values),self.scale)

    def test_unique_nested_dimensions_and_fixed_order(self):
        c = self.contract
        self.assertEqual(c['approval_status'],'NOT_APPROVED');self.assertFalse(c['training_authorized'])
        for h,n in [(1,9),(2,18),(3,27)]:
            pairs = list(map(tuple,c['ordered_offsets'][str(h)]))
            self.assertEqual(len(pairs),n);self.assertEqual(len(set(pairs)),n)
            self.assertTrue(all(max(map(abs,p))<=h for p in pairs))
        self.assertEqual(c['ordered_offsets']['2'][:9],c['ordered_offsets']['1'])
        self.assertEqual(c['ordered_offsets']['3'][:18],c['ordered_offsets']['2'])
        self.assertEqual(c['ordered_reference_ids']['2'][9:17],[f'R{k:02d}' for k in self.plan['two_hop_fixed_ray_ids']])
        self.assertEqual(c['ordered_reference_ids']['3'][18:26],[f'R{k:02d}' for k in self.plan['three_hop_fixed_ray_ids']])

    def test_numbered_reference_identity(self):
        ref=pd.read_csv(ROOT/'results_v2/routing_policy/recording_18_multihop_dimensions_v1/spatial_reference_cells.csv')
        ref=ref[ref.region_hops==3]
        for row,pair in zip(ref.itertuples(),self.geo.templates[3]):
            self.assertEqual((row.relative_row,row.relative_column),pair)
        for h in (1,2,3):
            for name,pair in zip(self.contract['ordered_reference_ids'][str(h)],self.contract['ordered_offsets'][str(h)]):
                self.assertEqual(tuple(pair),self.geo.templates[3][int(name[1:])-1])

    def test_predeclared_selection_and_numeric_tie(self):
        rows=pd.read_csv(OUT/'candidate_support.csv').to_dict('records')
        for h,key in [(2,'two_hop_remaining_candidate_ids'),(3,'three_hop_remaining_candidate_ids')]:
            chosen=choose(rows,self.plan[key])
            self.assertEqual(self.contract['ordered_reference_ids'][str(h)][-1],f'R{chosen:02d}')
        self.assertEqual(choose([dict(reference_id='R11',causal_price_supported_contexts=4),
                                 dict(reference_id='R13',causal_price_supported_contexts=4)],[13,11]),11)
        with self.assertRaises(ValueError):choose(rows,[11,11])

    def test_duplicate_clients_do_not_change_unique_score(self):
        a=unique_contexts(np.array([[0,0,1],[0,1,1]]))
        b=unique_contexts(np.tile(np.array([[0,0,1],[0,1,1]]),(1,3)))
        np.testing.assert_array_equal(a[:,:2],b[:,:2])
        np.testing.assert_array_equal(3*a[:,2],b[:,2])

    def test_january_boundary_timezone_and_order(self):
        for times in [['2026-02-01T05:00Z'],['2026-01-06'],['2026-01-06T06:00Z','2026-01-06T05:00Z'],
                      ['2026-01-06T05:00Z']*2]:
            with self.assertRaises(ValueError):january_times(times)
        self.assertEqual(len(january_times(['2026-02-01T04:00Z'])),1) # January 31 New York

    def test_prefix_reader_and_label_member_isolation(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'source.npz'
            # Deliberately unreadable object member must never be decoded.
            np.savez_compressed(p,statistics=np.arange(24).reshape(6,2,2),y=np.array([object()]))
            np.testing.assert_array_equal(read_prefix(p,'statistics',2),np.arange(8).reshape(2,2,2))
            with self.assertRaises(ValueError):read_prefix(p,'y',1)

    def test_loader_reads_only_authorized_members(self):
        with tempfile.TemporaryDirectory() as td:
            p,b=Path(td)/'memory.npz',Path(td)/'bundle.npz'
            t=np.array(pd.date_range('2026-01-06T05:00Z',periods=192,freq='30min').astype(str),dtype='U25')
            np.savez_compressed(p,origins=np.zeros((192,1000),dtype=int),times=t,y=np.array([object()]))
            extra=np.array(['2026-02-01T05:00:00+00:00'])
            np.savez_compressed(b,times=np.concatenate((t,extra)),observation_cutoffs=np.concatenate((t,extra)),
                                statistics=np.concatenate((np.ones((192,142,2)),np.full((1,142,2),np.inf))))
            opened=[];original=zipfile.ZipFile.open
            def record(z,name,*a,**k):
                opened.append(str(name));return original(z,name,*a,**k)
            with patch.object(zipfile.ZipFile,'open',record):
                result=load_january(p,b,t.tolist(),tuple(range(142)))
            self.assertEqual(set(opened),{'origins.npy','times.npy','statistics.npy','observation_cutoffs.npy'})
            self.assertTrue(np.isfinite(result[3]).all())
            bad=t.copy();bad[-1]=extra[0]
            np.savez_compressed(p,origins=np.zeros((192,1000),dtype=int),times=bad)
            with self.assertRaisesRegex(ValueError,'January'):load_january(p,b,bad.tolist(),tuple(range(142)))

    def test_missing_zero_boundary_and_firsthop_separation(self):
        stats=np.tile([20.,5.],(1,142,1));stats[0,0]=[0.,0.];stats[0,4]=np.nan
        contexts=np.array([[0,0,7]])
        rows,supported,first,status=measure(self.geo,contexts,stats)
        self.assertTrue(supported[0,0]);self.assertEqual(status[0,1],0) # north outside raster
        self.assertEqual(status[0,7],1) # west unused cell
        self.assertTrue(supported[0,23]);self.assertFalse(first[0,23]) # R24 / Grid10 via Grid4
        for r in rows:
            self.assertEqual(r['causal_price_supported_contexts']+r['missing_price_reachable_contexts']+
                             r['boundary_absent_contexts']+r['unreachable_valid_contexts'],1)

    def test_all_grid_builder_masks_order_and_reachability(self):
        values=np.column_stack((np.arange(142,dtype=float),np.arange(142)/2));values[1]=np.nan
        for h in (1,2,3):
            for g in self.geo.topology.ids:
                c=self.build(h,g,values)
                self.assertEqual(c['state'].shape,(18*h,))
                for key in ['geographic_action_mask','causal_price_support_mask','utility_evaluable_action_mask']:
                    self.assertEqual(c[key].shape,(9,))
                reached,frontier={g},{g}
                for _ in range(h):
                    frontier={d for x in frontier for d in self.geo.topology.edges[x].values()}-reached
                    reached |= frontier
                for i,r in enumerate(c['layout']):
                    self.assertEqual((r['dr'],r['dc']),tuple(self.contract['ordered_offsets'][str(h)][i]))
                    self.assertEqual(r['reachable'],r['grid'] in reached)
                    if r['reachable']:
                        end=g
                        for a in r['path']:end=self.geo.topology.edges[end][a]
                        self.assertEqual(end,r['grid']);self.assertLessEqual(len(r['path']),h)
                        self.assertIn(r['next_grid'],{g,*self.geo.topology.edges[g].values()})
                    if r['observed']:
                        np.testing.assert_array_equal(c['raw'][i],values[r['grid']])
                        np.testing.assert_allclose(c['state'][2*i:2*i+2],values[r['grid']]/self.scale.bounds,rtol=1e-7)
                    else:
                        self.assertTrue(np.isnan(c['raw'][i]).all())
                        np.testing.assert_array_equal(c['state'][2*i:2*i+2],[0.,0.])

    def test_no_private_preference_and_deterministic_output(self):
        self.assertNotIn('pmin',inspect.signature(ConfigurableBuilder.build).parameters)
        before=np.random.get_state();a=self.build(3,61);b=self.build(3,61)
        self.assertFalse(any('pref' in k or 'pmin' in k for k in a))
        self.assertEqual(self.contract['private_features'],[])
        np.testing.assert_array_equal(a['state'],b['state'])
        self.assertEqual(a['source_identity'],b['source_identity'])
        after=np.random.get_state();np.testing.assert_array_equal(before[1],after[1]);self.assertEqual(before[2:],after[2:])

    def test_population_and_exclusion_reconciliation(self):
        p=pd.read_csv(OUT/'january_context_population.csv')
        self.assertEqual(p.client_record_multiplicity.sum(),192000)
        self.assertFalse(p.duplicated(['timestamp_utc','origin_grid']).any())
        january_times(p.groupby('slot_index').timestamp_utc.first().tolist())
        s=pd.read_csv(OUT/'all_reference_support.csv')
        total=s.causal_price_supported_contexts+s.missing_price_reachable_contexts+s.boundary_absent_contexts+s.unreachable_valid_contexts
        self.assertTrue((total==len(p)).all())
        a=pd.read_csv(OUT/'alternative_coverage.csv')
        self.assertTrue((a.delta_support_contexts_vs_recommended==a.gained_contexts_vs_recommended-a.lost_contexts_vs_recommended).all())

    def test_reject_unapproved_selection_and_duplicate_offsets(self):
        with self.assertRaises(ValueError):proposal_arrays(self.plan,12,27,self.geo.templates[3])
        offsets=self.contract['ordered_offsets']['2'].copy();offsets[-1]=offsets[0]
        with self.assertRaises(ValueError):OffsetSpecification(2,offsets,'test')


if __name__=='__main__': unittest.main()
