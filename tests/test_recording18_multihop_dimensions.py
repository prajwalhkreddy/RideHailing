"""Explicit arbitrary test layouts below are NOT scientific offset proposals."""
import inspect
import unittest
import numpy as np
from src.routing_study.core import OFFSETS
from src.routing_study.multihop_candidate import public_state, candidate_teacher
from src.routing_study.multihop_dimensions import (
    OffsetSpecification,PathRule,ConfigurableBuilder,architecture,static_teacher,require_training_contract)
from tests.test_recording18_multihop_geometry import actual_geometry,snapshot
from src.routing_study.multihop_candidate import FrozenScale

# Hand-authored noncanonical permutations solely to detect indexing/count bugs.
# They are never exported as selected or proposed scientific layouts.
FIXTURE18=((2,2),(0,0),(-1,0),(-1,1),(0,1),(1,1),(1,0),(1,-1),(0,-1),(-1,-1),
           (-2,0),(0,2),(2,0),(0,-2),(-2,-2),(-2,2),(2,-2),(2,1))
FIXTURE27=((3,3),(0,0),(-1,0),(-1,1),(0,1),(1,1),(1,0),(1,-1),(0,-1),(-1,-1),
           (-3,-3),(-3,0),(-3,3),(0,-3),(0,3),(3,-3),(3,0),(-2,-2),(-2,0),(-2,2),
           (0,-2),(0,2),(2,-2),(2,0),(2,2),(2,1),(2,-3))
LEX=PathRule('HISTORICAL_FEWEST_EDGES_LEXICOGRAPHIC','historical candidate, not new approval')
TIE='HISTORICAL_MAX_U1_SHORTEST_LEXICOGRAPHIC'


class DimensionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.geo=actual_geometry()
        cls.scale=FrozenScale((100.,50.),'2026-01-17T12:30Z','b'*64)

    def spec(self,h=2,offsets=None):
        return OffsetSpecification(h,offsets if offsets is not None else {1:OFFSETS,2:FIXTURE18,3:FIXTURE27}[h],
                                   'UNIT_TEST_FIXTURE_ONLY_NOT_SCIENTIFIC_SELECTION')

    def build(self,h=2,g=0,values=None,spec=None,rule=LEX):
        return ConfigurableBuilder(self.geo,spec or self.spec(h),path_rule=rule).build(g,snapshot(self.geo,values),self.scale)

    def test_selected_architecture_not_old_widths(self):
        for h,n,p in [(1,18,11273),(2,36,13577),(3,54,15881)]:
            c=architecture(h)
            self.assertEqual((c['input'],c['hidden'],c['output_logits']),(n,[128,64],9))
            self.assertEqual(c['parameter_count'],p)
            self.assertEqual(c['masked_softmax_count'],1)
            self.assertEqual(self.build(h)['state'].shape,(n,))

    def test_explicit_order_and_mean_sd_interleaving(self):
        values=np.column_stack((np.arange(142)+1,np.arange(142)/2))
        for h in (2,3):
            c=self.build(h,g=61,values=values)
            for i,(dr,dc) in enumerate(self.spec(h).ordered_offsets):
                r=c['layout'][i];self.assertEqual((r['dr'],r['dc']),(dr,dc))
                if r['observed']:
                    np.testing.assert_array_equal(c['raw'][i],values[r['grid']])
                    np.testing.assert_allclose(c['state'][2*i:2*i+2],values[r['grid']]/self.scale.bounds,rtol=1e-7)

    def test_no_automatic_subset_or_padding(self):
        for values in (None,FIXTURE18[:-1],FIXTURE18+((1,2),),self.geo.templates[2]):
            with self.assertRaises(ValueError):OffsetSpecification(2,values,'test')
        with self.assertRaises(ValueError):OffsetSpecification(3,self.geo.templates[3],'test')
        with self.assertRaises(ValueError):ConfigurableBuilder(self.geo,None,path_rule=LEX)

    def test_duplicate_noninteger_and_out_of_radius_rejected(self):
        for pair in [(0,0),(3,0),(True,0),(1.5,0),(0,0,0)]:
            a=list(FIXTURE18);a[0]=pair
            with self.assertRaises(ValueError):self.spec(offsets=a)
        for h in [True,2.5,4]:
            with self.assertRaises(ValueError):architecture(h)

    def test_firstnine_feature_positions_not_action_assumption(self):
        c=self.build(2)
        self.assertEqual((c['layout'][0]['dr'],c['layout'][0]['dc']),(2,2))
        old=public_state(self.geo,0,2,snapshot(self.geo),self.scale)
        for name in ['geographic_action_mask','causal_price_support_mask','utility_evaluable_action_mask']:
            np.testing.assert_array_equal(c[name],old[name])
        np.testing.assert_array_equal(c['physical_raw'],old['raw'][:9])

    def test_all_grid_boundaries_and_missing_masks(self):
        for h in (1,2,3):
            for g in self.geo.topology.ids:
                c=self.build(h,g=g)
                present=[r['grid'] for r in c['layout'] if r['exists']]
                self.assertEqual(len(present),len(set(present)))
                for r,raw in zip(c['layout'],c['raw']):
                    if r['observed']:
                        self.assertTrue(np.isfinite(raw).all())
                    else:
                        self.assertTrue(np.isnan(raw).all())
                    if r['reachable']:
                        self.assertIn(r['next_grid'],{g,*self.geo.topology.edges[g].values()})

    def test_zero_observation_and_missing_are_distinct(self):
        v=np.tile([20.,5.],(142,1));v[0]=[0,0];v[1]=np.nan
        c=self.build(values=v)
        zero=next(r for r in c['layout'] if r['grid']==0)
        missing=next(r for r in c['layout'] if r['grid']==1)
        self.assertTrue(zero['observed']);self.assertFalse(missing['observed'])
        self.assertTrue(c['geographic_action_mask'][3]);self.assertFalse(c['utility_evaluable_action_mask'][3])

    def test_unrepresented_immediate_grid_never_added_to_network(self):
        a=list(FIXTURE18);a[a.index((0,0))]=(-2,-1)
        c=self.build(spec=self.spec(offsets=a))
        self.assertFalse(any(r['grid']==0 for r in c['layout']))
        self.assertEqual(c['state'].shape,(36,))
        self.assertTrue(c['utility_evaluable_action_mask'][0])
        d=static_teacher(c,20,tie_rule=TIE)
        self.assertNotEqual(d['target_grid'],0)

    def test_path_rule_mandatory(self):
        with self.assertRaisesRegex(ValueError,'PATH_RULE_REQUIRED'):ConfigurableBuilder(self.geo,self.spec(),path_rule=None)
        with self.assertRaises(ValueError):PathRule('automatic','test')
        with self.assertRaises(ValueError):PathRule('UNIQUE_SHORTEST_ONLY','')

    def test_unique_shortest_does_not_resolve_equal_paths(self):
        rule=PathRule('UNIQUE_SHORTEST_ONLY','strict ambiguity rejection fixture')
        self.assertEqual(rule.resolve(self.geo,0,1,2),(3,))
        self.assertEqual(rule.resolve(self.geo,0,0,2),())
        with self.assertRaisesRegex(ValueError,'AMBIGUOUS_SHORTEST_PATH'):rule.resolve(self.geo,0,10,2)
        with self.assertRaisesRegex(ValueError,'AMBIGUOUS_SHORTEST_PATH'):self.build(rule=rule)

    def test_explicit_alternative_path_is_respected(self):
        rule=PathRule('EXPLICIT_GRAPH_PATHS','test-only externally supplied choice',((0,10,(5,4)),))
        self.assertEqual(rule.resolve(self.geo,0,10,2),(5,4))
        self.assertEqual(LEX.resolve(self.geo,0,10,2),(4,5))
        # Supply the complete relevant table to the builder, changing only this path.
        paths=self.geo.topology.paths(0,2)
        entries=tuple((0,g,(5,4) if g==10 else p) for g,p in paths.items())
        c=self.build(rule=PathRule('EXPLICIT_GRAPH_PATHS','test-only full table',entries))
        r=next(r for r in c['layout'] if r['grid']==10)
        self.assertEqual((r['path'],r['next_grid'],r['first_action']),((5,4),3,5))

    def test_invalid_or_missing_explicit_path_rejected(self):
        with self.assertRaisesRegex(ValueError,'EXPLICIT_PATH_REQUIRED'):PathRule('EXPLICIT_GRAPH_PATHS','test').resolve(self.geo,0,10,2)
        for path in [(1,5),(3,3),(4,5,1),(3,7)]:
            with self.assertRaises(ValueError):PathRule('EXPLICIT_GRAPH_PATHS','test',((0,10,path),)).resolve(self.geo,0,10,2)
        with self.assertRaises(ValueError):PathRule('EXPLICIT_GRAPH_PATHS','test',((0,10,(4,5)),(0,10,(5,4))))
        with self.assertRaises(ValueError):PathRule('UNIQUE_SHORTEST_ONLY','test',((0,10,(4,5)),))

    def test_teacher_ties_are_explicit(self):
        c=self.build()
        with self.assertRaises(ValueError):static_teacher(c,20,tie_rule=None)
        with self.assertRaisesRegex(ValueError,'AMBIGUOUS_TARGET_UTILITY'):static_teacher(c,20,tie_rule='REJECT_EXACT_UTILITY_TIES')
        self.assertEqual(static_teacher(c,20,tie_rule=TIE)['candidate_label'],0)

    def test_raw_u1_invariant_and_private_preference_exclusion(self):
        v=np.tile([10.,10.],(142,1));v[0]=[20,1]
        c=self.build(values=v);state=c['state'].copy()
        lo=static_teacher(c,5,tie_rule=TIE);hi=static_teacher(c,25,tie_rule=TIE)
        self.assertNotEqual(lo['candidate_label'],hi['candidate_label'])
        np.testing.assert_array_equal(c['state'],state)
        self.assertNotIn('pmin',inspect.signature(ConfigurableBuilder.build).parameters)
        self.assertFalse(any('pmin' in x or 'preference' in x for x in c))
        old=candidate_teacher(public_state(self.geo,0,1,snapshot(self.geo,v),self.scale),25)
        current=static_teacher(self.build(1,values=v),25,tie_rule=TIE)
        self.assertEqual(current['target_u1'],old['target_u1'])

    def test_target_firsthop_price_support_and_distinct_utility(self):
        v=np.tile([10.,5.],(142,1));v[10]=[30,5]
        d=static_teacher(self.build(values=v),20,tie_rule=TIE)
        self.assertEqual(d['target_grid'],10);self.assertEqual(d['next_grid'],4)
        self.assertGreater(d['target_u1'],d['executed_first_hop_u1'])
        v[4]=np.nan;d=static_teacher(self.build(values=v),20,tie_rule=TIE)
        target=next(r for r in d['candidates'] if r['grid']==10)
        self.assertFalse(target['eligible_target'])
        self.assertEqual(target['path'],(4,5))

    def test_empty_prices_no_fallback(self):
        c=self.build(values=np.full((142,2),np.nan))
        with self.assertRaisesRegex(ValueError,'NO_REPRESENTED'):static_teacher(c,20,tie_rule=TIE)

    def test_identity_and_rng_reproduction(self):
        before=np.random.get_state();a=self.build();b=self.build()
        np.testing.assert_array_equal(a['state'],b['state']);self.assertEqual(a['source_identity'],b['source_identity'])
        x=list(FIXTURE18);x[0],x[1]=x[1],x[0]
        c=self.build(spec=self.spec(offsets=x))
        self.assertNotEqual(a['builder_identity'],c['builder_identity'])
        self.assertNotEqual(LEX.contract(),PathRule('UNIQUE_SHORTEST_ONLY','test').contract())
        after=np.random.get_state();np.testing.assert_array_equal(before[1],after[1]);self.assertEqual(before[2:],after[2:])

    def test_onehop_historical_identity(self):
        c=self.build(1);old=public_state(self.geo,0,1,snapshot(self.geo),self.scale)
        np.testing.assert_array_equal(c['state'],old['state'])
        a=static_teacher(c,20,tie_rule=TIE);b=candidate_teacher(old,20)
        self.assertEqual((a['candidate_label'],a['target_grid']),(b['candidate_label'],b['target_grid']))
        with self.assertRaises(ValueError):self.spec(1,tuple(reversed(OFFSETS)))

    def test_training_gate_dimensions_not_approval(self):
        with self.assertRaisesRegex(ValueError,'offsets'):require_training_contract()


if __name__=='__main__':unittest.main()
