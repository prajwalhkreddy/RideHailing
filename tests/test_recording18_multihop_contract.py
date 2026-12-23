"""Static scientific contract tests; no model/optimizer construction."""
import copy
import inspect
import json
from pathlib import Path
import unittest
import numpy as np

from src.routing_study.core import ACTIONS, fingerprint
from src.routing_study.multihop_contract import (
    BoundMembershipBuilder, proposed_utility_decision, verify_contract,
    checkpoint_binding, validate_checkpoint_binding, require_training_approval)
from src.routing_study.multihop_candidate import PriceSnapshot
from src.routing_study.multihop_dimensions import architecture
from tests.test_recording18_multihop_geometry import actual_geometry

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results_v2/routing_policy/recording_18_multihop_contract_v1'


class ContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c=json.loads((OUT/'scientific_contract.json').read_text());cls.g=actual_geometry()
        cls.builders={h:BoundMembershipBuilder(cls.g,cls.c,h) for h in (1,2,3)}

    def snapshot(self, values=None, digest=None):
        if values is None:values=np.tile([20.,5.],(142,1))
        return PriceSnapshot(self.g.topology.ids,values,'2026-01-06T05:00Z','2026-01-06T05:00Z',
                             digest or self.c['price_source']['sha256'])

    def build(self,h=2,origin=61,values=None):
        return self.builders[h].build(origin,self.snapshot(values))

    def test_exact_confirmed_proposal_arrays(self):
        p=json.loads((ROOT/'results_v2/routing_policy/recording_18_multihop_offset_proposal_v1/proposal_contract.json').read_text())
        for name in ['ordered_offsets','ordered_reference_ids']:
            self.assertEqual(self.c[name],p[name])
        self.assertEqual(self.c['membership_status'],'CONFIRMED')
        for h in (1,2,3):
            a=self.c['ordered_offsets'][str(h)]
            self.assertEqual(len(set(map(tuple,a))),9*h)
            self.assertTrue(all(max(map(abs,r))<=h for r in a))
        self.assertEqual(self.c['ordered_reference_ids']['2'][-1],'R13')
        self.assertEqual(self.c['ordered_reference_ids']['3'][-1],'R36')

    def test_dimensions_and_architecture_counts_without_models(self):
        for h,p in [(1,11273),(2,13577),(3,15881)]:
            self.assertEqual(architecture(h)['parameter_count'],p)
            self.assertEqual(self.build(h)['state'].shape,(18*h,))
        self.assertEqual(self.c['network']['2']['hidden'],[128,64])

    def test_utility_first_max_is_destination_order_not_path_priority(self):
        c=self.build();by_position={r['position']:r for r in c['layout']}
        r14=by_position[10];r13=by_position[17]
        self.assertTrue(r14['reachable'] and r13['reachable'])
        values=np.tile([0.,1.],(142,1));values[r14['grid']]=[20.,1.];values[r13['grid']]=[20.,1.]
        d=proposed_utility_decision(self.build(values=values),20.)
        self.assertEqual(d['selected_position'],10)
        self.assertEqual(d['target_grid'],r14['grid'])
        self.assertEqual(d['historical_tie_target'],r13['grid'])
        self.assertEqual((d['action'],d['historical_tie_action']),(2,1))

    def test_first_max_all_tied_stays_and_zero_sd_floor(self):
        values=np.tile([20.,0.],(142,1))
        for h in (1,2,3):
            d=proposed_utility_decision(self.build(h,values=values),20.)
            self.assertEqual(d['target_u1'],.5);self.assertEqual(d['action'],0)
            self.assertEqual(d['selected_position'],0)

    def test_exact_max_without_rounding_or_epsilon_ties(self):
        values=np.tile([20.,5.],(142,1));c=self.build(1)
        north=c['layout'][1]['grid'];values[north,0]=20.+1e-10
        d=proposed_utility_decision(self.build(1,values=values),20.)
        self.assertEqual(d['action'],1);self.assertGreater(d['target_u1'],.5)

    def test_target_and_firsthop_support_required_without_rerouting(self):
        c=self.build(origin=0)
        r=next(r for r in c['layout'] if r['reachable'] and len(r['path'])==2 and r['next_grid']!=r['grid'])
        values=np.tile([20.,5.],(142,1));values[r['next_grid']]=np.nan
        d=proposed_utility_decision(self.build(origin=0,values=values),20.)
        target=next(x for x in d['candidates'] if x['position']==r['position'])
        self.assertIsNotNone(target['target_u1']);self.assertFalse(target['eligible'])
        self.assertEqual(target['path'],r['path'])

    def test_missing_target_is_not_an_observed_zero(self):
        values=np.tile([20.,5.],(142,1));values[61]=np.nan
        c=self.build(values=values);d=proposed_utility_decision(c,20.)
        self.assertIsNone(d['candidates'][0]['target_u1'])
        self.assertFalse(d['candidates'][0]['eligible'])
        self.assertTrue(np.isnan(c['raw'][0]).all());np.testing.assert_array_equal(c['state'][:2],[0.,0.])

    def test_no_fabricated_empty_support_label(self):
        with self.assertRaisesRegex(ValueError,'NO_UTILITY'):
            proposed_utility_decision(self.build(values=np.full((142,2),np.nan)),20.)

    def test_immediate_actions_masks_do_not_expand(self):
        a=self.build(1)
        for h in (2,3):
            b=self.build(h)
            for key in ['geographic_action_mask','causal_price_support_mask','utility_evaluable_action_mask']:
                np.testing.assert_array_equal(a[key],b[key]);self.assertEqual(b[key].shape,(9,))
            d=proposed_utility_decision(b,20.)
            self.assertIn(d['next_grid'],{61,*self.g.topology.edges[61].values()})
        self.assertEqual(tuple(self.c['action_order']),ACTIONS)

    def test_raw_utility_independent_of_normalized_inputs(self):
        c=self.build();d=proposed_utility_decision(c,20.)
        modified=copy.deepcopy(c);modified['state'][:]=999.
        self.assertEqual(proposed_utility_decision(modified,20.),d)

    def test_private_preferences_do_not_enter_or_mutate_public_state(self):
        self.assertNotIn('pmin',inspect.signature(BoundMembershipBuilder.build).parameters)
        c=self.build();raw=c['raw'].copy();state=c['state'].copy();rng=np.random.get_state()
        a=proposed_utility_decision(c,10.);b=proposed_utility_decision(c,30.)
        self.assertNotEqual(a['target_u1'],b['target_u1'])
        np.testing.assert_array_equal(c['raw'],raw);np.testing.assert_array_equal(c['state'],state)
        self.assertFalse(any('pmin' in k or 'pref' in k for k in c))
        self.assertEqual(self.c['private_network_features'],[])
        np.testing.assert_array_equal(np.random.get_state()[1],rng[1])
        self.assertEqual(proposed_utility_decision(c,10.),a)

    def test_price_source_binding_rejection(self):
        with self.assertRaisesRegex(ValueError,'price source'):
            self.builders[2].build(61,self.snapshot(digest='b'*64))

    def test_contract_fingerprint_rejection_and_training_gate(self):
        self.assertEqual(verify_contract(self.c),self.c['fingerprint'])
        c=copy.deepcopy(self.c);c['ordered_offsets']['2'][-1]=[2,1]
        with self.assertRaisesRegex(ValueError,'fingerprint'):verify_contract(c)
        with self.assertRaisesRegex(ValueError,'TRAINING_BLOCKED'):require_training_approval(self.c)
        c=copy.deepcopy(self.c);c['training_authorized']=True;c.pop('fingerprint');c['fingerprint']=fingerprint(c)
        with self.assertRaisesRegex(ValueError,'cannot authorize'):verify_contract(c)

    def test_checkpoint_metadata_identity_without_loading_weights(self):
        m=checkpoint_binding(self.c,2);validate_checkpoint_binding(copy.deepcopy(m),self.c,2)
        for k,v in [('input_dimension',18),('utility_tie','OLD_TIE'),('normalization_sha256','b'*64),('actions',list(reversed(ACTIONS)))]:
            changed=copy.deepcopy(m);changed[k]=v
            with self.assertRaisesRegex(ValueError,'Incompatible'):validate_checkpoint_binding(changed,self.c,2)
        with self.assertRaises(ValueError):validate_checkpoint_binding(checkpoint_binding(self.c,1),self.c,2)
        with self.assertRaises(ValueError):validate_checkpoint_binding({'contract':'RECORDING17_ROUTING_Y_EQ19_V1'},self.c,2)

    def test_e7_protocol_match_and_explicit_nonlaunchable_configuration(self):
        c=json.loads((OUT/'experiment_36d_config.json').read_text())
        e7=json.loads((ROOT/c['E7_protocol_source']).read_text())
        for k,v in c['matched_E7_protocol'].items():self.assertEqual(v,e7[k])
        self.assertEqual(c['dimension'],36);self.assertEqual(c['parameter_count'],13577)
        self.assertEqual(c['population']['expected_optimizer_updates'],500000)
        self.assertEqual(c['population']['expected_presentations'],32000000)
        self.assertFalse(c['training_authorized']);self.assertIsNone(c['launch_command'])
        self.assertFalse(c['checkpoint_restoration_validated'])
        self.assertEqual(c['scientific_contract_fingerprint'],self.c['fingerprint'])

    def test_original_january_label_verification_complete(self):
        v=json.loads((OUT/'january_source_validation.json').read_text())
        self.assertEqual(v['status'],'PASS');self.assertEqual(v['exact_saved_onehop_labels_matched'],192000)
        self.assertEqual(v['per_hop_summary'][0]['expanded_vs_saved_onehop_action_changes'],0)
        self.assertFalse(v['new_training_memories_written']);self.assertFalse(v['development_contexts_read'])


if __name__=='__main__':unittest.main()
