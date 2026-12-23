"""Bounded lifecycle fixtures; never launch a campaign or load old weights."""
import copy
import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from src.routing_study.core import ACTIONS, fingerprint
from src.routing_study.multihop_contract import PATH, BoundMembershipBuilder
from src.routing_study.multihop_candidate import PriceSnapshot
from src.routing_study.recording18_multihop import HISTORICAL, guards
from src.routing_study.recording18_campaign import state_digest
from src.routing_study.recording18_threehop import SHAPES, evaluate_frozen
from src.routing_study.checkpoint import atomic
from src.routing_study import recording18_full_client_preflight as new
from tests.test_recording18_multihop_geometry import actual_geometry

ROOT = Path(__file__).resolve().parents[1]
MEMBERSHIP = ROOT/'results_v2/routing_policy/recording_18_multihop_contract_v1/scientific_contract.json'


def contract():
    m=json.loads(MEMBERSHIP.read_text())
    c=dict(version=new.SCIENTIFIC_VERSION,status='PROPOSED_54D',campaign_authorized=False,
        architecture=[54,128,64,9],parameters=15881,action_order=list(ACTIONS),teacher_rule=HISTORICAL,
        path_rule=PATH,private_network_features=[],clients=1000,preference_counts=[500,250,250],
        batch_size=64,learning_rate=.001,intended_campaign_rounds=500,intended_campaign_seed=42,
        pilot_round_limit=1,pilot_initialization_seed=43,sampling_seed=42,privacy='NONPRIVATE',
        persistent_local_adam=True,membership_fingerprint=m['fingerprint'],
        ordered_offsets=m['ordered_offsets']['3'],ordered_reference_ids=m['ordered_reference_ids']['3'],
        normalization=m['normalization'],memory_digest='unit-memory-not-scientific-data')
    c['fingerprint']=fingerprint(c)
    return c,m


def binding():
    c,m=contract()
    return new.pilot_binding(c,m,{})


def terminal_fixture(a):
    """Typed synthetic boundary; no updates claimed for this test fixture."""
    s=a.state();values=copy.deepcopy(a.zero_optimizer);values[0]=np.int64(1)
    values[2]=np.full_like(values[2],.125)
    s.update(federation_rounds=1,optimizer_updates=1000,optimizers={i:values for i in range(1000)},
             orders=np.tile(np.arange(192),(1000,1)),cursor=64)
    return s


class FullClientPreflightTests(unittest.TestCase):
    def test_proposed_contract_and_exact_membership(self):
        c,m=contract();b=new.pilot_binding(c,m,{})
        self.assertEqual(b['execution_round_limit'],1)
        self.assertEqual(b['technical_round_limit'],2) # unchanged kernel ceiling, NOT execution limit
        self.assertEqual(b['ordered_offsets'][-1],[-1,3])
        for key,value in [('status','APPROVED'),('campaign_authorized',True),('teacher_rule','FIRST_MAX'),
                          ('architecture',[36,128,64,9]),('intended_campaign_seed',43)]:
            d=copy.deepcopy(c);d[key]=value;d.pop('fingerprint');d['fingerprint']=fingerprint(d)
            with self.assertRaises(ValueError):new.pilot_binding(d,m,{})
        d=copy.deepcopy(c);d['ordered_offsets'][10],d['ordered_offsets'][11]=d['ordered_offsets'][11],d['ordered_offsets'][10]
        d.pop('fingerprint');d['fingerprint']=fingerprint(d)
        with self.assertRaisesRegex(ValueError,'membership'):new.pilot_binding(d,m,{})

    def test_no_campaign_or_partial_client_binding(self):
        b=binding()
        for k,v in [('execution_role','CAMPAIGN'),('execution_round_limit',500),('technical_client_ids',[0,1,2]),
                    ('privacy','DP'),('persistent_adam',False),('pilot_weights_eligible_for_campaign',True)]:
            d=copy.deepcopy(b);d[k]=v
            with self.assertRaises(ValueError):new.validate_binding(d)

    def test_architecture_determinism_and_finite_gradient(self):
        a=new.FullClientPilot(binding());b=new.FullClientPilot(a.binding)
        self.assertEqual([w.shape for w in a.global_weights],SHAPES)
        self.assertEqual(a.model.count_params(),15881)
        self.assertEqual(state_digest(a.global_weights),state_digest(b.global_weights))
        seed42=new.initialization_digest(42)
        self.assertEqual(seed42,new.initialization_digest(42))
        self.assertNotEqual(seed42,state_digest(a.global_weights))
        x=np.ones((64,54),np.float32);m=np.ones((64,9),bool);m[:,8]=False
        loss,norm,sums=a.step(x,np.zeros(64,np.int32),m)
        self.assertTrue(np.isfinite(float(loss)));self.assertGreater(float(norm),0)
        self.assertTrue(np.isfinite(sums.numpy()).all())

    def test_one_round_stop_and_nonzero_restoration(self):
        a=new.FullClientPilot(binding());s=terminal_fixture(a);new.validate_state(s,a.binding)
        a.restore(s);self.assertEqual(state_digest(a.state()),state_digest(s))
        with self.assertRaisesRegex(ValueError,'HARD_STOP'):a.train_round(None,None,None)
        s['federation_rounds']=2;s['optimizer_updates']=2000
        with self.assertRaises(ValueError):new.validate_state(s,a.binding)

    def test_atomic_checkpoint_hash_identity_and_interchange(self):
        a=new.FullClientPilot(binding());b=a.binding
        with tempfile.TemporaryDirectory() as d:
            receipt=new.save(d,a,{})
            mode,p=new.recovery_mode(d,b,ROOT)
            self.assertEqual(mode,'RESUME_COMMITTED_INITIAL_STATE')
            a.rng.random(5);a.restore(p['state'])
            self.assertEqual(state_digest(a.state()),state_digest(p['state']))
            def interrupt(path,data):
                if Path(path).name=='current.json':raise OSError('Interrupted pointer')
                atomic(path,data)
            with patch('src.routing_study.recording18_threehop.atomic',interrupt):
                with self.assertRaises(OSError):new.save(d,a,{})
            self.assertEqual(new.load(d,b,ROOT)['identity'],fingerprint(b))
            for dimension in (18,36):
                bad=copy.deepcopy(b);bad['dimension']=dimension
                with self.assertRaises(ValueError):new.load(d,bad,ROOT)
            bad=copy.deepcopy(b);bad['proposed_scientific_fingerprint']='0'*64
            with self.assertRaises(ValueError):new.load(d,bad,ROOT)
            bad=copy.deepcopy(p['state']);bad['contract']='HISTORICAL_E7_CHECKPOINT'
            with self.assertRaises(ValueError):a.restore(bad)
            Path(d,receipt['file']).write_bytes(b'corrupt')
            with self.assertRaisesRegex(ValueError,'hash'):new.load(d,b,ROOT)

    def test_terminal_frozen_export_and_independent_responses(self):
        a=new.FullClientPilot(binding());s=terminal_fixture(a)
        with tempfile.TemporaryDirectory() as d:
            a.restore(s);new.save(d,a,{})
            mode,payload=new.recovery_mode(d,a.binding,ROOT);self.assertEqual(mode,'EVALUATION_ONLY')
            policy=new.FrozenFullClientPolicy(payload['state'],a.binding)
            self.assertFalse(hasattr(policy,'optimizer'));self.assertFalse(policy.model.trainable)
            g=actual_geometry();_,m=contract();builder=BoundMembershipBuilder(g,m,3)
            prices=np.column_stack((10+np.arange(142)/7,2+np.arange(142)/13))
            q=builder.build(61,PriceSnapshot(g.topology.ids,prices,'2026-02-16T05:00Z','2026-02-16T05:00Z',m['price_source']['sha256']))
            first=evaluate_frozen(policy,[q],['fixture'],['2026-02-16T05:00Z'])
            self.assertEqual(first['updates'],0);self.assertEqual(len(first['rows']),4)
            with patch.object(policy,'logits',return_value=np.zeros((1,9))):
                second=evaluate_frozen(policy,[q],['fixture'],['2026-02-16T05:00Z'])
            for x,y in zip(first['rows'],second['rows']):
                self.assertEqual([x[f'empirical_{j}'] for j in range(9)],[y[f'empirical_{j}'] for j in range(9)])
            self.assertEqual(state_digest(payload['state']),state_digest(s))

    def test_resource_guards_fail_closed(self):
        limits=dict(minimum_free_bytes=0,maximum_rss_bytes=2**60,maximum_output_bytes=2**60,maximum_worker_seconds=100)
        with tempfile.TemporaryDirectory() as d:
            guards(d,limits,time.monotonic())
            for key,value,reason in [('minimum_free_bytes',2**80,'DISK'),('maximum_rss_bytes',0,'RSS'),
                                     ('maximum_output_bytes',-1,'OUTPUT'),('maximum_worker_seconds',-1,'WALL')]:
                bad=dict(limits);bad[key]=value
                with self.assertRaisesRegex(RuntimeError,reason):guards(d,bad,time.monotonic())

    def test_strict_timestamp_export_and_protected_boundary(self):
        from src.routing_study.recording17_recovery import utc_strings
        from src.routing_study.offset_proposal import january_times
        stamps,ns=utc_strings(np.array(['2026-02-16T05:00:00+00:00'],dtype='U25'))
        self.assertEqual(len(ns),1);self.assertIn('2026-02-16',json.dumps(stamps.tolist()))
        with self.assertRaisesRegex(ValueError,'January'):january_times(['2026-03-17T05:00Z'])


if __name__=='__main__':unittest.main()
