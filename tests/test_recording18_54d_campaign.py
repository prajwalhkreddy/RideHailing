"""54D execution gates and pure frozen-export fixtures; no full-client rerun."""
import ast
import copy
import inspect
import json
import tempfile
import textwrap
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from src.routing_study.core import fingerprint
from src.routing_study import recording18_54d_campaign as model
from src.routing_study import recording18_threehop as prior
from src.routing_study import recording18_campaign as old_lifecycle
from src.routing_study.checkpoint import atomic,Ownership
from scripts import recording18_54d_campaign as runner
from scripts import recording18_36d_campaign as old_runner
from tests.test_recording18_multihop_geometry import actual_geometry
from src.routing_study.multihop_contract import BoundMembershipBuilder
from src.routing_study.multihop_candidate import PriceSnapshot


def contract():
    spec=runner.read(runner.PREFLIGHT/'proposed_54d_contract.json')
    c=dict(version=model.VERSION,status='APPROVED',campaign_authorized=True,
        approval='USER_APPROVED_54D_500_ROUNDS_2026_12_22',fingerprint=model.EXPECTED_SCIENTIFIC,specification=spec,
        resource_guards=spec['resource_guards'],memory_digest=spec['memory_digest'],execution_source_hashes={},
        recovery=dict(maximum_automatic_interrupt_recoveries=3))
    c['execution_fingerprint']=fingerprint(c);return c


def parsed(function):return ast.parse(textwrap.dedent(inspect.getsource(function))).body[0]


class Campaign54Tests(unittest.TestCase):
    def test_exact_approved_specification_and_checkpoint_role(self):
        c=contract();b=model.binding(c)
        self.assertEqual(b['scientific_fingerprint'],model.EXPECTED_SCIENTIFIC)
        self.assertEqual(b['dimension'],54);self.assertEqual(b['initialization_seed'],42)
        self.assertEqual(c['specification']['ordered_offsets'][-1],[-1,3])
        for role in ['FULL_CLIENT_PILOT','TECHNICAL_PILOT_ONLY']:
            with self.assertRaises(ValueError):model.binding(c,role=role)
        for key,value in [('dimension',36),('initialization_seed',43),('technical_round_limit',501),
                          ('scientific_fingerprint','0'*64),('teacher_rule','FIRST_MAX')]:
            bad=copy.deepcopy(b);bad[key]=value
            with self.assertRaises(ValueError):model.validate_binding(bad)
        c['specification']['ordered_offsets'][0]=[4,4]
        with self.assertRaises(ValueError):model.verify_contract(c)

    def test_numerical_client_loop_matches_validated_54d_verbatim(self):
        def loop(fn):
            return next(n for n in parsed(fn).body if isinstance(n,ast.For))
        self.assertEqual(ast.dump(loop(model.CampaignLearner.train_round)),ast.dump(loop(prior.ThreeHopLearner.train_round)))
        # These lifecycle functions are copied verbatim from the validated36D implementation.
        for name in ['commit','load','validate_state','recoverable_exit','state_digest']:
            self.assertEqual(ast.dump(parsed(getattr(model,name))),ast.dump(parsed(getattr(old_lifecycle,name))))
        for name in ['supervise','launch','materialize_commit','terminal_training_check']:
            self.assertEqual(ast.dump(parsed(getattr(runner,name))),ast.dump(parsed(getattr(old_runner,name))))

    def test_fresh_seed42_and_local_step_match_validated_kernel(self):
        a=model.CampaignLearner(model.binding(contract()))
        self.assertEqual(a.model.count_params(),15881)
        expected=runner.read(runner.PREFLIGHT/'full_client_pilot_validation.json')['proposed_seed42_initial_weight_digest']
        self.assertEqual(model.state_digest(a.global_weights),expected)
        membership=runner.read(runner.MEMBERSHIP/'scientific_contract.json')
        old=prior.ThreeHopLearner(prior.technical_binding(membership,{},[0],'unit'))
        old.model.set_weights(a.global_weights)
        x=np.arange(64*54,dtype=np.float32).reshape(64,54)/1000
        y=np.arange(64,dtype=np.int32)%8;m=np.ones((64,9),bool);m[:,8]=False
        result=a.step(x,y,m);previous=old.step(x,y,m)
        for one,two in zip(result,previous):np.testing.assert_array_equal(one.numpy(),two.numpy())
        for one,two in zip(a.model.get_weights(),old.model.get_weights()):np.testing.assert_array_equal(one,two)
        self.assertTrue(np.isfinite(float(result[0])));self.assertGreater(float(result[1]),0)

    def test_500_round_sampling_exact_and_boundary_cursor(self):
        from src.routing_study.recording17 import FixedMemoryLearner
        a=object.__new__(model.CampaignLearner);b=object.__new__(FixedMemoryLearner)
        for obj in [a,b]:obj.rng=np.random.default_rng(42);obj.orders=None;obj.cursor=0
        for n in range(1,501):
            np.testing.assert_array_equal(a.batches(1000,192),b.batches(1000,192))
            self.assertEqual(a.cursor,64*((n-1)%3+1))

    def test_atomic_recovery_and_historical_checkpoint_rejection(self):
        a=model.CampaignLearner(model.binding(contract()));b=a.binding
        with tempfile.TemporaryDirectory() as temp:
            initial=a.state();receipt=model.commit(temp,a,dict(history=[]))
            payload,_=model.load(temp,b,runner.ROOT)
            a.rng.random(20);a.restore(payload['state'])
            self.assertEqual(model.state_digest(a.state()),model.state_digest(initial))
            for old in ['RECORDING18_54D_TECHNICAL_PREFLIGHT_V1','RECORDING18_APPROVED_36D_HISTORICAL_TEACHER_CAMPAIGN_V1','E7']:
                bad=copy.deepcopy(initial);bad['contract']=old
                with self.assertRaises(ValueError):a.restore(bad)
            def interrupt(path,data):
                if Path(path).name=='current.json':raise OSError('Interrupted pointer')
                atomic(path,data)
            with patch('src.routing_study.recording18_54d_campaign.atomic',interrupt):
                with self.assertRaises(OSError):model.commit(temp,a,dict(history=[]))
            self.assertEqual(model.load(temp,b,runner.ROOT)[1],receipt)
            Path(temp,receipt['file']).write_bytes(b'corrupt')
            with self.assertRaisesRegex(ValueError,'hash'):model.load(temp,b,runner.ROOT)

    def terminal(self,a,n=500):
        s=a.state();values=copy.deepcopy(a.zero_optimizer);values[0]=np.asarray(n,dtype=values[0].dtype)
        values[2]=np.full_like(values[2],.1)
        s.update(federation_rounds=n,optimizer_updates=1000*n,optimizers={i:values for i in range(1000)},
            orders=np.tile(np.arange(192),(1000,1)),cursor=64*((n-1)%3+1))
        return s

    def test_hard_stop_full_adam_and_frozen_interface(self):
        a=model.CampaignLearner(model.binding(contract()));s=self.terminal(a)
        model.validate_state(s,a.binding);a.restore(s)
        self.assertEqual(model.state_digest(a.state()),model.state_digest(s))
        with self.assertRaisesRegex(ValueError,'HARD_STOP'):a.train_round(None,None,None)
        frozen=model.FrozenPolicy(s,a.binding);self.assertFalse(hasattr(frozen,'optimizer'))
        self.assertFalse(frozen.model.trainable)
        with self.assertRaises(ValueError):model.FrozenPolicy(self.terminal(a,499),a.binding)
        bad=copy.deepcopy(s);bad['cursor']=192
        with self.assertRaisesRegex(ValueError,'cursor'):model.validate_state(bad,a.binding)

    def test_frozen_export_masks_private_responses_and_serialization(self):
        g=actual_geometry();membership=runner.read(runner.MEMBERSHIP/'scientific_contract.json')
        builder=BoundMembershipBuilder(g,membership,3)
        values=np.column_stack((10+np.arange(142)/7,2+np.arange(142)/13))
        contexts=[builder.build(origin,PriceSnapshot(g.topology.ids,values,'2026-02-16T05:00Z','2026-02-16T05:00Z',membership['price_source']['sha256'])) for origin in [0,61,141]]
        ids=['one','two','three'];times=np.array(['2026-02-16T05:00:00+00:00']*3,dtype='U25')
        z=np.arange(27,dtype=float).reshape(3,9)/10
        first,p,m=runner.evaluate_logits_54(contexts,z,ids,times)
        second,_,_=runner.evaluate_logits_54(contexts,-z,ids,times)
        self.assertEqual(len(first['rows']),12);self.assertEqual(len(first['classes']),36)
        self.assertEqual(len(first['confusions']),324);self.assertTrue((p[~m]==0).all())
        np.testing.assert_allclose(p.sum(1),1)
        for a,b in zip(first['rows'],second['rows']):
            self.assertEqual([a[f'empirical_{i}'] for i in range(9)],[b[f'empirical_{i}'] for i in range(9)])
            self.assertEqual(a['teacher_target_u1'],b['teacher_target_u1'])
            self.assertEqual(sum(a[f'response_count_{i}'] for i in range(9)),1000)
        json.dumps(first,allow_nan=False)
        with tempfile.TemporaryDirectory() as temp:
            runner.table(Path(temp)/'responses.csv',first['rows']);runner.js(Path(temp)/'summary.json',first['summaries'])
            self.assertTrue((Path(temp)/'responses.csv').is_file())

    def test_supervisor_recoverable_signal_then_complete(self):
        c=contract();calls=[]
        with tempfile.TemporaryDirectory() as temp,patch.object(runner,'OUT',Path(temp)):
            class Child:
                def __init__(self,cmd,**kwargs):calls.append(cmd);self.pid=400+len(calls)
                def wait(self):
                    if len(calls)==1:
                        Path(temp,'checkpoints').mkdir();runner.js(Path(temp,'checkpoints/current.json'),{})
                        runner.js(Path(temp,'training_status.json'),dict(status='CAMPAIGN_RUNNING'))
                        return -15
                    runner.js(Path(temp,'final_validation.json'),dict(status='COMPLETE_VALIDATED',scientific_fingerprint=c['fingerprint'],artifacts={}))
                    runner.js(Path(temp,'training_status.json'),dict(final_validation_sha256=runner.sha(Path(temp,'final_validation.json'))))
                    return 0
            with patch.object(runner,'launch_gate',return_value=c),patch.object(runner.subprocess,'Popen',Child),\
                 patch.object(runner,'load',return_value=({},dict(round=7,optimizer_updates=7000,presentations=448000))),\
                 patch.object(runner,'guards',return_value={}):runner.supervise()
            self.assertEqual(len(calls),2);self.assertNotIn('--resume',calls[0]);self.assertIn('--resume',calls[1])
            self.assertEqual(runner.read(Path(temp,'supervisor_status.json'))['status'],'COMPLETE_VALIDATED')

    def test_scientific_failure_stops_and_exclusive_ownership(self):
        c=contract();calls=[]
        with tempfile.TemporaryDirectory() as temp,patch.object(runner,'OUT',Path(temp)):
            class Child:
                pid=123
                def __init__(self,cmd,**kwargs):calls.append(cmd)
                def wait(self):return 1
            with patch.object(runner,'launch_gate',return_value=c),patch.object(runner.subprocess,'Popen',Child):
                with self.assertRaisesRegex(RuntimeError,'recovery forbidden'):runner.supervise()
            self.assertEqual(len(calls),1)
            with Ownership(Path(temp)/'lock'):
                with self.assertRaises(RuntimeError):
                    with Ownership(Path(temp)/'lock'):pass

    def test_optional_comparison_failure_preserves_primary(self):
        with tempfile.TemporaryDirectory() as temp,patch.object(runner,'OUT',Path(temp)):
            runner.js(Path(temp)/'final_validation.json',dict(status='COMPLETE_VALIDATED'))
            runner.js(Path(temp)/'supervisor_status.json',dict(started_unix=0))
            original=Path(temp,'final_validation.json').read_bytes()
            with patch.object(runner,'guards',return_value={}),patch.object(runner,'compare_saved',side_effect=ValueError('fixture export')):
                runner.optional_comparison(contract())
            self.assertEqual(Path(temp,'final_validation.json').read_bytes(),original)
            self.assertEqual(runner.read(Path(temp,'comparison_status.json'))['status'],'COMPARISON_BLOCKED_PRIMARY_54D_PRESERVED')


if __name__=='__main__':unittest.main()
