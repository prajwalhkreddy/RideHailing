"""Approved lifecycle fixtures; no campaign updates or historical model loading."""
import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from src.routing_study.core import ACTIONS,fingerprint
from src.routing_study.multihop_contract import PATH
from src.routing_study.recording18_multihop import HISTORICAL,SHAPES
from src.routing_study.recording18_campaign import (VERSION,binding,validate_binding,validate_state,
    CampaignLearner,FrozenPolicy,commit,load,state_digest,recoverable_exit)
from src.routing_study.checkpoint import atomic,Ownership
from scripts import recording18_36d_campaign as runner


def contract():
    c=dict(version=VERSION,approval='USER_APPROVED_HISTORICAL_TIE_2026_12_22',architecture=[36,128,64,9],
        teacher_rule=HISTORICAL,action_order=list(ACTIONS),path_rule=PATH,selected_positions=18,
        private_network_features=[],clients=1000,rounds=500,batch_size=64,learning_rate=.001,seed=42,
        membership_fingerprint='unit-membership',geometry_identity='unit-geometry',memory_digest='unit-memory',
        execution_source_hashes={})
    c['fingerprint']=fingerprint(c);return c


class CampaignTests(unittest.TestCase):
    def test_approved_binding_limits_and_pilot_separation(self):
        c=contract();a=binding(c,role='CAMPAIGN');p=binding(c,role='FULL_CLIENT_PILOT')
        self.assertEqual((a['technical_round_limit'],a['initialization_seed'],a['sampling_seed']),(500,42,42))
        self.assertEqual((p['technical_round_limit'],p['initialization_seed'],p['sampling_seed']),(1,43,42))
        self.assertNotEqual(fingerprint(a),fingerprint(p))
        for key,value in [('dimension',18),('teacher_rule','FIRST_MAX'),('clients',3),('convention_status','PROPOSED'),
                          ('technical_round_limit',501),('sampling_seed',43),('path_rule','other')]:
            changed=copy.deepcopy(a);changed[key]=value
            with self.assertRaises(ValueError):validate_binding(changed)
        c['seed']=43
        with self.assertRaises(ValueError):binding(c,role='CAMPAIGN')

    def test_architecture_seed_and_finite_real_gradient_step(self):
        a=CampaignLearner(binding(contract(),role='CAMPAIGN'));b=CampaignLearner(a.binding)
        self.assertEqual(a.model.count_params(),13577);self.assertEqual([w.shape for w in a.global_weights],SHAPES)
        self.assertEqual(state_digest(a.global_weights),state_digest(b.global_weights))
        x=np.ones((64,36),np.float32);m=np.ones((64,9),bool);m[:,8]=False;y=np.zeros(64,np.int32)
        loss,norm,classes=a.step(x,y,m)
        self.assertTrue(np.isfinite(float(loss)) and np.isfinite(float(norm)))
        self.assertGreater(float(norm),0);self.assertEqual(int(a.optimizer.iterations),1)
        from src.routing_study.distribution_validation import masked_log_softmax
        p=np.exp(masked_log_softmax(a.model(x).numpy(),m));self.assertTrue((p[:,8]==0).all())
        np.testing.assert_allclose(p.sum(1),1)

    def test_all_500_sampling_rounds_equal_e7(self):
        from src.routing_study.recording17 import FixedMemoryLearner
        a=object.__new__(CampaignLearner);b=object.__new__(FixedMemoryLearner)
        for obj in (a,b):obj.rng=np.random.default_rng(42);obj.orders=None;obj.cursor=0
        for _ in range(500):np.testing.assert_array_equal(a.batches(1000,192),b.batches(1000,192))

    def test_checkpoint_atomic_recovery_rng_and_mismatch(self):
        b=binding(contract(),role='CAMPAIGN');a=CampaignLearner(b)
        with tempfile.TemporaryDirectory() as temp:
            initial=a.state();receipt=commit(temp,a,dict(history=[]))
            payload,r=load(temp,b,runner.ROOT);self.assertEqual(receipt,r)
            a.rng.random(20);restored=CampaignLearner(b);restored.restore(payload['state'])
            self.assertEqual(state_digest(initial),state_digest(restored.state()))
            changed=copy.deepcopy(b);changed['scientific_fingerprint']='wrong'
            with self.assertRaises(ValueError):load(temp,changed,runner.ROOT)
            with self.assertRaises(ValueError):load(temp,binding(contract(),role='FULL_CLIENT_PILOT'),runner.ROOT)
            bad=copy.deepcopy(initial);bad['global_weights'][0]=np.zeros((18,128),np.float32)
            with self.assertRaises(ValueError):validate_state(bad,b)
            def interrupt(path,data):
                if Path(path).name=='current.json':raise OSError('Interrupted commit pointer')
                atomic(path,data)
            with patch('src.routing_study.recording18_campaign.atomic',interrupt):
                with self.assertRaises(OSError):commit(temp,restored,dict(history=[]))
            self.assertEqual(load(temp,b,runner.ROOT)[1],r)
            commit(temp,restored,dict(history=[]))
            Path(temp,receipt['file']).write_bytes(b'corrupt')
            with self.assertRaisesRegex(ValueError,'hash'):load(temp,b,runner.ROOT)

    def test_nonzero_adam_cursor_round500_and_hard_stop(self):
        b=binding(contract(),role='CAMPAIGN');a=CampaignLearner(b);s=a.state()
        # Typed boundary fixture, not generated scientific evidence or updates.
        values=copy.deepcopy(a.zero_optimizer);values[0]=np.int64(500)
        s.update(federation_rounds=500,optimizer_updates=500000,
            optimizers={i:values for i in range(1000)},orders=np.tile(np.arange(192),(1000,1)),cursor=128)
        validate_state(s,b);a.restore(s)
        with self.assertRaisesRegex(ValueError,'HARD_STOP'):
            a.train_round(np.zeros((192,1000,36),np.float32),None,None)
        frozen=FrozenPolicy(s,b);self.assertFalse(hasattr(frozen,'optimizer'))
        self.assertFalse(frozen.model.trainable)
        s['cursor']=192
        with self.assertRaisesRegex(ValueError,'cursor'):validate_state(s,b)

    def test_reporting_repair_exact_and_conflicts_fail(self):
        record=dict(round=1,participants=1000,optimizer_updates=1000,presentations=64000,mean_local_ce=1.5,std_local_ce=.1)
        e=dict(history=[record],clients=[dict(client_id=i,examples=64) for i in range(1000)],
               indices=np.tile(np.arange(64),(1000,1)))
        p=dict(state=dict(binding=dict(scientific_fingerprint='test')),evidence=e)
        r=dict(round=1,optimizer_updates=1000,presentations=64000)
        with tempfile.TemporaryDirectory() as tmp,patch.object(runner,'OUT',Path(tmp)):
            runner.materialize_commit(p,r);path=Path(tmp,'rounds/round_0001.json.gz');blob=path.read_bytes()
            runner.materialize_commit(p,r);self.assertEqual(blob,path.read_bytes())
            self.assertEqual(runner.read_round(path)['record']['mean_local_ce'],1.5)
            e['history'][0]['mean_local_ce']=2.
            with self.assertRaisesRegex(ValueError,'Conflicting'):runner.materialize_commit(p,r)

    def test_failure_marker_and_no_silent_restart(self):
        with tempfile.TemporaryDirectory() as tmp,patch.object(runner,'OUT',Path(tmp)):
            runner.js(Path(tmp)/'training_status.json',dict(status='CAMPAIGN_RUNNING',completed_rounds=3))
            try:raise ValueError('Scientific mismatch')
            except ValueError as exc:
                with patch('sys.stderr'):runner.failed('worker',exc)
            failure=runner.read(Path(tmp)/'worker_failure.json');status=runner.read(Path(tmp)/'training_status.json')
            self.assertIn('Scientific mismatch',failure['traceback']);self.assertEqual(status['status'],'CAMPAIGN_FAILED')
            self.assertEqual(status['completed_rounds'],3)
        for code in (1,0,137):self.assertFalse(recoverable_exit(code,False,True))
        self.assertTrue(recoverable_exit(-9,False,True))
        self.assertFalse(recoverable_exit(-9,True,True));self.assertFalse(recoverable_exit(-9,False,False))

    def test_exclusive_ownership(self):
        with tempfile.TemporaryDirectory() as tmp,Ownership(Path(tmp)/'lock'):
            with self.assertRaises(RuntimeError):
                with Ownership(Path(tmp)/'lock'):pass

    def test_source_membership_and_strict_reporting(self):
        source=(runner.ROOT/'results_v2/routing_policy/recording_18_multihop_contract_v1/scientific_contract.json')
        c=json.loads(source.read_text())
        self.assertEqual(c['ordered_reference_ids']['2'][-1],'R13')
        self.assertEqual(c['ordered_offsets']['2'][-1],[-2,1])
        self.assertEqual(len(c['ordered_offsets']['2']),18)
        # Actual exporter serialization is also exercised with every finite
        # result by the mandatory full-client development export gate.
        with tempfile.TemporaryDirectory() as tmp:
            runner.table(Path(tmp)/'metrics.csv',[dict(group='H05',kl_q_p=.5,contexts=7384)])
            runner.js(Path(tmp)/'metrics.json',dict(contexts=7384,at='2026-02-16T05:00:00+00:00'))
            self.assertEqual(runner.read(Path(tmp)/'metrics.json')['contexts'],7384)
            with self.assertRaises(ValueError):runner.js(Path(tmp)/'invalid.json',dict(loss=float('nan')))

    def test_supervisor_signal_recovery_then_terminal_validation(self):
        c=contract();c['recovery']=dict(maximum_automatic_interrupt_recoveries=3);c['resource_guards']={}
        c.pop('fingerprint');c['fingerprint']=fingerprint(c)
        with tempfile.TemporaryDirectory() as tmp,patch.object(runner,'OUT',Path(tmp)):
            calls=[]
            class Child:
                def __init__(self,command,**kwargs):calls.append(command);self.pid=400+len(calls)
                def wait(self):
                    if len(calls)==1:
                        Path(tmp,'checkpoints').mkdir();runner.js(Path(tmp,'checkpoints/current.json'),{})
                        runner.js(Path(tmp,'training_status.json'),dict(status='CAMPAIGN_RUNNING'))
                        return -15
                    runner.js(Path(tmp,'final_validation.json'),dict(status='COMPLETE_VALIDATED',scientific_fingerprint=c['fingerprint'],artifacts={}))
                    runner.js(Path(tmp,'training_status.json'),dict(final_validation_sha256=runner.sha(Path(tmp,'final_validation.json'))))
                    return 0
            receipt=dict(round=7,optimizer_updates=7000,presentations=448000)
            with patch.object(runner,'launch_gate',return_value=c),patch.object(runner.subprocess,'Popen',Child),\
                 patch.object(runner,'load',return_value=({},receipt)),patch.object(runner,'guards',return_value={}):
                runner.supervise()
            self.assertEqual(len(calls),2);self.assertNotIn('--resume',calls[0]);self.assertIn('--resume',calls[1])
            self.assertEqual(runner.read(Path(tmp,'supervisor_status.json'))['status'],'COMPLETE_VALIDATED')
            self.assertEqual(runner.read(Path(tmp,'recovery_01.json'))['checkpoint']['round'],7)

    def test_supervisor_scientific_failure_never_restarts(self):
        c=contract();c['recovery']=dict(maximum_automatic_interrupt_recoveries=3)
        c.pop('fingerprint');c['fingerprint']=fingerprint(c)
        with tempfile.TemporaryDirectory() as tmp,patch.object(runner,'OUT',Path(tmp)):
            calls=[]
            class Child:
                pid=123
                def __init__(self,command,**kwargs):calls.append(command)
                def wait(self):return 1
            with patch.object(runner,'launch_gate',return_value=c),patch.object(runner.subprocess,'Popen',Child):
                with self.assertRaisesRegex(RuntimeError,'recovery forbidden'):runner.supervise()
            self.assertEqual(len(calls),1)


if __name__=='__main__':unittest.main()
