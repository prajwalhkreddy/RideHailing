"""Bounded schedule/recovery checks; no campaign, no protected observations."""
import copy,gzip,json,pickle,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
from src.routing_study.recording18_learning_rate import ScheduledLearner,round_rate,SCHEDULE,DIVERGENCE_GUARDS
from src.routing_study.recording17 import FixedMemoryLearner
from src.routing_study.checkpoint import encode
from scripts import recording18_learning_rate as r

class ScheduleTests(unittest.TestCase):
    def memory(self):
        rng=np.random.default_rng(8)
        return rng.random((192,3,18),dtype=np.float32),rng.integers(0,8,(192,3)),np.tile(np.array([True]*8+[False]),(192,3,1))

    def test_schedule_and_hard_stop(self):
        self.assertEqual(round_rate(1),.1);self.assertEqual(round_rate(500),.0002)
        self.assertTrue(all(round_rate(i+1)<round_rate(i) for i in range(1,500)))
        for bad in [0,501,1.5]:
            with self.assertRaises(ValueError):round_rate(bad)
        a=ScheduledLearner('stop');a.federation_rounds=500
        with self.assertRaises(ValueError):a.train_round(*self.memory())
        self.assertEqual(a.optimizer_updates,0)

    def test_initialization_and_unchanged_adam(self):
        a=ScheduledLearner('fresh');b=FixedMemoryLearner('reference',hidden=(128,64))
        self.assertEqual(r.weights_hash(a),r.weights_hash(b));self.assertEqual(a.model.count_params(),11273)
        ca=a.optimizer.get_config();cb=b.optimizer.get_config()
        # Keras auto-increments display names; these are not Adam hyperparameters.
        ca.pop('name');cb.pop('name');self.assertEqual(ca,cb)
        self.assertIsNone(a.optimizer.get_config()['clipnorm'])
        self.assertEqual(r.weights_hash(a),r.read(r.REF/'initialization.json')['weights_sha256'])

    def test_all_client_learning_rates_after_state_restore_and_fedavg(self):
        a=ScheduledLearner('updates');b=ScheduledLearner('updates');x,y,m=self.memory()
        ix=b.batches(3,192);local=[];b.current_rate=.1
        for i,idx in enumerate(ix):
            b.model.set_weights(b.global_weights)
            for v,w in zip(b.optimizer.variables,b.zero_optimizer):v.assign(w)
            b.step(x[idx,i],y[idx,i].astype(np.int32),m[idx,i]);local.append(b.model.get_weights())
        rec,clients,idx=a.train_round(x,y,m);np.testing.assert_array_equal(ix,idx)
        for j,w in enumerate(a.global_weights):np.testing.assert_array_equal(w,(sum(v[j].astype(float) for v in local)/3).astype(np.float32))
        self.assertEqual((rec['round'],rec['optimizer_updates'],rec['presentations']),(1,3,192))
        self.assertEqual(rec['effective_learning_rate'],float(np.float32(.1)))
        # Deliberately stale stored LR must be superseded, without resetting moments.
        lr=next(i for i,v in enumerate(a.optimizer.variables) if 'learning_rate' in v.name)
        for s in a.optimizers.values():s[lr]=np.array(.987,dtype=np.float32)
        rec,clients,_=a.train_round(x,y,m)
        self.assertEqual(rec['effective_learning_rate'],float(np.float32(.05)))
        self.assertTrue(all(int(s[0])==2 for s in a.optimizers.values()))
        self.assertTrue(all(c['effective_learning_rate']==float(np.float32(.05)) for c in clients))

    def test_exact_checkpoint_recovery_and_incompatible_rejection(self):
        a=ScheduledLearner('resume');x,y,m=self.memory();rec,clients,idx=a.train_round(x,y,m)
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);(p/'rounds').mkdir();r.runner.commit(p/'checkpoints','resume',a,rec,clients,idx,[rec])
            b=ScheduledLearner('resume');payload=r.runner.restore(p/'checkpoints','resume',b)
            with r.e7.destination(p):r.runner.write_round(payload);r.runner.write_round(payload)
            aa,ac,ai=a.train_round(x,y,m);bb,bc,bi=b.train_round(x,y,m)
            self.assertEqual(aa,bb);self.assertEqual(ac,bc);np.testing.assert_array_equal(ai,bi)
            self.assertEqual(encode(a.state()),encode(b.state()))
            for field in ['learning_rate_schedule','divergence_guards','learning_rate_contract']:
                bad=copy.deepcopy(a.state());bad[field]=None
                with self.assertRaises(ValueError):b.restore(bad)
            with self.assertRaises(ValueError):b.restore(FixedMemoryLearner('resume',hidden=(128,64)).state())
            with self.assertRaises(ValueError):r.runner.restore(p/'checkpoints','other',b)

    def test_guards_and_frozen_evaluation(self):
        a=ScheduledLearner('safety');x,y,m=self.memory()
        with patch.dict(DIVERGENCE_GUARDS,maximum_local_ce=0):
            with self.assertRaises(FloatingPointError):a.train_round(x,y,m)
        self.assertEqual(a.federation_rounds,0)
        b=ScheduledLearner('frozen');before=encode(b.state());z=b.logits(x[0]);self.assertEqual(before,encode(b.state()))
        lp=r.masked_log_softmax(z,m[0]);self.assertTrue(np.isneginf(lp[:,8]).all());np.testing.assert_allclose(np.exp(lp).sum(1),1)

    def test_exact_500_round_batch_schedule_without_updates(self):
        a=ScheduledLearner('schedule')
        for n in range(1,501):
            saved=json.loads(gzip.decompress((r.REF/'rounds'/f'round_{n:04d}.json.gz').read_bytes()))
            np.testing.assert_array_equal(a.batches(1000,192),saved['batch_indices'])
        self.assertEqual(a.optimizer_updates,0)

class ExportTests(unittest.TestCase):
    def test_actual_worker_failure_markers_are_terminal(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)
            with patch.object(r,'OUT',p),patch.object(r,'verify',side_effect=ValueError('fixture provenance mismatch')):
                with self.assertRaises(ValueError):r.worker()
            self.assertEqual(r.read(p/'status.json')['state'],'FAILED')
            self.assertEqual(r.read(p/'final_validation.json')['status'],'FAILED')
            self.assertIn('fixture provenance mismatch',r.read(p/'failure.json')['traceback'])
            self.assertFalse((p/'checkpoints/current.json').exists())

    def test_actual_saved_output_comparison_and_metric_identities(self):
        # Reuse unchanged reference outputs to exercise publication before pilot.
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)
            for name in ['development_outputs.npz','response_distributions.csv','evaluation_metrics.csv']:
                (p/name).symlink_to(r.REF/name)
            rows=r.compare(p,pd.read_csv(r.REF/'training_history.csv').to_dict('records'))
            f=pd.DataFrame(rows)
            for group in r.GROUPS:
                for weighting in f.weighting.unique():
                    a=f[(f.scenario==group)&(f.weighting==weighting)].set_index('arm')
                    self.assertEqual(a.loc['E7_REFERENCE'].to_dict(),a.loc['E7_INVERSE_ROUND'].to_dict())
            self.assertEqual(len(rows),16)
            self.assertTrue((p/'figures/reference_schedule_loss_variation.png').exists())
            r.interpretation(p,500)
            report=(p/'scientific_comparison.md').read_text()
            self.assertIn('Training fit Δmasked CE=+0',report)
            self.assertIn('MIXED: ΔKL=+0',report)

if __name__=='__main__':unittest.main()
