import hashlib
import io
import json
import pickle
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
from src.routing_study.recording17_recovery import (
    PROTOCOL,utc_strings,load_safe_archive,_TimestampUnpickler,
    FrozenPolicy,isolated_outputs,record_failure,forbidden_update)
from src.routing_study.optimizer_state_control import logit_metrics


class TimestampTests(unittest.TestCase):
    def test_explicit_unicode_and_nanosecond_roundtrip(self):
        values=pd.Series(['2026-02-16 00:00:00-05:00','2026-02-16T05:00:00.123456789Z'])
        iso,ns=utc_strings(values.tolist())
        self.assertEqual(iso.dtype.kind,'U');self.assertEqual(ns.dtype,np.int64)
        self.assertEqual(iso[0],'2026-02-16T05:00:00+00:00')
        self.assertEqual(ns[1]-ns[0],123456789)
        np.testing.assert_array_equal(utc_strings(iso)[1],ns)

    def test_reject_naive_missing_and_objects(self):
        for value in ['2026-02-16','NaT',None,object(),123]:
            with self.assertRaises((ValueError,TypeError)):utc_strings([value])

    def test_dst_adjacent_instants(self):
        iso,ns=utc_strings(['2026-03-08T01:59:59-05:00','2026-03-08T03:00:00-04:00'])
        self.assertEqual(ns[1]-ns[0],1_000_000_000)
        local=pd.to_datetime(ns,utc=True).tz_convert('America/New_York')
        self.assertEqual(local.hour.tolist(),[1,3])
        _,ns=utc_strings(['2026-11-01T01:30:00-04:00','2026-11-01T01:30:00-05:00'])
        self.assertEqual(ns[1]-ns[0],3600*1_000_000_000)

    def test_nonobject_safe_loader_and_order(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'data.npz';iso,ns=utc_strings(['2026-02-16T05:00:00Z','2026-02-16T05:30:00Z'])
            np.savez(p,times=iso,times_utc_ns=ns,timestamp_protocol=PROTOCOL,x=np.zeros((2,18)))
            a=load_safe_archive(p);self.assertFalse(any(v.dtype.hasobject for v in a.values()))
            np.savez(p,times=iso[::-1],times_utc_ns=ns[::-1],timestamp_protocol=PROTOCOL)
            with self.assertRaises(ValueError):load_safe_archive(p)
            np.savez(p,times=np.asarray(iso,dtype=object),times_utc_ns=ns,timestamp_protocol=PROTOCOL)
            with self.assertRaises(ValueError):load_safe_archive(p)

    def test_restricted_unpickler_rejects_unexpected_global(self):
        with self.assertRaises(pickle.UnpicklingError):
            _TimestampUnpickler(io.BytesIO(pickle.dumps(eval))).load()

    def test_no_update_entrypoint(self):
        with self.assertRaises(RuntimeError):forbidden_update()

    def test_completion_gate_and_failure_preservation(self):
        with tempfile.TemporaryDirectory() as d:
            base=Path(d);attempt=base/'attempt';attempt.mkdir()
            def js(path,value):Path(path).write_text(json.dumps(value))
            runner=SimpleNamespace(OUT=base,js=js)
            with self.assertRaises(RuntimeError):
                with isolated_outputs(runner,attempt):
                    runner.js(attempt/'final_validation.json',{'status':'COMPLETE'})
                    raise RuntimeError('Injected evaluation failure')
            self.assertEqual(runner.OUT,base)
            self.assertFalse((attempt/'final_validation.json').exists())
            self.assertEqual(json.loads((attempt/'evaluation_generated_manifest.json').read_text())['status'],'PENDING_INDEPENDENT_VALIDATION')
            record_failure(runner,base,attempt,ValueError('test'),'original traceback')
            self.assertEqual(json.loads((base/'status.json').read_text())['state'],'FAILED')
            self.assertIn('original traceback',(attempt/'failure.json').read_text())


class SavedPopulationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from scripts import recover_recording17_evaluation as r
        cls.r=r
        cls.a=load_safe_archive(r.R/'inputs/development_contexts.npz')

    def test_full7384_row_equivalence_and_source_join(self):
        r=self.r;a=self.a;source=pd.read_csv(r.SOURCE,dtype={'mask':str})
        self.assertEqual(len(a['times']),7384)
        np.testing.assert_array_equal(utc_strings(source.timestamp.tolist())[1],a['times_utc_ns'])
        np.testing.assert_array_equal(source.origin,a['origins'])
        with np.load(r.B/'inputs/development_contexts.npz',allow_pickle=False) as old:
            for k in old.files:
                if k=='times':continue
                self.assertEqual(old[k].dtype,a[k].dtype);self.assertEqual(old[k].tobytes(),a[k].tobytes())
        self.assertFalse(source[['timestamp','origin']].duplicated().any())
        self.assertLess(pd.to_datetime(a['times_utc_ns'],utc=True).max(),pd.Timestamp('2026-03-01T05:00Z'))

    def test_source_checkpoint_and_recovery_identity(self):
        r=self.r;report=json.loads((r.R/'preflight_validation.json').read_text())
        r.verify_preservation(report)
        _,identity,receipt,payload=r.checked_checkpoint()
        self.assertEqual(identity,report['identity']);self.assertEqual(receipt,report['checkpoint'])
        self.assertEqual(payload['state']['federation_rounds'],500)

    def test_frozen_deterministic_logits_ce_and_no_mutation(self):
        r=self.r;_,identity,_,payload=r.checked_checkpoint()
        policy=FrozenPolicy(payload['state'],identity)
        before=pickle.dumps(policy.state(),5)
        with np.load(r.B/'inputs/training_memory.npz',allow_pickle=False) as f:
            x=f['x'].reshape(-1,18)[:32];y=f['y'].ravel()[:32];m=f['masks'].reshape(-1,9)[:32]
        z=policy.logits(x);np.testing.assert_array_equal(z,policy.logits(x))
        with np.load(r.B/'training_outputs.npz',allow_pickle=False) as f:
            np.testing.assert_array_equal(z,f['logits'][:32])
        metrics,*_=logit_metrics(z,y,m);self.assertTrue(all(np.isfinite(v) for v in metrics.values()))
        self.assertEqual(hashlib.sha256(before).digest(),hashlib.sha256(pickle.dumps(policy.state(),5)).digest())
        for x,y in zip(policy.model.get_weights(),payload['state']['global_weights']):np.testing.assert_array_equal(x,y)
        self.assertFalse(hasattr(policy,'optimizer'))
        with self.assertRaises(RuntimeError):policy.train_round(None,None,None)
        bad=dict(payload['state'],identity='wrong')
        with self.assertRaises(ValueError):FrozenPolicy(bad,identity)


if __name__=='__main__':unittest.main()
