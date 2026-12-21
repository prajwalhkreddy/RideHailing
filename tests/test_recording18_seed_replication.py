import copy,gzip,json,tempfile,unittest,shutil
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
from src.routing_study.checkpoint import encode
from src.routing_study.recording17 import FixedMemoryLearner,masked_loss
from scripts import recording18_seed_replication as s

class SeedTests(unittest.TestCase):
    def memory(self):
        rng=np.random.default_rng(1)
        return rng.random((192,3,18),dtype=np.float32),rng.integers(0,8,(192,3)),np.tile(np.array([True]*8+[False]),(192,3,1))

    def test_seed43_deterministic_architecture_specific_initialization(self):
        hashes=[]
        for arm in s.ARMS:
            a=s.learner('seed43-'+arm,arm);b=s.learner('seed43-'+arm,arm)
            self.assertEqual(s.weight_hash(a),s.weight_hash(b));hashes.append(s.weight_hash(a))
            seed42=FixedMemoryLearner('seed42',seed=42,hidden=s.ARMS[arm])
            self.assertNotEqual(s.weight_hash(a),s.weight_hash(seed42))
            self.assertEqual(a.model.count_params(),3593 if arm=='R1' else 11273)
        self.assertNotEqual(hashes[0],hashes[1])

    def test_paired_all500_minibatches_and_new_seed(self):
        a=s.learner('a','R1');b=s.learner('b','R2');schedule=s.schedule_hashes()
        for row in schedule:
            aa=a.batches(1000,192);bb=b.batches(1000,192)
            np.testing.assert_array_equal(aa,bb);self.assertEqual(s.array_hash(aa),row['batch_indices_sha256'])
        old=json.loads(gzip.decompress((s.E7/'rounds/round_0001.json.gz').read_bytes()))['batch_indices']
        self.assertNotEqual(s.array_hash(np.array(old)),schedule[0]['batch_indices_sha256'])
        self.assertEqual(a.optimizer_updates,0)

    def test_eq19_finite_masked_loss_and_equal_client_averaging(self):
        x,y,m=self.memory()
        for arm in s.ARMS:
            a=s.learner('average',arm);b=s.learner('average',arm);ix=b.batches(3,192);local=[]
            for i,idx in enumerate(ix):
                b.model.set_weights(b.global_weights)
                for v,w in zip(b.optimizer.variables,b.zero_optimizer):v.assign(w)
                loss,norm,_=b.step(x[idx,i],y[idx,i].astype(np.int32),m[idx,i]);local.append(b.model.get_weights())
                self.assertTrue(np.isfinite(float(loss)));self.assertGreater(float(norm),0)
            rec,clients,actual=a.train_round(x,y,m);np.testing.assert_array_equal(ix,actual)
            for j,w in enumerate(a.global_weights):np.testing.assert_array_equal(w,(sum(v[j].astype(float) for v in local)/3).astype(np.float32))
            self.assertEqual((rec['round'],rec['optimizer_updates'],rec['presentations']),(1,3,192))
            lp=s.masked_log_softmax(a.logits(x[0]),m[0]);self.assertTrue(np.isneginf(lp[:,8]).all());np.testing.assert_allclose(np.exp(lp).sum(1),1)

    def test_exact_resume_and_cross_arm_rejection(self):
        x,y,m=self.memory()
        for arm in s.ARMS:
            a=s.learner(arm,arm);rec,clients,ix=a.train_round(x,y,m)
            with tempfile.TemporaryDirectory() as tmp:
                p=Path(tmp);(p/'rounds').mkdir();s.runner.commit(p/'checkpoints',arm,a,rec,clients,ix,[rec])
                b=s.learner(arm,arm);payload=s.runner.restore(p/'checkpoints',arm,b)
                with s.e7.destination(p):s.runner.write_round(payload);s.runner.write_round(payload)
                ra,ca,ia=a.train_round(x,y,m);rb,cb,ib=b.train_round(x,y,m)
                self.assertEqual(ra,rb);self.assertEqual(ca,cb);np.testing.assert_array_equal(ia,ib);self.assertEqual(encode(a.state()),encode(b.state()))
                self.assertTrue(all(int(v[0])==2 for v in a.optimizers.values()))
                with self.assertRaises(ValueError):s.runner.restore(p/'checkpoints','wrong-seed-identity',b)
                other='R2' if arm=='R1' else 'R1'
                with self.assertRaises(ValueError):s.runner.restore(p/'checkpoints',arm,s.learner(arm,other))

    def test_sequential_controller_fail_closed(self):
        events=[]
        result=s.sequential(lambda a:events.append('run'+a),lambda a:(events.append('verify'+a) or {'status':'COMPLETE'}),lambda:(events.append('publish') or 'done'))
        self.assertEqual(result,'done');self.assertEqual(events,['runR1','verifyR1','runR2','verifyR2','publish'])
        events=[]
        with self.assertRaises(ValueError):s.sequential(lambda a:events.append(a),lambda a:{'status':'FAILED'},lambda:events.append('bad'))
        self.assertEqual(events,['R1'])

    def test_supervisor_failure_is_terminal(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)
            with patch.object(s,'OUT',p),patch.object(s,'verify',side_effect=ValueError('fixture identity mismatch')):
                with self.assertRaises(ValueError):s.supervisor()
            self.assertEqual(s.read(p/'status.json')['state'],'FAILED')
            self.assertEqual(s.read(p/'final_validation.json')['status'],'FAILED')
            self.assertIn('fixture identity mismatch',s.read(p/'failure.json')['traceback'])
        events=[]
        def fail(a):events.append(a);raise RuntimeError('resource')
        with self.assertRaises(RuntimeError):s.sequential(fail,lambda a:{'status':'COMPLETE'},lambda:None)
        self.assertEqual(events,['R1'])

class SavedEvidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dev=s.e7.inputs()[3]
        with patch('src.routing_study.recording17.teacher',side_effect=AssertionError('Do not regenerate teachers')),patch('src.routing_study.recording17.response_distribution',side_effect=AssertionError('Do not regenerate responses')):
            cls.ref=s.reference_arrays(cls.dev)

    def test_original_arrays_and_preference_assignments_unchanged(self):
        with np.load(s.B/'inputs/training_memory.npz',allow_pickle=False) as f:
            hashes={k:s.array_hash(f[k]) for k in f.files}
            self.assertEqual(hashes,s.read(s.E7/'source_identity.json')['scientific_array_hashes'])
            self.assertEqual(f['x'].shape,(192,1000,18))
            np.testing.assert_array_equal(np.unique(f['preference_multipliers'],return_counts=True)[1],[500,250,250])
            self.assertTrue(np.take_along_axis(f['masks'],f['y'][...,None],2).all())
        self.assertTrue(all(t.startswith('2026-02-') for t in self.dev['times']))

    def test_uniform_true_feasible_reference_and_raw_u1(self):
        rows,conf,per,p=s.metrics(np.zeros((7384,9)),self.dev,self.ref,'UNIFORM',None)
        m=self.dev['masks'];np.testing.assert_allclose(p,m/m.sum(1,keepdims=True),atol=1e-15,rtol=0)
        self.assertTrue((p[~m]==0).all());self.assertEqual(len(rows),4);self.assertEqual(len(per),7384*4)
        for j,r in enumerate(rows):
            ce=np.log(m.sum(1)).mean();self.assertAlmostEqual(r['masked_ce'],ce,places=12)
            self.assertAlmostEqual(r['kl_q_p'],ce-r['response_entropy'],places=12)
            self.assertAlmostEqual(r['policy_expected_u1'],(self.ref['utilities'][j].sum(1)/m.sum(1)).mean(),places=12)
        # Explicitly non-STAY-supported context uses a valid greedy action.
        lp=s.masked_log_softmax(np.zeros((1,9)),np.array([[False,True,True,False,False,False,False,False,False]]))
        self.assertEqual(np.exp(lp).argmax(1)[0],1)

    def test_original_saved_logits_reconcile_and_serialization(self):
        old=pd.read_csv(s.DIST/'preference_group_comparison.csv')
        with np.load(s.E7/'development_outputs.npz',allow_pickle=False) as f:rows,cm,per,p=s.metrics(f['logits'],self.dev,self.ref,'E7',42)
        for r in rows:
            previous=old[(old.arm=='E7')&(old.scenario==r['scenario'])&(old.weighting=='EQUAL_CONTEXT')].iloc[0]
            for key in ['kl_q_p','euclidean','mse_per_action']:self.assertAlmostEqual(r[key],previous[key],places=12)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp);s.runner.csv(path/'rows.csv',per[:3]);s.runner.js(path/'status.json',dict(state='fixture',metrics=rows))
            self.assertEqual(pd.read_csv(path/'rows.csv').timestamp.iloc[0],str(self.dev['times'][0]))
            self.assertEqual(s.read(path/'status.json')['metrics'][0]['seed'],42)
            with self.assertRaises(ValueError):s.runner.js(path/'bad.json',dict(value=float('nan')))

    def test_complete_comparison_export_from_explicit_reference_fixtures(self):
        # Reporting fixture only: no seed43 scientific claim; all files discarded.
        with tempfile.TemporaryDirectory(dir=s.ROOT) as tmp:
            p=Path(tmp)
            with patch.object(s,'OUT',p),patch.object(s,'refs',return_value=self.ref),patch.object(s,'verify',return_value=({},'fixture')),patch.object(s,'validate_arm',return_value={'status':'COMPLETE'}):
                (p/'README.md').write_text('Test fixture only\n')
                s.uniform_reference()
                for arm,source,history in [('R1',s.E1,s.B),('R2',s.E7,s.E7)]:
                    (p/arm).mkdir()
                    with np.load(source/'development_outputs.npz',allow_pickle=False) as f:rows,*_=s.metrics(f['logits'],self.dev,self.ref,arm,43)
                    s.runner.csv(p/arm/'development_metrics.csv',rows)
                    h=pd.read_csv(history/'aggregation_history.csv');h['seed']=43
                    s.runner.csv(p/arm/'aggregation_history.csv',h.to_dict('records'))
                    s.runner.js(p/arm/'final_validation.json',dict(identity='EXPLICIT_REPORT_TEST_FIXTURE'))
                result=s.comparison({})
                self.assertTrue(result['comparison_ready']);self.assertEqual(result['combined_optimizer_updates'],1000000)
                pairs=pd.read_csv(p/'seed_pair_comparison.csv')
                self.assertTrue((pairs.loc[pairs.seed=='two_seed_descriptive','difference_seed43_minus_seed42'].abs()<1e-12).all())
                self.assertEqual(len(pd.read_csv(p/'per_arm_training_history.csv')),2000)
                self.assertEqual(len(list((p/'figures').glob('*.png'))),5)

if __name__=='__main__':unittest.main()
