"""Committed-evidence export, corruption and offline retry tests."""
import json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from src.review import md3_package as p
from src.review.md3_unattended import BASE

class PackageTests(unittest.TestCase):
 def test_incomplete_or_ahead_rejected(self):
  with self.assertRaisesRegex(ValueError,'horizon'):p.validate_science(BASE/'bounded_restore_003/state')
 def test_fixture_export_reconciliation_and_corruption(self):
  import pandas as pd
  with tempfile.TemporaryDirectory() as t:
   source=BASE/'bounded_restore_003/state'
   before={str(f):p.file_hash(f) for sub in ['review','diagnostics'] for f in (source/sub).rglob('*') if f.is_file()}
   r=p.export_package(source,Path(t),fixture_slots=1)
   self.assertEqual(before,{f:p.file_hash(f) for f in before})
   out=Path(r['package']);s=pd.read_csv(out/'tables/slots.csv').iloc[0]
   self.assertEqual((s.source,s.eligible,s.excluded),(4493,4434,59))
   self.assertEqual(r['embedded_figures'],15);self.assertFalse(r['REVIEW_READY'])
   passengers=pd.read_csv(out/'data/000001/passengers.csv')
   self.assertEqual(int(passengers.accepted.sum()),s.accepted)
   self.assertAlmostEqual(passengers.reward_contribution.sum(),s.revenue_usd)
   self.assertEqual(pd.read_csv(out/'tables/actions.csv').contexts.sum(),23818)
   self.assertEqual(pd.read_csv(out/'tables/sensitivity.csv')['count'].sum(),4434)
   self.assertFalse(any('price_preference' in c for c in pd.read_csv(out/'tables/utility.csv').columns))
   p.validate_package(out,r['archive'])
   with (out/'tables/slots.csv').open('a') as f:f.write('corruption\n')
   with self.assertRaisesRegex(ValueError,'hash'):p.validate_package(out,r['archive'])
 def test_interrupted_export_preserved_and_retry(self):
  with tempfile.TemporaryDirectory() as t:
   root=BASE/'bounded_restore_003/state'
   def fail(point):
    if point=='tables':raise OSError('injected export crash')
   with self.assertRaises(OSError):p.export_package(root,Path(t),fixture_slots=1,fault=fail)
   self.assertEqual(len(list(Path(t).glob('.stage_*'))),1)
   self.assertFalse((Path(t)/'latest.json').exists())
   r=p.export_package(root,Path(t),fixture_slots=1)
   self.assertTrue(r['archive_integrity']);self.assertEqual(len(list(Path(t).glob('.stage_*'))),1)
 def test_package_budget(self):
  with tempfile.TemporaryDirectory() as t,patch.object(p,'PACKAGE_BUDGET',0):
   (Path(t)/'x').write_text('data')
   with self.assertRaisesRegex(RuntimeError,'budget'):p.guard(t)

class SyntheticHorizon(unittest.TestCase):
 def test_full_32_partition_fixture_package(self):
  from tests.test_md3_two_episode_review import fixture,writer,c,ev,AtomicTests
  import pandas as pd
  original_payload=AtomicTests.payload;original_stage=ev.stage
  def payload(self):
   d=original_payload(self)
   for x in d['ewma']:x.update(previous=0.,updated=0.,observation=None,observation_count=0,coefficient=.3,units='fixture only',no_observation_path='hold')
   d['summary'].update(energy_added_kwh=0.,local_optimizer_updates=0,round=0,global_version_after=0)
   d['private_candidates']=[dict(grid=0,action=0,total_utility=1.,U1=1.,U2=0.,cost=0.,chosen=True,feasible=True,price_preference=3.)]
   return d
  def stage(root,r,rows,data,updates,identity):
   rows[0].update(epsilon=1.,sensitivity_condition='SYNTHETIC_TEST_ONLY',selected_action=0)
   data['ev_energy_start_kwh']=0.;r.engine.fleet=type('Fleet',(),{'vehicles':[]})()
   return original_stage(root,r,rows,data,updates,identity)
  with tempfile.TemporaryDirectory() as t,patch.object(AtomicTests,'payload',payload),patch.object(ev,'stage',side_effect=stage),patch.object(c.base,'guard',return_value=0):
   root=Path(t);store=c.Commits(root/'science','SYNTHETIC_TEST_ONLY')
   for n in range(1,33):
    r,ds=fixture(store,n)
    with patch.object(c.base.checkpoint,'save',side_effect=lambda r,cp:writer(store,ds,r,cp)):store.commit(r)
   result=p.export_package(store.root,root/'package',fixture_slots=32)
   out=Path(result['package']);slots=pd.read_csv(out/'tables/slots.csv');episodes=pd.read_csv(out/'tables/episodes.csv')
   self.assertEqual(len(slots),32);self.assertEqual(len(episodes),2)
   self.assertEqual(int(slots.source.sum()),64);self.assertEqual(int(slots.eligible.sum()),32)
   self.assertEqual(len(list((out/'data').glob('*/transitions.npz'))),32)
   self.assertFalse(result['TRAINING_COMPLETE']);self.assertFalse(result['REVIEW_READY'])
   store._lock.close()
