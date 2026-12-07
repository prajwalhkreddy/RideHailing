import unittest,tempfile,json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from src.simulation import corrected_md3_campaign as c

class CampaignTests(unittest.TestCase):
 def test_guard_memory(self):
  with patch.object(c.resource,'getrusage',return_value=SimpleNamespace(ru_maxrss=17*c.GIB)),patch.object(c.sys,'platform','darwin'):
   with self.assertRaises(RuntimeError):c.guard('.')
 def test_guard_disk(self):
  with patch.object(c,'check_space',side_effect=RuntimeError('disk')):
   with self.assertRaises(RuntimeError):c.guard('.')
 def test_roles(self):
  with tempfile.TemporaryDirectory() as t:
   store=c.Commits(t,'fixture')
   for i in range(1,6):(Path(t)/f'exposure_{i:04d}').mkdir()
   c.atomic_json(store.pointer,dict(sequence=80,latest='exposure_0005',previous='exposure_0004',milestone='exposure_0001',best='exposure_0002',selection=dict(score=10.,episode=2)))
   store._retire()
   self.assertFalse((Path(t)/'exposure_0003').exists())
   self.assertTrue((Path(t)/'exposure_0001').exists())
   store.select_best(10.,5)
   self.assertEqual(store.roles()['best'],'exposure_0002')
   store.select_best(11.,5)
   self.assertEqual(store.roles()['best'],'exposure_0005')
 def test_lineage(self):
  with tempfile.TemporaryDirectory() as t:
   c.Commits(t,'first')
   with self.assertRaises(ValueError):c.Commits(t,'different')
 def test_protected_eval(self):
  with self.assertRaises(ValueError):
   with c.evaluation(None,'2026-03-17T04:00Z',None):pass
 def test_fresh_multipass_and_restore(self):
  from src.routing.online_provenance import SOURCES
  from src.simulation.distance_pricing_checkpoint import restore_hierarchy
  p=Path('results_v2/pricing_dqn/2026-11-20_multi_episode_orchestration/routing_initialization.json')
  manifest=json.loads(p.read_text());manifest['source_sha256']={p:c.file_hash(p) for p in SOURCES}
  h=c.fresh_hierarchy(manifest,updates_enabled=False)
  self.assertEqual(h.exposure_episode,1);self.assertEqual(h.round,0)
  restored=restore_hierarchy(h.snapshot(),h.contract())
  self.assertEqual(restored.exposure_episode,1)
  self.assertEqual(restored._memory,{})
  for a,b in zip(h._global.get_weights(),restored._global.get_weights()):np.testing.assert_array_equal(a,b)

class CommitBoundaryTests(unittest.TestCase):
 def test_each_publication_boundary(self):
  from tests.test_diagnostic_capture import AtomicTests
  from src.simulation.diagnostic_capture import PartitionStore,packed,file_hash
  for boundary in ['journal','writer_stage','checkpoint','published','pointer']:
   with self.subTest(boundary=boundary),tempfile.TemporaryDirectory() as t:
    store=c.Commits(t,'crash-fixture');diag=PartitionStore(Path(t)/'diagnostics',{'fixture':True})
    diag.stage('000001',AtomicTests.payload(None))
    r=SimpleNamespace(episode_offset=0,slots=1)
    def fail(name):
     if name==boundary:raise RuntimeError('injected')
    def writer(runtime,target):
     staging=Path(t)/'.distance_test';staging.mkdir();(staging/'runtime.json').write_text('{}')
     (staging/'manifest.json').write_bytes(packed({'components':{'runtime.json':file_hash(staging/'runtime.json')}}))
     fail('writer_stage');diag.bind('000001',staging/'manifest.json',target)
     staging.rename(target);fail('checkpoint');diag.publish('000001',target)
    with patch.object(c,'guard',return_value=0),patch.object(c.checkpoint,'save',side_effect=writer):
     with self.assertRaisesRegex(RuntimeError,'injected'):store.commit(r,fault=fail)
     if boundary in ['journal','writer_stage']:
      with self.assertRaisesRegex(ValueError,'No committed slot'):store.recover()
      self.assertEqual(store.roles()['sequence'],0)
      self.assertTrue((Path(t)/'aborted_0001').exists())
     else:
      with patch.object(c.checkpoint,'load',return_value=r),patch.object(store,'attach'):
       store.recover()
      self.assertEqual(store.roles()['sequence'],1)
      diag.validate_committed('000001',Path(t)/'exposure_0001')
 def test_no_skipped_slot(self):
  with tempfile.TemporaryDirectory() as t:
   store=c.Commits(t,'fixture')
   with self.assertRaisesRegex(ValueError,'Duplicate/skipped'):
    store.commit(SimpleNamespace(episode_offset=0,slots=2))

class OwnershipTests(unittest.TestCase):
 def test_unowned_directory(self):
  with tempfile.TemporaryDirectory() as t:
   (Path(t)/'historical').write_text('preserve')
   with self.assertRaisesRegex(ValueError,'unowned'):c.Commits(t,'new')
   self.assertEqual((Path(t)/'historical').read_text(),'preserve')
 def test_duplicate_writer(self):
  with tempfile.TemporaryDirectory() as t:
   first=c.Commits(t,'same')
   with self.assertRaisesRegex(RuntimeError,'Another'):c.Commits(t,'same')
   first._lock.close()
