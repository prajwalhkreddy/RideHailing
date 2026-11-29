import unittest,tempfile,json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import pandas as pd
from src.simulation import historical_request_replay as h
from src.simulation.civil_timestamp_policy import VERSION
from tests import test_historical_replay_dst_incident as incident
class CivilPolicyTests(unittest.TestCase):
 def frame(self,a,b):return incident.DSTSourceTests().frame(a,b)
 def replay(self,f,t):return h.replay_requests(f,t,[(46,60)],utc_mode=True,civil_time_policy=VERSION)
 def test_confirmed_and_overlap(self):
  f=self.frame(['2026-03-07 02:44:37'],['2026-03-08 02:31:49']);f.loc[0,'fare_amount']=-1
  rows,r=self.replay(f,'2026-03-07T07:30Z');self.assertEqual(rows,[])
  self.assertEqual((r['source_rows'],r['eligible_rows'],r['excluded_invalid_civil_timestamp_rows'],r['excluded_existing_trip_rows'],r['excluded_invalid_trip_rows']),(1,0,1,0,1))
  self.assertEqual(r['civil_timestamp_exclusions'][0]['exclusion_reasons'],['NONEXISTENT_DROPOFF_CIVIL_TIME'])
 def test_nonexistent_pickup(self):
  f=self.frame(['2026-03-08 02:15'],['2026-03-08 03:30:00'])
  rows,r=self.replay(f,'2026-03-08T06:30Z');self.assertFalse(rows);self.assertEqual(r['excluded_invalid_civil_timestamp_rows'],1)
 def test_ambiguous_and_absolute_autumn(self):
  f=self.frame(['2026-11-01 01:15'],['2026-11-01 02:15'])
  with patch.object(h,'_time',return_value=pd.Timestamp('2026-11-01T05:00Z')):
   self.assertEqual(self.replay(f,'synthetic')[1]['excluded_invalid_civil_timestamp_rows'],1)
   f['tpep_pickup_datetime']=pd.to_datetime(['2026-11-01T05:15Z']);f['tpep_dropoff_datetime']=pd.to_datetime(['2026-11-01T06:15Z'])
   rows,r=self.replay(f,'synthetic');self.assertEqual(rows[0].trip_duration_minutes,60);self.assertEqual(r['eligible_rows'],1)
 def test_valid_spring_order_and_duration(self):
  f=self.frame(['2026-03-08 01:59:59','2026-03-08 01:30:00'],['2026-03-08 03:00:01','2026-03-08 03:30:00'])
  a,r=self.replay(f,'2026-03-08T06:30Z');b,q=h.replay_requests(f,'2026-03-08T06:30Z',[(46,60)],utc_mode=True)
  self.assertEqual([vars(x) for x in a],[vars(x) for x in b]);self.assertEqual(r,q)
 def test_actual_realize_determinism_and_generated_fail_closed(self):
  t='2026-03-07T07:30Z';f=self.frame(['2026-03-07 02:44:37'],['2026-03-08 02:31:49'])
  state=h.initial_state(t,utc_mode=True);state['civil_time_policy']=VERSION
  with patch.object(h,'read_slot',return_value=f):
   a=h.realize(state,t,[(46,60)],utc_mode=True);b=h.realize(json.loads(json.dumps(state)),t,[(46,60)],utc_mode=True);self.assertEqual(a,b)
  from src.simulation.master_od_contract import utc
  with self.assertRaises(ValueError):utc('2026-03-08 02:31:49')
 def test_persist_exposure_identity(self):
  from scripts.continue_md3_training import persist_exclusions
  f=self.frame(['2026-03-07 02:44:37'],['2026-03-08 02:31:49']);_,report=self.replay(f,'2026-03-07T07:30Z')
  with tempfile.TemporaryDirectory() as d:
   r=SimpleNamespace(continuation_evidence=[])
   for ep,seq in [(19,293),(36,560)]:persist_exclusions(r,Path(d),report,ep,6,seq)
   files=[json.loads((Path(d)/x['path']).read_text()) for x in r.continuation_evidence]
   self.assertEqual(files[0]['records'][0]['source_trip_id'],files[1]['records'][0]['source_trip_id']);self.assertNotEqual(files[0]['records'][0]['exposure_sequence'],files[1]['records'][0]['exposure_sequence'])
 def test_exact_checkpoint_migration(self):
  from src.simulation.multipass_checkpoint import civil_source_compatible,CIVIL_SOURCE_HASHES,CIVIL_SOURCE_MANIFEST
  # Exercise the exact allowlist without depending on retired production storage.
  with tempfile.TemporaryDirectory() as d:
   p=Path(d);(p/'manifest.json').write_text('{}')
   with patch('src.simulation.multipass_checkpoint.sha',return_value=CIVIL_SOURCE_MANIFEST):
    for name,value in CIVIL_SOURCE_HASHES.items():self.assertTrue(civil_source_compatible(p,name,value))
    self.assertFalse(civil_source_compatible(p,'src/pricing/distance_pricing.py','wrong'))
    self.assertFalse(civil_source_compatible(p,'unlisted.py','wrong'))
   with patch('src.simulation.multipass_checkpoint.sha',return_value='different_manifest'):
    for name,value in CIVIL_SOURCE_HASHES.items():self.assertFalse(civil_source_compatible(p,name,value))
