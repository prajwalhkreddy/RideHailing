"""Source civil-time ambiguity must not invent events or silently exclude rows."""
import unittest
from unittest.mock import patch
import pandas as pd
from src.simulation import historical_request_replay as h
class DSTSourceTests(unittest.TestCase):
 def frame(self,pickup,dropoff):
  return pd.DataFrame(dict(tpep_pickup_datetime=pd.to_datetime(pickup),tpep_dropoff_datetime=pd.to_datetime(dropoff),PUGridID=[46]*len(pickup),DOGridID=[60]*len(pickup),trip_distance=[2.46]*len(pickup),fare_amount=[12.8]*len(pickup),source_file_month=[3]*len(pickup),source_prepared_row=list(range(585682,585682+len(pickup)))))
 def test_exact_source_failure_does_not_advance_cursor(self):
  start='2026-03-07T07:30Z';state=h.initial_state(start,utc_mode=True);before=state.copy()
  f=self.frame(['2026-03-07 02:44:37'],['2026-03-08 02:31:49']);original=f.copy()
  with patch.object(h,'read_slot',return_value=f):
   with self.assertRaisesRegex(ValueError,'2026-03-08 02:31:49'):h.realize(state,start,[(46,60)],utc_mode=True)
  self.assertEqual(state,before);pd.testing.assert_frame_equal(f,original)
 def test_crossing_order_duration_and_accounting(self):
  f=self.frame(['2026-03-08 01:59:59','2026-03-08 01:30:00'],['2026-03-08 03:00:01','2026-03-08 03:30:00'])
  rows,report=h.replay_requests(f,'2026-03-08T06:30Z',[(46,60)],utc_mode=True)
  self.assertEqual([r.source_prepared_row for r in rows],[585683,585682])
  self.assertEqual([r.request_time for r in rows],[0,14]);self.assertAlmostEqual(rows[0].trip_duration_minutes,60);self.assertAlmostEqual(rows[1].trip_duration_minutes,2/60)
  self.assertEqual(report['source_rows'],2);self.assertEqual(report['eligible_rows'],2);self.assertEqual(report['excluded_invalid_trip_rows'],0)
 def test_autumn_source_ambiguity(self):
  # Patch only protected-date gate for synthetic civil-time conversion, no file reads.
  f=self.frame(['2026-11-01 01:15:00'],['2026-11-01 02:15:00'])
  with patch.object(h,'_time',return_value=pd.Timestamp('2026-11-01T05:00Z')):
   with self.assertRaises(ValueError):h.replay_requests(f,'synthetic',[(46,60)],utc_mode=True)
