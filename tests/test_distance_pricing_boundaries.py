"""No simulation or optimizer steps: revised boundary regressions."""
import unittest,json,tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np,pandas as pd
from src.simulation.distance_pricing_runtime import DistancePricingRuntime
from src.simulation.distance_pricing_checkpoint import load
from src.pricing.distance_pricing import DIM
class Boundaries(unittest.TestCase):
 def runtime(self):
  r=object.__new__(DistancePricingRuntime);r.engine=SimpleNamespace(timestamp=pd.Timestamp('2026-03-12T04:00Z'));r.pairs=((0,1),);r.local_pop={(0,1):.3};r.contexts=pd.DataFrame([dict(PUGridID=0,DOGridID=1,distance_category=1,representative_km=3.4)])
  r.decision_weather={str(r.engine.timestamp):dict(issued_at='2026-03-12T03:30Z',assumed_available_at='2026-03-12T03:00Z',observation_time='2026-03-12T01:00Z',Temperature=-3,WindSpeed=5)}
  return r
 def test_causal_context(self):
  r=self.runtime();old=np.array([5,2,0,1,0,0,0,0,0,0,0,0,.75],np.float32)
  with patch('src.simulation.distance_pricing_runtime.od_states',return_value={(0,1):old}):
   s=r.build_states()[(0,1,1)];self.assertEqual(s.shape,(DIM,));self.assertAlmostEqual(s[12],.3);self.assertAlmostEqual(s[13],3.4,places=5);self.assertEqual(s[16],-3)
   r.decision_weather[str(r.engine.timestamp)]['assumed_available_at']='2026-03-12T04:30Z'
   with self.assertRaises(ValueError):r.build_states()
 def test_historical_checkpoint_rejected(self):
  with tempfile.TemporaryDirectory() as t:
   (Path(t)/'manifest.json').write_text(json.dumps(dict(version='FEASIBLE_OD_PRICING_V1')))
   with self.assertRaises(ValueError):load(t)
 def test_source_metadata_adapter(self):
  from src.pricing.slot_v3_request import V3Request
  from src.pricing.distance_request import DistanceRequest
  r=V3Request(request_id=1,request_time=0,origin_grid=0,destination_grid=1)
  r.source_file_month=3;r.source_prepared_row=123;r.observed_fare=12.5
  v=DistanceRequest.adapt(r)
  self.assertEqual((v.source_file_month,v.source_prepared_row,v.observed_fare),(3,123,12.5))
 def test_reject_float32_overflow(self):
  from src.pricing.distance_pricing import validate_state
  x=np.array([1e100,0,0,1,0,0,0,0,0,0,0,0,.1,3,.1,.1,0,0])
  with self.assertRaises(ValueError):validate_state(x)
if __name__=='__main__':unittest.main()
