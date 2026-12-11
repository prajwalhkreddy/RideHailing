import unittest
import numpy as np
import pandas as pd
from scripts.prepare_recording16_prices import accumulate,moments
from src.routing_study.core import price_statistics
class CausalBundleTests(unittest.TestCase):
 def test_vectorized_windows_match_reference(self):
  times=pd.date_range('2026-01-05T05:00Z',periods=9,freq='30min').as_unit('ns');tt=times.asi8
  # Boundary pickup, completion at boundary, future completion and 3-hour expiry.
  a=pd.to_datetime(['2026-01-05T05:00Z','2026-01-05T05:01Z','2026-01-05T04:59Z','2026-01-05T05:10Z']);b=pd.to_datetime(['2026-01-05T05:30Z','2026-01-05T06:31Z','2026-01-05T05:00Z','2026-01-05T05:20Z']);v=np.array([10.,20.,30.,0.]);g=np.array([0,0,1,0]);N=len(times)
  start=np.maximum(np.searchsorted(tt,a.as_unit("ns").asi8,side='right'),np.searchsorted(tt,b.as_unit("ns").asi8,side='left'));end=np.minimum(np.searchsorted(tt,a.as_unit("ns").asi8+180*60*10**9,side='right'),N);ok=start<end
  d=np.zeros((N+1,2,3));accumulate(d,start[ok],end[ok],g[ok],v[ok]);n,s=moments(np.cumsum(d,axis=0)[:-1])
  frame=pd.DataFrame(dict(pickup_utc=a,dropoff_utc=b,origin=g,fare=v,source_id=range(4)))
  for i,t in enumerate(times):
   ref,counts,_=price_statistics(frame,t,grid_ids=range(2));np.testing.assert_allclose(s[i],ref,equal_nan=True,atol=1e-6);np.testing.assert_array_equal(n[i],counts)
 def test_missing_not_zero_and_population_sd(self):
  r=np.array([[[2,30,500],[0,0,0],[1,0,0]]],float);n,s=moments(r)
  np.testing.assert_allclose(s[0,0],[15,5]);self.assertTrue(np.isnan(s[0,1]).all());np.testing.assert_array_equal(s[0,2],[0,0])
 def test_future_completion_excluded(self):
  t=pd.Timestamp('2026-01-05T06:00Z');f=pd.DataFrame(dict(pickup_utc=[t-pd.Timedelta(minutes=1)],dropoff_utc=[t+pd.Timedelta(seconds=1)],origin=[0],fare=[100],source_id=['a']))
  a,n,_=price_statistics(f,t,grid_ids=[0]);self.assertEqual(n[0],0);self.assertTrue(np.isnan(a).all())
if __name__=='__main__':unittest.main()
