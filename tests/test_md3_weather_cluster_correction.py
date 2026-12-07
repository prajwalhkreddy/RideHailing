import ast,copy,json,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np,pandas as pd
from src.pricing.distance_pricing import DistanceSensitivity,sensitivity_identity,require_sensitivity_identity,SENSITIVITY_ARTIFACT
class Correction(unittest.TestCase):
 @classmethod
 def setUpClass(cls):cls.s=DistanceSensitivity(43)
 def test_actual_expression_regression(self):
  tree=ast.parse(Path('src/pricing/distance_pricing.py').read_text());expr=next(n.value for n in ast.walk(tree) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Subscript) and ast.unparse(t)=="d['cluster']" for t in n.targets))
  d=pd.DataFrame({'weather_code':[1,1],'T':['T1','T2']},index=[100,200]);env={'d':d,'self':SimpleNamespace(mapping={(1,'T1'):{'time_specific_weather_group':'T1_G1'}})}
  self.assertEqual(eval(compile(ast.Expression(expr),'actual','eval'),env),['T1_G1',''])
  self.assertEqual([env['self'].mapping.get((w,t),{}).get('time_specific_weather_group','') for w,t in zip(d.weather_code,d.T)],['',''])
 def test_independent_membership(self):
  s=self.s;d=s.data
  self.assertEqual(set(d['T']),{'T1','T2','T3','T4'});self.assertTrue(d['T'].map(lambda x:isinstance(x,str)).all())
  for (c,sid),values in s.pools.items():
   if sid.startswith('T1_G'):
    weather=[w for (w,t),r in s.mapping.items() if t=='T1' and r['time_specific_weather_group']==sid]
    expected=d.loc[d.category.eq(c)&d.hour.lt(4)&d.weather_code.isin(weather),'epsilon'].to_numpy()
    np.testing.assert_array_equal(values,expected)
  self.assertTrue(any(k[1]=='T1_G1' for k in s.pools))
 def test_cluster_first_and_seeded_restore(self):
  s=self.s;state=copy.deepcopy(s.rng.bit_generator.state);t=pd.Timestamp('2026-03-01T01:00')
  a=[s.draw(1,t,3) for _ in range(30)];s.rng.bit_generator.state=state;b=[s.draw(1,t,3) for _ in range(30)]
  self.assertEqual(a,b);self.assertTrue(all(x['sensitivity_condition']=='1:T1_G1' for x in a));self.assertTrue(all(x['epsilon'] in s.pools[(1,'T1_G1')] and np.isfinite(x['epsilon']) and x['epsilon']>0 for x in a))
 def test_sparse_and_unknown_fallback(self):
  s=self.s;t=pd.Timestamp('2026-03-01T01:00');p=s.pools.copy();p[(1,'T1_G1')]=np.array([1.])
  with patch.object(s,'pools',p):self.assertEqual(s.draw(1,t,3)['sensitivity_condition'],'1:RAW_1')
  p[(1,'RAW_1')]=np.array([1.])
  with patch.object(s,'pools',p):self.assertEqual(s.draw(1,t,3)['sensitivity_condition'],'1:T1_POOLED')
  self.assertEqual(s.draw(999,t,3)['sensitivity_condition'],'1:T1_POOLED')
  p[(1,'T1_POOLED')]=np.array([1.])
  with patch.object(s,'pools',p):self.assertEqual(s.draw(1,t,3)['sensitivity_condition'],'1:DISTANCE_POOLED')
 def test_distance_fallback_independent(self):
  s=self.s;t=pd.Timestamp('2026-03-01T01:00');state=copy.deepcopy(s.rng.bit_generator.state)
  for km in [1.,80.]:self.assertEqual(s.draw(1,t,km)['fallback_level'],'OUTSIDE_DISTANCE_SUPPORT')
  self.assertEqual(state,s.rng.bit_generator.state)
 def test_future_rejected(self):
  d=self.s.data.head(1).copy();d['pickup_timestamp']='2026-03-01'
  with patch('src.pricing.distance_pricing.pd.read_parquet',return_value=d):
   with self.assertRaisesRegex(ValueError,'Calibration support'):DistanceSensitivity(43)
 def test_checkpoint_identity(self):
  require_sensitivity_identity({'sensitivity_contract':sensitivity_identity()})
  for m in [{},{'sensitivity_contract':{'version':'JAN_FEB_OBSERVED_TRIP_DISTANCE_EMPIRICAL_V1'}},{'sensitivity_contract':dict(sensitivity_identity(),artifact_sha256='bad')}]:
   with self.assertRaisesRegex(ValueError,'Incompatible sensitivity'):require_sensitivity_identity(m)
 def test_historical_checkpoint_readable_not_resumable(self):
  p=Path('models/pricing_dqn/md3_episode03_ep50_seed42/exposure_0800');m=json.loads((p/'manifest.json').read_text());self.assertEqual(m['version'],'OBSERVED_OD_DISTANCE_PRICING_V1');self.assertNotIn('sensitivity_contract',m)
  from src.simulation.distance_pricing_checkpoint import load
  with self.assertRaisesRegex(ValueError,'Incompatible sensitivity'):load(p)
 def test_save_rejects_old_provider_before_writing(self):
  from src.simulation.distance_pricing_checkpoint import save
  r=SimpleNamespace(provider=SimpleNamespace(VERSION='JAN_FEB_OBSERVED_TRIP_DISTANCE_EMPIRICAL_V1',calibration_hash='old'))
  with self.assertRaisesRegex(ValueError,'Sampler/checkpoint contract mismatch'):save(r,'unused_no_write')
 def test_artifact_mismatch_rejected(self):
  c=json.loads(SENSITIVITY_ARTIFACT.read_text());self.assertEqual(c['N'],4519480)
  self.assertEqual(self.s.calibration_hash,sensitivity_identity()['artifact_sha256'])
if __name__=='__main__':unittest.main()
