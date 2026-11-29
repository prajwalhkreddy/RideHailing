"""Bounded offline amendment analysis checks; never simulate or train."""
import unittest,re,json
from pathlib import Path
from urllib.parse import unquote
import numpy as np
import pandas as pd
from scripts.analyze_meeting_review_03 import elasticity,categories,exp_probs,zipf_probs,action_mask,time_guard,PBASE,LBASE,OUT

class FormulaTests(unittest.TestCase):
 def test_elasticity(self):self.assertAlmostEqual(elasticity([2*LBASE],[2*PBASE])[0],1)
 def test_zero_denominator(self):self.assertTrue(np.isnan(elasticity([2],[PBASE])[0]))
 def test_sign_and_zero(self):np.testing.assert_allclose(elasticity([LBASE,2*LBASE],[2*PBASE,PBASE/2]),[0,-2])
 def test_distance_boundaries(self):np.testing.assert_array_equal(categories([0,2,5,10,20,45,75,75.1,-1,np.nan]),[0,1,2,3,4,5,5,-1,-2,-2])
 def test_exponential_integral(self):
  e=np.array([.2,.5,1,8]);p=exp_probs(e,.7);expected=(np.exp(-.7*(e[:-1]-.2))-np.exp(-.7*(e[1:]-.2)))/(1-np.exp(-.7*7.8));np.testing.assert_allclose(p,expected);self.assertAlmostEqual(p.sum(),1)
 def test_exponential_uniform_limit(self):np.testing.assert_allclose(exp_probs([0,1,3],0),[1/3,2/3])
 def test_zipf(self):
  np.testing.assert_allclose(zipf_probs(3,1),np.array([1,.5,1/3])/(1+.5+1/3));self.assertAlmostEqual(zipf_probs(17,20).sum(),1)
 def test_rank_mapping(self):np.testing.assert_allclose(zipf_probs(3,1,[2,0,1])[[2,0,1]],zipf_probs(3,1))
 def test_empty_mask(self):self.assertFalse(action_mask([.5,1,2],3*PBASE,4*PBASE).any())
 def test_inclusive_mask(self):np.testing.assert_array_equal(action_mask([.5,1,2],.5*PBASE,PBASE),[True,True,False])
 def test_protected_boundary(self):
  time_guard(pd.Series(pd.to_datetime(['2026-01-01','2026-03-15 23:59:59'],format='mixed')))
  for x in ['2026-03-16','2026-03-17','2026-03-31','2025-12-31']:
   with self.assertRaises(ValueError):time_guard(pd.Series([pd.Timestamp(x)]))

class EvidenceTests(unittest.TestCase):
 def table(self,name):return pd.read_csv(OUT/'tables'/f'{name}.csv')
 def test_population_reconciliation(self):
  p=self.table('population_reconciliation');cols=[x for x in p if x.startswith('excluded_')];np.testing.assert_array_equal(p.source_N,p.valid_signed_N+p[cols].sum(axis=1));np.testing.assert_array_equal(p.valid_signed_N,p.positive_N+p.negative_N+p.zero_N)
 def test_histogram_reconciliation(self):
  h=self.table('signed_histogram').groupby(['split','category'])[['count','probability']].sum();p=self.table('population_reconciliation').set_index(['split','category']);np.testing.assert_array_equal(h['count'],p.loc[h.index,'valid_signed_N']);np.testing.assert_allclose(h.loc[h['count']>0,'probability'],1,atol=1e-12)
 def test_fit_normalization(self):
  p=self.table('fit_bin_probabilities');np.testing.assert_allclose(p.groupby(['category','model']).fitted_probability.sum(),1,atol=1e-12)
 def test_fare_histogram(self):
  h=self.table('fare_histogram').groupby('category').N.sum();f=self.table('fare_boundaries').query("split=='calibration'").set_index('category');np.testing.assert_array_equal(h,f.loc[h.index,'valid_fare_N']);self.assertTrue((f.P01>=f.minimum).all());self.assertTrue((f.P99<=f.maximum).all())
 def test_local_popularity(self):np.testing.assert_allclose(self.table('local_destination_popularity').groupby('origin').local_probability.sum(),1,atol=1e-12)
 def test_original_reconciliation(self):
  a=self.table('original_population_totals').set_index('population').loc['all_requests'];self.assertEqual(a[['N','accepted','rejected','assigned','accepted_unmatched']].tolist(),[68845,18218,50627,14834,3384])
 def test_counterfactual_scope(self):
  f=self.table('passenger_ceiling_counterfactual');self.assertTrue((f.groupby(['range','rule']).N.sum()==68845).all());self.assertTrue(f[(f.category=='OUTSIDE')&(f.rule!='unbounded')].accepted.isna().all())
 def test_temporal_manifest(self):
  m=json.loads((OUT/'manifest.json').read_text());self.assertFalse(m['protected_period_accessed']);self.assertIn('2026-03-16',m['development']);self.assertEqual(m['calibration_source_N'],6810587)
 def test_links(self):
  for f in OUT.rglob('*.md'):
   for link in re.findall(r'\]\(([^)]+)\)',f.read_text()):
    if not link.startswith(('http:','https:','#')):self.assertTrue((f.parent/unquote(link.split('#')[0])).exists(),link)
if __name__=='__main__':unittest.main()
