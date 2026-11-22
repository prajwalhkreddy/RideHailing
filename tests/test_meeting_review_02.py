"""Meeting evidence checks; no model or simulator invocation."""
from pathlib import Path
import unittest,json,re
import numpy as np,pandas as pd
R=Path(__file__).resolve().parents[1];O=R/'results_v2/publication/meeting_review_02';T=O/'tables'
class MeetingEvidence(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.a=pd.read_csv(T/'table_a_first_slot_passengers.csv',float_precision='round_trip');cls.b=pd.read_csv(T/'table_b_distance_elasticity.csv');cls.c=pd.read_csv(T/'table_c_grid_supply_demand.csv');cls.e=pd.read_csv(T/'table_e_destination_popularity.csv');cls.f=pd.read_csv(T/'table_f_od_actions.csv')
 def test_exact_filter_and_order(self):
  x=pd.read_csv(R/'results_v2/publication/tables/two_episode_passenger_acceptance_details.csv');x=x[(x.episode_id==1)&(x.slot_index==1)];self.assertEqual(self.a.request_id.tolist(),x.request_id.tolist());self.assertEqual(len(self.a),4434);self.assertTrue(self.a.request_id.is_unique)
 def test_equation_units(self):
  a=self.a;np.testing.assert_allclose(a.p_base_usd,22.354198442390455);np.testing.assert_allclose(a.l_base_km,4.616983790655043);np.testing.assert_allclose(a.offered_price_usd,a.selected_pricing_factor*a.p_base_usd,rtol=0,atol=1e-12);np.testing.assert_allclose(a.acceptable_price_rhs_usd,a.p_base_usd+a.p_base_usd/a.sampled_elasticity*((a.trip_distance_km-a.l_base_km)/a.l_base_km),rtol=0,atol=1e-10);self.assertTrue((a.accepted==(a.offered_price_usd<=a.acceptable_price_rhs_usd)).all());self.assertFalse(a.dataset_nyc_fare_usd.isna().any())
 def test_funnel(self):
  a=self.a;self.assertEqual(a.accepted.sum(),1306);self.assertEqual(a.rejected.sum(),3128);self.assertEqual(a.assigned.sum(),692);self.assertEqual(a.accepted_unmatched.sum(),614);self.assertTrue((a.accepted!=a.rejected).all());self.assertTrue(((a.assigned|a.accepted_unmatched)==a.accepted).all());self.assertAlmostEqual(a.successful_dispatch_reward_usd.sum(),15727.60419844239,places=8)
 def test_runtime_vs_historical(self):
  a=self.b[self.b.analysis=='A_RUNTIME_SAMPLED'];b=self.b[self.b.analysis=='B_HISTORICAL_BIN_ESTIMATES'];self.assertEqual(a.N.sum(),4434);self.assertTrue(b.acceptance_rate.isna().all());self.assertTrue((b.bin_estimates>0).all());self.assertTrue((b.effective_bin_support<=b.bin_estimates+1e-10).all());self.assertEqual(b[b.condition=='GLOBAL'].N.sum(),5457435)
 def test_endpoints(self):
  bins=[0,2,5,10,20,40,np.nextafter(75.,np.inf)];v=pd.cut([0,2,5,10,20,40,75,75.001,-1],bins,right=False,labels=False);np.testing.assert_equal(v[:7],[0,1,2,3,4,5,5]);self.assertTrue(np.isnan(v[7:]).all());self.assertTrue(self.a.trip_distance_km.between(0,75).all())
 def test_conditional_probabilities(self):
  np.testing.assert_allclose(self.e.groupby('origin_grid').conditional_probability.sum(),1,rtol=0,atol=1e-12);self.assertEqual(self.e.historical_count.sum(),3616239);self.assertEqual(len(self.e),9572)
 def test_supply_missing_honestly(self):
  c=self.c;self.assertEqual(len(c),142);self.assertTrue(c.available_idle_vehicles.isna().all());self.assertTrue(c.supply_minus_demand.isna().all());self.assertEqual(c.realized_eligible_requests.sum(),4434);self.assertEqual(set(c.target_start_utc),{'2026-03-01T05:00:00Z'});self.assertFalse(c.baseline_predicted_demand.isna().any());self.assertFalse((O/'figures/07_grid_supply_demand_balance.png').exists())
 def test_od_action_reconciliation(self):
  f=self.f;self.assertEqual(len(f[~f.fallback_od]),9572);self.assertEqual(f.request_count.sum(),4434);self.assertEqual(f.accepted.sum(),1306);self.assertEqual(f.assigned.sum(),692);self.assertAlmostEqual(f.od_successful_dispatch_reward_usd.sum(),15727.60419844239,places=8);self.assertTrue(f.driver_eligibility.isna().all());self.assertTrue(f.loc[f.fallback_od,'selected_action'].isna().all())
 def test_graph_sources(self):
  g=pd.read_csv(O/'analysis/graph_inventory.csv');self.assertEqual((g.status=='AVAILABLE').sum(),8);self.assertEqual((g.status=='UNAVAILABLE').sum(),2)
  for row in g.itertuples():self.assertEqual((O/'figures'/row.graph).exists(),row.status=='AVAILABLE')
 def test_links_and_provenance(self):
  for file in [O/'README.md',R/'README.md']:
   for link in re.findall(r'\]\(([^)]+)\)',file.read_text()):
    if link.startswith(('http:','https:','#')):continue
    from urllib.parse import unquote
    self.assertTrue((file.parent/unquote(link.split('#')[0])).exists(),link)
  p=json.loads((O/'provenance.json').read_text());self.assertTrue(p['no_training'] and p['no_simulation'] and p['no_protected_period_access']);self.assertEqual(p['master_document2_sha256'],'904925bc92d198762b6f43136445bde22e23fc7f1f8e2e6bc8ea6f86a361077d');self.assertGreater(len(p['source_sha256']),10)
if __name__=='__main__':unittest.main()
