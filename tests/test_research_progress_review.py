"""Saved-evidence report integrity, without scientific execution."""
import unittest,json
from pathlib import Path
import pandas as pd,numpy as np
O=Path('results_v2/publication/research_progress_review_2026_11_29')
class ReviewTests(unittest.TestCase):
 def test_conservation(self):
  d=pd.read_csv(O/'tables/run_episode_summary.csv');self.assertEqual(len(d),50);self.assertEqual(d.eligible.sum(),2067097);self.assertEqual(d.assigned.sum(),556115)
  np.testing.assert_allclose(d.accepted+d.rejected,d.eligible);np.testing.assert_allclose(d.assigned+d.accepted_unmatched,d.accepted);np.testing.assert_allclose(d.supported_reward+d.fallback_revenue,d.gross_revenue)
 def test_inventory(self):
  d=pd.read_csv(O/'tables/master_figure_table_inventory.csv');self.assertFalse(d.requirement_id.duplicated().any());self.assertTrue({f'MD3-F{i:02}' for i in range(1,9)}<=set(d.requirement_id));self.assertTrue(d.original_requirement.notna().all())
 def test_figures_sources(self):
  for f in json.loads((O/'manifests/figure_manifest.json').read_text()):
   self.assertTrue((O/f['path']).is_file());self.assertTrue((O/f['source']).is_file() or Path(f['source']).is_file())
 def test_fit_probability_conservation(self):
  d=pd.read_csv(O/'tables/fit_bin_probabilities.csv')
  for _,b in d.groupby(['category','model']):self.assertAlmostEqual(b.observed_probability.sum(),1,places=8);self.assertAlmostEqual(b.fitted_probability.sum(),1,places=8)
 def test_policy_evidence_no_updates(self):
  j=json.loads((O/'validation/policy_inference.json').read_text());self.assertEqual(j['optimizer_updates'],0);self.assertEqual(j['simulation_steps'],0);self.assertEqual(len(j['model_hashes_before_after']),6)
  d=pd.read_csv(O/'tables/policy_distance_stability.csv');self.assertTrue(d.agreement.between(0,1).all());self.assertEqual(d.query('category == -1').N.unique().tolist(),[384])
 def test_original_examples(self):
  d=pd.read_csv(O/'tables/worked_passenger_examples.csv');np.testing.assert_allclose(d.P_raw,d.P_base+d.P_base/d.epsilon*(d.L-d.L_base)/d.L_base);self.assertTrue(((d.P_offer<=d.P_bounded)==d.accepted).all())
if __name__=='__main__':unittest.main()
