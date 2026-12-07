"""Bounded analytical/source-expression tests; no scientific-code changes."""
import ast,json,unittest,hashlib,re
from pathlib import Path
from types import SimpleNamespace
import numpy as np,pandas as pd
O=Path(__file__).resolve().parent;R=O.parents[2]
class Validation(unittest.TestCase):
 def test_actual_cluster_expression(self):
  tree=ast.parse((R/'src/pricing/distance_pricing.py').read_text())
  expr=next(n.value for n in ast.walk(tree) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Subscript) and ast.unparse(t)=="d['cluster']" for t in n.targets))
  d=pd.DataFrame({'weather_code':[5,5],'T':['T1','T2']},index=[7,9]);self_fixture=SimpleNamespace(mapping={(5,'T1'):{'time_specific_weather_group':'T1_G1'}})
  actual=eval(compile(ast.Expression(expr),'<actual cluster expression>','eval'),{'d':d,'self':self_fixture})
  self.assertEqual(actual,['','']);self.assertEqual([self_fixture.mapping.get((w,t),{}).get('time_specific_weather_group','') for w,t in zip(d.weather_code,d['T'])],['T1_G1',''])
 def test_counts_and_selected_support(self):
  p=json.loads((O/'provenance.json').read_text());self.assertEqual(p['failed'],0);self.assertEqual(p['generated_N'],2067097);self.assertEqual(p['cluster_discrepancy_draws'],109825)
  s=pd.read_csv(O/'support_and_fallback_report.csv');self.assertEqual(int(s.nonmember_N.sum()),0);self.assertEqual(int(s.outside_support_N.sum()),0)
 def test_pmf_counts(self):
  p=pd.read_csv(O/'pmf_deviation_summary.csv');self.assertTrue(np.allclose(p.groupby('group_id').generated_probability.sum(),1));self.assertTrue(np.allclose(p.groupby('group_id').empirical_probability.sum(),1));self.assertTrue((p.groupby('group_id').generated_count.sum()==p.groupby('group_id').generated_N.first()).all())
 def test_figures_tables(self):
  m=json.loads((O/'figure_source_manifest.json').read_text());p=pd.read_csv(O/'pmf_deviation_summary.csv');e=pd.read_csv(O/'ecdf_plot_data.csv')
  for x in m:
   self.assertTrue((O/x['path']).exists());self.assertIn(x['group_id'],set(p.group_id));self.assertIn(x['group_id'],set(e.group_id))
 def test_source_hashes_preserved(self):
  p=json.loads((O/'provenance.json').read_text())
  for f,h in p['source_hashes'].items():
   v=hashlib.sha256()
   with (R/f).open('rb') as s:
    for b in iter(lambda:s.read(1024*1024),b''):v.update(b)
   self.assertEqual(v.hexdigest(),h,f)
 def test_document_links(self):
  for f in [O/'README.md']:
   for target in re.findall(r'\]\(([^)]+)\)',f.read_text()):self.assertTrue((f.parent/target).exists(),target)
if __name__=='__main__':unittest.main()
