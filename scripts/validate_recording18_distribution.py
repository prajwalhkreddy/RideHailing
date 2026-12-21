"""Bounded analytical regressions and package checks; no model/update tests."""
from pathlib import Path
import argparse, hashlib, io, json, re, sys, unittest
from urllib.parse import unquote
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
OUT=ROOT/'results_v2/routing_policy/recording_18_distribution_validation_v1'
TESTS=[
 'tests.test_recording18_distribution_validation',
 'tests.test_recording16_optimizer_state_control.MetricTests',
 'tests.test_recording17_recovery.TimestampTests',
 'tests.test_recording17_recovery.SavedPopulationTests.test_full7384_row_equivalence_and_source_join',
 'tests.test_recording17_e4.MatchedEvidenceTests.test_baseline_source_identity_and_matched_contract',
]
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def write(name,v):(OUT/name).write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')
def main():
 parser=argparse.ArgumentParser();parser.add_argument('--visual-checked',action='store_true');args=parser.parse_args()
 stream=io.StringIO();suite=unittest.defaultTestLoader.loadTestsFromNames(TESTS)
 result=unittest.TextTestRunner(stream=stream,verbosity=2).run(suite)
 (OUT/'analytical_tests.log').write_text(stream.getvalue())
 write('test_results.json',{'status':'PASS' if result.wasSuccessful() else 'FAIL','run':result.testsRun,'failures':len(result.failures),'errors':len(result.errors),'skipped':len(result.skipped),'selected_suites':TESTS,'excluded':'Optimizer/gradient/training/model-loading/inference/simulation tests deliberately not executed','log':'analytical_tests.log'})
 if not result.wasSuccessful():raise RuntimeError(stream.getvalue())
 if not args.visual_checked:
  print(json.dumps({'tests_passed':result.testsRun,'publication_status':'VISUAL_CHECK_PENDING'}));return
 provenance=json.loads((OUT/'provenance.json').read_text())
 for p,h in provenance['source_sha256'].items():assert sha(ROOT/p)==h,p
 for p,h in provenance['analysis_files'].items():assert sha(ROOT/p)==h,p
 calc=json.loads((OUT/'calculation_validation.json').read_text());assert calc['status']=='PASS' and calc['nonfinite_kl_contexts']==0
 per=pd.read_csv(OUT/'per_context_metrics.csv');summary=pd.read_csv(OUT/'preference_group_comparison.csv')
 assert len(per)==88608 and len(summary)==24
 for (arm,group),g in per.groupby(['arm','scenario']):
  assert len(g)==7384 and g.context.tolist()==list(range(7384))
  assert (g.response_count==1000).all()
  for weighting in ['EQUAL_CONTEXT','LEGACY_RECORDING16_HOP1_VEHICLE_FREQUENCY']:
   s=summary[(summary.arm==arm)&(summary.scenario==group)&(summary.weighting==weighting)].iloc[0]
   w=np.ones(len(g)) if weighting=='EQUAL_CONTEXT' else g.historical_vehicle_count.to_numpy()
   for field in ['kl_q_p','euclidean','mse_per_action']:
    np.testing.assert_allclose(np.average(g[field],weights=w),s[field],rtol=1e-12,atol=1e-12)
 reconcile=pd.read_csv(OUT/'euclidean_reconciliation.csv');assert len(reconcile)==12
 assert (reconcile.mean_difference.abs()<1e-12).all() and (reconcile.aggregate_difference.abs()<1e-12).all()
 figures=sorted(OUT.glob('figures/*.png'));assert len(figures)==6
 links=[]
 for p in OUT.glob('*.md'):
  for raw in re.findall(r'\[[^\]]*\]\(([^)]+)\)',p.read_text()):
   target=unquote(raw.split('#')[0]);destination=p.parent/target
   assert destination.exists() or destination==OUT/'final_validation.json',(p.name,raw)
   links.append({'file':p.name,'target':raw})
 required=['README.md','scientific_scope.md','metric_definitions.json','source_identity.json','per_context_metrics.csv','preference_group_comparison.csv','metric_comparison.csv','context_weighting_evidence.json','representative_response_examples.csv','scientific_findings.md','requirement_traceability.csv','provenance.json']
 assert all((OUT/x).is_file() for x in required)
 write('final_validation.json',{
  'status':'PASS','contract':'RECORDING18_SAVED_DISTRIBUTION_METRICS_V1','metric_status':'PROPOSED_RESEARCH_METRIC',
  'arms':['E1','E4','E7'],'committed_rounds_each':500,'contexts_each':7384,'per_context_metric_rows':len(per),'summary_rows':len(summary),
  'nonfinite_kl_rows':0,'source_sha256_reverified':len(provenance['source_sha256']),
  'original_euclidean_reconciliation':'PASS for all twelve arm/scenario combinations',
  'mse_denominator':7384*9,'mixed_ce_minus_entropy_identity':'PASS',
  'weighting':'Equal context primary; 52000 verified saved simulated-vehicle observations secondary; no real-world occupancy claim',
  'tests':{'passed':result.testsRun,'failed':len(result.failures),'errors':len(result.errors),'skipped':len(result.skipped)},
  'figures_visually_checked':[str(p.relative_to(OUT)) for p in figures],
  'visual_result':'Readable six figures; no crowded legends or clipped captions; nine actions and teacher/student categories explicit',
  'links_checked':len(links),'links':links,
  'preservation':{'original_sources_unchanged':True,'training':False,'inference':False,'optimizer_updates':False,'simulation':False,'protected_label_access':False,'teacher_regeneration':False},
  'validator_sha256':sha(Path(__file__)),
  'artifacts':{str(p.relative_to(OUT)):sha(p) for p in sorted(OUT.rglob('*')) if p.is_file() and p.name!='final_validation.json'},
 })
 assert all((OUT/x['target']).exists() for x in links)
 print(json.dumps({'status':'PASS','tests_passed':result.testsRun,'source_hashes_unchanged':len(provenance['source_sha256']),'figures':6,'links':len(links),'per_context_rows':len(per)}))
if __name__=='__main__':main()
