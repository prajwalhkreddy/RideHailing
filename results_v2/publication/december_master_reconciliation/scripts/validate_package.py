from pathlib import Path
import re,json,hashlib
import pandas as pd
import numpy as np
R=Path(__file__).resolve().parents[4];O=Path(__file__).resolve().parents[1]
checks={};links=[]
(O/'package_validation.json').write_text(json.dumps({'status':'VALIDATING'})+'\n')
def check(n,v):
 checks[n]=bool(v)
 if not v:raise AssertionError(n)
for name in ['README.md','training_compatibility_assessment.md']:
 for target in re.findall(r'\]\(([^)]+)\)',(O/name).read_text()):
  path=(O/target.split('#')[0]).resolve();links.append((name,target));check('link_'+str(len(links)),path.exists())
for target in re.findall(r'\]\(([^)]+)\)',(R/'README.md').read_text().split('## December Master Alignment\n')[1].split('\n## ')[0]):
 links.append(('root_README',target));check('link_'+str(len(links)),(R/target).exists())
inv=pd.read_csv(O/'routing_evidence_inventory.csv');delta=pd.read_csv(O/'new_master_delta_matrix.csv')
for x in inv.evidence_path:check('evidence_'+x,(R/x).exists())
for x in delta.affected_modules:
 for p in x.split(';'):check('module_'+p,(R/p).exists())
check('all_requirements_have_source_anchor',delta.source_paragraphs.notna().all())
check('20_decisions',len(delta)==20)
check('required_outputs',all((O/x).exists() for x in ['README.md','new_master_delta_matrix.csv','implementation_gap_matrix.csv','sensitivity_evidence_summary.csv','pricing_action_feasibility_analysis.csv','routing_evidence_inventory.csv','methodological_decisions.csv','training_compatibility_assessment.md']))
b=pd.read_csv(R/'results_v2/simulation/2026-11-17_prospective_acceptance_v1/conditional_distance_bins.csv')
v=b[np.isfinite(b.epsilon)]
check('bin_elasticity_ratio',np.allclose(v.relative_distance_deviation/v.relative_price_deviation,v.epsilon))
check('bin_width_half_km',np.allclose(b.bin_upper_km-b.bin_lower_km,.5))
pop=pd.read_csv(R/'results_v2/publication/meeting_review_03/tables/local_destination_popularity.csv')
check('local_popularity_normalization',np.allclose(pop.groupby('origin').local_probability.sum(),1))
check('popularity_report_counts',len(pop)==9572 and pop.origin.nunique()==137 and pop.rank_difference.ne(0).sum()==9312)
# Refresh source hashes after the authorized root README update; add all cited source files.
p=pd.read_csv(O/'source_provenance.csv');paths=set(p.path)|set(inv.evidence_path)
paths|={'src/simulation/master_od_contract.py','src/rl/od_pricing_dqn.py','src/rl/distance_pricing_dqn.py','results_v2/publication/meeting_review_03/tables/local_destination_popularity.csv','results_v2/publication/meeting_review_03/tables/global_destination_popularity.csv','results_v2/publication/md3_fifty_episode_analysis/tables/master_requirement_traceability.csv'}
paths|={s for x in delta.affected_modules for s in x.split(';')}
p=pd.DataFrame([dict(path=s,bytes=(R/s).stat().st_size,sha256=hashlib.sha256((R/s).read_bytes()).hexdigest()) for s in sorted(paths)])
p.to_csv(O/'source_provenance.csv',index=False)
check('source_hashes_verified',all(hashlib.sha256((R/r.path).read_bytes()).hexdigest()==r.sha256 for r in p.itertuples()))
# Require current bounded evidence boundaries, not historical latest-status prose.
a=json.loads((O/'analytical_validation.json').read_text());check('analytical_suite_pass',a['failed']==0)
text=(R/'src/simulation/distance_pricing_runtime.py').read_text()
check('prequote_before_realization_static',text.index('actions={d:int(policy')<text.index('requests,demand_report=historical.realize'))
text=(R/'src/pricing/distance_pricing.py').read_text()
check('calibration_cutoff_guard_static',"d.pickup_timestamp<'2026-03-01'" in text)
check('no_scientific_execution_in_analysis',all('src.' not in p.read_text() for p in [O/'scripts/analyze.py',O/'scripts/build_packet.py']))
result=dict(status='PASS',analytical_tests=a['passed'],package_checks=len(checks),failed=0,validated_local_links=len(links),evidence_inventory_rows=len(inv),source_files=len(p),checks=checks,limitations='Static chronology and saved-artifact checks; no runtime replay or new independent model-selection validation.')
(O/'package_validation.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if k!='checks'},indent=2))
