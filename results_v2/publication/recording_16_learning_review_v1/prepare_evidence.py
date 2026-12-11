"""Read-only consolidation of completed evidence. No model libraries or inference."""
from pathlib import Path
import hashlib,json,shutil,csv
import pandas as pd
import numpy as np
ROOT=Path('/Users/prajwalhk/Keerthi/Implementation')
OUT=ROOT/'results_v2/publication/recording_16_learning_review_v1'
BASE=ROOT/'results_v2/routing_policy/recording_16_standalone_study'
OLD=ROOT/'results_v2/publication/recording_16_nonprivate_review/v1'
DIRS={'original':BASE/'action_support_v1/activation_v1/comparison_campaign_v1/comparison','stay':BASE/'stay_dominance_diagnosis_v1','generalization':BASE/'frozen_generalization_diagnosis_v1','isolation':BASE/'optimization_isolation_v1','audit':BASE/'optimization_result_audit_v1','reset':BASE/'fedavg_optimizer_state_isolation_v1','prior_review':OLD,'roadmap':BASE}
for d in ['sources','tables','figures']: (OUT/d).mkdir(exist_ok=True)
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for c in iter(lambda:f.read(1024*1024),b''):h.update(c)
 return h.hexdigest()
checks=[]; sources={}
def bind(p):
 p=p.resolve(); s=str(p.relative_to(ROOT)); sources[s]={'sha256':sha(p),'bytes':p.stat().st_size};return s
def check_man(key,fn,field='artifacts'):
 p=DIRS[key]/fn;d=json.loads(p.read_text());bind(p)
 for rel,expected in d[field].items():
  p1=(ROOT/rel) if rel.startswith(('results_v2/','results/','models/','src/','scripts/','tests/')) else p.parent/rel
  actual=sha(p1);assert actual==expected,(p1,actual,expected)
  bind(p1);checks.append({'manifest':str(p.relative_to(ROOT)),'file':str(p1.relative_to(ROOT)),'sha256':actual,'match':True})
for args in [('original','final_validation.json'),('isolation','final_validation.json'),('generalization','artifact_manifest.json'),('audit','validation.json','output_sha256'),('reset','final_validation.json'),('reset','ce_correction_validation.json','correction_hashes')]:check_man(*args)
selection={
'original':['README.md','final_validation.json','comparison_summary.csv','aggregation_history.csv','preference_group_metrics.csv','movement_distribution.csv','source_support_diagnostics.json','fedavg_loss_by_aggregation.png'],
'stay':['README.md','validation.json','teacher_action_distribution.csv','per_action_metrics.csv','action_confusion_by_hop.csv','preference_group_diagnostics.csv','utility_interpretation.md','diagnostic_summary.json'],
'generalization':['README.md','validation.json','artifact_manifest.json','training_state_metrics.csv','matched_development_metrics.csv','preference_conflict_analysis.csv','logit_margin_diagnostics.csv','train_development_shift.csv','diagnostic_configuration.json'],
'isolation':['README.md','final_validation.json','training_comparison.csv','budget_accounting.csv','optimization_diagnostics.csv','frozen_experiment_contract.json'],
'audit':['README.md','validation.json','scientific_interpretation.md','population_reconciliation.csv','agreement_ceiling_reconciliation.csv','cross_entropy_diagnostics.csv','federated_mechanism_inventory.csv','verified_comparison.csv','update_norm_summary.csv'],
'reset':['README.md','final_validation.json','training_comparison.csv','frozen_evaluation_comparison.csv','classwise_metrics.csv','confusion_matrices.csv','slot_metrics.csv','ce_correction_validation.json','optimizer_reset_validation.json','original_evaluation_reconciliation.csv','frozen_experiment_contract.json','corrected_evaluation_v1/metrics.csv','corrected_evaluation_v1/confusion_matrices.csv','loss_and_probability_figures/loss_and_probability.png'],
'prior_review':['tables/decision_matrix.csv','tables/coverage.csv','tables/participation.csv','tables/loss_diagnostics.csv','tables/six_level_evidence_matrix.csv','tables/preference_performance.csv','sources/roadmap_text.txt','sources/Recording_16_16_2_Implementation_Roadmap.docx','source_validation.json'],
'roadmap':['dp_protocol_decisions.md','normalization_contract.json','requirement_traceability.csv']}
for key,files in selection.items():
 for f in files:
  p=DIRS[key]/f;bind(p);dest=OUT/'sources'/key/f;dest.parent.mkdir(exist_ok=True,parents=True);shutil.copy2(p,dest);sources[str(p.relative_to(ROOT))]['package_copy']=str(dest.relative_to(OUT))
bind(ROOT/'scripts/recording16_optimizer_state_isolation.py')
# Table reconciliation uses saved numerical evidence only.
def read(k,p):return pd.read_csv(DIRS[k]/p)
orig=read('original','comparison_summary.csv');hist=read('original','aggregation_history.csv')
loss=read('prior_review','tables/loss_diagnostics.csv')
for h in [1,2,3]:
 g=hist[(hist.hop==h)&(hist.local_optimizer_updates>0)]
 assert len(g)==129 and g.federation_round.tolist()==list(range(1,130))
 assert g.local_optimizer_updates.sum()==129000
 r=loss[loss.hop==h].iloc[0]
 assert np.isclose(g.mean_local_ce.iloc[0],r.first_loss,atol=1e-14) and np.isclose(g.mean_local_ce.iloc[-1],r.last_loss,atol=1e-14)
train=read('isolation','training_comparison.csv');train=train[train.population=='TRAIN'].copy()
dev=read('reset','corrected_evaluation_v1/metrics.csv')
assert len(dev)==12 and np.isfinite(dev.masked_ce).all()
reset=read('reset','training_comparison.csv');rdev=read('reset','frozen_evaluation_comparison.csv')
cm=read('reset','confusion_matrices.csv')
# Integer training decisions exactly agree; mixture weighted counts tolerate CSV numeric roundtrip only.
for pop in ['TRAIN','DEV_PMIN_1','DEV_MIXTURE']:
 a=cm[(cm.arm=='ORIGINAL')&(cm.population==pop)].sort_values(['teacher','predicted'])['count'].to_numpy()
 b=cm[(cm.arm=='FEDAVG_ADAM_RESET_PER_BROADCAST_V1')&(cm.population==pop)].sort_values(['teacher','predicted'])['count'].to_numpy()
 assert len(a)==81 and np.array_equal(a,b),(pop,np.max(abs(a-b)))
new=reset[reset.arm=='FEDAVG_ADAM_RESET_PER_BROADCAST_V1'].iloc[0];old=reset[reset.arm=='ORIGINAL'].iloc[0]
raw=list(csv.DictReader((DIRS['reset']/'training_comparison.csv').open()))
rn=next(z for z in raw if z['arm']=='FEDAVG_ADAM_RESET_PER_BROADCAST_V1');ro=next(z for z in raw if z['arm']=='ORIGINAL')
delta={k:float(rn[k])-float(ro[k]) for k in ['accuracy','balanced_accuracy','nonstay_recall','stay_fraction','masked_ce']}
assert max(abs(delta[k]) for k in ['accuracy','balanced_accuracy','nonstay_recall'])<1e-12
(OUT/'tables/reset_decision_reconciliation.json').write_text(json.dumps({'original_readme_expansion_statement':'Preserved but not supported by action counts','cause':'Strict > comparisons at scripts/recording16_optimizer_state_isolation.py:189 treat CSV floating-point roundtrip residuals as improvement','raw_metric_deltas':delta,'confusion_matrices_exactly_equal':['TRAIN','DEV_PMIN_1','DEV_MIXTURE'],'scientific_conclusion':'NEGATIVE_BEHAVIORAL_RESULT; modest CE change, no action recovery; no justified expansion from this result alone'},indent=2))
train['ce_evidence']='Historical finite training aggregate; no new inference'
train.to_csv(OUT/'tables/training_fit.csv',index=False);dev.to_csv(OUT/'tables/corrected_development.csv',index=False)
# Target selected U1 is published max reachable minus target regret; not immediate utility.
orig['selected_target_u1']=orig.evaluation_maximum_reachable_u1-orig.evaluation_target_opportunity_regret
orig['derived_note']='selected target = maximum reachable U1 - target opportunity regret; arithmetic of persisted population means'
orig.to_csv(OUT/'tables/original_frozen_performance.csv',index=False)
reset.to_csv(OUT/'tables/adam_reset_training.csv',index=False);rdev.to_csv(OUT/'tables/adam_reset_development.csv',index=False)
req=[
('R01','U1-only routing; nine relative first-hop actions','COMPLETE','18D/50D/98D, fixed support, NONPRIVATE completed','Original configurations and frozen evaluation'),
('R02','Three-curve FedAvg experiment','COMPLETE','129 actual rounds per hop; 129000 local updates','Original aggregation_history.csv'),
('R03','Useful convergence before DP','PARTIAL','Loss falls; STAY collapse persists; useful convergence not demonstrated','Original plus training-state diagnoses'),
('R04','Price utility / regret comparison','COMPLETE','624000 decisions per arm; target and immediate utility separated','Original comparison_summary.csv'),
('R05','Satisfaction distribution','PENDING','U1 is modeled utility, not observed satisfaction; utility-band interpretation not frozen','Recording 16 roadmap section 8'),
('R06','Six price-preference levels','PARTIAL','Six support levels; learned-policy evaluation at only 0.5, 1.0, 1.5','six_level_evidence_matrix.csv'),
('R07','Homogeneous vs heterogeneous experiment','PARTIAL','Homogeneous training and mixed evaluation; fixed 1x diagnostic exists, not matched trajectory campaign','Generalization and corrected CE evidence'),
('R08','CE numerical validity','COMPLETE','Versioned stable masked-logit evaluation; 12 finite dev populations','ce_correction_validation.json'),
('R09','Optimizer mechanism isolation','PARTIAL','Central control and negative 1-hop Adam reset complete; dominant mechanism unresolved','Optimization isolation and reset'),
('R10','DP matched neighbourhood comparison','PENDING','No private run; privacy budget and release decisions unset','dp_protocol_decisions.md'),
('R11','Greedy / full-system ablations and U2/U3','PENDING','No matched closed-loop greedy baseline or pricing/dispatch/charging ablations','Recording 16 roadmap'),
('R12','Causal inputs and frozen normalization','COMPLETE','Verified identities; inherited offline Feb15 fit is not prospective Jan6-only','Original source provenance')]
pd.DataFrame(req,columns=['id','requirement','status','finding','evidence']).to_csv(OUT/'requirement_completion_matrix.csv',index=False)
dec=[
('D01','Scientific gate before DP','Decide an explicit useful NONPRIVATE learning criterion across action agreement, non-STAY recall, stable development CE and achieved utility. Current collapse does not satisfy the roadmap intent.','PENDING_APPROVAL','Freeze criteria and one diagnostic protocol, not a campaign'),
('D02','Next optimizer question','If further fitting is authorized, isolate one remaining mechanism: effective global-update cadence versus matched presentation count; predefine budgets and retained round-level update evidence. Do not repeat Adam reset without a new hypothesis.','PENDING_APPROVAL','No learning-rate/local-step search authorized here'),
('D03','Population and preference target','Choose homogeneous/mixed training and evaluation, six-level coverage and tie-aware utility reporting; define offline versus prospective normalization lineage.','PENDING_APPROVAL','Public state cannot resolve conflicting private labels'),
('D04','DP threat model and releases','Confirm driver-level replacement unit, trusted aggregator, fixed participation and composition across all arms/releases; restrict local memories, preferences and optimizer/RNG state.','PENDING_APPROVAL','Proposed design only, not an executed privacy guarantee'),
('D05','DP numerical protocol and implementation','Freeze C, noise multiplier, epsilon, delta, accountant, total releases and budget stop. Approve secure noise and recovery/release handling.','PENDING_APPROVAL','No numerical privacy parameters selected'),
('D06','Evaluation / satisfaction releases','Decide public versus private evaluation statistics and any additional privacy treatment; freeze modeled satisfaction bands and matched baselines.','PENDING_APPROVAL','Utility is not observed subjective satisfaction')]
pd.DataFrame(dec,columns=['id','decision','question_or_action','status','constraint']).to_csv(OUT/'scientific_decisions_and_pending_work.csv',index=False)
manifest={'scope':'READ_ONLY_SCIENTIFIC_CONSOLIDATION','source_root':str(ROOT),'support_contract':'APPROVED_ACTION_SUPPORT_V1','support_fingerprint':'46ca7d9b6740ea2728d38f924d68e01834b8c53b219d2f87f0e1b0966b385f08','ce_contract':'MASKED_LOGIT_SPACE_CE_V1','optimizer_control':'FEDAVG_ADAM_RESET_PER_BROADCAST_V1','sources':sources,'published_hash_checks':checks,'new_training':False,'new_inference':False,'simulation':False,'protected_data_access':False}
(OUT/'evidence_provenance_manifest.json').write_text(json.dumps(manifest,indent=2))
(OUT/'source_validation.json').write_text(json.dumps({'status':'PASS','published_artifact_hashes_verified':len(checks),'bound_sources':len(sources),'original_comparison_hashes_verified':7,'corrected_development_populations':12,'reset_confusion_matrices_exactly_equal':3,'adam_reset_expansion_narrative_conflict':True,'historical_files_modified':False,'new_inference':False,'new_training':False},indent=2))
shutil.copy2(DIRS['original']/'fedavg_loss_by_aggregation.png',OUT/'figures/original_three_hop_fedavg_loss.png')
print(json.dumps({'hash_checks':len(checks),'sources':len(sources),'reset_deltas':delta,'status':'PASS'}))
