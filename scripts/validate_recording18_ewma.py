"""Bounded saved-slot and reference validation. No runtime, model, or optimizer execution."""
from pathlib import Path
import sys,json,hashlib,gzip,io,unittest,subprocess,re
from dataclasses import asdict
from collections import Counter,defaultdict
from zipfile import ZipFile
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.routing_study.ewma_validation import VERSION,price_update,saved_slot_update
from src.simulation.master_od_contract import ewma
from src.simulation.operational_state import SmoothingParameters

OUT=ROOT/'results_v2/routing_policy/recording_18_ewma_validation_v1'
DOC=ROOT/'notebooks/plan/masterdocument'
R=ROOT/'results_v2/pricing_dqn/corrected_md3_two_episode_review/unattended_run_001'
S=ROOT/'results_v2/routing_policy/recording_18_seed_replication_v1'
L=ROOT/'results_v2/routing_policy/recording_18_learning_rate_v1'
B=ROOT/'results_v2/routing_policy/recording_17_eq19_routing_v1'
old_hashes={};checks=[]
def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
 return h.hexdigest()
def track(path):
 path=Path(path);old_hashes[str(path.relative_to(ROOT))]=sha(path);return path

def read(path):return json.loads(track(path).read_text())
def check(label,condition):
 if not bool(condition):raise AssertionError(label)
 checks.append(label)
def near(label,a,b):check(label,np.allclose(a,b,rtol=1e-12,atol=1e-12))
def write(name,data): (OUT/name).write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
def relative(path):return str(Path(path).relative_to(ROOT))
def link(path):
 import os
 return os.path.relpath(path,OUT).replace(' ','%20')

def main():
 OUT.mkdir(exist_ok=True,parents=True)
 source_files=['src/simulation/master_od_contract.py','src/simulation/master_operational_state.py',
  'src/simulation/research_observability.py','src/simulation/operational_state.py','src/simulation/statistics.py',
  'src/simulation/diagnostic_capture.py','src/simulation/distance_pricing_runtime.py',
  'src/simulation/distance_pricing_checkpoint.py','src/simulation/corrected_md3_campaign.py',
  'src/simulation/final_production.py','src/routing/research_hierarchy.py','src/pricing/distance_pricing.py',
  'src/rl/distance_pricing_dqn.py','src/routing_study/core.py','src/routing_study/recording17.py',
  'src/routing_study/recording18_learning_rate.py',
  'tests/test_research_observability.py','tests/test_operational_grid_state.py','tests/test_master_od_math.py','tests/test_statistics.py']
 # Only known local files; a renamed optional historical module is not searched broadly.
 for name in source_files:
  if (ROOT/name).is_file():track(ROOT/name)
 docs={}
 ns={'w':'http://schemas.openxmlformats.org/wordprocessingml/2006/main'}
 for name in ['FINAL_COMBINED_MASTER_DOCUMENT_NO_CONTENT_OMITTED.docx','Final_Implementation_Decisions_Six_Pending_Questions.docx','Three_Recordings_Detailed_Explanation_Updated.docx']:
  p=track(DOC/name);root=ET.fromstring(ZipFile(p).read('word/document.xml'))
  docs[name]=[''.join(t.text or '' for t in el.findall('.//w:t',ns)) for el in root.findall('.//w:p',ns)]
 master=docs['FINAL_COMBINED_MASTER_DOCUMENT_NO_CONTENT_OMITTED.docx'];dec=docs['Final_Implementation_Decisions_Six_Pending_Questions.docx'];guidance=docs['Three_Recordings_Detailed_Explanation_Updated.docx']
 check('direct master equations located',master[556].startswith('(5)') and master[557].startswith('(6)') and 'μ(g,t−1)' in master[557])
 check('decision source discrepancy located','smoothing rule' in dec[9] and '0.1/(1+t)' in dec[45])
 check('zero convention accurately qualified','proposed implementation convention' in dec[41])
 check('meeting alpha beta qualification','experimental recommendations' in guidance[79])
 decision=read(L/'evaluation_metric_decision.json')
 lr=read(L/'final_validation.json');seed=read(S/'final_validation.json');read(S/'scientific_contract.json')
 geometry=read(B/'geometry_decision.json')
 for p in [B/'scientific_contract.json',B/'normalization_bounds.json',B/'preference_protocol.json',
           B/'e4_normalized_quantized_10bin_v1/final_validation.json',B/'e7_normalized_capacity_128_64_v1/final_validation.json',
           S/'R1/final_validation.json',S/'R2/final_validation.json',S/'scientific_report.md']:
  track(p)
 check('existing completed schedule',lr['status']=='COMPLETE' and lr['rounds']==500 and lr['optimizer_updates']==500000)
 check('existing completed seed evidence',seed['status']=='COMPLETE' and seed['comparison_ready'])
 check('frozen no smoothing',decision['status']=='FROZEN_BY_USER_DECISION' and 'No epsilon/smoothing/clipping' in decision['zero_policy'])
 check('geometry remains blocked',geometry['exact_36d_offsets'] is None and geometry['exact_54d_offsets'] is None)
 lrcsv=track(L/'kl_comparison.csv')
 if relative(lrcsv) in lr['artifacts']:check('published LR summary hash',sha(lrcsv)==lr['artifacts'][relative(lrcsv)])
 k=pd.read_csv(lrcsv);k=k[k.weighting=='EQUAL_CONTEXT'];negative=[]
 for group in ['H05','H10','H15','MIXED']:
  rows=k[k.scenario==group];base=float(rows[rows.arm=='E7_REFERENCE'].kl_q_p.iloc[0]);tested=float(rows[rows.arm=='E7_INVERSE_ROUND'].kl_q_p.iloc[0])
  check('negative schedule '+group,tested>base)
  negative.append(dict(group=group,constant_0001_kl=base,inverse_round_kl=tested))
 # Check mathematical re-indexing only. Do not import the learner module.
 for r in range(1,501):check('schedule equivalence '+str(r),.1/(1+(r-1))==.1/r)

 suite_names=['tests.test_recording18_ewma_validation', 'tests.test_research_observability',
              'tests.test_operational_grid_state','tests.test_statistics',
              'tests.test_master_od_math.MasterMathTests.test_previous_mean_deviation']
 loader=unittest.TestLoader();suite=unittest.TestSuite(loader.loadTestsFromName(n) for n in suite_names)
 stream=io.StringIO();res=unittest.TextTestRunner(stream=stream,verbosity=2).run(suite)
 (OUT/'tests.log').write_text(stream.getvalue())
 tests=dict(run=res.testsRun,failures=len(res.failures),errors=len(res.errors),selection=suite_names,
            scope='Analytical fixtures, state-update unit tests and legacy statistics; no optimizer, inference or runtime rollout tests')
 write('test_results.json',tests)
 check('focused and bounded regression tests',res.wasSuccessful())

 # Earliest committed real-data slot, selected by fixed sequence, not outcomes.
 review=R/'scientific/review/000001';diag=R/'scientific/diagnostics/000001'
 final=read(R/'final_validation.json');check('saved integrated evidence ready',final['REVIEW_READY'] and final['committed_slots']==32)
 m=read(review/'manifest.json');complete=read(review/'complete.json')
 stage=read(diag/'stage.json');binding=read(diag/'binding.json');done=read(diag/'complete.json')
 payload=read(diag/'public.json');passfile=track(review/'passengers.jsonl.gz')
 anchor=read(ROOT/'results_v2/publication/corrected_md3_two_episode_meeting_review/v1/provenance.json')
 check('published review manifest identity',sha(review/'manifest.json')==anchor['source_hashes'][relative(review/'manifest.json')])
 check('committed review receipt',sha(review/'manifest.json')==complete['review_manifest_sha256'])
 check('genuine passenger evidence hash',sha(passfile)==m['components']['passengers.jsonl.gz'])
 check('genuine operational evidence hash',sha(diag/'public.json')==m['diagnostic_public_hash']==stage['files']['public.json'])
 check('committed diagnostic receipts',done['status']=='COMPLETE' and done['stage_sha256']==sha(diag/'stage.json') and done['binding_sha256']==sha(diag/'binding.json'))
 check('same scientific checkpoint binding',complete['checkpoint_manifest_sha256']==binding['checkpoint_manifest_sha256']==done['checkpoint_manifest_sha256'])
 check('same partition lineage',stage['lineage']==binding['lineage']==done['lineage'] and stage['key']==done['key']=='000001')
 check('bounded unprotected slot',m['start']=='2026-03-01 05:00:00+00:00' and m['end']=='2026-03-01 05:30:00+00:00' and m['episode']==1 and m['slot']==1)
 check('diagnostics same slot',payload['meta']['start_utc']==m['start'] and payload['meta']['end_utc']==m['end'] and payload['meta']['episode']==1 and payload['meta']['slot']==1)
 with gzip.open(passfile,'rt') as stream:records=[json.loads(s) for s in stream]
 check('unique original eligible requests',len(records)==m['eligible'] and len({r['request_id'] for r in records})==len(records))
 check('population reconciliation',m['source_rows']==m['eligible']+m['excluded'])
 bygrid=defaultdict(list)
 for row in records:bygrid[row['origin_grid']].append(row)
 check('valid-grid records only',set(bygrid)<=set(range(142)))
 ew={(r['grid'],r['equation']):r for r in payload['ewma']}
 check('142 grid Eq5/Eq6 records',all((g,e) in ew for g in range(142) for e in [5,6]))
 outputs=[]
 for g in range(142):
  mu,sg=ew[g,5],ew[g,6]
  check('saved metadata '+str(g),mu['field']=='mu' and sg['field']=='sigma' and mu['units']==sg['units']=='USD' and mu['observation_timestamp']==sg['observation_timestamp']==m['end'])
  result=saved_slot_update(mu['previous'],sg['previous'],bygrid[g],grid=g,
      slot_start=m['start'],slot_end=m['end'],update_at=m['end'],alpha=mu['coefficient'],beta=sg['coefficient'])
  check('dispatch count '+str(g),result.successful_dispatch_count==mu['observation_count']==sg['observation_count'])
  if result.zero_dispatch:
   check('null samples hold '+str(g),mu['observation'] is None and sg['observation'] is None and mu['no_observation_path']==sg['no_observation_path']=='hold')
  else:near('genuine samples '+str(g),[result.mean_sample,result.deviation_sample],[mu['observation'],sg['observation']])
  near('saved updates '+str(g),[result.mu_new,result.sigma_new],[mu['updated'],sg['updated']])
  # The integrated recurrence is invoked purely as a function, without runtime initialization.
  params=SmoothingParameters(mu['coefficient'],sg['coefficient'],.3,.3,1e-6)
  fares=[r['P_offer'] for r in bygrid[g] if r['dispatch_outcome']=='ACCEPTED_AND_ASSIGNED']
  current=ewma([mu['previous'],sg['previous'],0,0],fares,None,params)[:2]
  near('current integrated function '+str(g),current,[mu['updated'],sg['updated']])
  counts=Counter(r['dispatch_outcome'] for r in bygrid[g])
  outputs.append(dict(episode=1,slot=1,grid=g,source_slot_start_utc=m['start'],update_at_utc=m['end'],
      **asdict(result),eligible_requests=len(bygrid[g]),rejected=counts['PASSENGER_REJECTED'],accepted_unmatched=counts['ACCEPTED_BUT_UNMATCHED'],
      saved_mu_new=mu['updated'],saved_sigma_new=sg['updated'],mu_error=result.mu_new-mu['updated'],sigma_error=result.sigma_new-sg['updated']))
 frame=pd.DataFrame(outputs);frame.to_csv(OUT/'saved_evidence_comparison.csv',index=False)
 counts=Counter(r['dispatch_outcome'] for r in records)
 near('dispatch reward total',frame.successful_dispatch_revenue.sum(),payload['summary']['system_revenue'])
 near('recorded reward total',sum(r['reward_contribution'] for r in records),payload['summary']['system_revenue'])
 check('full eligible partition compared',sum(counts.values())==len(records) and int(frame.successful_dispatch_count.sum())==counts['ACCEPTED_AND_ASSIGNED'])
 evidence=dict(selection='Earliest committed slot only: Episode1 Slot1; no later slot inspected',run=relative(R),
    source_slot_start_utc=m['start'],update_at_utc=m['end'],source_rows=m['source_rows'],eligible=len(records),excluded=m['excluded'],outcomes=dict(counts),
    grids=142,grids_with_dispatch=int((~frame.zero_dispatch).sum()),zero_dispatch_grids=int(frame.zero_dispatch.sum()),
    successful_dispatch_revenue_usd=float(frame.successful_dispatch_revenue.sum()),
    saved_alpha=sorted(frame.alpha.unique().tolist()),saved_beta=sorted(frame.beta.unique().tolist()),
    max_abs_mu_error=float(frame.mu_error.abs().max()),max_abs_sigma_error=float(frame.sigma_error.abs().max()),
    comparison_tolerance=dict(rtol=1e-12,atol=1e-12),all_saved_updates_match=True,
    scientific_checkpoint_receipt=complete['checkpoint_manifest_sha256'],
    full_checkpoint_available=(Path(binding['checkpoint_path'])/'manifest.json').exists(),
    limits=['The early full checkpoint was subject to rolling retention; verified saved commit receipts, not reloaded learner state.',
            'source_pickup is request-event time; separate exact per-passenger dispatch timestamps/vehicle IDs are not present in this export.',
            'Final committed outcomes and prior/updated states suffice for this slot-level calculation; no missing events fabricated.',
            'Original TLC observed_fare is not used as successful-dispatch revenue.',
            'This checks one saved slot, not all32 slots or fleet/charging correctness.'])
 write('saved_evidence_validation.json',evidence)

 contract=dict(version=VERSION,status='STANDALONE_REFERENCE_VALIDATED_NOT_RUNTIME_ADOPTION',
   equations={'5':'mean_sample=successful_dispatch_revenue/count; mu_new=alpha*mean_sample+(1-alpha)*mu_previous',
              '6':'deviation_sample=mean(abs(successful_dispatch_price-mu_previous)); sigma_new=beta*deviation_sample+(1-beta)*sigma_previous'},
   units={'mu':'USD','sigma':'USD: EWMA absolute deviation, not population SD/variance','revenue':'USD','count':'successful simulator assignments'},
   implementation={'existing_scalar_reference':'src/simulation/research_observability.py:ewma_reference',
                   'existing_integrated_recurrence':'src/simulation/master_od_contract.py:ewma',
                   'new_validation_boundary':'src/routing_study/ewma_validation.py',
                   'integration_modified':False,'extra_frequency_wait_arguments':'Neutral helper arguments only; no Eq7/Eq8 output or charging-Z implementation'},
   zero_dispatch={'mu':'carry forward','sigma':'carry forward','sample_statistics':None,'zero_dispatch':True,
                  'authority':'Proposed implementation convention explicitly requested for standalone validation; not a journal requirement'},
   coefficients={'proposal_only':{'alpha':.1,'beta':.1},'saved_integrated_evidence':{'alpha':.3,'beta':.3},
                 'reference_domain':'finite [0,1], including analytical endpoint tests','integrated_domain_unchanged':'(0,1] via existing SmoothingParameters','integrated_parameters_overwritten':False},
   temporal={'window':'completed previous half-hour [start,end), elapsed UTC','update_at':'exactly previous slot end','outcome_availability':'source-bound completed-slot commit required by caller','request_timestamp':'source_pickup, not fabricated dispatch event time','future_or_foreign_records':'reject'},
   selection={'outcome':'ACCEPTED_AND_ASSIGNED','fare':'recorded P_offer; reconcile to reward_contribution','excluded':['PASSENGER_REJECTED','ACCEPTED_BUT_UNMATCHED'],'unknown_outcome':'reject'},
   historic_statistics={'routing_onehop':'population SD ddof0 remains unchanged','legacy_operational_state':'population-SD smoothing remains unchanged'},
   geometry='36D/54D BLOCKED: exact ordered offsets, dimensional definition, indexing/ties, path and boundary support approval required',
   sources=[dict(path=str((DOC/n).relative_to(ROOT)),sha256=old_hashes[relative(DOC/n)]) for n in docs])
 write('eq05_eq06_contract.json',contract)

 (OUT/'decision_reconciliation.md').write_text(f'''# 21 December decision reconciliation addendum v1

This is an addendum, not an overwrite of the supplied decision document. All three named DOCX sources are present locally and were read directly from their actual `word/document.xml`. Paragraph references below are zero-based XML indices, including table paragraphs, not page numbers. The current explicit task resolves conflicts with proposals in the six-decision document. No original-paper verification beyond these supplied documents is claimed.

| Decision | Versioned status | Reconciliation |
|---|---|---|
| D1: distribution discrepancy | RETAIN FROZEN | Mean equal-context KL(q\\|\\|p), empirical utility responses q to model p, in nats. The decision document calls them P and Q: map P=q, Q=p. Use stable log probabilities; q=0 contributes0; positive q at true p=0 gives infinity; invalid masked mass fails. No arbitrary smoothing/clipping. This supersedes the document's smoothing request in paragraphs9 and57. |
| D2: weighting | RETAIN FROZEN | Equal-context primary; fixed legacy simulated occupancy only supplementary. Its52,000 simulated roster observations are not human occupancy, are policy-dependent and not preference-specific. See existing frozen metric decision; do not recompute weights. |
| D3: higher hops | BLOCKED | Exact ordered two/three-hop offsets, dimensions, paths and first-hop approval remain missing (decision paragraphs17-28,65; meeting paragraph88). No36D/54D builders. |
| D4: ties | RETAIN HISTORICAL | STAY,N,NE,E,SE,S,SW,W,NW; deterministic first exact maximum of unrounded raw utility. Preserve teachers. Master left-first discrepancy and5,720 tie-sensitive historical labels remain documented. New higher-hop conventions still need explicit approval; this does not silently adopt a new geometry. |
| D5: Eq5/Eq6 | REFERENCE VALIDATED | Alpha smooths successful-dispatch mean; beta smooths absolute deviation around the PREVIOUS mean, not variance or population SD. Proposal alpha=beta=0.1 is analytical only; saved integrated alpha=beta=0.3 remains unchanged. Zero-dispatch carry-forward is a proposed convention, not a journal requirement. |
| D6: learning rate | COMPLETE - NEGATIVE | For actual rounds r=1..500, set t=r-1;0.1/(1+t)=0.1/r. This exact treatment already completed500 rounds,500,000 local updates,32 million presentations. The proposed repeat in paragraphs43-61 is superseded. No repeat, extra seed, or new schedule is recommended. |

## Completed learning-rate evidence (unchanged)

| Group | Constant0.001 mean KL | Tested0.1/r mean KL |
|---|---:|---:|
'''+''.join(f"| {x['group']} | {x['constant_0001_kl']:.9f} | {x['inverse_round_kl']:.9f} |\n" for x in negative)+f'''
All four development KLs worsened. This is the saved seed42 treatment result, not a claim that every possible schedule is inferior. The completed two-seed capacity finding remains unchanged: normalized18D,128-64-9,constantAdam0.001 is the current tested one-hop reference, without significance or real-world superiority claims.

## Direct source locators

- [Six-decision document]({link(DOC/'Final_Implementation_Decisions_Six_Pending_Questions.docx')}): paragraphs4-16 (metrics),17-33 (geometry/ties),34-41 (equations and zero dispatch),42-61 (schedule/repeat recommendation).
- [Combined master]({link(DOC/'FINAL_COMBINED_MASTER_DOCUMENT_NO_CONTENT_OMITTED.docx')}): paragraphs553-557, successful dispatch reward and exact Eq5/Eq6; paragraph50, left-first indexing. It does not prescribe a zero-dispatch fallback.
- [Updated recording guidance]({link(DOC/'Three_Recordings_Detailed_Explanation_Updated.docx')}): paragraphs72-80, alpha/beta and previous-mean absolute deviation; paragraph88, unresolved geometry.
- [Frozen distribution decision]({link(L/'evaluation_metric_decision.json')}), [completed LR validation]({link(L/'final_validation.json')}), [saved KL table]({link(L/'kl_comparison.csv')}).
- [Completed two-seed conclusion]({link(S/'scientific_report.md')}) and [existing geometry decision sheet]({link(ROOT/'results_v2/publication/recording_18_multihop_decision_v1/scientific_decisions.md')}).

The earlier geometry packet's D1-D6 labels name geometry sub-decisions, not this document's six research questions. That approval sheet remains pending; this addendum does not imply geometry approval.
''')
 example=frame.loc[frame.successful_dispatch_count.idxmax()]
 (OUT/'README.md').write_text(f'''# Recording 18: decision reconciliation and Eq5/Eq6 reference validation

**Complete: bounded reference validation. Integrated MD3 and historical routing experiments are unchanged.** The actual six-decision DOCX is present and directly verified. [Read the versioned correction/addendum](decision_reconciliation.md).

## Existing functionality reused

`src/simulation/research_observability.py::ewma_reference` already supplies an independent scalar implementation; `src/simulation/master_od_contract.py::ewma` implements the master recurrence used by `MasterOperationalGridState`. The new [standalone audit boundary]({link(ROOT/'src/routing_study/ewma_validation.py')}) delegates to the existing scalar helper. It adds explicit finite coefficients/measurements, successful-outcome/reward and UTC slot checks, duplicate rejection, sample/revenue outputs and a zero-dispatch flag. It is not imported by an integrated runtime.

For successful offered prices p:

- mean_sample = sum(p)/N; mu_new = alpha*mean_sample + (1-alpha)*mu_previous.
- deviation_sample = mean(abs(p-mu_previous)); sigma_new = beta*deviation_sample + (1-beta)*sigma_previous.
- N=0: retain both estimates, report null samples and zero_dispatch=true. This proposed implementation convention is not specified by the journal.

All prices, means and deviations are USD; sigma is absolute deviation, not variance or population SD. Alpha=beta=0.1 is a proposed experimental setting only. The actual saved integrated run used0.3/0.3 and was compared with those exact coefficients. Analytical endpoint tests allow[0,1]; the integrated configuration's existing(0,1] domain is preserved.

## Tests

**{tests['run']} tests passed, zero failures/errors.** [Focused tests]({link(ROOT/'tests/test_recording18_ewma_validation.py')}), [test results](test_results.json), [full bounded log](tests.log). Coverage: hand arithmetic, multiple destinations, rejected/unmatched exclusion, no-dispatch denominator, zero deviation, finite values/overflow, coefficient boundaries, previous-mean and sequential updates, repeatability/input/RNG preservation, UTC/DST and future-data rejection, reward consistency and historical population-SD behavior. No optimizer, model inference or simulation rollout was executed.

## One genuine saved-slot comparison

Fixed selection: corrected-MD3 Episode1 Slot1,2026-03-01 05:00-05:30 UTC (00:00-00:30 New York). Final committed passenger records and actual pre/post grid state suffice; no taxi history was regenerated.

- Source population: {m['source_rows']:,} rows = {m['eligible']:,} eligible + {m['excluded']} excluded.
- Eligible outcomes: {counts['ACCEPTED_AND_ASSIGNED']:,} successful assignments; {counts['PASSENGER_REJECTED']:,} rejected; {counts['ACCEPTED_BUT_UNMATCHED']:,} accepted-unmatched.
- Successful-dispatch revenue: ${evidence['successful_dispatch_revenue_usd']:,.2f}; use recorded offered prices, never original TLC `observed_fare`.
- All142 grids compared: {evidence['grids_with_dispatch']} with successes and {evidence['zero_dispatch_grids']} zero-dispatch carry-forward cases.
- Maximum absolute discrepancies: mean {evidence['max_abs_mu_error']:.3g} USD; deviation {evidence['max_abs_sigma_error']:.3g} USD, within1e-12 relative/absolute tolerance.
- Example grid{int(example.grid)}: N={int(example.successful_dispatch_count)}, revenue=${example.successful_dispatch_revenue:.6f}, prior mean={example.mu_previous:.9f}, prior deviation={example.sigma_previous:.9f}, sample mean={example.mean_sample:.9f}, sample previous-mean deviation={example.deviation_sample:.9f}, updated mean={example.mu_new:.9f}, updated deviation={example.sigma_new:.9f} USD.

[All142 grid calculations](saved_evidence_comparison.csv) and [source/reconciliation details](saved_evidence_validation.json). The original eligible passenger partition and public diagnostic payload are hash-bound to the same saved scientific checkpoint receipt. The early full checkpoint was subject to rolling retention; no weights were loaded or restoration claimed. Request-event timestamps and final slot outcomes establish the slot boundary; the export lacks separate exact per-passenger dispatch timestamps and assigned vehicle IDs, so no missing event histories are inferred. This validates one slot, not a new fleet or charging experiment.

## Preserved scope and remaining dependency

[Contract](eq05_eq06_contract.json), [source provenance](provenance.json), [validation](validation.json), [reproduction script]({link(Path(__file__))}). Historical population-SD features, teacher labels/masks/ties, E1/E4/E7, seed42/43 results, the negative learning-rate run, integrated EWMA parameters, models and scientific documents are unchanged. No protected March labels were accessed. Charging-Z/DP is not implemented.

Next single task: obtain explicit approval of the ordered higher-hop geometry, dimensions, action/tie conventions, first-hop path and boundary/support rules in the existing decision sheet; only then implement separately versioned static geometry/teacher builders. Do not repeat the completed learning-rate experiment.

Reproduce with `PYTHONDONTWRITEBYTECODE=1 TF_CPP_MIN_LOG_LEVEL=3 /Users/prajwalhk/miniconda3/envs/ridehailing-phd/bin/python scripts/validate_recording18_ewma.py` from the repository root. Only this versioned evidence directory is written by the validator.
''')
 # Source anchors before/after tests and comparison; no model checkpoint loading.
 for name,h in old_hashes.items():check('preserved '+name,sha(ROOT/name)==h)
 new_files=['src/routing_study/ewma_validation.py','tests/test_recording18_ewma_validation.py','scripts/validate_recording18_ewma.py']
 provenance=dict(version=VERSION,date='2026-12-21',git_head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
    source_sha256=old_hashes,new_implementation_sha256={p:sha(ROOT/p) for p in new_files},direct_documents_available=list(docs),
    source_locators={'combined_master':[553,556,557],'six_decisions':[9,11,18,30,32,36,38,40,41,45,46,57,61],'updated_guidance':[74,77,78,79,80]},
    previous_experiments='Read completed manifests and exact cited summary only; no experiment rerun or broad re-audit',
    saved_partition='scientific/review/000001 and scientific/diagnostics/000001 only',
    preserved_source_count=len(old_hashes),integrated_scientific_code_modified=False,models_loaded=False,
    training=False,inference=False,simulation=False,protected_labels_accessed=False)
 write('provenance.json',provenance)
 write('validation.json',{'status':'CHECKING_LINKS'})
 links=[]
 from urllib.parse import unquote
 for doc in OUT.glob('*.md'):
  for _,url in re.findall(r'\[([^\]]*)\]\(([^)]+)\)',doc.read_text()):
   check('link '+url,(doc.parent/unquote(url.split('#')[0])).resolve().is_file());links.append(dict(document=doc.name,target=url))
 write('validation.json',dict(status='PASS_STANDALONE_VALIDATION',tests=tests,checks_passed=len(checks),checks=checks,
   saved_evidence=evidence,source_hashes_unchanged=len(old_hashes),decision_status={'D1':'RETAIN_FROZEN','D2':'RETAIN_FROZEN','D3':'BLOCKED_GEOMETRY','D4':'PRESERVE_HISTORICAL','D5':'REFERENCE_VALIDATED_PROPOSED_COEFFICIENTS_NOT_ADOPTED','D6':'COMPLETE_NEGATIVE_NO_REPEAT'},
   links_checked=len(links),links=links,training=False,inference=False,simulation=False,protected_labels_accessed=False,
   artifacts={p.name:sha(p) for p in sorted(OUT.iterdir()) if p.is_file() and p.name!='validation.json'}))
 print(json.dumps(dict(status='PASS',tests=tests['run'],checks=len(checks),source_hashes=len(old_hashes),evidence=evidence),indent=2))

if __name__=='__main__':
 try:main()
 except Exception:
  import traceback
  OUT.mkdir(exist_ok=True,parents=True)
  (OUT/'failure_traceback.txt').write_text(traceback.format_exc())
  write('validation.json',{'status':'FAILED_VALIDATION','traceback':'failure_traceback.txt','training':False})
  raise
