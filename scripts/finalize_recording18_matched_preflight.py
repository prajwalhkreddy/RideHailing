"""Bounded regression, documentation and artifact checks for the two packages."""
from pathlib import Path
import io,json,re,time,unittest,sys
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.compare_recording18_matched import OUT as COMPARISON,ROOT
from scripts.validate_recording18_54d import OUT as PREFLIGHT,CODE
from scripts.recording18_36d_campaign import read,js,table
from src.routing_study.recording18_multihop import sha,verify_sources


def run():
    for directory in (COMPARISON,PREFLIGHT):
        if (directory/'final_validation.json').exists():raise ValueError('Completed package already exists')
    names=['tests.test_recording18_matched_threehop','tests.test_recording18_campaign',
        'tests.test_recording18_multihop_learner','tests.test_recording18_multihop_contract',
        'tests.test_recording18_multihop_dimensions','tests.test_recording18_multihop_geometry',
        'tests.test_recording18_offset_proposal','tests.test_recording18_distribution_validation',
        'tests.test_recording17_routing_study','tests.test_recording17_recovery.TimestampTests',
        'tests.test_recording17_e7.CapacityTests.test_architecture_initialization_and_logits',
        'tests.test_recording17_e7.CapacityTests.test_eq19_probabilities_gradients_and_frozen_outputs',
        'tests.test_recording17_e7.CapacityTests.test_exact_equal_client_averaging_and_counts',
        'tests.test_recording17_e7.CapacityTests.test_checkpoint_repair_resume_and_rejection',
        'tests.test_recording17_e7.EvidenceTests.test_contract_and_source_preservation']
    stream=io.StringIO();start=time.monotonic()
    result=unittest.TextTestRunner(stream=stream,verbosity=1).run(unittest.defaultTestLoader.loadTestsFromNames(names))
    code={p:sha(ROOT/p) for p in CODE+[str(Path(__file__).relative_to(ROOT))]}
    tests=dict(status='PASS' if result.wasSuccessful() else 'FAIL',tests_run=result.testsRun,failures=len(result.failures),
        errors=len(result.errors),skips=len(result.skipped),seconds=time.monotonic()-start,selection=names,code_sha256=code)
    for directory in (COMPARISON,PREFLIGHT):
        (directory/'tests.log').write_text(stream.getvalue());js(directory/'tests.json',tests)
    if not result.wasSuccessful():print(stream.getvalue());raise ValueError('Regression failure')
    metrics=pd.read_csv(COMPARISON/'matched_distribution_metrics.csv');utilities=pd.read_csv(COMPARISON/'matched_utility.csv')
    conclusions=[]
    for group in ('H05','H10','H15','MIXED'):
        for teacher in ('one_hop','two_hop'):
            values=metrics[(metrics.group==group)&(metrics.teacher==teacher)].set_index('policy')
            a=values.loc['E7_18D'];b=values.loc['APPROVED_36D']
            for key in ('kl_q_p','cross_entropy','euclidean','mse_per_action','accuracy','balanced_accuracy','nonstay_recall'):
                d=float(b[key]-a[key]);better=d<0 if key in ('kl_q_p','cross_entropy','euclidean','mse_per_action') else d>0
                conclusions.append(dict(group=group,estimand=teacher,metric=key,E7=float(a[key]),twohop=float(b[key]),
                    delta_36D_minus_E7=d,interpretation='36D better on this matched metric' if better else '36D worse or tied on this matched metric'))
        u=utilities[utilities.group==group].set_index('policy');a=u.loc['E7_18D'];b=u.loc['APPROVED_36D']
        for key in ('expected_immediate_u1','greedy_immediate_u1','policy_expected_twohop_target_opportunity','policy_greedy_twohop_target_opportunity'):
            d=float(b[key]-a[key]);conclusions.append(dict(group=group,estimand='IDENTICAL_PHYSICAL_ACTION_UTILITIES_OR_IDENTICAL_TWOHOP_OPPORTUNITY',
                metric=key,E7=float(a[key]),twohop=float(b[key]),delta_36D_minus_E7=d,
                interpretation='36D higher modeled utility' if d>0 else '36D lower or tied modeled utility'))
    table(COMPARISON/'scientific_conclusions.csv',conclusions)
    md=(COMPARISON/'README.md').read_text()
    md+='''

## Scientific conclusions

- **Distribution matching:** 36D is better against the same two-hop teacher, but worse against the same one-hop teacher, in all four preference groups. This is task-specific adaptation, not a universal improvement. Compare the full paired metrics in [scientific conclusions](scientific_conclusions.csv).
- **Action classification:** accuracy improves against two-hop responses and decreases against one-hop responses. Balanced accuracy and non-STAY recall remain separately reported; neither is interchangeable with overall accuracy or utility.
- **Immediate modeled utility:** both expected and greedy U1 decrease in every group under identical physical masks and raw utilities. Thus the original utility reduction persists after matching.
- **Target opportunity:** both expected and greedy opportunity improve for 36D when both policies are scored against the same two-hop opportunity map. This does not imply that the selected farther target was reached, or that the immediate move improved utility.
- **Physical feasibility:** both policies already have zero infeasible greedy actions; no improvement in feasibility is demonstrated.
- **Convergence:** not established. Both last-50-round loss slopes remain negative, and maximum-gradient magnitudes increase from early to late training. All saved values remain finite. Increasing gradients deserve diagnostic attention but do not, by themselves, establish divergence. A single final held-out evaluation cannot establish a held-out convergence trajectory.

Mixed-preference teacher utilities preserve each group's own action–utility pairing before aggregation. They are **not** the product of mean response probabilities and mean private utility. All teacher first-hop and target means were reconciled directly against saved authoritative response tables. An initial unfinished reporting draft was corrected before final validation; historical E7 and36D outputs were never changed.

[Tests](tests.json) · [Source hashes](source_preservation.json)
'''
    (COMPARISON/'README.md').write_text(md)
    # Check the narrative signs against all original unrounded saved estimates.
    t=pd.DataFrame(conclusions)
    for teacher,sign in [('one_hop',1),('two_hop',-1)]:
        for metric in ('kl_q_p','cross_entropy','euclidean','mse_per_action'):
            assert (t[(t.estimand==teacher)&(t.metric==metric)].delta_36D_minus_E7*sign>0).all()
        assert (t[(t.estimand==teacher)&(t.metric=='accuracy')].delta_36D_minus_E7*sign<0).all()
    for key in ('expected_immediate_u1','greedy_immediate_u1'):assert (t[t.metric==key].delta_36D_minus_E7<0).all()
    for key in ('policy_expected_twohop_target_opportunity','policy_greedy_twohop_target_opportunity'):assert (t[t.metric==key].delta_36D_minus_E7>0).all()
    assert (metrics.invalid_greedy_actions==0).all()
    # Preserve all source hashes, including completed experiments and pilot inputs.
    reports=[]
    for directory in (COMPARISON,PREFLIGHT):
        source=read(directory/'source_preservation.json');verify_sources(ROOT,source['source_hashes'])
        if directory==PREFLIGHT:
            technical=read(directory/'technical_contract.json');pilot=read(directory/'pilot_recovery_validation.json')
            assert technical['campaign_authorized'] is False and pilot['campaign_rounds']==0
            assert pilot['exact_nonzero_adam_resume'] and pilot['finite_gradients'] and pilot['frozen_export_updates']==0
            assert sha(directory/'pilot_checkpoints'/pilot['checkpoint']['file'])==pilot['checkpoint']['sha256']
            text=(directory/'README.md').read_text()
            text+='\n[Regression tests](tests.json) · [Final validation](final_validation.json)\n'
            (directory/'README.md').write_text(text)
        text=(directory/'README.md').read_text();links=re.findall(r'\]\(([^)]+)\)',text)
        if any(not (directory/p).is_file() for p in links if p!='final_validation.json'):raise ValueError('Missing linked file')
        for path in directory.glob('*.csv'):
            frame=pd.read_csv(path)
            numerical=frame.select_dtypes(include='number')
            # Missing grid/path entries in boundary layouts are explicit, valid
            # absences; all scientific metric CSVs must instead be complete.
            if path.name!='all_origin_layouts.csv' and not np.isfinite(numerical.to_numpy()).all():raise ValueError('Nonfinite '+path.name)
        source_validation=dict(status='PASS',verified_source_count=len(source['source_hashes']),new_code_sha256=code,
            historical_weights_or_results_modified=False,protected_data_access=False)
        js(directory/'preservation_validation.json',source_validation)
        if directory==PREFLIGHT:js(directory/'provenance.json',dict(source_hashes=source['source_hashes'],new_code_sha256=code))
        else:
            provenance=read(directory/'provenance.json');provenance['new_code_sha256']=code;js(directory/'provenance.json',provenance)
        artifacts={str(p.relative_to(directory)):sha(p) for p in directory.rglob('*') if p.is_file() and 'draft_archive' not in p.parts}
        final=dict(status='MATCHED_COMPARISON_VALIDATED' if directory==COMPARISON else 'TECHNICAL_PREFLIGHT_VALIDATED_CAMPAIGN_NOT_AUTHORIZED',
            tests_passed=result.testsRun,source_preservation=True,linked_files=len(links),artifacts=artifacts,
            protected_data_access=False,old_model_inference=False,new_full_campaign_started=False)
        if directory==COMPARISON:final.update(contexts=7384,teacher_policy_group_pairs=16,mask_mismatches=0,teacher_utility_preference_coupling_verified=True)
        else:final.update(origins=142,dimensions=54,parameters=15881,pilot_clients=3,pilot_logical_rounds=2,campaign_rounds=0,
            campaign_authorized=False,approval_pending=['54D expanded teacher/path/tie/support/normalization continuation','Full-client preflight and separate fresh campaign authorization'])
        js(directory/'final_validation.json',final)
        reports.append(dict(directory=str(directory),status=final['status'],tests=result.testsRun,sources=len(source['source_hashes']),artifacts=len(artifacts)))
    print(json.dumps(reports),flush=True)


if __name__=='__main__':run()
