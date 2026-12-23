"""One user-approved 54D campaign. Preserved36D supervisor lifecycle, new identity."""
from pathlib import Path
import argparse,copy,csv,gzip,hashlib,io,json,os,re,subprocess,sys,time,traceback,unittest
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
from scripts.propose_recording18_offsets import geometry,BASE,BUNDLE
from scripts.recording18_36d_campaign import environment_identity
from src.routing_study.checkpoint import atomic,Ownership
from src.routing_study.core import ACTIONS,fingerprint
from src.routing_study.multihop_candidate import PriceSnapshot
from src.routing_study.multihop_contract import BoundMembershipBuilder,verify_contract as verify_membership,PATH
from src.routing_study.offset_proposal import load_january,unique_contexts
from src.routing_study.recording17_recovery import utc_strings
from src.routing_study.recording18_multihop import decision,HISTORICAL,sha,verify_sources,guards
from src.routing_study.recording18_threehop import memory_fingerprint
from src.routing_study.recording18_multihop_evaluation import GROUPS,utility_responses
from src.routing_study.recording18_54d_campaign import (VERSION,EXPECTED_SCIENTIFIC,binding,verify_contract,
    CampaignLearner,FrozenPolicy,commit,load,state_digest,recoverable_exit)
from src.routing_study.distribution_validation import masked_log_softmax,distribution_metrics
from src.routing_study.matched_routing import matched_metrics,common_support

PARENT=ROOT/'results_v2/routing_policy'
OUT=PARENT/'recording_18_multihop_54d_campaign_v1'
PRIOR=PARENT/'recording_18_multihop_54d_preflight_v1'
PREFLIGHT=PARENT/'recording_18_multihop_54d_full_client_preflight_v1'
MEMBERSHIP=PARENT/'recording_18_multihop_contract_v1'
E7=BASE/'e7_normalized_capacity_128_64_v1'
TWOHOP=PARENT/'recording_18_multihop_36d_campaign_v1'
MATCHED=PARENT/'recording_18_18d_36d_matched_comparison_v1'
COMPARISON=PARENT/'recording_18_18d_36d_54d_matched_comparison_v1'
REQUEST=Path('/Users/prajwalhk/.codex/attachments/128e879c-d66d-4312-bf95-e9ea932c119d/pasted-text.txt')
CODE=['src/routing_study/recording18_54d_campaign.py','scripts/recording18_54d_campaign.py','tests/test_recording18_54d_campaign.py']


def prior_gate():
    spec=read(PREFLIGHT/'proposed_54d_contract.json')
    from src.routing_study.recording18_full_client_preflight import verify_proposal
    verify_proposal(spec)
    if spec['fingerprint']!=EXPECTED_SCIENTIFIC:raise ValueError('Unexpected approved scientific fingerprint')
    final=read(PREFLIGHT/'final_validation.json')
    if (final['status']!='FULL_CLIENT_TECHNICAL_PREFLIGHT_VALIDATED_APPROVAL_REQUIRED'
        or final['tests_passed']!=150 or final['scientific_fingerprint']!=EXPECTED_SCIENTIFIC
        or not all(final[k] for k in ('full_client_pilot','recovery','frozen_evaluation','source_preservation'))):
        raise ValueError('Full-client preflight is not validated')
    hashes=read(PREFLIGHT/'source_preservation.json')['source_hashes'].copy()
    for name,value in final['artifacts'].items():hashes[str((PREFLIGHT/name).relative_to(ROOT))]=value
    hashes[str((PREFLIGHT/'final_validation.json').relative_to(ROOT))]=sha(PREFLIGHT/'final_validation.json')
    verify_sources(ROOT,hashes)
    pilot=read(PREFLIGHT/'full_client_pilot_validation.json')
    if (pilot['status']!='PASS' or pilot['clients']!=1000 or pilot['preference_counts']!=[500,250,250]
        or pilot['logical_technical_rounds']!=1 or pilot['unique_committed_updates']!=1000
        or pilot['committed_presentations']!=64000 or pilot['actual_local_updates_including_recovery_replay']!=2000
        or pilot['actual_presentations_including_recovery_replay']!=128000 or pilot['campaign_rounds']!=0):
        raise ValueError('Pilot accounting mismatch')
    for name in ('recovery_validation.json','evaluation_adapter_validation.json','resource_validation.json'):
        if read(PREFLIGHT/name)['status']!='PASS':raise ValueError('Preflight component failure')
    if read(PREFLIGHT/'resource_validation.json')['unchanged_36d_limits']!=spec['resource_guards']:
        raise ValueError('Resource guard mismatch')
    if environment_identity()!=spec['environment']:raise ValueError('Frozen numerical environment changed')
    membership=read(MEMBERSHIP/'scientific_contract.json');verify_membership(membership)
    if (spec['ordered_offsets']!=membership['ordered_offsets']['3']
        or spec['ordered_reference_ids']!=membership['ordered_reference_ids']['3']):raise ValueError('Confirmed membership mismatch')
    return spec,hashes,membership


def prepare():
    if OUT.exists():raise ValueError('Preserve existing campaign; never overwrite or duplicate')
    spec,preserved,membership=prior_gate()
    if COMPARISON.exists():raise ValueError('Separate versioned comparison already exists')
    OUT.mkdir(mode=0o700);(OUT/'inputs').mkdir(mode=0o700)
    atomic(OUT/'approval_request.txt',REQUEST.read_bytes())
    guards(OUT,spec['resource_guards'],time.monotonic())
    # Pure source reconstruction; no optimizer, inference or repeated full-client pilot.
    x,y,m=prepare_memories(membership,spec)
    if memory_fingerprint(x,y,m)!=spec['memory_digest']:raise ValueError('Preflight full-client memory changed')
    np.savez_compressed(OUT/'inputs/training_memory_54d.npz',x=x,y=y,masks=m)
    sources={**preserved,**{name:sha(ROOT/name) for name in CODE},
        str((OUT/'inputs/training_memory_54d.npz').relative_to(ROOT)):sha(OUT/'inputs/training_memory_54d.npz'),
        str((OUT/'approval_request.txt').relative_to(ROOT)):sha(OUT/'approval_request.txt')}
    c=dict(version=VERSION,status='APPROVED',campaign_authorized=True,
        approval='USER_APPROVED_54D_500_ROUNDS_2026_12_22',authority_sha256=sha(OUT/'approval_request.txt'),
        fingerprint=EXPECTED_SCIENTIFIC,specification=spec,
        fingerprint_semantics='Unmodified approved preflight specification; execution wrapper has its own fingerprint',
        execution_source_hashes=sources,execution_environment=environment_identity(),
        resource_guards=spec['resource_guards'],memory_digest=spec['memory_digest'],
        recovery=dict(maximum_automatic_interrupt_recoveries=3,
            policy='Validated committed checkpoint only after signal interruption; scientific/resource exceptions fail closed',
            retention='Current and previous immutable generations; pointer is commit boundary'),
        pilot_reused=dict(source=str(PREFLIGHT.relative_to(ROOT)),final_validation_sha256=sha(PREFLIGHT/'final_validation.json'),
            scientific_updates_counted=0,full_client_execution_repeated=False),
        expected_rounds=500,expected_updates=500000,expected_presentations=32000000,
        optional_comparison=str(COMPARISON.relative_to(ROOT)))
    c['execution_fingerprint']=fingerprint(c);binding(c)
    js(OUT/'approved_contract.json',c)
    js(OUT/'scientific_fingerprint.json',dict(fingerprint=EXPECTED_SCIENTIFIC,
        execution_fingerprint=c['execution_fingerprint'],contract_sha256=sha(OUT/'approved_contract.json'),
        algorithm='Repository canonical SHA256 JSON; approved original specification and execution wrapper separately identified'))
    js(OUT/'source_preservation.json',dict(status='VERIFIED_BEFORE_EXECUTION',hashes=preserved,
        verified_hashes=len(preserved),historical_models_loaded=False,protected_label_access=False,
        new_source_files=CODE,git_head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()))
    selection=read(PREFLIGHT/'tests.json')['selection']+['tests.test_recording18_full_client_reporting','tests.test_recording18_54d_campaign']
    log=io.StringIO();started=time.monotonic()
    tests=unittest.TextTestRunner(stream=log,verbosity=1).run(unittest.defaultTestLoader.loadTestsFromNames(selection))
    atomic(OUT/'tests.log',log.getvalue().encode())
    result=dict(status='PASS' if tests.wasSuccessful() and not tests.skipped else 'FAIL',tests_run=tests.testsRun,
        failures=len(tests.failures),errors=len(tests.errors),skips=len(tests.skipped),seconds=time.monotonic()-started,
        selection=selection,code_sha256={name:sha(ROOT/name) for name in CODE})
    js(OUT/'tests.json',result)
    if result['status']!='PASS':raise ValueError('Campaign binding regression tests failed')
    verify_sources(ROOT,sources)
    js(OUT/'preflight_validation.json',dict(status='PASS',scientific_fingerprint=EXPECTED_SCIENTIFIC,
        execution_fingerprint=c['execution_fingerprint'],prior_tests_passed=150,new_tests_passed=tests.testsRun,
        full_client_pilot_reused=True,full_client_pilot_repeated=False,
        prior_final_validation_sha256=sha(PREFLIGHT/'final_validation.json'),
        tests_sha256=sha(OUT/'tests.json'),input_validation_sha256=sha(OUT/'input_validation.json'),
        campaign_updates_executed=0,campaign_launch_authorized=True))
    js(OUT/'training_status.json',dict(status='PREFLIGHT_PASSED',scientific_fingerprint=EXPECTED_SCIENTIFIC,
        completed_rounds=0,optimizer_updates=0,presentations=0,campaign_started=False))
    atomic(OUT/'README.md',f'''# Approved Recording18 three-hop54D campaign — v1

One user-authorized seed42 NONPRIVATE campaign: exactly500 committed FedAvg rounds,500,000 local optimizer updates and32,000,000 presentations. The scientific specification is unchanged from the approved preflight, fingerprint `{EXPECTED_SCIENTIFIC}`. Its historical PROPOSED status is preserved inside the specification; this new wrapper records explicit approval and has a distinct execution fingerprint `{c['execution_fingerprint']}`.

[Approved contract](approved_contract.json) · [Fingerprint](scientific_fingerprint.json) · [Preflight](preflight_validation.json) · [Tests](tests.json) · [Source preservation](source_preservation.json) · [Training status](training_status.json)

Exactly27 confirmed ordered positions (including R36) provide54 interleaved price-mean/population-SD features, normalized with frozen January E7 scales without clipping or refit. The network is54→128 ReLU→64 ReLU→9 logits (15,881 parameters). Private Pmin/identity are excluded from public inputs. North-first output actions execute only the first physical graph edge. Raw unquantized U1, historical cross-target ties, fewest-edge lexicographic paths and causal target AND first-hop support are unchanged.

The preserved full-client pilot and150 tests were verified; no full-client execution was repeated. Pilot initialization seed43 and all pilot/replay updates are excluded. This campaign starts independently with seed42 and the original E7 minibatch schedule,1,000 clients,500/250/250 preferences, Adam0.001,batch64,persistent local moments and equal-client aggregation.

Atomic checkpoints retain current/previous generations and full Adam/RNG/cursor state. A detached local supervisor permits at most3 validated signal-interruption recoveries. Resource or scientific-integrity exceptions stop; no silent restart or duplicate campaign. CPU threads1, minimum free disk5GiB, peak RSS6GiB, output4GiB and total wall time86,400s remain unchanged.

Automatic final evaluation uses the original7,384 February16–28 public contexts and H05/H10/H15/MIXED responses. Primary equal-context KL(q||p) uses independent raw-utility teacher q and one masked-softmax p. Target opportunity, teacher first-hop utility and policy immediate utility remain distinct. The optional three-way comparison is independently versioned and cannot erase validated54D results if export fails. No March protected labels, DP, charging/Z, pricing-DQN or integrated MD3 changes.

North-first/master-left-first indexing discrepancy and5,720 historical affected labels remain disclosed. Geometry retains historical raster lineage. Expanded observations and teacher destinations change together; no observation-only causal or convergence claim follows. The completed matched36D comparison showed lower immediate modeled U1 than E7 in every preference group.

Files for future stages appear only when genuinely produced. Manual monitoring after launch: `training_status.json`, `supervisor_status.json`, `execution.log`, `error.log`, `checkpoints/current.json`. COMPLETE_VALIDATED requires all500 committed rounds, frozen evaluation, finite metrics, artifact verification and source preservation.
'''.encode())
    print(json.dumps(dict(status='PREFLIGHT_PASSED',fingerprint=EXPECTED_SCIENTIFIC,execution_fingerprint=c['execution_fingerprint'],tests=tests.testsRun)),flush=True)


def verify():
    c=read(OUT/'approved_contract.json');binding(c)
    f=read(OUT/'scientific_fingerprint.json')
    if (f['fingerprint']!=EXPECTED_SCIENTIFIC or f['execution_fingerprint']!=c['execution_fingerprint']
        or f['contract_sha256']!=sha(OUT/'approved_contract.json')):raise ValueError('Immutable campaign manifest mismatch')
    if c['specification']!=read(PREFLIGHT/'proposed_54d_contract.json'):raise ValueError('Approved scientific specification changed')
    verify_sources(ROOT,c['execution_source_hashes'])
    if environment_identity()!=c['execution_environment']:raise ValueError('Frozen execution environment mismatch')
    return c


def launch_gate():
    c=verify();p=read(OUT/'preflight_validation.json')
    if p['status']!='PASS' or p['scientific_fingerprint']!=EXPECTED_SCIENTIFIC or p['execution_fingerprint']!=c['execution_fingerprint']:
        raise ValueError('Preflight identity/status')
    for key,path in [('tests_sha256',OUT/'tests.json'),('input_validation_sha256',OUT/'input_validation.json'),
                     ('prior_final_validation_sha256',PREFLIGHT/'final_validation.json')]:
        if sha(path)!=p[key]:raise ValueError('Preflight evidence changed')
    if read(OUT/'tests.json')['status']!='PASS':raise ValueError('Tests failed')
    verify_sources(ROOT,read(OUT/'tests.json')['code_sha256'])
    return c


def memories(c):
    with np.load(OUT/'inputs/training_memory_54d.npz',allow_pickle=False) as f:x=f['x'];y=f['y'];m=f['masks']
    if memory_fingerprint(x,y,m)!=c['memory_digest']:raise ValueError('Materialized source memory mismatch')
    return x,y,m


def evaluate_logits_54(contexts,z,ids,times):
    """Independent utility responses; no learner or optimizer in this function."""
    z=np.asarray(z);n=len(contexts);utc_strings(times)
    if (z.shape!=(n,9) or not np.isfinite(z).all() or len(set(ids))!=n or len(times)!=n
        or any(q['state'].shape!=(54,) for q in contexts)):raise ValueError('54D evaluation population')
    masks=np.stack([q['utility_evaluable_action_mask'] for q in contexts])
    lp=masked_log_softmax(z,masks);p=np.exp(lp);greedy=p.argmax(1)
    raw=[utility_responses(q,rule=HISTORICAL) for q in contexts]
    labels=np.stack([r['labels'] for r in raw]);rows=[];summaries=[];classes=[];confusions=[]
    for group,weights in GROUPS.items():
        w=np.asarray(weights);q=np.zeros((n,9))
        for i in range(n):np.add.at(q[i],labels[i],w)
        immediate=np.stack([w@r['immediate'] for r in raw])
        metrics,cm,precision,recall=matched_metrics(z,q,masks,immediate)
        individual=distribution_metrics(q,lp,masks);utility=[]
        for i in range(n):
            opportunity=w@raw[i]['target']
            u=dict(teacher_target_u1=float(w@raw[i]['teacher_target']),
                teacher_firsthop_u1=float(w@raw[i]['teacher_immediate']),
                policy_expected_immediate_u1=float(p[i]@immediate[i]),
                policy_greedy_immediate_u1=float(immediate[i,greedy[i]]),
                policy_expected_target_opportunity_u1=float(p[i]@opportunity),
                policy_greedy_target_opportunity_u1=float(opportunity[greedy[i]]))
            utility.append(u)
            counts=np.rint(q[i]*1000).astype(int)
            if counts.sum()!=1000:raise ValueError('Independent response counts')
            rows.append(dict(context_id=ids[i],timestamp_utc=str(times[i]),origin=contexts[i]['origin'],group=group,
                responses=1000,**{k:float(v[i]) for k,v in individual.items()},**u,
                **{f'predicted_{a}':float(p[i,a]) for a in range(9)},
                **{f'empirical_{a}':float(q[i,a]) for a in range(9)},
                **{f'response_count_{a}':int(counts[a]) for a in range(9)}))
        summaries.append(dict(group=group,estimand='EQUAL_PUBLIC_CONTEXT_PRIMARY',**metrics,
            **{k:float(np.mean([r[k] for r in utility])) for k in utility[0]}))
        for a in range(9):
            classes.append(dict(group=group,action=a,action_name=ACTIONS[a],precision=float(precision[a]),recall=float(recall[a]),
                teacher_mass=float(cm[a].sum()),predicted_mass=float(cm[:,a].sum())))
            for b in range(9):confusions.append(dict(group=group,teacher=a,predicted=b,equal_context_mass=float(cm[a,b])))
    result=dict(rows=rows,summaries=summaries,classes=classes,confusions=confusions)
    json.dumps(result,allow_nan=False)
    return result,p,masks


def reference_outputs(directory,ids,times,origins):
    """Saved outputs only. Never instantiate historical models."""
    with np.load(directory/'development_outputs.npz',allow_pickle=False) as f:
        data={k:f[k] for k in f.files}
    frame=pd.read_csv(directory/'response_distributions.csv')
    responses={}
    for group in GROUPS:
        r=frame[frame.group==group].reset_index(drop=True)
        if directory==E7:
            r=r.sort_values('context').reset_index(drop=True)
            if r.context.tolist()!=list(range(7384)):raise ValueError('E7 context order')
            timestamp=r.timestamp
        else:
            if r.context_id.tolist()!=ids:raise ValueError('Saved context identity/order')
            timestamp=r.timestamp_utc
        if not np.array_equal(utc_strings(np.asarray(timestamp))[1],utc_strings(times)[1]):
            raise ValueError('Saved timestamps mismatch')
        np.testing.assert_array_equal(r.origin.to_numpy(),origins)
        responses[group]=r[[f'empirical_{a}' for a in range(9)]].to_numpy()
        np.testing.assert_allclose(r[[f'predicted_{a}' for a in range(9)]].to_numpy(),data['probabilities'],rtol=1e-12,atol=1e-15)
    np.testing.assert_allclose(np.exp(masked_log_softmax(data['logits'],data['masks'])),data['probabilities'],rtol=1e-12,atol=1e-15)
    if 'times' in data:
        np.testing.assert_array_equal(utc_strings(data['times'])[1],utc_strings(times)[1])
    return data,responses


def export_evaluation(policy,out,c):
    contexts,ids,times,source_sha=frozen_contexts(read(MEMBERSHIP/'scientific_contract.json'))
    if (state_digest([ids,times])!=read(PREFLIGHT/'evaluation_adapter_validation.json')['context_identity']
        or source_sha!=read(PREFLIGHT/'evaluation_adapter_validation.json')['source_sha256']):
        raise ValueError('Preflight development identity changed')
    before=weights_digest(policy.model.get_weights())
    z=policy.logits(np.stack([q['state'] for q in contexts]))
    result,p,masks=evaluate_logits_54(contexts,z,ids,times)
    if weights_digest(policy.model.get_weights())!=before or hasattr(policy,'optimizer'):
        raise ValueError('Frozen evaluation modified weights or owns an optimizer')
    table(out/'response_distributions.csv',result['rows']);table(out/'preference_metrics.csv',result['summaries'])
    table(out/'action_diagnostics.csv',result['classes']);table(out/'action_confusion.csv',result['confusions'])
    np.savez_compressed(out/'development_outputs.npz',logits=z,probabilities=p,masks=masks,
        times=np.asarray(times,dtype=np.str_),origins=np.array([q['origin'] for q in contexts]))
    g=geometry();paths=[];supports=[]
    for i,q in enumerate(contexts):
        action=int(p[i].argmax());hop=q['layout'][action]
        if not masks[i,action] or hop['grid'] not in {q['origin'],*g.topology.edges[q['origin']].values()}:
            raise ValueError('Invalid physical greedy hop')
        supports.append(dict(context_id=ids[i],timestamp_utc=times[i],origin=q['origin'],
            observed_positions=int(q['candidate_observation_mask'].sum()),geographic_actions=int(q['geographic_action_mask'].sum()),
            price_supported_actions=int(q['causal_price_support_mask'].sum()),evaluable_actions=int(masks[i].sum()),
            normalized_above_one=q['normalized_above_one'],normalized_below_zero=int((q['state']<0).sum()),
            greedy_action=action,greedy_first_hop=hop['grid'],greedy_stay=action==0))
        for mult in (.5,1.,1.5):
            d=decision(q,mult*c['specification']['Pbase'],rule=HISTORICAL)
            at=q['origin']
            for edge in d['path']:at=g.topology.edges[at][edge]
            if at!=d['target_grid'] or len(d['path'])>3 or not masks[i,d['action']]:raise ValueError('Invalid teacher path')
            paths.append(dict(context_id=ids[i],origin=q['origin'],preference_multiplier=mult,teacher_action=d['action'],
                selected_target=d['target_grid'],first_hop=d['next_grid'],path=str(d['path']),target_u1=d['target_u1'],
                first_hop_u1=d['immediate_u1'],greedy_action=action,greedy_first_hop=hop['grid']))
    table(out/'movement_paths.csv',paths);table(out/'support_diagnostics.csv',supports)
    changes=[];origins=np.array([q['origin'] for q in contexts])
    for name,directory in [('E7_18D',E7),('APPROVED_36D',TWOHOP)]:
        saved,q_old=reference_outputs(directory,ids,times,origins)
        for group in GROUPS:
            fresh=np.array([[r[f'empirical_{a}'] for a in range(9)] for r in result['rows'] if r['group']==group])
            changes.append(dict(reference=name,group=group,contexts=7384,
                mask_difference_contexts=int(np.any(masks!=saved['masks'],axis=1).sum()),
                changed_response_contexts=int(np.any(fresh!=q_old[group],axis=1).sum()),
                mean_response_euclidean=float(np.linalg.norm(fresh-q_old[group],axis=1).mean()),
                reference_teacher_stay=float(q_old[group][:,0].mean()),threehop_teacher_stay=float(fresh[:,0].mean())))
    table(out/'teacher_response_changes.csv',changes)
    summary=dict(status='FROZEN_EVALUATION_VALIDATED',scientific_fingerprint=EXPECTED_SCIENTIFIC,
        execution_fingerprint=c['execution_fingerprint'],policy_identity=policy.identity,contexts=7384,
        context_identity=state_digest([ids,times]),source_sha256=source_sha,primary='Equal-context KL(q||p), nats',
        preference_metrics=result['summaries'],finite_metrics=True,zero_empty_masks=True,
        evaluation_updates=0,source_weights_unchanged=True,protected_label_access=False,
        interpretation='Modeled utilities and offline graph actions; not observed physical trajectories or satisfaction')
    js(out/'evaluation_summary.json',summary)
    return summary


def finish_reports(c,receipt,summary,history,start):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    figures=OUT/'figures';figures.mkdir(exist_ok=True)
    fig,ax=plt.subplots(figsize=(8,4))
    for directory,label in [(E7,'18D E7'),(TWOHOP,'36D'),(OUT,'54D')]:
        frame=history if directory==OUT else pd.read_csv(directory/'training_history.csv')
        ax.plot(frame['round'],frame.mean_local_ce,label=label)
    ax.set(xlabel='Actual committed FedAvg round',ylabel='Raw mean client-local Eq.(19) CE (nats)');ax.legend()
    fig.tight_layout();fig.savefig(figures/'raw_three_arm_loss.png',dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4));ax.plot(history['round'],history.std_local_ce)
    ax.set(xlabel='Actual committed FedAvg round',ylabel='54D client CE population SD (nats)')
    fig.tight_layout();fig.savefig(figures/'client_loss_variation.png',dpi=160);plt.close(fig)
    late=history.tail(50);gradients=[]
    for n in range(451,501):
        r=read_round(OUT/'rounds'/f'round_{n:04d}.json.gz')
        gradients.append(max(row['gradient_l2'] for row in r['clients']))
    js(OUT/'late_round_stability.json',dict(window='Actual committed rounds451–500',mean=float(late.mean_local_ce.mean()),
        std=float(late.mean_local_ce.std(ddof=0)),minimum=float(late.mean_local_ce.min()),maximum=float(late.mean_local_ce.max()),
        linear_slope_per_round=float(np.polyfit(late['round'],late.mean_local_ce,1)[0]),
        mean_maximum_client_gradient=float(np.mean(gradients)),maximum_client_gradient=float(max(gradients)),
        interpretation='Descriptive only; falling loss does not establish useful or held-out convergence'))
    preserved=read(OUT/'source_preservation.json');verify_sources(ROOT,preserved['hashes']);verify_sources(ROOT,c['execution_source_hashes'])
    js(OUT/'source_preservation_final.json',dict(status='PASS',verified_hashes=len(preserved['hashes']),
        manifest_sha256=sha(OUT/'source_preservation.json'),protected_label_access=False))
    text=(OUT/'README.md').read_text()
    if '\n## Completed campaign' not in text:
        text+='''
## Completed campaign

All500 committed rounds,500,000 local updates and32,000,000 presentations reconcile. Pilot work and replayed uncommitted work are excluded. Frozen February evaluation has zero optimizer updates. These are offline routing-policy results, not fleet simulation or measured satisfaction.

[Training history](training_history.csv) · [Evaluation](evaluation_summary.json) · [Preference metrics](preference_metrics.csv) · [Action metrics](action_diagnostics.csv) · [Confusion](action_confusion.csv) · [Predictions and utility responses](response_distributions.csv) · [Teacher changes](teacher_response_changes.csv) · [Movement/path checks](movement_paths.csv) · [Support checks](support_diagnostics.csv) · [Late stability](late_round_stability.json) · [Preservation](source_preservation_final.json)

![Unsmoothed losses](figures/raw_three_arm_loss.png)
![Client loss variation](figures/client_loss_variation.png)

The three loss curves have different teacher contracts and input dimensions. They are not matched held-out utility comparisons. The independently versioned three-way comparison reports fixed-teacher metrics and raw immediate U1. No improvement or convergence claim follows from declining local CE alone.
'''
        atomic(OUT/'README.md',text.encode())
    links=re.findall(r'\]\(([^)]+)\)',text)
    if any(not (OUT/name).is_file() for name in links):raise ValueError('Broken completed-report link')
    required=['README.md','approved_contract.json','scientific_fingerprint.json','preflight_validation.json','tests.json',
        'source_preservation.json','input_validation.json','checkpoint_manifest.json','training_history.csv',
        'evaluation_summary.json','preference_metrics.csv','action_diagnostics.csv','action_confusion.csv',
        'response_distributions.csv','development_outputs.npz','teacher_response_changes.csv','movement_paths.csv',
        'support_diagnostics.csv','late_round_stability.json','source_preservation_final.json']
    paths=required+[str(p.relative_to(OUT)) for p in figures.glob('*.png')]+[str(p.relative_to(OUT)) for p in (OUT/'rounds').glob('*.json.gz')]
    result=dict(status='COMPLETE_VALIDATED',scientific_fingerprint=EXPECTED_SCIENTIFIC,execution_fingerprint=c['execution_fingerprint'],
        **counters(receipt),checkpoint=receipt,evaluation_contexts=7384,finite_metrics=True,evaluation_updates=0,
        protected_label_access=False,preservation=True,links_validated=len(links),artifacts={p:sha(OUT/p) for p in paths},
        resources=guards(OUT,c['resource_guards'],start))
    js(OUT/'final_validation.json',result)
    return result


def compare_saved(c):
    if COMPARISON.exists():raise ValueError('Preserve existing comparison; never overwrite')
    COMPARISON.mkdir(mode=0o700)
    contexts,ids,times,_=frozen_contexts(read(MEMBERSHIP/'scientific_contract.json'))
    origins=np.array([q['origin'] for q in contexts]);data={};teachers={};hashes={}
    for name,directory in [('18D',E7),('36D',TWOHOP),('54D',OUT)]:
        final=read(directory/'final_validation.json')
        if final['status'] not in ('COMPLETE','COMPLETE_VALIDATED'):raise ValueError('Incomplete reference arm')
        if final.get('rounds',final.get('completed_rounds'))!=500 or final['optimizer_updates']!=500000:
            raise ValueError('Reference scientific budget')
        for artifact,h in final['artifacts'].items():
            path=ROOT/artifact if artifact.startswith('results_v2/') else directory/artifact
            if sha(path)!=h:raise ValueError('Reference artifact changed')
        data[name],teachers[name]=reference_outputs(directory,ids,times,origins)
        for file in ['final_validation.json','development_outputs.npz','response_distributions.csv']:
            hashes[str((directory/file).relative_to(ROOT))]=sha(directory/file)
    masks={name:d['masks'] for name,d in data.items()};logits={name:d['logits'] for name,d in data.items()}
    differences=np.any(np.stack(list(masks.values()))!=masks['18D'][None,:,:],axis=(0,2))
    table(COMPARISON/'mask_reconciliation.csv',[dict(context_id=ids[i],origin=int(origins[i]),different=bool(differences[i]),
        **{f'{name}_actions':int(m[i].sum()) for name,m in masks.items()}) for i in range(7384)])
    from src.routing_study.core import u1
    private=np.array([[[u1(mult*c['specification']['Pbase'],*q['physical_raw'][a],sigma_floor=1e-6)
        if np.isfinite(q['physical_raw'][a]).all() else np.nan for a in range(9)] for mult in (.5,1.,1.5)] for q in contexts])
    rows=[];utility=[];conditioning=[]
    for group,w in GROUPS.items():
        u=np.einsum('g,nga->na',w,private)
        qset={name:q[group] for name,q in teachers.items()}
        for policy in data:
            own,*_=matched_metrics(logits[policy],qset[policy],masks[policy],u)
            utility.append(dict(group=group,policy=policy,contexts=7384,
                expected_immediate_u1=own['expected_immediate_u1'],greedy_immediate_u1=own['greedy_immediate_u1']))
        if differences.any():
            shared=common_support(logits,qset,masks);keep=shared['kept'];support=shared['mask']
            zset=shared['logits'];qs=shared['teachers'];uu=u[keep];label=shared['label']
            conditioning.append(dict(group=group,label=label,kept=int(keep.sum()),omitted=shared['omitted_contexts'],
                retained_mass={name:values.tolist() for name,values in shared['retained_teacher_mass'].items()}))
        else:
            zset=logits;qs=qset;support=masks['18D'];uu=u;label='PRIMARY_IDENTICAL_NATIVE_SUPPORT'
        for teacher,q in qs.items():
            for policy,z in zset.items():
                m,*_=matched_metrics(z,q,support,uu)
                rows.append(dict(group=group,policy=policy,teacher=teacher,comparison=label,**m))
    table(COMPARISON/'matched_distribution_metrics.csv',rows);table(COMPARISON/'matched_immediate_utility.csv',utility)
    js(COMPARISON/'support_conditioning.json',dict(mask_difference_contexts=int(differences.sum()),secondary=conditioning))
    reference=pd.read_csv(MATCHED/'utility_differences.csv').set_index('group');checks=[]
    for group in GROUPS:
        a=next(r for r in utility if r['group']==group and r['policy']=='18D')
        b=next(r for r in utility if r['group']==group and r['policy']=='36D')
        delta=[b['expected_immediate_u1']-a['expected_immediate_u1'],b['greedy_immediate_u1']-a['greedy_immediate_u1']]
        np.testing.assert_allclose(delta,reference.loc[group].to_numpy(),rtol=1e-12,atol=1e-14)
        if not all(v<0 for v in delta):raise ValueError('Established E7/36D immediate utility finding changed')
        checks.append(dict(group=group,expected_delta=delta[0],greedy_delta=delta[1]))
    table(COMPARISON/'preserved_18d_36d_findings.csv',checks)
    js(COMPARISON/'provenance.json',dict(status='PASS',source_hashes=hashes,scientific_fingerprint_54d=EXPECTED_SCIENTIFIC,
        source_identity=True,contexts=7384,timestamps_origins_order_match=True,no_historical_inference=True,
        protected_label_access=False,comparison_teacher_contracts=['onehop','twohop','threehop']))
    atomic(COMPARISON/'README.md',b'''# Matched18D/36D/54D frozen routing comparison

Saved outputs on identical7,384 February contexts and raw first-hop utilities. No historical inference or retraining. Each model is scored against each fixed one-/two-/three-hop private utility-response distribution. Where masks differ, the matched table explicitly conditions BOTH p and q on common support and reports retained mass and excluded contexts; native immediate utilities retain their original masks.

[Matched distribution metrics](matched_distribution_metrics.csv) | [Immediate modeled utility](matched_immediate_utility.csv) | [Mask reconciliation](mask_reconciliation.csv) | [Conditional support](support_conditioning.json) | [Preserved18D/36D findings](preserved_18d_36d_findings.csv) | [Provenance](provenance.json)

Target opportunity is not utility of the immediately executed first hop. Expanded observations and candidate destinations change together. Read each fixed-teacher comparison before claiming improvement; loss reduction alone is not useful convergence. The previous36D immediate-utility reduction versus E7 is numerically reconciled and remains unchanged. These are offline modeled outcomes, not vehicle trajectories or observed satisfaction.
''')
    links=re.findall(r'\]\(([^)]+)\)',(COMPARISON/'README.md').read_text())
    if any(not (COMPARISON/name).is_file() for name in links):raise ValueError('Comparison link missing')
    js(COMPARISON/'final_validation.json',dict(status='MATCHED_COMPARISON_VALIDATED',contexts=7384,
        policy_teacher_group_pairs=len(rows),mask_difference_contexts=int(differences.sum()),source_preservation=True,
        artifacts={str(p.relative_to(COMPARISON)):sha(p) for p in COMPARISON.iterdir() if p.is_file()}))


def optional_comparison(c):
    try:
        started=read(OUT/'supervisor_status.json')['started_unix']
        start=time.monotonic()-max(0,time.time()-started)
        guards(OUT,c['resource_guards'],start)
        compare_saved(c)
        guards(OUT,c['resource_guards'],start)
        guards(COMPARISON,c['resource_guards'],start)
        total=sum(p.stat().st_size for directory in (OUT,COMPARISON) for p in directory.rglob('*') if p.is_file())
        if total>c['resource_guards']['maximum_output_bytes']:raise RuntimeError('COMBINED_OUTPUT_GUARD')
        js(OUT/'comparison_status.json',dict(status='MATCHED_COMPARISON_VALIDATED',directory=str(COMPARISON),
            final_validation_sha256=sha(COMPARISON/'final_validation.json')))
    except Exception as exc:
        js(OUT/'comparison_status.json',dict(status='COMPARISON_BLOCKED_PRIMARY_54D_PRESERVED',
            error_type=type(exc).__name__,error=str(exc),traceback=traceback.format_exc()))
        # The independently validated scientific54D result remains COMPLETE_VALIDATED.


def main():
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['prepare','worker','supervise','launch'])
    parser.add_argument('--resume',action='store_true');args=parser.parse_args();os.umask(0o077)
    existed=OUT.exists()
    try:
        if args.stage=='worker':worker(args.resume)
        else:globals()[args.stage]()
    except Exception as exc:
        if OUT.exists() and args.stage!='launch' and not (args.stage=='prepare' and existed):
            failed(args.stage,exc)
            if args.stage=='supervise' and (OUT/'supervisor_status.json').exists():
                s=read(OUT/'supervisor_status.json');s.update(status='CAMPAIGN_FAILED',failure=str(exc));js(OUT/'supervisor_status.json',s)
        raise

def read(path):return json.loads(Path(path).read_text())

def js(path,v):atomic(Path(path),(json.dumps(v,indent=2,allow_nan=False)+'\n').encode())

def table(path,rows):
    if not rows:raise ValueError('No fabricated empty scientific table')
    s=io.StringIO();w=csv.DictWriter(s,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    atomic(Path(path),s.getvalue().encode())

def now():return pd.Timestamp.now(tz='UTC').isoformat()

def weights_digest(weights):return state_digest(weights)

def counters(receipt):
    return dict(completed_rounds=receipt['round'],optimizer_updates=receipt['optimizer_updates'],presentations=receipt['presentations'])

def round_blob(evidence):
    value=dict(record=evidence['history'][-1],clients=evidence['clients'],batch_indices=evidence['indices'].tolist())
    return gzip.compress(json.dumps(value,sort_keys=True,allow_nan=False,separators=(',',':')).encode(),mtime=0)

def materialize_commit(payload,receipt):
    """Repair only derivative reporting from the durable scientific checkpoint."""
    n=receipt['round'];e=payload['evidence']
    if len(e['history'])!=n or [v['round'] for v in e['history']]!=list(range(1,n+1)):
        raise ValueError('Committed history accounting')
    directory=OUT/'rounds';directory.mkdir(exist_ok=True,mode=0o700)
    if any(int(p.name[6:10])>n for p in directory.glob('round_*.json.gz')):
        raise ValueError('Scientific round evidence ahead of committed checkpoint')
    if n:
        dest=directory/f'round_{n:04d}.json.gz';blob=round_blob(e)
        if dest.exists() and dest.read_bytes()!=blob:raise ValueError('Conflicting committed round evidence')
        if not dest.exists():atomic(dest,blob)
        table(OUT/'training_history.csv',e['history'])
    js(OUT/'checkpoint_manifest.json',dict(scientific_fingerprint=payload['state']['binding']['scientific_fingerprint'],
        checkpoint=receipt,retention='Current and previous generation',**counters(receipt)))

def terminal_training_check(c,receipt):
    if (receipt['round'],receipt['optimizer_updates'],receipt['presentations'])!=(500,500000,32000000):
        raise ValueError('Actual hard-stop counters do not match approved budget')
    history=pd.read_csv(OUT/'training_history.csv')
    if history['round'].tolist()!=list(range(1,501)) or not (history.participants==1000).all():
        raise ValueError('Incomplete actual round history')
    for n,row in enumerate(history.to_dict('records'),1):
        r=read_round(OUT/'rounds'/f'round_{n:04d}.json.gz')
        if r['record']['round']!=n or len(r['clients'])!=1000 or [q['client_id'] for q in r['clients']]!=list(range(1000)):
            raise ValueError('Round participant accounting')
        if (r['record']['optimizer_updates'],r['record']['presentations'])!=(1000*n,64000*n):
            raise ValueError('Round update/presentation accounting')
        if np.asarray(r['batch_indices']).shape!=(1000,64) or sum(q['examples'] for q in r['clients'])!=64000:
            raise ValueError('Round actual example accounting')
        for key in ('mean_local_ce','std_local_ce'):
            np.testing.assert_allclose(row[key],r['record'][key],rtol=1e-14,atol=1e-14)
    if len(list((OUT/'rounds').glob('round_*.json.gz')))!=500:raise ValueError('Unexpected round evidence')
    return history

def read_round(path):return json.loads(gzip.decompress(Path(path).read_bytes()))

def failed(stage,exc):
    trace=traceback.format_exc();path=OUT/f'{stage}_failure.json'
    info=dict(status='PREFLIGHT_FAILED' if stage in ('prepare','pilot') else 'CAMPAIGN_FAILED',stage=stage,
        timestamp_utc=now(),pid=os.getpid(),exception_type=type(exc).__name__,message=str(exc),traceback=trace)
    js(path,info);atomic(OUT/f'{stage}_traceback.txt',trace.encode())
    previous=read(OUT/'training_status.json') if (OUT/'training_status.json').exists() else {}
    previous.update(status=info['status'],failure_marker=path.name,failed_at=now());js(OUT/'training_status.json',previous)
    print(trace,file=sys.stderr,flush=True)

def worker(resume=False):
    with Ownership(OUT/'worker.lock'):
        c=launch_gate();b=binding(c,role='CAMPAIGN');checkpoint=OUT/'checkpoints'
        supervisor=read(OUT/'supervisor_status.json')
        start=time.monotonic()-max(0,time.time()-supervisor['started_unix'])
        guards(OUT,c['resource_guards'],start);x,y,m=memories(c)
        a=CampaignLearner(b)
        if resume:
            payload,receipt=load(checkpoint,b,ROOT);a.restore(payload['state'])
        else:
            if (checkpoint/'current.json').exists():raise ValueError('Fresh launch cannot overwrite committed campaign')
            expected=read(PREFLIGHT/'full_client_pilot_validation.json')['proposed_seed42_initial_weight_digest']
            if weights_digest(a.global_weights)!=expected:raise ValueError('Fresh seed42 initialization mismatch')
            receipt=commit(checkpoint,a,dict(history=[]));payload=dict(state=a.state(),evidence=dict(history=[]))
        materialize_commit(payload,receipt);history=payload['evidence']['history'];del payload
        status=dict(status='CAMPAIGN_RUNNING',pid=os.getpid(),supervisor_pid=supervisor['pid'],
            scientific_fingerprint=c['fingerprint'],started_at=now(),checkpoint='checkpoints/current.json',
            **counters(receipt))
        js(OUT/'training_status.json',status);js(OUT/'startup_ready.json',status)
        step=a.step;seen=[0]
        def guarded_step(*args):
            if seen[0]%100==0:guards(OUT,c['resource_guards'],start)
            seen[0]+=1;return step(*args)
        a.step=guarded_step
        while a.federation_rounds<500:
            before=time.monotonic();r,clients,indices=a.train_round(x,y,m)
            history=history+[r];e=dict(history=history,clients=clients,indices=indices)
            receipt=commit(checkpoint,a,e)
            materialize_commit(dict(state=dict(binding=b),evidence=e),receipt)
            telemetry=dict(timestamp_utc=now(),seconds=time.monotonic()-before,**guards(OUT,c['resource_guards'],start))
            js(OUT/'resource_status.json',telemetry)
            status.update(**counters(receipt),last_commit_at=now());js(OUT/'training_status.json',status)
            print(json.dumps(dict(**r,elapsed_seconds=telemetry['seconds']),allow_nan=False),flush=True)
        history_frame=terminal_training_check(c,receipt)
        status['status']='TRAINING_COMPLETE_EVALUATION_PENDING';js(OUT/'training_status.json',status)
        committed,receipt=load(checkpoint,b,ROOT)
        frozen=FrozenPolicy(committed['state'],b)
        summary=export_evaluation(frozen,OUT,c)
        guards(OUT,c['resource_guards'],start)
        final=finish_reports(c,receipt,summary,history_frame,start)
        status.update(status=final['status'],completed_at=now(),final_validation_sha256=sha(OUT/'final_validation.json'))
        js(OUT/'training_status.json',status)
        optional_comparison(c)
        print(json.dumps(status),flush=True)

def child_environment():
    env=os.environ.copy()
    env.update(PYTHONDONTWRITEBYTECODE='1',TF_CPP_MIN_LOG_LEVEL='3',MPLCONFIGDIR='/private/tmp/recording18_geometry_mpl',
        TF_NUM_INTEROP_THREADS='1',TF_NUM_INTRAOP_THREADS='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    return env

def supervise():
    with Ownership(OUT/'supervisor.lock'):
        c=launch_gate();b=binding(c,role='CAMPAIGN')
        if (OUT/'checkpoints/current.json').exists():raise ValueError('One supervisor campaign only; existing checkpoint requires explicit recovery')
        status=dict(status='STARTING',pid=os.getpid(),started_unix=time.time(),started_at=now(),
            scientific_fingerprint=c['fingerprint'],recoveries=0,worker_pid=None)
        js(OUT/'supervisor_status.json',status);resume=False
        while True:
            command=[sys.executable,str(Path(__file__).resolve()),'worker']+(['--resume'] if resume else [])
            with (OUT/'execution.log').open('ab',buffering=0) as log,(OUT/'error.log').open('ab',buffering=0) as error:
                child=subprocess.Popen(command,cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=error,
                    close_fds=True,env=child_environment())
                status.update(status='CAMPAIGN_RUNNING',worker_pid=child.pid,worker_command=command)
                js(OUT/'supervisor_status.json',status)
                code=child.wait()  # Local durable supervisor, never an interactive Codex polling loop.
            if code==0:
                final=read(OUT/'final_validation.json');current=read(OUT/'training_status.json')
                if final['status']!='COMPLETE_VALIDATED' or current['final_validation_sha256']!=sha(OUT/'final_validation.json'):
                    raise ValueError('Worker exited without validated completion')
                if final['scientific_fingerprint']!=c['fingerprint']:raise ValueError('Final scientific identity')
                for name,h in final['artifacts'].items():
                    if sha(OUT/name)!=h:raise ValueError('Final artifact mismatch')
                status.update(status='COMPLETE_VALIDATED',finished_at=now());js(OUT/'supervisor_status.json',status);return
            has_failure=(OUT/'worker_failure.json').exists()
            can_resume=recoverable_exit(code,has_failure,(OUT/'checkpoints/current.json').exists())
            if not can_resume or status['recoveries']>=c['recovery']['maximum_automatic_interrupt_recoveries']:
                raise RuntimeError(f'Worker exited {code}; recovery forbidden or exhausted; failure marker={has_failure}')
            payload,receipt=load(OUT/'checkpoints',b,ROOT);del payload
            guards(OUT,c['resource_guards'],time.monotonic()-(time.time()-status['started_unix']))
            status['recoveries']+=1
            event=dict(status='CAMPAIGN_RECOVERABLE',exit_code=code,checkpoint=receipt,at=now(),attempt=status['recoveries'])
            js(OUT/f'recovery_{status["recoveries"]:02d}.json',event)
            current=read(OUT/'training_status.json');current.update(status='CAMPAIGN_RECOVERABLE',**counters(receipt))
            js(OUT/'training_status.json',current);resume=True

def launch():
    with Ownership(OUT/'launch.lock'):
        c=launch_gate()
        if any((OUT/name).exists() for name in ('launch.json','supervisor_status.json','checkpoints/current.json')):
            raise ValueError('A launch already exists; never launch a duplicate or restart silently')
        guards(OUT,c['resource_guards'],time.monotonic())
        command=[sys.executable,str(Path(__file__).resolve()),'supervise']
        with (OUT/'supervisor.log').open('ab',buffering=0) as log,(OUT/'supervisor_error.log').open('ab',buffering=0) as error:
            supervisor=subprocess.Popen(command,cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=error,
                start_new_session=True,close_fds=True,env=child_environment())
        caffeine=subprocess.Popen(['/usr/bin/caffeinate','-i','-w',str(supervisor.pid)],stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,start_new_session=True,close_fds=True)
        receipt=dict(supervisor_pid=supervisor.pid,caffeinate_pid=caffeine.pid,command=command,
            scientific_fingerprint=c['fingerprint'],run_directory=str(OUT),at=now())
        js(OUT/'launch.json',receipt)
        # One bounded startup handshake only; never wait for a scientific round.
        deadline=time.monotonic()+60
        while time.monotonic()<deadline:
            if supervisor.poll() is not None:raise RuntimeError('Supervisor exited during startup; inspect preserved failure logs')
            if (OUT/'startup_ready.json').exists():
                ready=read(OUT/'startup_ready.json');sup=read(OUT/'supervisor_status.json')
                if ready['pid']==sup['worker_pid'] and ready['scientific_fingerprint']==c['fingerprint']:
                    if caffeine.poll() is not None or os.getpgid(supervisor.pid)!=supervisor.pid:
                        raise RuntimeError('Detached ownership or caffeinate startup not confirmed; preserve existing worker')
                    receipt.update(status='CAMPAIGN_RUNNING',worker_pid=ready['pid'],**{k:ready[k] for k in ('completed_rounds','optimizer_updates','presentations')})
                    js(OUT/'launch.json',receipt);print(json.dumps(receipt),flush=True);return
            time.sleep(.5)
        raise RuntimeError('Startup unconfirmed after60seconds; do not launch another process')


def prepare_memories(c, c36):
    g = geometry(); builder = BoundMembershipBuilder(g, c, 3)
    manifest = read(BASE / 'training_population_manifest.json')
    origins, times, cutoffs, stats = load_january(BASE / 'inputs/training_memory.npz', BUNDLE,
                                                manifest['training_times'], g.topology.ids)
    with np.load(BASE / 'inputs/training_memory.npz', allow_pickle=False) as f:
        old = {k: f[k] for k in ('x', 'y', 'masks', 'pmin', 'preference_multipliers')}
    prefs = np.array([.5] * 500 + [1.] * 250 + [1.5] * 250)
    np.random.default_rng(42).shuffle(prefs)
    np.testing.assert_array_equal(prefs, old['preference_multipliers'])
    np.testing.assert_array_equal(prefs * c36['Pbase'], old['pmin'])
    x = np.empty((192, 1000, 54), np.float32)
    y = np.empty((192, 1000), np.int64)
    masks = np.empty((192, 1000, 9), bool)
    covered = np.zeros((192, 1000), bool)
    layouts = []
    for origin in g.topology.ids:
        q = builder.build(origin, PriceSnapshot(g.topology.ids, stats[0], times[0], cutoffs[0], c['price_source']['sha256']))
        if (q['state'].shape != (54,) or [(r['dr'], r['dc']) for r in q['layout']] != list(map(tuple, c['ordered_offsets']['3']))
                or any('pmin' in k.lower() or 'preference' in k.lower() for k in q)):
            raise ValueError('Public ordered geometry')
        for r in q['layout']:
            if r['reachable']:
                at = origin
                for action in r['path']:
                    at = g.topology.edges[at][action]
                if at != r['grid'] or len(r['path']) > 3:
                    raise ValueError('Nonphysical target path')
            layouts.append(dict(origin=origin, reference=c['ordered_reference_ids']['3'][r['position']],
                dr=r['dr'], dc=r['dc'], grid=r['grid'], reachable=r['reachable'], observed=r['observed'],
                path=str(r['path']), first_action=r['first_action'], next_grid=r['next_grid']))
    changes = 0; above = 0; examples = []
    contexts = unique_contexts(origins)
    for slot, origin, count in contexts:
        slot, origin, count = int(slot), int(origin), int(count)
        q = builder.build(origin, PriceSnapshot(g.topology.ids, stats[slot], times[slot], cutoffs[slot], c['price_source']['sha256']))
        clients = np.flatnonzero(origins[slot] == origin)
        x[slot, clients] = q['state']; masks[slot, clients] = q['utility_evaluable_action_mask']
        np.testing.assert_array_equal(x[slot, clients, :18], old['x'][slot, clients])
        np.testing.assert_array_equal(masks[slot, clients], old['masks'][slot, clients])
        above += q['normalized_above_one'] * count
        for pref in np.unique(prefs[clients]):
            members = clients[prefs[clients] == pref]
            d = decision(q, float(pref * c36['Pbase']), rule=HISTORICAL)
            if (d['next_grid'] not in {origin, *g.topology.edges[origin].values()}
                    or not q['utility_evaluable_action_mask'][d['action']]):
                raise ValueError('Unsupported or nonphysical teacher')
            y[slot, members] = d['action']; covered[slot, members] = True
            changes += int((old['y'][slot, members] != d['action']).sum())
            if len(examples) < 24:
                examples.append(dict(slot=slot, origin=origin, preference_multiplier=float(pref),
                    action=d['action'], target=d['target_grid'], first_hop=d['next_grid'],
                    teacher_target_u1=d['target_u1'], teacher_firsthop_u1=d['immediate_u1']))
    if not covered.all() or changes != 46295 or len(contexts) != 1754:
        raise ValueError('Full January population/teacher reconciliation')
    # Independently reconcile the prior three-client technical adapter byte for byte.
    with np.load(PRIOR / 'pilot_memory.npz', allow_pickle=False) as f:
        ids = f['client_ids']
        for actual, key in [(x[:, ids], 'x'), (y[:, ids], 'y'), (masks[:, ids], 'masks')]:
            np.testing.assert_array_equal(actual, f[key])
    table(OUT / 'all_origin_layouts.csv', layouts)
    table(OUT / 'raw_utility_examples.csv', examples)
    js(OUT / 'input_validation.json', dict(status='PASS', clients=1000, preference_counts=[500, 250, 250],
        records=192000, chronological_slots=192, unique_public_contexts=1754, origins=142,
        first18_and_nine_masks_exact=True, raw_teacher_changes_vs_onehop=changes,
        prior_three_client_memory_exact=True, historical_labels_overwritten=False,
        normalized_above_one_client_weighted=above, normalization_clipped=False,
        memory_digest=memory_fingerprint(x, y, masks), protected_data_access=False))
    return x, y, masks

def frozen_contexts(c):
    config = read(MEMBERSHIP / 'experiment_36d_config.json')
    path = ROOT / config['evaluation']['source_contexts']
    if sha(path) != config['evaluation']['source_sha256']:
        raise ValueError('Frozen development source')
    with np.load(path, allow_pickle=False) as f:
        dev = {k: f[k] for k in ('raw', 'x', 'masks', 'times', 'times_utc_ns', 'origins')}
    stamps, ns = utc_strings(dev['times'])
    np.testing.assert_array_equal(ns, dev['times_utc_ns'])
    local = pd.to_datetime(stamps, utc=True).tz_convert('America/New_York')
    if (len(stamps) != 7384 or local.min() < pd.Timestamp('2026-02-16', tz='America/New_York')
            or local.max() >= pd.Timestamp('2026-03-01', tz='America/New_York')):
        raise ValueError('Protected boundary / development population')
    with np.load(BUNDLE, allow_pickle=False) as f:
        prices = {k: f[k] for k in ('times', 'statistics', 'observation_cutoffs')}
    index = {pd.Timestamp(str(t)).value: i for i, t in enumerate(prices['times'])}
    g = geometry(); builder = BoundMembershipBuilder(g, c, 3); contexts = []; ids = []
    for j, (stamp, origin) in enumerate(zip(stamps, dev['origins'])):
        i = index[pd.Timestamp(str(stamp)).value]
        q = builder.build(int(origin), PriceSnapshot(g.topology.ids, prices['statistics'][i], str(stamp),
            str(prices['observation_cutoffs'][i]), c['price_source']['sha256']))
        np.testing.assert_array_equal(q['raw'][:9], dev['raw'][j])
        np.testing.assert_array_equal(q['state'][:18], dev['x'][j])
        np.testing.assert_array_equal(q['utility_evaluable_action_mask'], dev['masks'][j])
        contexts.append(q); ids.append(f'{stamp}|origin={int(origin)}')
    if len(set(ids)) != 7384:
        raise ValueError('Duplicate development context')
    return contexts, ids, stamps.tolist(), sha(path)


if __name__=='__main__':main()
