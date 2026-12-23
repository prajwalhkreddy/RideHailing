"""One approved 36D campaign, full-client gate and durable signal recovery."""
from pathlib import Path
import argparse
import copy
import csv
import gzip
import hashlib
import io
import json
import os
import platform
import subprocess
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
from scripts.propose_recording18_offsets import geometry,BASE,BUNDLE
from src.routing_study.checkpoint import atomic,Ownership
from src.routing_study.core import ACTIONS,fingerprint
from src.routing_study.multihop_candidate import PriceSnapshot
from src.routing_study.multihop_contract import BoundMembershipBuilder,verify_contract,PATH
from src.routing_study.offset_proposal import load_january,unique_contexts
from src.routing_study.recording17_recovery import utc_strings
from src.routing_study.recording18_multihop import decision,HISTORICAL,sha,verify_sources,memory_fingerprint,guards
from src.routing_study.recording18_multihop_evaluation import evaluate_frozen,GROUPS
from src.routing_study.recording18_campaign import (
    VERSION,binding,CampaignLearner,FrozenPolicy,commit,load,state_digest,recoverable_exit)
from src.routing_study.distribution_validation import masked_log_softmax,summarize

OUT=ROOT/'results_v2/routing_policy/recording_18_multihop_36d_campaign_v1'
PRIOR=ROOT/'results_v2/routing_policy/recording_18_multihop_36d_preflight_v1'
MEMBERSHIP=ROOT/'results_v2/routing_policy/recording_18_multihop_contract_v1'
E7=BASE/'e7_normalized_capacity_128_64_v1'
CODE=['src/routing_study/recording18_campaign.py','scripts/recording18_36d_campaign.py',
      'tests/test_recording18_campaign.py']
REQUEST=Path('/Users/prajwalhk/.codex/attachments/29b5bc44-c0b6-4957-8658-7c230c2aa4ca/pasted-text.txt')


def read(path):return json.loads(Path(path).read_text())
def js(path,v):atomic(Path(path),(json.dumps(v,indent=2,allow_nan=False)+'\n').encode())
def table(path,rows):
    if not rows:raise ValueError('No fabricated empty scientific table')
    s=io.StringIO();w=csv.DictWriter(s,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    atomic(Path(path),s.getvalue().encode())
def now():return pd.Timestamp.now(tz='UTC').isoformat()
def weights_digest(weights):return state_digest(weights)


def environment_identity():
    from importlib.metadata import version
    return dict(python=platform.python_version(),machine=platform.machine(),system=platform.system(),
        packages={k:version(k) for k in ('tensorflow','keras','numpy','pandas')},
        thread_limits={k:os.environ.get(k) for k in ('TF_NUM_INTEROP_THREADS','TF_NUM_INTRAOP_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS')})


def sources():
    c=read(MEMBERSHIP/'scientific_contract.json');verify_contract(c)
    prepared=read(MEMBERSHIP/'experiment_36d_config.json')
    if prepared['fingerprint']!=fingerprint({k:v for k,v in prepared.items() if k!='fingerprint'}):
        raise ValueError('Prepared source configuration fingerprint')
    return c,prepared


def development_contexts():
    c,p=sources();g=geometry();builder=BoundMembershipBuilder(g,c,2)
    with np.load(ROOT/p['evaluation']['source_contexts'],allow_pickle=False) as f:
        dev={k:f[k] for k in ['raw','x','masks','times','times_utc_ns','origins','y']}
    stamps,ns=utc_strings(dev['times']);np.testing.assert_array_equal(ns,dev['times_utc_ns'])
    local=pd.to_datetime(stamps,utc=True).tz_convert('America/New_York')
    if len(stamps)!=7384 or local.min()<pd.Timestamp('2026-02-16',tz='America/New_York') or local.max()>=pd.Timestamp('2026-03-01',tz='America/New_York'):
        raise ValueError('Frozen development boundary/population')
    with np.load(BUNDLE,allow_pickle=False) as f:prices={k:f[k] for k in ['times','statistics','observation_cutoffs']}
    index={pd.Timestamp(str(t)).value:i for i,t in enumerate(prices['times'])}
    contexts=[];ids=[]
    for j,(stamp,origin) in enumerate(zip(stamps,dev['origins'])):
        i=index[pd.Timestamp(str(stamp)).value]
        context=builder.build(int(origin),PriceSnapshot(g.topology.ids,prices['statistics'][i],str(stamp),
            str(prices['observation_cutoffs'][i]),c['price_source']['sha256']))
        np.testing.assert_array_equal(context['raw'][:9],dev['raw'][j])
        np.testing.assert_array_equal(context['state'][:18],dev['x'][j])
        np.testing.assert_array_equal(context['utility_evaluable_action_mask'],dev['masks'][j])
        if not context['utility_evaluable_action_mask'].any():raise ValueError('Empty development support')
        contexts.append(context);ids.append(f'{stamp}|origin={int(origin)}')
    if len(set(ids))!=7384:raise ValueError('Duplicate development contexts')
    return contexts,ids,stamps.tolist(),dev


def prepare():
    if OUT.exists():raise ValueError('New campaign directory already exists; never overwrite or restart')
    f=read(PRIOR/'final_validation.json')
    if f['status']!='IMPLEMENTATION_AND_TECHNICAL_PREFLIGHT_PASSED':raise ValueError('Prior preflight gate')
    old=read(PRIOR/'provenance.json');preserved={**old['source_sha256'],**old['new_source_sha256']}
    for name,h in f['artifacts'].items():preserved[str((PRIOR/name).relative_to(ROOT))]=h
    preserved[str((PRIOR/'final_validation.json').relative_to(ROOT))]=sha(PRIOR/'final_validation.json')
    c,p=sources()
    for path in [E7/'development_outputs.npz',E7/'response_distributions.csv',E7/'training_history.csv']:
        preserved[str(path.relative_to(ROOT))]=sha(path)
    verify_sources(ROOT,preserved)
    OUT.mkdir(mode=0o700);(OUT/'inputs').mkdir(mode=0o700)
    atomic(OUT/'approval_request.txt',REQUEST.read_bytes())
    g=geometry();builder=BoundMembershipBuilder(g,c,2)
    manifest=read(BASE/'training_population_manifest.json')
    origins,times,cut,stats=load_january(BASE/'inputs/training_memory.npz',BUNDLE,manifest['training_times'],g.topology.ids)
    with np.load(BASE/'inputs/training_memory.npz',allow_pickle=False) as f:
        prefs=f['preference_multipliers'];pmin=f['pmin'];old_y=f['y'];old_x=f['x'];old_m=f['masks']
    expected=np.array([.5]*500+[1.]*250+[1.5]*250);np.random.default_rng(42).shuffle(expected)
    np.testing.assert_array_equal(prefs,expected);np.testing.assert_array_equal(pmin,prefs*p['matched_E7_protocol']['Pbase'])
    x=np.empty((192,1000,36),np.float32);y=np.empty((192,1000),np.int64);m=np.empty((192,1000,9),bool)
    target=np.empty((192,1000),np.int64);next_grid=target.copy();ut=np.empty((192,1000));ui=ut.copy()
    differences=0;exceed=0;all_origins=0
    for origin in g.topology.ids:
        context=builder.build(origin,PriceSnapshot(g.topology.ids,stats[0],times[0],cut[0],c['price_source']['sha256']))
        assert context['state'].shape==(36,)
        assert [(r['dr'],r['dc']) for r in context['layout']]==list(map(tuple,c['ordered_offsets']['2']))
        all_origins+=1
    for s,o,n in unique_contexts(origins):
        s=int(s);o=int(o);clients=np.flatnonzero(origins[s]==o)
        context=builder.build(o,PriceSnapshot(g.topology.ids,stats[s],times[s],cut[s],c['price_source']['sha256']))
        mask=context['utility_evaluable_action_mask']
        if not mask.any():raise ValueError('Empty training support')
        x[s,clients]=context['state'];m[s,clients]=mask;exceed+=context['normalized_above_one']
        np.testing.assert_array_equal(x[s,clients,:18],old_x[s,clients]);np.testing.assert_array_equal(m[s,clients],old_m[s,clients])
        for preference in np.unique(pmin[clients]):
            ids=clients[pmin[clients]==preference];d=decision(context,float(preference),rule=HISTORICAL)
            if d['next_grid'] not in {o,*g.topology.edges[o].values()}:raise ValueError('Destination jump')
            y[s,ids]=d['action'];target[s,ids]=d['target_grid'];next_grid[s,ids]=d['next_grid']
            ut[s,ids]=d['target_u1'];ui[s,ids]=d['immediate_u1']
            differences+=int((old_y[s,ids]!=d['action']).sum())
    if differences!=36517 or exceed!=7:raise ValueError('Validated January teacher/normalization counts changed')
    np.savez_compressed(OUT/'inputs/training_memory_36d.npz',x=x,y=y,masks=m,pmin=pmin,preferences=prefs,
        origins=origins,times=np.asarray([v.isoformat() for v in times],dtype=np.str_),
        selected_target=target,executed_firsthop=next_grid,target_u1=ut,immediate_u1=ui)
    contexts,ids,stamps,dev=development_contexts()
    if sum(q['normalized_above_one'] for q in contexts)!=619:raise ValueError('Development exceedance identity')
    execution={**{k:sha(ROOT/k) for k in CODE},
        **{k:v for k,v in preserved.items() if k.startswith('src/') or k.startswith('scripts/')},
        str((OUT/'inputs/training_memory_36d.npz').relative_to(ROOT)):sha(OUT/'inputs/training_memory_36d.npz'),
        str((MEMBERSHIP/'scientific_contract.json').relative_to(ROOT)):sha(MEMBERSHIP/'scientific_contract.json'),
        c['memory_source']['path']:c['memory_source']['sha256'],c['price_source']['path']:c['price_source']['sha256'],
        c['normalization']['source']:c['normalization']['sha256'],
        p['evaluation']['source_contexts']:p['evaluation']['source_sha256']}
    protocol=p['matched_E7_protocol'];limits={k:protocol[k] for k in ['minimum_free_bytes','maximum_rss_bytes','maximum_output_bytes','maximum_worker_seconds']}
    contract=dict(version=VERSION,approval='USER_APPROVED_HISTORICAL_TIE_2026_12_22',status='APPROVED',
        authority_sha256=sha(OUT/'approval_request.txt'),membership_fingerprint=c['fingerprint'],geometry_identity=g.identity,
        ordered_offsets=c['ordered_offsets']['2'],ordered_reference_ids=c['ordered_reference_ids']['2'],selected_positions=18,
        architecture=[36,128,64,9],parameter_count=13577,private_network_features=[],
        action_order=list(ACTIONS),teacher_rule=HISTORICAL,path_rule=PATH,
        candidate_destinations='Exactly the selected ordered18 observations',raw_u1=c['utility'],
        target_tie='Maximum float64 raw U1; fewest edges; lexicographic full north-first action path',
        execution='STAY or first physical graph edge, never distant-target jumps',
        support='Reachable represented target with causal price AND causal-price-supported physical first hop; no rerouting/fallback',
        normalization=dict(c['normalization'],status='APPROVED_REUSE_E7_CHANNEL_SCALES_NO_REFIT'),
        missing_data=dict(c['missing'],status='APPROVED_REUSE_EXISTING_MASKS'),
        clients=1000,preference_counts=[500,250,250],preferences=[.5,1.,1.5],Pbase=protocol['Pbase'],
        rounds=500,seed=42,batch_size=64,learning_rate=.001,optimizer='Adam',local_steps_per_client_round=1,
        optimizer_parameters=dict(beta_1=.9,beta_2=.999,epsilon=1e-7,amsgrad=False),
        persistent_local_adam=True,aggregation=protocol['aggregation'],privacy='NONPRIVATE',charging_Z=False,
        input_population=dict(client_slot_records=192000,slots=192,period='January6-17 2026 America/New_York',
            memory_order='Original chronological client identities and192-slot memories; E7 seed42 permutations',
            public_state='Mean/SD interleaved, exactly36D; no private preference'),
        memory_digest=memory_fingerprint(x,y,m),execution_source_hashes=execution,
        execution_environment=environment_identity(),
        reference_E7_identity=p['E7_identity'],expected_updates=500000,expected_presentations=32000000,
        evaluation=dict(contexts=7384,period='February16-28 2026 America/New_York',
            source=p['evaluation']['source_contexts'],source_sha256=p['evaluation']['source_sha256'],
            primary='Equal public-context KL(q||p), nats; per H05/H10/H15/MIXED',
            response='Independent raw private U1 using approved expanded candidates and historical ties',
            physical_utility='Immediate first-hop U1 separate from represented-target opportunity U1',
            context_ids_sha256=hashlib.sha256('\n'.join(ids).encode()).hexdigest()),
        resource_guards=limits,pilot=dict(initialization_seed=43,sampling_seed=42,round_limit=1,clients=1000,
            role='FULL_CLIENT_PILOT; separate checkpoints, never inherited by campaign'),
        recovery=dict(policy='Only validated checkpoint recovery after signal interruptions; scientific/resource failures stop',
            maximum_automatic_interrupt_recoveries=3,checkpoint_retention='Current and previous generation; pointer is commit boundary',
            work_after_commit='Discard and reproduce uncommitted local work; no counter duplication'),
        limitations=['Expanded observations AND teacher destinations; not isolated neural-information treatment',
            'North-first versus master left-first discrepancy;5720 historical affected labels preserved',
            'Historical Jan-Mar raster lineage; no protected March labels read',
            'Assumed completed-trip price availability; no observed satisfaction or closed-loop claim'])
    contract['fingerprint']=fingerprint(contract);binding(contract,role='CAMPAIGN')
    js(OUT/'approved_contract.json',contract)
    js(OUT/'scientific_fingerprint.json',dict(algorithm='SHA256_CANONICAL_SORTED_JSON',fingerprint=contract['fingerprint'],
        contract_sha256=sha(OUT/'approved_contract.json'),source_manifest='source_preservation.json'))
    js(OUT/'source_preservation.json',dict(status='VERIFIED_BEFORE_EXECUTION',hashes=preserved,
        source_hashes_verified=len(preserved),protected_label_access=False,historical_weights_loaded=False,
        git_head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        new_source_files=CODE,authority_sha256=sha(OUT/'approval_request.txt')))
    js(OUT/'input_validation.json',dict(status='PASS',all_origins=all_origins,source_records=192000,clients=1000,
        development_contexts=7384,expanded_teacher_action_changes=36517,training_above_one=7,development_above_one=619,
        original_first18_features_and_masks_equal=True,empty_used_contexts=0,memory_digest=contract['memory_digest']))
    js(OUT/'training_status.json',dict(status='PREFLIGHT_PENDING',scientific_fingerprint=contract['fingerprint'],
        completed_rounds=0,optimizer_updates=0,presentations=0,campaign_started=False))
    (OUT/'README.md').write_text('''# Approved Recording 18 two-hop 36D campaign — v1

One authorized seed-42 NONPRIVATE campaign: 500 actual FedAvg rounds, 1,000 clients, batch64, persistent local Adam0.001, equal-client aggregation. The approved historical cross-target tie rule replaces the pending choice in prior immutable evidence. Exact18-position membership includes R13; the network is36→128→64→9 (13,577 parameters). Nine north-first actions execute at most one graph edge. Raw target U1 and immediate first-hop U1 are distinct; both target and first-hop prices must be causally supported.

[Approved contract](approved_contract.json) · [Scientific fingerprint](scientific_fingerprint.json) · [Source preservation](source_preservation.json) · [Current status](training_status.json)

The pilot uses all1,000 original clients with initialization seed43 in a separate namespace; the real campaign starts fresh with seed42. Sampling remains the E7 seed42 schedule. Pilot updates never count toward the campaign. Launch is gated on tests, the full-client pilot, exact recovery and complete frozen export validation. A durable supervisor handles only validated signal-interruption recovery, at most three times; scientific/resource failures stop. No additional independent campaign is permitted.

Final evaluation uses the original7,384 February16–28 contexts, equal-context primary KL(q||p), and H05/H10/H15/MIXED groups. Raw utility responses define empirical q independently of the policy. This condition expands both observations and teacher destinations, so a difference from E7 is not solely an information or capacity effect. Modeled offline utility is not observed satisfaction, causal superiority or a closed-loop gain. No54D, DP, DQN or MD3 experiment is started.

Output files appear only when their stages execute. `COMPLETE_VALIDATED` requires counters, frozen evaluation, finite metrics, artifact hashes and preservation checks. The local supervisor automatically produces final tables, diagnostic figures and validation after training. Use `training_status.json`, `supervisor_status.json`, `execution.log`, `error.log` and `checkpoints/current.json` for manual monitoring once launched.
''')
    print(json.dumps(dict(status='PREPARED',fingerprint=contract['fingerprint'],preserved=len(preserved))),flush=True)


def verify():
    c=read(OUT/'approved_contract.json');binding(c,role='CAMPAIGN')
    f=read(OUT/'scientific_fingerprint.json')
    if f['contract_sha256']!=sha(OUT/'approved_contract.json') or f['fingerprint']!=c['fingerprint']:
        raise ValueError('Immutable approved contract mismatch')
    original=read(MEMBERSHIP/'scientific_contract.json')
    if c['ordered_offsets']!=original['ordered_offsets']['2'] or c['membership_fingerprint']!=original['fingerprint']:
        raise ValueError('Confirmed membership/order mismatch')
    verify_sources(ROOT,c['execution_source_hashes'])
    if environment_identity()!=c['execution_environment']:raise ValueError('Frozen numerical environment changed')
    return c


def memories(c):
    with np.load(OUT/'inputs/training_memory_36d.npz',allow_pickle=False) as f:x=f['x'];y=f['y'];m=f['masks']
    if memory_fingerprint(x,y,m)!=c['memory_digest']:raise ValueError('Materialized memory identity')
    return x,y,m


def export_evaluation(policy,out,c,*,pilot=False):
    out=Path(out);out.mkdir(parents=True,exist_ok=True,mode=0o700)
    contexts,ids,times,dev=development_contexts()
    result=evaluate_frozen(policy,contexts,rule=HISTORICAL,context_ids=ids,times=times)
    if hashlib.sha256('\n'.join(ids).encode()).hexdigest()!=c['evaluation']['context_ids_sha256']:
        raise ValueError('Frozen evaluation context identity')
    table(out/'response_distributions.csv',result['rows']);table(out/'preference_metrics.csv',result['summaries'])
    table(out/'action_diagnostics.csv',result['confusions'])
    z=policy.logits(np.stack([v['state'] for v in contexts]));lp=masked_log_softmax(z,np.stack([v['utility_evaluable_action_mask'] for v in contexts]))
    np.savez_compressed(out/'development_outputs.npz',logits=z,probabilities=np.exp(lp),
        masks=np.stack([v['utility_evaluable_action_mask'] for v in contexts]),times=np.asarray(times,dtype=np.str_))
    movement=[];supports=[]
    for j,context in enumerate(contexts):
        greedy=int(lp[j].argmax());physical=context['layout'][greedy]
        assert physical['reachable'] and len(physical['path'])<=1
        supports.append(dict(context=j,timestamp=times[j],origin=context['origin'],
            observed_positions=int(context['candidate_observation_mask'].sum()),
            geographic_actions=int(context['geographic_action_mask'].sum()),
            price_supported_actions=int(context['causal_price_support_mask'].sum()),
            evaluable_actions=int(context['utility_evaluable_action_mask'].sum()),
            normalized_above_one=context['normalized_above_one'],greedy_action=greedy,next_grid=physical['grid']))
        for mult in (.5,1.,1.5):
            d=decision(context,mult*c['Pbase'],rule=HISTORICAL)
            movement.append(dict(context=j,origin=context['origin'],preference_multiplier=mult,
                teacher_action=d['action'],selected_target=d['target_grid'],first_hop=d['next_grid'],path=str(d['path']),
                target_u1=d['target_u1'],first_hop_u1=d['immediate_u1'],greedy_action=greedy))
    table(out/'movement_paths.csv',movement);table(out/'support_diagnostics.csv',supports)
    with np.load(E7/'development_outputs.npz',allow_pickle=False) as f:ez=f['logits'];em=f['masks']
    np.testing.assert_array_equal(em,dev['masks'])
    elp=masked_log_softmax(ez,em);ep=np.exp(elp)
    reference=pd.read_csv(E7/'response_distributions.csv');comparisons=[];teacher_shift=[]
    for group,w in GROUPS.items():
        q=np.zeros((7384,9))
        for j in range(7384):np.add.at(q[j],dev['y'][j],w)
        metrics=summarize(q,elp,em);r=reference[reference.group==group].sort_values('context')
        if r.context.tolist()!=list(range(7384)):raise ValueError('E7 reference context population')
        np.testing.assert_allclose(r[[f'empirical_{i}' for i in range(9)]].to_numpy(),q,atol=0,rtol=0)
        np.testing.assert_allclose(r[[f'predicted_{i}' for i in range(9)]].to_numpy(),ep,rtol=1e-12,atol=1e-15)
        metrics.update(group=group,arm='E7_18D_REFERENCE',policy_expected_immediate_u1=float(r.policy_expected_u1.mean()),
            policy_greedy_immediate_u1=float(r.policy_greedy_u1.mean()),teacher_target_u1=float(r.teacher_mean_u1.mean()))
        comparisons.append(metrics)
        new=next(row for row in result['summaries'] if row['group']==group)
        comparisons.append({k:new[k] for k in metrics if k!='arm'}|dict(arm='PILOT_36D' if pilot else 'APPROVED_36D'))
        rows=[v for v in result['rows'] if v['group']==group]
        nq=np.array([[v[f'empirical_{i}'] for i in range(9)] for v in rows])
        teacher_shift.append(dict(group=group,contexts=7384,changed_response_contexts=int(np.any(q!=nq,axis=1).sum()),
            mean_response_l2=float(np.linalg.norm(nq-q,axis=1).mean()),
            old_teacher_stay=float(q[:,0].mean()),new_teacher_stay=float(nq[:,0].mean()),
            policy_stay=float(np.exp(lp)[:,0].mean()),greedy_stay=float((lp.argmax(1)==0).mean())))
    table(out/'comparison_with_E7.csv',comparisons);table(out/'teacher_response_changes.csv',teacher_shift)
    summary=dict(status='PILOT_EVALUATION_VALIDATED' if pilot else 'FROZEN_EVALUATION_VALIDATED',
        scientific_fingerprint=c['fingerprint'],policy_identity=policy.identity,contexts=7384,
        primary='Equal-context KL(q||p)',preference_metrics=result['summaries'],teacher_response_changes=teacher_shift,
        context_population_fingerprint=result['context_population_fingerprint'],source_weights_unchanged=True,
        zero_empty_masks=True,finite_metrics=True,protected_label_access=False,
        interpretation='Expanded observations AND expanded teacher destinations; modeled utility only; no convergence claim')
    js(out/'evaluation_summary.json',summary)
    return summary


def pilot():
    c=verify();tests=read(OUT/'tests.json')
    if tests['status']!='PASS':raise ValueError('Tests must pass before full-client pilot')
    p=OUT/'pilot_seed43';p.mkdir(mode=0o700)
    b=binding(c,role='FULL_CLIENT_PILOT');start=time.monotonic();limits=c['resource_guards']
    guards(OUT,limits,start);x,y,m=memories(c)
    a=CampaignLearner(b);initial=weights_digest(a.global_weights)
    initial_receipt=commit(p/'checkpoints',a,{})
    # Independent accumulated local parameters verify full-client averaging.
    sums=[np.zeros_like(v,dtype=np.float64) for v in a.global_weights];step=a.step;seen=[0]
    def counted_step(*args):
        result=step(*args)
        for total,w in zip(sums,a.model.get_weights()):total+=w
        seen[0]+=1
        if seen[0]%100==0:guards(OUT,limits,start)
        return result
    a.step=counted_step
    r,clients,indices=a.train_round(x,y,m)
    for actual,total in zip(a.global_weights,sums):np.testing.assert_array_equal(actual,(total/1000).astype(np.float32))
    if seen[0]!=1000 or [v['client_id'] for v in clients]!=list(range(1000)):raise ValueError('Full participation')
    original_state=a.state();reference_digest=state_digest(original_state)
    # Exact saved E7 round1 sampling, independent of the pilot initialization seed.
    old=json.loads(gzip.decompress((BASE/'rounds/round_0001.json.gz').read_bytes()))
    np.testing.assert_array_equal(indices,old['batch_indices'])
    recovered=CampaignLearner(b);payload,_=load(p/'checkpoints',b,ROOT);recovered.restore(payload['state'])
    rr,cc,ii=recovered.train_round(x,y,m)
    if rr!=r or cc!=clients or not np.array_equal(ii,indices) or state_digest(recovered.state())!=reference_digest:
        raise ValueError('Full-client uninterrupted/resumed mismatch')
    receipt=commit(p/'checkpoints',recovered,dict(record=rr,clients=cc,indices=ii))
    nonzero,_=load(p/'checkpoints',b,ROOT);fresh=CampaignLearner(b);fresh.restore(nonzero['state'])
    if state_digest(fresh.state())!=reference_digest:raise ValueError('Nonzero Adam/RNG restoration')
    table(p/'client_metrics.csv',clients)
    result=export_evaluation(FrozenPolicy(nonzero['state'],b),p/'evaluation',c,pilot=True)
    if state_digest(nonzero['state'])!=reference_digest:raise ValueError('Frozen export mutated checkpoint')
    # Fresh campaign initialization is measured independently, never pilot weights.
    campaign=CampaignLearner(binding(c,role='CAMPAIGN'));w0=weights_digest(campaign.global_weights)
    another=CampaignLearner(binding(c,role='CAMPAIGN'))
    if w0!=weights_digest(another.global_weights) or w0==initial:raise ValueError('Fresh seed-specific initialization')
    resources=guards(OUT,limits,start)
    verify_sources(ROOT,read(OUT/'source_preservation.json')['hashes'])
    validation=dict(status='PASS',scientific_fingerprint=c['fingerprint'],clients=1000,preference_counts=[500,250,250],
        pilot_seed=43,sampling_seed=42,logical_pilot_rounds=1,actual_local_updates_with_reference_replay=2000,
        unique_committed_updates=1000,presentations=64000,exact_equal_client_average=True,all_clients_participate=True,
        masks_and_labels_valid=True,finite_gradients=True,full_state_resume_exact=True,nonzero_adam_restore_exact=True,
        E7_batch_indices_exact=True,pilot_initial_weights=initial,campaign_fresh_initial_weights=w0,
        pilot_checkpoint=receipt,initial_checkpoint=initial_receipt,evaluation_contexts=result['contexts'],
        resource_observations=resources,elapsed_seconds=time.monotonic()-start,
        campaign_rounds=0,campaign_weights_inherit_pilot=False)
    js(OUT/'full_client_pilot_validation.json',validation)
    js(OUT/'preflight_validation.json',dict(status='PASS',scientific_fingerprint=c['fingerprint'],
        tests=tests['tests_run'],full_client_pilot='PASS',input_validation_sha256=sha(OUT/'input_validation.json'),
        pilot_sha256=sha(OUT/'full_client_pilot_validation.json'),tests_sha256=sha(OUT/'tests.json'),
        source_preservation=True,campaign_launch_authorized=True))
    print(json.dumps(dict(status='FULL_CLIENT_PREFLIGHT_PASS',clients=1000,logical_rounds=1,actual_updates=2000,
        evaluation_contexts=7384,seconds=validation['elapsed_seconds'])),flush=True)


def launch_gate():
    c=verify();p=read(OUT/'preflight_validation.json')
    if p['status']!='PASS' or p['scientific_fingerprint']!=c['fingerprint']:
        raise ValueError('Preflight identity/status')
    for key,name in [('input_validation_sha256','input_validation.json'),
                     ('pilot_sha256','full_client_pilot_validation.json'),('tests_sha256','tests.json')]:
        if sha(OUT/name)!=p[key] or read(OUT/name)['status']!='PASS':raise ValueError('Preflight evidence changed')
    t=read(OUT/'tests.json')
    verify_sources(ROOT,t['code_sha256']);verify_sources(ROOT,read(OUT/'source_preservation.json')['hashes'])
    return c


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


def finish_reports(c,receipt,summary,history,start):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    figures=OUT/'figures';figures.mkdir(exist_ok=True)
    old=pd.read_csv(E7/'training_history.csv')
    fig,ax=plt.subplots(figsize=(8,4))
    for frame,label in [(old,'E7:18D one-hop'),(history,'Approved36D two-hop')]:
        ax.plot(frame['round'],frame.mean_local_ce,label=label,lw=1)
    ax.set(xlabel='Actual FedAvg round',ylabel='Mean pre-update client CE (nats)',title='Raw, unsmoothed routing-only Equation(19) loss')
    ax.legend();fig.tight_layout();fig.savefig(figures/'raw_loss_E7_36D.png',dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4));ax.plot(history['round'],history.std_local_ce)
    ax.set(xlabel='Actual FedAvg round',ylabel='Population SD across1,000 client losses (nats)')
    fig.tight_layout();fig.savefig(figures/'client_loss_variation.png',dpi=160);plt.close(fig)
    metrics=pd.DataFrame(summary['preference_metrics']);comparison=pd.read_csv(OUT/'comparison_with_E7.csv')
    fig,axes=plt.subplots(1,2,figsize=(10,4));xx=np.arange(4)
    for offset,arm in [(-.18,'E7_18D_REFERENCE'),(.18,'APPROVED_36D')]:
        data=comparison[comparison.arm==arm].set_index('group').loc[list(GROUPS)]
        axes[0].bar(xx+offset,data.kl_q_p,.35,label=arm)
        axes[1].bar(xx+offset,data.policy_expected_immediate_u1,.35,label=arm)
    for ax in axes:ax.set_xticks(xx,list(GROUPS));ax.legend(fontsize=7)
    axes[0].set(ylabel='Equal-context KL(q || p), nats');axes[1].set(ylabel='Expected immediate modeled U1')
    fig.tight_layout();fig.savefig(figures/'frozen_comparison.png',dpi=160);plt.close(fig)
    late=history.tail(50);stability=dict(window='Actual rounds451-500',mean=float(late.mean_local_ce.mean()),
        std=float(late.mean_local_ce.std(ddof=0)),minimum=float(late.mean_local_ce.min()),maximum=float(late.mean_local_ce.max()),
        linear_slope_per_round=float(np.polyfit(late['round'],late.mean_local_ce,1)[0]),
        interpretation='Descriptive stability only; falling loss does not establish useful convergence')
    js(OUT/'late_round_stability.json',stability)
    preserved=read(OUT/'source_preservation.json');verify_sources(ROOT,preserved['hashes'])
    js(OUT/'source_preservation_final.json',dict(status='PASS',verified_hashes=len(preserved['hashes']),
        original_manifest_sha256=sha(OUT/'source_preservation.json'),protected_label_access=False))
    text=(OUT/'README.md').read_text()
    if '\n## Completed campaign' not in text:
        text+='''
## Completed campaign

All500 rounds,500,000 local updates and32,000,000 presentations are reconciled from committed evidence. These are routing-only offline updates, not physical fleet simulation.

[Raw training history](training_history.csv) · [Frozen evaluation](evaluation_summary.json) · [Preference metrics](preference_metrics.csv) · [Action confusion](action_diagnostics.csv) · [Per-state probabilities and utility responses](response_distributions.csv) · [Teacher response changes](teacher_response_changes.csv) · [E7 comparison](comparison_with_E7.csv) · [Movement/path diagnostics](movement_paths.csv) · [Support diagnostics](support_diagnostics.csv) · [Late-round stability](late_round_stability.json)

![Raw loss curves](figures/raw_loss_E7_36D.png)
![Client loss variability](figures/client_loss_variation.png)
![Frozen comparison](figures/frozen_comparison.png)

Read the preference-specific results before claiming any group improvement. Additional observations also change admissible teacher destinations and hence the response distribution; these comparisons do not isolate information alone. Modeled first-hop utility is distinct from target opportunity and observed satisfaction. No causal superiority or operational convergence is implied.
'''
        atomic(OUT/'README.md',text.encode())
    import re
    links=re.findall(r'\]\(([^)]+)\)',text)
    if any(not (OUT/p).is_file() for p in links):raise ValueError('Broken final README link')
    required=['approved_contract.json','scientific_fingerprint.json','preflight_validation.json','full_client_pilot_validation.json',
        'checkpoint_manifest.json','training_history.csv','evaluation_summary.json','preference_metrics.csv','action_diagnostics.csv',
        'response_distributions.csv','development_outputs.npz','comparison_with_E7.csv','teacher_response_changes.csv',
        'movement_paths.csv','support_diagnostics.csv','late_round_stability.json','source_preservation_final.json','README.md']
    paths=required+[str(p.relative_to(OUT)) for p in figures.glob('*.png')]+[str(p.relative_to(OUT)) for p in (OUT/'rounds').glob('*.json.gz')]
    artifacts={p:sha(OUT/p) for p in paths}
    result=dict(status='COMPLETE_VALIDATED',scientific_fingerprint=c['fingerprint'],**counters(receipt),
        checkpoint=receipt,evaluation_contexts=7384,preference_groups=list(GROUPS),finite_metrics=True,
        evaluation_updates=0,protected_label_access=False,preservation=True,links_validated=len(links),artifacts=artifacts)
    result['resources']=guards(OUT,c['resource_guards'],start)
    js(OUT/'final_validation.json',result)
    return result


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
            expected=read(OUT/'full_client_pilot_validation.json')['campaign_fresh_initial_weights']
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
        js(OUT/'training_status.json',status);print(json.dumps(status),flush=True)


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


def main():
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['prepare','pilot','worker','supervise','launch'])
    parser.add_argument('--resume',action='store_true');args=parser.parse_args();os.umask(0o077)
    try:
        if args.stage=='worker':worker(args.resume)
        else:globals()[args.stage]()
    except Exception as exc:
        if OUT.exists() and args.stage!='launch':
            failed(args.stage,exc)
            if args.stage=='supervise' and (OUT/'supervisor_status.json').exists():
                s=read(OUT/'supervisor_status.json');s.update(status='CAMPAIGN_FAILED',failure=str(exc));js(OUT/'supervisor_status.json',s)
        raise


if __name__=='__main__':main()
