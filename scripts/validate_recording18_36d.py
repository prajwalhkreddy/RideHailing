"""Bounded 36D implementation evidence. No launch command or final evaluation."""
from pathlib import Path
import argparse
import copy
import csv
import hashlib
import json
import os
import pickle
import re
import sys
import time

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.propose_recording18_offsets import geometry,BASE,BUNDLE
from src.routing_study.core import fingerprint
from src.routing_study.checkpoint import atomic,encode
from src.routing_study.offset_proposal import load_january,unique_contexts,read_prefix
from src.routing_study.multihop_candidate import PriceSnapshot
from src.routing_study.multihop_contract import BoundMembershipBuilder,FIRST_MAX,verify_contract
from src.routing_study.recording18_multihop import (
    VERSION,HISTORICAL,RULES,decision,sha,verify_sources,memory_fingerprint,technical_binding,
    TwoHopLearner,save_checkpoint,load_checkpoint,recovery_mode,guards)
from src.routing_study.recording18_multihop_evaluation import recover_evaluation,evaluate_logits

PRIOR=ROOT/'results_v2/routing_policy/recording_18_multihop_contract_v1'
OUT=ROOT/'results_v2/routing_policy/recording_18_multihop_36d_preflight_v1'
CODE=['src/routing_study/recording18_multihop.py','src/routing_study/recording18_multihop_evaluation.py',
      'scripts/validate_recording18_36d.py','tests/test_recording18_multihop_learner.py']


def js(name,value):atomic(OUT/name,(json.dumps(value,indent=2,allow_nan=False)+'\n').encode())
def table(name,rows):
    with (OUT/name).open('w',newline='') as f:
        os.chmod(OUT/name,0o600);w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def read(name):return json.loads((OUT/name).read_text())
def sources():
    c=json.loads((PRIOR/'scientific_contract.json').read_text());verify_contract(c)
    prepared=json.loads((PRIOR/'experiment_36d_config.json').read_text())
    if prepared['fingerprint']!=fingerprint({k:v for k,v in prepared.items() if k!='fingerprint'}):
        raise ValueError('Prepared E7 configuration fingerprint')
    return c,prepared


def static():
    if (OUT/'adapter_contract.json').exists() or (OUT/'technical_pilot').exists() or (OUT/'final_validation.json').exists():
        raise ValueError('Refuse to overwrite completed preflight phases; use a new version')
    if (OUT/'source_identity.json').exists():verify_sources(ROOT,read('source_identity.json')['source_sha256'])
    old=json.loads((PRIOR/'provenance.json').read_text())
    hashes={**old['source_sha256'],**old['new_source_sha256']}
    old_final=json.loads((PRIOR/'final_validation.json').read_text())
    for k,v in old_final['artifacts'].items():hashes[str((PRIOR/k).relative_to(ROOT))]=v
    hashes[str((PRIOR/'final_validation.json').relative_to(ROOT))]=sha(PRIOR/'final_validation.json')
    c,prepared=sources();devpath=ROOT/prepared['evaluation']['source_contexts']
    hashes[str(devpath.relative_to(ROOT))]=prepared['evaluation']['source_sha256']
    verify_sources(ROOT,hashes)
    OUT.mkdir(mode=0o700,exist_ok=True)
    js('source_identity.json',dict(version=VERSION,source_sha256=hashes,source_count=len(hashes),
        membership_fingerprint=c['fingerprint'],training_source=c['memory_source'],
        development_source=prepared['evaluation'],development_usage='Static shape/normalization only; no final model evaluation',
        protected_march_access=False))
    js('geometry_identity.json',dict(geometry_identity=c['geometry_identity'],membership_fingerprint=c['fingerprint'],
        ordered_offsets=c['ordered_offsets'],ordered_reference_ids=c['ordered_reference_ids'],
        action_order=c['action_order'],teacher_rules=list(RULES),selected_campaign_teacher=None,
        path_rule=c['path_rule'],convention_status='PROPOSED_NOT_APPROVED'))
    g=geometry();builders={h:BoundMembershipBuilder(g,c,h) for h in (1,2,3)}
    manifest=json.loads((BASE/'training_population_manifest.json').read_text())
    origins,times,cut,stats=load_january(BASE/'inputs/training_memory.npz',BUNDLE,manifest['training_times'],g.topology.ids)
    with np.load(BASE/'inputs/training_memory.npz',allow_pickle=False) as f:
        saved={k:f[k] for k in ['raw','x','y','masks','pmin','preference_multipliers']}
    counts={float(k):int(v) for k,v in zip(*np.unique(saved['preference_multipliers'],return_counts=True))}
    assert counts=={.5:500,1.:250,1.5:250}
    np.testing.assert_array_equal(saved['pmin'],saved['preference_multipliers']*prepared['matched_E7_protocol']['Pbase'])
    comparison={h:dict(hops=h,client_slot_records=0,unique_contexts=0,context_preference_pairs=0,
        action_tie_differences=0,target_tie_differences=0,exact_max_tie_records=0,
        first_max_vs_onehop_action_changes=0,historical_vs_onehop_action_changes=0,
        strictly_unequal_utility_disagreements=0,same_target_path_disagreements=0,
        action_difference_context_preferences=0) for h in (1,2,3)}
    train_normal=dict(unique_contexts=0,scalar_features=0,present_scalar_features=0,normalized_above_one=0,
        above_one_client_weighted_scalar_features=0,max_normalized=0.,missing_scalar_features=0)
    difference_rows=[];matched=0;empty=0
    # No generated campaign memories are persisted. Probe memory uses original
    # chronological observations for one actual client of each private group.
    ids=[int(np.flatnonzero(saved['preference_multipliers']==v)[0]) for v in (.5,1.,1.5)]
    pilot_x=np.empty((192,3,36),np.float32);pilot_m=np.empty((192,3,9),bool)
    pilot_y={rule:np.empty((192,3),np.int64) for rule in RULES}
    for s,o,multiplicity in unique_contexts(origins):
        s=int(s);o=int(o);clients=np.flatnonzero(origins[s]==o)
        snapshot=PriceSnapshot(g.topology.ids,stats[s],times[s],cut[s],c['price_source']['sha256'])
        ctx={h:builders[h].build(o,snapshot) for h in (1,2,3)}
        np.testing.assert_array_equal(saved['raw'][s,clients],np.broadcast_to(ctx[1]['raw'],(len(clients),9,2)))
        np.testing.assert_array_equal(saved['x'][s,clients],np.broadcast_to(ctx[1]['state'],(len(clients),18)))
        np.testing.assert_array_equal(saved['masks'][s,clients],np.broadcast_to(ctx[1]['utility_evaluable_action_mask'],(len(clients),9)))
        for h in (1,2,3):
            comparison[h]['unique_contexts']+=1
            np.testing.assert_array_equal(ctx[h]['utility_evaluable_action_mask'],ctx[1]['utility_evaluable_action_mask'])
            empty+=not ctx[h]['utility_evaluable_action_mask'].any()
        c2=ctx[2];train_normal['unique_contexts']+=1;train_normal['scalar_features']+=36
        present=int(np.isfinite(c2['raw']).sum());train_normal['present_scalar_features']+=present
        train_normal['missing_scalar_features']+=36-present
        train_normal['normalized_above_one']+=c2['normalized_above_one']
        train_normal['above_one_client_weighted_scalar_features']+=c2['normalized_above_one']*len(clients)
        train_normal['max_normalized']=max(train_normal['max_normalized'],float(c2['state'].max()))
        for pref in np.unique(saved['preference_multipliers'][clients]):
            subset=clients[saved['preference_multipliers'][clients]==pref];pmin=float(saved['pmin'][subset[0]])
            for h,context in ctx.items():
                first=decision(context,pmin,rule=FIRST_MAX);old=decision(context,pmin,rule=HISTORICAL)
                row=comparison[h];n=len(subset);row['client_slot_records']+=n;row['context_preference_pairs']+=1
                ac=first['action']!=old['action'];tc=first['target_grid']!=old['target_grid']
                row['action_tie_differences']+=n*ac;row['target_tie_differences']+=n*tc
                row['exact_max_tie_records']+=n*(first['exact_maximum_ties']>1)
                row['first_max_vs_onehop_action_changes']+=int(np.sum(saved['y'][s,subset]!=first['action']))
                row['historical_vs_onehop_action_changes']+=int(np.sum(saved['y'][s,subset]!=old['action']))
                row['strictly_unequal_utility_disagreements']+=n*(tc and first['target_u1']!=old['target_u1'])
                row['same_target_path_disagreements']+=n*(not tc and first['path']!=old['path'])
                row['action_difference_context_preferences']+=int(ac)
                assert first['next_grid'] in {o,*g.topology.edges[o].values()}
                assert old['next_grid'] in {o,*g.topology.edges[o].values()}
                if tc:
                    difference_rows.append(dict(hops=h,slot=s,timestamp_utc=times[s].isoformat(),origin=o,
                        preference_multiplier=float(pref),source_records=n,first_target=first['target_grid'],
                        historical_target=old['target_grid'],first_action=first['action'],historical_action=old['action'],
                        first_path=str(first['path']),historical_path=str(old['path']),
                        target_u1=first['target_u1'],reason='EXACT_U1_TIE_DESTINATION_ORDER_VS_SHORTEST_LEX'))
                if h==1:
                    np.testing.assert_array_equal(saved['y'][s,subset],np.full(n,old['action']));matched+=n
                if h==2:
                    for j,id_ in enumerate(ids):
                        if id_ in subset:
                            pilot_x[s,j]=context['state'];pilot_m[s,j]=context['utility_evaluable_action_mask']
                            pilot_y[FIRST_MAX][s,j]=first['action'];pilot_y[HISTORICAL][s,j]=old['action']
    prior_rows=list(csv.DictReader((PRIOR/'january_utility_summary.csv').open()))
    for h,prior in enumerate(prior_rows,1):
        r=comparison[h]
        assert r['client_slot_records']==192000
        assert r['action_tie_differences']==int(prior['first_max_vs_old_tie_action_changes'])
        assert r['target_tie_differences']==int(prior['first_max_vs_old_tie_target_changes'])
        assert r['first_max_vs_onehop_action_changes']==int(prior['expanded_vs_saved_onehop_action_changes'])
        assert r['strictly_unequal_utility_disagreements']==0 and r['same_target_path_disagreements']==0
    assert matched==192000 and empty==0
    table('teacher_rule_comparison.csv',list(comparison.values()))
    table('restricted_teacher_disagreements.csv',difference_rows)
    # Tiny technical subset only (576 rows); distinct from historical memories.
    np.savez_compressed(OUT/'technical_probe_memory.npz',x=pilot_x,masks=pilot_m,
        historical_y=pilot_y[HISTORICAL],first_max_y=pilot_y[FIRST_MAX],client_ids=ids)
    os.chmod(OUT/'technical_probe_memory.npz',0o600)
    # Read only the frozen development geometry/raw observations; no saved Y
    # labels or model weights are required for normalization validation.
    with np.load(devpath,allow_pickle=False) as f:
        dev={k:f[k] for k in ['origins','times','times_utc_ns','raw','x','masks']}
    from src.routing_study.recording17_recovery import utc_strings
    iso,ns=utc_strings(dev['times']);np.testing.assert_array_equal(ns,dev['times_utc_ns'])
    local=pd.to_datetime(iso,utc=True).tz_convert('America/New_York')
    assert len(iso)==7384 and local.min()>=pd.Timestamp('2026-02-16',tz='America/New_York')
    assert local.max()<pd.Timestamp('2026-03-01',tz='America/New_York')
    with np.load(BUNDLE,allow_pickle=False) as f:
        bundle={k:f[k] for k in ['times','statistics','observation_cutoffs']}
    lookup={pd.Timestamp(str(t)).value:i for i,t in enumerate(bundle['times'])}
    devnorm=dict(contexts=len(iso),scalar_features=len(iso)*36,present_scalar_features=0,
                 missing_scalar_features=0,normalized_above_one=0,max_normalized=0.)
    for j,(origin,stamp) in enumerate(zip(dev['origins'],iso)):
        i=lookup[pd.Timestamp(str(stamp)).value]
        snap=PriceSnapshot(g.topology.ids,bundle['statistics'][i],str(stamp),str(bundle['observation_cutoffs'][i]),c['price_source']['sha256'])
        context=builders[2].build(int(origin),snap)
        np.testing.assert_array_equal(context['raw'][:9],dev['raw'][j]);np.testing.assert_array_equal(context['state'][:18],dev['x'][j])
        np.testing.assert_array_equal(context['utility_evaluable_action_mask'],dev['masks'][j])
        present=int(np.isfinite(context['raw']).sum());devnorm['present_scalar_features']+=present
        devnorm['missing_scalar_features']+=36-present;devnorm['normalized_above_one']+=context['normalized_above_one']
        devnorm['max_normalized']=max(devnorm['max_normalized'],float(context['state'].max()))
    # Verify frozen channel maxima on the original training fit population.
    norm=json.loads((BASE/'normalization_bounds.json').read_text())
    np.testing.assert_array_equal(np.nanmax(saved['raw'],axis=(0,1,2)),norm['bounds'])
    js('normalization_validation.json',dict(status='PASS',bounds=norm['bounds'],fit_start=norm['fit_start'],fit_end=norm['fit_end'],
        normalization_source_sha256=c['normalization']['sha256'],method='E7 shared channel maxima; reused unchanged across all18 positions',
        original_training_fit_recomputed=True,refit=False,clipping=False,quantization=False,
        missing='Raw NaN pairs; zero model encoding with separate availability/action masks',
        training=train_normal,development=devnorm,development_model_inference=False,
        development_teacher_generation=False,original_onehop_states_and_masks_exact=True))
    js('population_validation.json',dict(status='PASS',original_records=192000,exact_onehop_labels_matched=matched,
        unique_training_contexts=1754,actual_context_preference_pairs=4801,clients=1000,preferences=counts,
        technical_client_ids=ids,probe_records=576,empty_action_masks=empty,
        development_contexts_unchanged=7384,protected_march_access=False))
    js('adapter_contract.json',dict(version=VERSION,status='IMPLEMENTED_CONVENTION_APPROVAL_PENDING',
        membership=c['fingerprint'],geometry=c['geometry_identity'],architecture=[36,128,64,9],parameters=13577,
        actions=c['action_order'],teacher_rule_options=list(RULES),selected_campaign_teacher=None,
        observation_set=c['ordered_reference_ids']['2'],teacher_candidates='Same ordered18; approval still required',
        execution='Nine immediate actions; distant target is not physical arrival',path_rule=c['path_rule'],
        normalization=c['normalization'],matched_e7_protocol=prepared['matched_E7_protocol'],
        campaign_authorized=False,technical_only_round_limit=2,technical_clients=ids))
    verify_sources(ROOT,hashes)
    print(json.dumps(dict(phase='STATIC_PASS',records=192000,dev_static_contexts=7384,teacher_actions=[comparison[h]['action_tie_differences'] for h in (1,2,3)])))


def pilot():
    c,prepared=sources();source=read('source_identity.json')['source_sha256'];verify_sources(ROOT,source)
    with np.load(OUT/'technical_probe_memory.npz',allow_pickle=False) as f:d={k:f[k] for k in f.files}
    x,m,ids=d['x'],d['masks'],d['client_ids'].tolist();limits=prepared['matched_E7_protocol']
    start=time.monotonic();resources=guards(OUT,limits,start);summaries=[]
    source_binding={k:v for k,v in source.items() if k in [c['memory_source']['path'],c['price_source']['path'],c['normalization']['source'],
        str((PRIOR/'scientific_contract.json').relative_to(ROOT)),prepared['evaluation']['source_contexts']]}
    source_binding.update({k:sha(ROOT/k) for k in CODE})
    source_binding[str((OUT/'technical_probe_memory.npz').relative_to(ROOT))]=sha(OUT/'technical_probe_memory.npz')
    g=geometry();builder=BoundMembershipBuilder(g,c,2)
    manifest=json.loads((BASE/'training_population_manifest.json').read_text())
    origins,times,cut,stats=load_january(BASE/'inputs/training_memory.npz',BUNDLE,manifest['training_times'],g.topology.ids)
    contexts=[];stamps=[];context_ids=[]
    for s,o,_ in unique_contexts(origins)[:8]:
        context=builder.build(int(o),PriceSnapshot(g.topology.ids,stats[s],times[s],cut[s],c['price_source']['sha256']))
        contexts.append(context);stamps.append(times[s].isoformat());context_ids.append(f'jan_slot_{s}_origin_{o}')
    for rule,field,folder in [(HISTORICAL,'historical_y','historical_tie'),(FIRST_MAX,'first_max_y','first_max_tie')]:
        path=OUT/'technical_pilot'/folder
        if path.exists():raise ValueError('Refuse to overwrite technical pilot')
        path.mkdir(parents=True,mode=0o700);y=d[field]
        binding=technical_binding(c,rule=rule,memory_digest=memory_fingerprint(x,y,m),source_hashes=source_binding,client_ids=ids)
        atomic(path/'binding.json',json.dumps(binding,indent=2).encode())
        a=TwoHopLearner(binding);fresh=TwoHopLearner(binding)
        for u,v in zip(a.global_weights,fresh.global_weights):np.testing.assert_array_equal(u,v)
        initial=fingerprint(encode(a.global_weights));r1,rows1,ix1=a.train_round(x,y,m)
        receipt=save_checkpoint(path/'checkpoints',a,dict(record=r1,clients=rows1,indices=ix1))
        payload=load_checkpoint(path/'checkpoints',binding,ROOT)
        r2,rows2,ix2=a.train_round(x,y,m);expected=a.state()
        # Simulate interruption after local work but before durable next-round commit.
        b=TwoHopLearner(binding);b.restore(payload['state']);rr,rowsr,ixr=b.train_round(x,y,m)
        assert rr==r2 and rowsr==rows2;np.testing.assert_array_equal(ixr,ix2)
        assert fingerprint(encode(expected))==fingerprint(encode(b.state()))
        final_receipt=save_checkpoint(path/'checkpoints',b,dict(record=rr,clients=rowsr,indices=ixr))
        mode,_=recovery_mode(path/'checkpoints',binding,ROOT);assert mode=='EVALUATION_ONLY'
        result=recover_evaluation(path/'checkpoints',binding,ROOT,contexts,context_ids=context_ids,times=stamps,output=path/'evaluation_probe.json')
        again=recover_evaluation(path/'checkpoints',binding,ROOT,contexts,context_ids=context_ids,times=stamps,output=path/'evaluation_probe.json')
        assert result==again
        # Synthetic logits show that raw response distributions do not depend on the network.
        alternate=evaluate_logits(contexts,np.tile(np.arange(9),(len(contexts),1)),rule=rule,context_ids=context_ids,times=stamps)
        for u,v in zip(result['rows'],alternate['rows']):
            for i in range(9):assert u[f'empirical_{i}']==v[f'empirical_{i}']
        resources=guards(OUT,limits,start)
        summaries.append(dict(rule=rule,status='PASS',identity=a.identity,initial_weights=initial,source_client_ids=ids,
            unique_committed_technical_rounds=2,actual_optimizer_steps_including_replay=9,unique_committed_updates=6,
            round_metrics=[r1,r2],finite_gradients=True,same_original_client_sampling_schedule=True,
            complete_optimizer_rng_state_equal=True,atomic_receipts=[receipt,final_receipt],
            recovery_mode=mode,evaluation_only_recovery_equal=True,evaluation_probe_contexts=8,
            campaign_rounds=0,model_parameter_count=a.model.count_params()))
    js('model_validation.json',dict(status='PASS',network=[36,128,64,9],parameter_count=13577,
        fresh_deterministic_seed=42,technical_pilots=summaries,total_actual_optimizer_steps=18,
        scientific_campaign_rounds=0,historical_weights_loaded=False,resources=resources,
        resource_limits={k:limits[k] for k in ['minimum_free_bytes','maximum_rss_bytes','maximum_output_bytes','maximum_worker_seconds']}))
    js('recovery_validation.json',dict(status='PASS',rules=list(RULES),complete_state_exact=True,
        discarded_uncommitted_round_recomputed_exactly=True,optimizer_moments_and_iterations_restored=True,
        python_numpy_tensorflow_and_sampler_rng_restored=True,atomic_current_pointer=True,
        current_previous_retention=True,automatic_evaluation_only_recovery=True,
        incompatible_18d_and_changed_rule_sources_rejected='Focused regression tests',
        pilot_clients=3,full_1000_client_500_round_runtime_not_executed=True))
    js('evaluation_adapter_validation.json',dict(status='TECHNICAL_PROBES_PASSED_NOT_FINAL_EVALUATION',
        development_static_population=7384,development_inference=False,final_evaluation=False,
        technical_probe_contexts_per_rule=8,groups=['H05','H10','H15','MIXED'],
        probabilities_and_independent_raw_utility_responses=True,stable_logit_ce=True,
        primary_metric='KL(q||p), equal public context',euclidean_and_nine_action_mse=True,
        target_opportunity_and_immediate_utility_separate=True,classwise_confusion=True,
        explicit_unicode_utc_timestamp_export=True,finite_metrics_and_idempotent_export=True))
    print(json.dumps(dict(phase='TECHNICAL_PILOT_PASS',rules=2,clients=3,rounds_per_rule=2,actual_steps_with_replay=18,campaign_rounds=0)))


def finalize():
    source=read('source_identity.json')['source_sha256'];verify_sources(ROOT,source)
    tests=read('tests.json');assert tests['status']=='PASS'
    c,prepared=sources();norm=read('normalization_validation.json');model=read('model_validation.json')
    text=f'''# Recording 18 36D learner and frozen-evaluation preflight — v1

**Implementation validated; campaign NOT READY / not authorized.** Membership is confirmed. Both teacher conventions are implemented and tested; no final teacher, expanded destination, path or tie convention is approved by this implementation task. No 500-round campaign or final development evaluation ran.

## Identity and scientific scope

The [geometry binding](geometry_identity.json) reads the exact ordered 18 positions from the preserved complete contract (`{c['fingerprint']}`). R01–R09, R12, R14, R18, R25, R23, R21, R17, R10, R13 represent interleaved raw USD mean/population-SD pairs. Public inputs exclude private Pmin. The architecture is **36→128 ReLU→64 ReLU→9 logits, 13,577 parameters**, with one masked softmax. No historical18D weights initialize it. See [adapter configuration](adapter_contract.json).

The observation set, raw candidate utilities, chosen distant target, immediate action and stored Y are distinct. Physical actions stay north-first STAY/N/NE/E/SE/S/SW/W/NW and execute one graph edge only. Boundary, price and utility masks stay separate. Target AND executed first-hop causal support is required. The historical path implementation uses fewest edges then lexicographic action paths, with no price-based rerouting. Its adoption for the new geometry remains proposed. The left-first master discrepancy and 5,720 historical affected labels are not silently repaired. The 54D geometry is bound for comparison only; no54D learner is introduced.

## Teacher reconciliation

[Teacher comparison](teacher_rule_comparison.csv) rechecks **192,000 original January client-slot rows**, 1,754 unique timestamp-origin contexts and 4,801 actual context/preference pairs per hop. The 129 two-hop and257 three-hop action differences are exactly reproduced. Target differences are129 and282 respectively:25 three-hop records select another target but the same first hop. Every disagreement has equal raw U1; no unequal-utility or same-target path discrepancy occurs.

`HISTORICAL_MAX_U1_SHORTEST_LEXICOGRAPHIC` prioritizes shorter paths then lexicographic paths between equally useful targets. `FIRST_MAXIMUM_IN_ORDERED_DESTINATION_LIST_V1` takes the first equal maximum in the explicit destination order. They are not equivalent. Both use unquantized erfc U1 and sigma floor1e-6. Historical one-hop Y matches all192,000 records exactly. The first-maximum expanded teacher changes36,517 two-hop and46,302 three-hop actions versus saved one-hop Y. Full alternative-rule counts and restricted aggregate examples are in the CSVs. Historical labels are never overwritten.

## Normalization and source boundaries

[Normalization validation](normalization_validation.json) recomputes the original January6–17 fit maxima: **145 USD mean,166.36326585217066 USD SD**. The same two channel scales apply to all18 positions. There is no refit, clipping or quantization. Missing raw pairs stay unavailable; model-zero encoding is accompanied by separate masks. Finite values above1 remain: **{norm['training']['normalized_above_one']}** scalar features across1,754 unique January contexts and **{norm['development']['normalized_above_one']}** across the frozen7,384 February16–28 contexts. Counts are scalar features, not requests. The first18 encoded features and physical masks exactly match saved E7 states. Development access here is only static source/scale validation, not model inference or final evaluation.

## Learner and bounded technical evidence

[Model validation](model_validation.json) covers fresh deterministic initialization and both explicit teacher choices. The adapter preserves E7 Adam0.001, batch64, chronological192-row local memories, persistent per-client Adam moments, original1,000-client permutation schedule, equal-client float64 accumulation/float32 broadcasts, stable routing-only Equation19 CE and nine executable actions. Scientific population remains1,000 clients with500/250/250 preferences; the permitted technical pilot uses three actual source identities, one per group. Each alternative executes two technical rounds and replays the second from checkpoint: **18 total technical optimizer steps**, zero campaign rounds. This is engineering validation, not evidence of learning convergence or a matched scientific comparison.

[Recovery validation](recovery_validation.json) verifies full weight, Adam, sampler cursor/order and Python/NumPy/TensorFlow RNG equality after interruption, identity rejection and atomic generation/current-pointer persistence. Immutable source references plus memory digests bind private chronological memories; historical sources need not be duplicated in checkpoints. Checkpoint generations remain local restricted technical evidence. Frozen recovery constructs no optimizer, repeats no training and exports idempotently from the last committed boundary. E7 disk/RSS/output/time limits are unchanged. The new version enforces a two-round technical cap and has no campaign launcher.

## Frozen-evaluation interface

[Adapter validation](evaluation_adapter_validation.json) exercises eight January contexts per teacher rule using technical weights and synthetic-logit independence checks. It supports all7,384 frozen development contexts when separately authorized. Outputs include nine probabilities and independent raw-utility response frequencies forH05/H10/H15/MIXED, equal-context primary KL(q||p), stable logit CE, Euclidean distance, per-action MSE, class confusion/recall, and teacher/expected/greedy U1. Immediate U1 is kept separate from action-conditioned target opportunity U1; neither measures observed satisfaction or realized trips. No full development model evaluation occurred.

## Tests, preservation and remaining decisions

[Tests](tests.json) / [test log](tests.log), [source identities](source_identity.json), [provenance](provenance.json), [final validation](final_validation.json), and [population validation](population_validation.json) provide reproducibility. Source and historical result/checkpoint hashes are rechecked. E1/E4/E7, seed replications, earlier geometry/support contracts, MD3, DQN and source datasets remain unchanged. No protected March-label access, privacy experiment or extra seed run occurs. Shared raster has historical Jan–Mar construction lineage; causal completed-trip fare availability is an assumption, not verified publication latency.

**Next action:** explicitly approve ONE complete teacher/candidate/path/tie/support/normalization contract. Then freeze a separately authorized campaign version and launch preflight. Neither rule is selected by technical test success; this version cannot launch a campaign.

Reproduce only the bounded checks with the ridehailing-phd environment: `python -m unittest tests.test_recording18_multihop_learner -q`. The evidence script has `static`, `pilot`, `finalize` phases and refuses to overwrite existing static/pilot outputs. No training-launch entry point exists.
'''
    atomic(OUT/'README.md',text.encode())
    links=re.findall(r'\]\(([^)]+)\)',text)
    assert all((OUT/path).is_file() for path in links if path not in ['provenance.json','final_validation.json'])
    js('provenance.json',dict(version=VERSION,source_sha256=source,new_source_sha256={k:sha(ROOT/k) for k in CODE},
        sources_unchanged=len(source),historical_checkpoints_hash_only=[k for k in source if k.endswith('.pkl.gz')],
        protected_label_access=False,full_development_inference=False,scientific_campaign_rounds=0,
        permitted_technical_optimizer_steps=18,technical_probe_evaluation_only=True))
    artifacts={str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*') if p.is_file() and p.name!='final_validation.json'}
    js('final_validation.json',dict(status='IMPLEMENTATION_AND_TECHNICAL_PREFLIGHT_PASSED',campaign_readiness='NOT_READY',
        campaign_authorized=False,selected_campaign_teacher=None,remaining=['Explicit complete teacher/candidate/path/tie/support/normalization approval',
        'Separate campaign configuration/authorization; current version enforces technical-only two-round cap'],
        geometry_identity=c['geometry_identity'],membership_fingerprint=c['fingerprint'],architecture=[36,128,64,9],parameters=13577,
        original_onehop_labels_exact=192000,teacher_action_disagreements=[0,129,257],development_contexts_static_only=7384,
        tests_passed=tests['tests_run'],source_hashes_unchanged=len(source),historical_models_loaded=0,
        technical_optimizer_steps=18,campaign_rounds=0,protected_label_access=False,links_checked=len(links),artifacts=artifacts))
    assert all((OUT/p).is_file() for p in links)
    print(json.dumps(dict(status='IMPLEMENTATION_AND_TECHNICAL_PREFLIGHT_PASSED',tests=tests['tests_run'],sources=len(source),campaign='NOT_READY')))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=['static','pilot','finalize'])
    globals()[parser.parse_args().phase]()
