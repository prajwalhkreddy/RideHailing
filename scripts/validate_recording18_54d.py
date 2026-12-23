"""Static54D validation and isolated three-client/two-round technical pilot."""
from pathlib import Path
import copy,json,sys,time
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.recording18_36d_campaign import BASE,BUNDLE,MEMBERSHIP,read,js,table,geometry
from scripts.compare_recording18_matched import validate_sources
from src.routing_study.offset_proposal import load_january,unique_contexts
from src.routing_study.multihop_contract import BoundMembershipBuilder,PATH,verify_contract
from src.routing_study.multihop_candidate import PriceSnapshot
from src.routing_study.core import ACTIONS,fingerprint
from src.routing_study.recording18_multihop import HISTORICAL,decision,sha,verify_sources,guards
from src.routing_study.recording18_campaign import state_digest
from src.routing_study.recording18_threehop import (VERSION,technical_binding,ThreeHopLearner,FrozenThreeHopPolicy,
    memory_fingerprint,save,load,evaluate_frozen)

OUT=ROOT/'results_v2/routing_policy/recording_18_multihop_54d_preflight_v1'
CODE=['src/routing_study/matched_routing.py','src/routing_study/recording18_threehop.py',
      'scripts/compare_recording18_matched.py','scripts/validate_recording18_54d.py','tests/test_recording18_matched_threehop.py']


def run():
    if OUT.exists():raise ValueError('Preserve existing versioned54D preflight')
    sources,c36=validate_sources();c=read(MEMBERSHIP/'scientific_contract.json');verify_contract(c)
    for p in CODE:sources[p]=sha(ROOT/p)
    OUT.mkdir(mode=0o700);g=geometry();builder=BoundMembershipBuilder(g,c,3)
    limits=c36['resource_guards'];start=time.monotonic();guards(OUT,limits,start)
    manifest=read(BASE/'training_population_manifest.json')
    origins,times,cut,statistics=load_january(BASE/'inputs/training_memory.npz',BUNDLE,manifest['training_times'],g.topology.ids)
    with np.load(BASE/'inputs/training_memory.npz',allow_pickle=False) as f:prefs=f['preference_multipliers'];pmin=f['pmin'];old_masks=f['masks'];old_x=f['x'];old_y=f['y']
    expected=np.array([.5]*500+[1.]*250+[1.5]*250);np.random.default_rng(42).shuffle(expected)
    np.testing.assert_array_equal(prefs,expected);np.testing.assert_array_equal(pmin,prefs*c36['Pbase'])
    ids=[int(np.flatnonzero(prefs==v)[0]) for v in (.5,1.,1.5)]
    x=np.empty((192,3,54),np.float32);y=np.empty((192,3),np.int64);m=np.empty((192,3,9),bool)
    layout=[];examples=[];contexts={};assigned=np.zeros((192,3),bool);actual_records=0;action_changes=0;above=0
    for origin in g.topology.ids:
        q=builder.build(origin,PriceSnapshot(g.topology.ids,statistics[0],times[0],cut[0],c['price_source']['sha256']))
        assert q['state'].shape==(54,) and [(r['dr'],r['dc']) for r in q['layout']]==list(map(tuple,c['ordered_offsets']['3']))
        assert not any('pmin' in key or 'preference' in key for key in q)
        for r in q['layout']:
            if r['reachable']:
                at=origin
                for a in r['path']:at=g.topology.edges[at][a]
                if at!=r['grid'] or len(r['path'])>3:raise ValueError('Invalid raster path')
            layout.append(dict(origin=origin,position=r['position'],reference_id=c['ordered_reference_ids']['3'][r['position']],
                dr=r['dr'],dc=r['dc'],grid=r['grid'],reachable=r['reachable'],observed=r['observed'],
                path=str(r['path']),first_action=r['first_action'],next_grid=r['next_grid']))
    for s,o,n in unique_contexts(origins):
        s=int(s);o=int(o);n=int(n);actual_records+=n
        q=builder.build(o,PriceSnapshot(g.topology.ids,statistics[s],times[s],cut[s],c['price_source']['sha256']))
        contexts[s,o]=q;above+=q['normalized_above_one']
        clients=np.flatnonzero(origins[s]==o)
        np.testing.assert_array_equal(old_x[s,clients],np.tile(q['state'][:18],(n,1)))
        np.testing.assert_array_equal(old_masks[s,clients],np.tile(q['utility_evaluable_action_mask'],(n,1)))
        for pref in np.unique(prefs[clients]):
            members=clients[prefs[clients]==pref];d=decision(q,float(pref*c36['Pbase']),rule=HISTORICAL)
            if d['next_grid'] not in {o,*g.topology.edges[o].values()}:raise ValueError('Nonphysical executable action')
            if not q['utility_evaluable_action_mask'][d['action']]:raise ValueError('Unsupported teacher')
            action_changes+=int((old_y[s,members]!=d['action']).sum())
            if len(examples)<24:examples.append(dict(slot=s,origin=o,preference_multiplier=float(pref),
                target=d['target_grid'],action=d['action'],first_hop=d['next_grid'],path=str(d['path']),target_u1=d['target_u1'],immediate_u1=d['immediate_u1']))
        for j,client in enumerate(ids):
            if origins[s,client]==o:
                x[s,j]=q['state'];m[s,j]=q['utility_evaluable_action_mask'];y[s,j]=decision(q,float(pmin[client]),rule=HISTORICAL)['action'];assigned[s,j]=True
    if actual_records!=192000 or not assigned.all() or action_changes!=46295:raise ValueError('January population/teacher reconciliation')
    table(OUT/'all_origin_layouts.csv',layout);table(OUT/'raw_utility_examples.csv',examples)
    np.savez_compressed(OUT/'pilot_memory.npz',x=x,y=y,masks=m,client_ids=ids)
    sources[str((OUT/'pilot_memory.npz').relative_to(ROOT))]=sha(OUT/'pilot_memory.npz')
    b=technical_binding(c,sources,ids,memory_fingerprint(x,y,m))
    contract=dict(version=VERSION,status='TECHNICAL_ONLY_CONVENTIONS_PROPOSED',campaign_authorized=False,
        membership_status='CONFIRMED',ordered_reference_ids=c['ordered_reference_ids']['3'],ordered_offsets=c['ordered_offsets']['3'],
        architecture=[54,128,64,9],parameter_count=15881,actions=list(ACTIONS),private_network_features=[],
        proposed_teacher=HISTORICAL,proposed_path=PATH,proposed_destination_candidates='Same selected27 positions as observations',
        proposed_support='Both target AND physical first-hop causal price; no fallback or price-based rerouting',
        proposed_missing=c['missing'],proposed_normalization=c['normalization'],
        physical_execution='STAY or first actual graph edge only; target opportunity is not achieved arrival utility',
        technical_binding=b,technical_fingerprint=fingerprint(b),pilot_client_ids=ids,pilot_preference_multipliers=[.5,1.,1.5],
        source_scientific_population=dict(records=192000,clients=1000,preferences=[500,250,250]),
        campaign_rounds_completed=0,future_campaign_protocol='Proposed unchanged E7/36D Adam0.001,batch64,persistent local moments,equal-client NONPRIVATE FedAvg,seed42,500 rounds',
        pending=['Explicit54D destination/path/tie/support/normalization continuation approval','Separate full-client execution preflight and500-round launch authorization'],
        pilot_weights_eligible_for_campaign=False)
    js(OUT/'technical_contract.json',contract)
    js(OUT/'static_validation.json',dict(status='PASS',origins=142,positions=27,features=54,layout_rows=len(layout),
        source_records=actual_records,unique_january_contexts=len(contexts),teacher_action_changes_vs_onehop=action_changes,
        above_one_scalar_features=above,private_features=0,first18_and_physical_masks_unchanged=True,
        empty_used_context_masks=0,historical_teacher_records_modified=False,protected_label_access=False))
    a=ThreeHopLearner(b);fresh=ThreeHopLearner(b);assert state_digest(a.global_weights)==state_digest(fresh.global_weights)
    r1,cl1,ix1=a.train_round(x,y,m);save(OUT/'pilot_checkpoints',a,dict(record=r1,clients=cl1,indices=ix1))
    reference,rows,indices=a.train_round(x,y,m);full=a.state();reference_digest=state_digest(full)
    p=load(OUT/'pilot_checkpoints',b,ROOT);fresh.restore(p['state'])
    resumed,rows2,indices2=fresh.train_round(x,y,m)
    if resumed!=reference or rows!=rows2 or not np.array_equal(indices,indices2) or state_digest(fresh.state())!=reference_digest:
        raise ValueError('54D deterministic nonzero-Adam recovery mismatch')
    receipt=save(OUT/'pilot_checkpoints',fresh,dict(record=resumed,clients=rows2,indices=indices2))
    p=load(OUT/'pilot_checkpoints',b,ROOT);policy=FrozenThreeHopPolicy(p['state'],b)
    keys=sorted(contexts);chosen=keys[:4]+keys[-4:]
    evaluation=evaluate_frozen(policy,[contexts[k] for k in chosen],[f'January_slot{s}_origin{o}' for s,o in chosen],
        [times[s].isoformat() for s,o in chosen])
    table(OUT/'pilot_evaluation_metrics.csv',evaluation['summaries']);table(OUT/'pilot_response_distributions.csv',evaluation['rows'])
    table(OUT/'pilot_round_history.csv',[r1,reference]);table(OUT/'pilot_client_metrics.csv',[dict(round=1,**r) for r in cl1]+[dict(round=2,**r) for r in rows])
    if state_digest(p['state'])!=reference_digest:raise ValueError('Frozen export altered scientific state')
    resources=guards(OUT,limits,start);verify_sources(ROOT,sources)
    validation=dict(status='PASS',purpose='ISOLATED_TECHNICAL_PILOT_NOT_CAMPAIGN',seed=43,sampling_seed=42,
        original_client_ids=ids,clients=3,logical_rounds=2,unique_committed_updates=6,actual_updates_including_recovery_replay=9,
        committed_presentations=384,actual_presentations=576,architecture_parameters=15881,finite_gradients=True,
        exact_nonzero_adam_resume=True,full_rng_orders_cursor_restored=True,checkpoint=receipt,
        frozen_export_contexts=8,frozen_export_updates=0,evaluation_population='January technical contexts only; not published February performance',
        campaign_rounds=0,resources=resources,seconds=time.monotonic()-start)
    js(OUT/'pilot_recovery_validation.json',validation)
    js(OUT/'source_preservation.json',dict(status='PASS',source_hashes=sources,verified_files=len(sources),
        original_weights_loaded=False,protected_label_access=False))
    (OUT/'README.md').write_text(f'''# Recording18 three-hop54D technical preflight — v1

**Technical pilot passed; a54D campaign is not approved or launched.**

The confirmed27 positions are read in exact order from the preserved membership contract and end with R36(-1,+3). Public mean/SD features are interleaved, giving54 inputs and no private Pmin. The network is54→128 ReLU→64 ReLU→9 logits (15,881 parameters); outputs remain STAY,N,NE,E,SE,S,SW,W,NW.

[Technical contract](technical_contract.json) · [All142 origin layouts](all_origin_layouts.csv) · [Static checks](static_validation.json) · [Raw utility examples](raw_utility_examples.csv) · [Pilot recovery](pilot_recovery_validation.json) · [Pilot loss records](pilot_round_history.csv) · [Technical frozen metrics](pilot_evaluation_metrics.csv) · [Pilot responses](pilot_response_distributions.csv) · [Source preservation](source_preservation.json)

Historical maximum-raw-U1/shortest/lexicographic target ties, fewest-edge lexicographic paths, expanded27 destination candidates, target AND first-hop causal support, existing missing masks and unchanged January-fitted E7 normalization are **proposed54D continuation conventions**, not newly approved scientific decisions. A farther target is never executed as a jump. Raw target opportunity, teacher first-hop utility and learned first-hop utility remain distinct. Above-one normalized values are retained.

Static validation covers142 origins and all{len(contexts):,} January public contexts representing192,000 original client-slot observations. The first18 features and nine physical masks match historical inputs. Under the proposed teacher,46,295 source labels differ from the one-hop teacher; this is a diagnostic comparison, not a rewrite of historical labels.

The isolated seed43 pilot uses original clients{ids}, one from each private preference group, their192 chronological memories, and the E7 seed42 batch schedule. Two logical rounds yield6 unique updates; replaying round2 adds3 technical updates (9 total). Persistent Adam, weights, RNGs, ordering and cursors restore exactly. Eight original January public contexts validate the frozen export interface without updates. These tiny-pilot metrics are not campaign learning or development performance. No pilot weights may initialize a campaign.

The adapter reuses the verified geometry, raw utility evaluator, sampling, stable Equation(19) loss and checkpoint atomic-generation rules. Its dimension-specific kernel retains the validated36D broadcast/persistent-Adam/equal-client loop semantics. Technical hard stop:2 rounds. No500-round launch entrypoint exists.

Before training: explicitly approve the complete54D continuation conventions and separately authorize a full-client execution preflight followed by one fresh campaign. The higher-hop observation and teacher changes are jointly varied, so performance cannot be attributed to observation breadth alone. North-first/master-left-first discrepancy and historical raster lineage remain disclosed. No E7/36D retraining, DP, pricing-DQN, MD3 change or protected March labels.
''')
    js(OUT/'technical_validation.json',dict(status='TECHNICAL_PREFLIGHT_PASS_APPROVAL_REQUIRED',training_authorized=False,
        static_validation=True,pilot_validation=True,source_preservation=True,technical_fingerprint=fingerprint(b)))
    print(json.dumps(validation),flush=True)


if __name__=='__main__':run()
