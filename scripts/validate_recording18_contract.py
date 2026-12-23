"""Freeze confirmed membership and statically validate pending conventions."""
from pathlib import Path
import copy, csv, hashlib, io, json, math, re, sys, unittest
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.propose_recording18_offsets import geometry, sha, BASE, BUNDLE
from src.routing_study.core import ACTIONS, fingerprint
from src.routing_study.action_support import CONTRACT as SUPPORT, FINGERPRINT as SUPPORT_FP
from src.routing_study.offset_proposal import load_january, unique_contexts
from src.routing_study.multihop_candidate import PriceSnapshot
from src.routing_study.multihop_dimensions import architecture
from src.routing_study.multihop_contract import (
    VERSION, FIRST_MAX, PATH, BoundMembershipBuilder, proposed_utility_decision,
    verify_contract, checkpoint_binding, require_training_approval)

OUT=ROOT/'results_v2/routing_policy/recording_18_multihop_contract_v1'
PROPOSAL=ROOT/'results_v2/routing_policy/recording_18_multihop_offset_proposal_v1'
E7=BASE/'e7_normalized_capacity_128_64_v1'


def write(name,obj):
    (OUT/name).write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')


def table(name,rows):
    with (OUT/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def prepare():
    if OUT.exists():raise ValueError('Refuse to overwrite versioned contract evidence')
    old=json.loads((PROPOSAL/'provenance.json').read_text())
    preserved={**old['source_sha256'],**old['new_code_sha256']}
    validation=json.loads((PROPOSAL/'final_validation.json').read_text())
    for name,h in validation['artifacts'].items():preserved[str((PROPOSAL/name).relative_to(ROOT))]=h
    preserved[str((PROPOSAL/'final_validation.json').relative_to(ROOT))]=sha(PROPOSAL/'final_validation.json')
    for name in ['source_identity.json','frozen_experiment_contract.json','final_validation.json','provenance.json']:
        p=E7/name;preserved[str(p.relative_to(ROOT))]=sha(p)
    for name in ['src/routing_study/recording17.py','scripts/recording17_e7.py']:
        preserved.setdefault(name,sha(ROOT/name))
    for p,h in preserved.items():
        if sha(ROOT/p)!=h:raise ValueError('Historical/source mismatch: '+p)
    proposal=json.loads((PROPOSAL/'proposal_contract.json').read_text())
    reference=proposal.pop('fingerprint')
    if fingerprint(proposal)!=reference:raise ValueError('Proposal fingerprint mismatch')
    g=geometry()
    if g.identity!=proposal['geometry_identity']:raise ValueError('Geometry identity mismatch')
    for h,ids in proposal['ordered_reference_ids'].items():
        if [list(g.templates[3][int(k[1:])-1]) for k in ids]!=proposal['ordered_offsets'][h]:
            raise ValueError('Reference ID/coordinate mismatch')
    expected2=list(range(1,10))+[12,14,18,25,23,21,17,10,13]
    expected3=expected2+[29,32,38,49,46,43,37,26,36]
    assert proposal['ordered_reference_ids']['2']==[f'R{k:02d}' for k in expected2]
    assert proposal['ordered_reference_ids']['3']==[f'R{k:02d}' for k in expected3]
    e7=json.loads((E7/'frozen_experiment_contract.json').read_text())
    e7_final=json.loads((E7/'final_validation.json').read_text())
    if e7_final['status']!='COMPLETE' or e7_final['rounds']!=500 or e7_final['identity']!=fingerprint(e7):
        raise ValueError('E7 protocol identity/completion mismatch')
    cp=E7/'checkpoints'/e7_final['checkpoint']['file']
    if sha(cp)!=e7_final['checkpoint']['sha256']:raise ValueError('E7 checkpoint mismatch')
    preserved[str(cp.relative_to(ROOT))]=sha(cp)
    norm=json.loads((BASE/'normalization_bounds.json').read_text())
    contract=dict(version=VERSION,membership_status='CONFIRMED',
        membership_authority='User confirmation on 2026-12-22: exact proposal membership; R13/R36; nested 9/18/27; no additions',
        convention_status='PROPOSED_NOT_APPROVED',training_authorized=False,
        source_proposal=dict(path=str((PROPOSAL/'proposal_contract.json').relative_to(ROOT)),
            sha256=sha(PROPOSAL/'proposal_contract.json'),fingerprint=reference),
        ordered_reference_ids=proposal['ordered_reference_ids'],ordered_offsets=proposal['ordered_offsets'],
        geometry_identity=g.identity,feature_order=proposal['feature_order'],private_network_features=[],
        network={str(h):architecture(h) for h in (1,2,3)},action_order=list(ACTIONS),
        action_order_status='PROPOSED_PRESERVE_HISTORICAL_NORTH_FIRST',
        observation_rule='EXACT_ORDERED_MEMBERSHIP; not full 25/49 squares',
        teacher_destination_rule='SAME_ORDERED_POSITIONS_AS_OBSERVATIONS',
        teacher_destination_status='PROPOSED_NOT_APPROVED; membership approval does not alone approve teacher expansion',
        physical_actions='Nine immediate graph moves including STAY, masked by feasibility/support; no jumps',
        utility=dict(formula='U1 = 0.5 * erfc((Pmin - raw_mean) / (sqrt(2) * max(raw_population_SD, 1e-6)))',
                     raw_units='USD',sigma_floor=1e-6,no_input_normalization_or_quantization_in_utility=True),
        utility_tie=dict(mode=FIRST_MAX,status='PROPOSED_NOT_APPROVED',
            order='First eligible maximum raw U1 in the exact ordered destination list; no rounding or epsilon ties',
            differs_from_previous_multihop_proposal='No shortest-path priority between equally useful target destinations; first maximum replaces that proposed target tie, not the path tie'),
        path_rule=dict(mode=PATH,status='PROPOSED_NOT_APPROVED',
            definition='Fewest actual directed graph edges; lexicographic complete north-first action sequence on equal lengths',
            execute='First edge only; STAY at origin',intermediates='Existing graph cells; may be outside represented observations',
            price_based_rerouting=False),
        support=dict(status='PROPOSED_BINDING_OF_EXISTING_MASK_RULES',
            geographic='Nine physical graph actions',price='Finite nonnegative causal raw mean/SD at first-hop grid',
            action_mask='geographic AND first-hop price support',
            target_evaluable='Selected target graph-reachable within budget AND target price support AND first-hop action mask',
            source_contract=SUPPORT,source_fingerprint=SUPPORT_FP,
            compatibility='MASK/PATH RULE REUSE ONLY: old full support fingerprint also binds a different target-tie rule; new complete contract required'),
        missing=dict(status='PROPOSED_BINDING_OF_EXISTING_MASKS',
            raw='NaN pairs for unavailable observations; separate outside/unused/unreachable/missing-price reasons',
            model='Fixed zero-encoded feature slots with mandatory separate observation/action masks; no fictitious grids or price observations',
            empty='Fail closed; no fabricated STAY or utility'),
        normalization=dict(status='PROPOSED_MATCH_E7; no refit',bounds=norm['bounds'],fit_start=norm['fit_start'],fit_end=norm['fit_end'],
            source=str((BASE/'normalization_bounds.json').relative_to(ROOT)),sha256=sha(BASE/'normalization_bounds.json'),
            clipping=False,quantization=False,out_of_range='Retain finite values; report exceedances'),
        price_source=dict(path=str(BUNDLE.relative_to(ROOT)),sha256=sha(BUNDLE),window_minutes=180,
            availability='Completed-trip fare availability assumed at decision; not verified TLC publication latency'),
        memory_source=dict(path=str((BASE/'inputs/training_memory.npz').relative_to(ROOT)),sha256=sha(BASE/'inputs/training_memory.npz'),
            examples=192000,slots=192,clients=1000,period='January 6-17 2026 America/New_York'),
        limitations=['Directional asymmetry retained','Historical raster construction has Jan-Mar lineage',
            'North-first versus master left-first discrepancy; 5720 historical tie-sensitive labels unchanged',
            'No prospective January-only spatial fit claimed','No learned performance or convergence evidence for 36D/54D'])
    contract['fingerprint']=fingerprint(contract);verify_contract(contract)
    OUT.mkdir(mode=0o700)
    write('scientific_contract.json',contract)
    rows=[]
    for h in (1,2,3):
        for i,(name,pair) in enumerate(zip(contract['ordered_reference_ids'][str(h)],contract['ordered_offsets'][str(h)])):
            rows.append(dict(hops=h,input_dimension=18*h,position=i+1,reference_id=name,dr=pair[0],dc=pair[1],mean_feature_index=2*i,sd_feature_index=2*i+1))
    table('ordered_offsets.csv',rows)
    fields=['ce_contract','seed','clients','hidden','actions','privacy','utilities','charging_Z','optimizer','learning_rate',
        'local_optimizer_state','batch_size','local_steps_per_round','round_limit','source_slots','aggregation','loss','input',
        'minimum_free_bytes','maximum_rss_bytes','maximum_output_bytes','maximum_worker_seconds','checkpoint','Pbase']
    protocol={k:e7[k] for k in fields}
    e7meta=json.loads((E7/'provenance.json').read_text());dev=e7meta['safe_development_archive']
    source=json.loads((E7/'source_identity.json').read_text())
    config=dict(version='RECORDING18_36D_E7_PROTOCOL_PREPARATION_V1',status='PREPARED_NOT_LAUNCHABLE',
        training_authorized=False,launch_command=None,scientific_contract_fingerprint=contract['fingerprint'],
        E7_protocol_source=str((E7/'frozen_experiment_contract.json').relative_to(ROOT)),E7_protocol_sha256=sha(E7/'frozen_experiment_contract.json'),
        E7_identity=e7_final['identity'],matched_E7_protocol=protocol,hops=2,dimension=36,hidden=[128,64],logits=9,parameter_count=13577,
        changed_scientific_scope='Expanded observations AND proposed expanded teacher destinations; not a capacity-only treatment',
        initialization='Fresh dimension-specific deterministic seed42 initialization; do not reuse E7 weights',
        action_order=list(ACTIONS),teacher_tie=FIRST_MAX,normalization=contract['normalization'],
        population=dict(original_examples=192000,clients=1000,preference_counts=[500,250,250],preference_multipliers=[0.5,1.,1.5],
            source_sha256=contract['memory_source']['sha256'],local_memory='Original chronological 192 slots per client; 36D states and proposed labels not materialized',
            sampling='Same per-client seed42 permutations of192; 3 consecutive batches64 per epoch; all1000 participate each round',
            expected_optimizer_updates=500000,expected_presentations=32000000),
        evaluation=dict(source_contexts=dev,source_sha256=source['hashes'][dev],contexts=7384,period='February16-28 development',
            raw_contexts='Same contexts and preferences; 36D inputs and candidate-based utility responses pending approved adapter',
            context_data_read_in_this_task=False,protected_march_access=False),
        checkpoint_binding=checkpoint_binding(contract,2),checkpoint_restoration_validated=False,
        blockers=['Explicit complete observation/teacher/path/tie/support/mask/normalization approval',
                  'Versioned 36D learner, memory and frozen-evaluation adapter: existing E7 code hard-codes18D',
                  'Future no-campaign technical pilot and deterministic full-state recovery validation',
                  'Separate explicit training launch authorization'])
    config['fingerprint']=fingerprint(config);write('experiment_36d_config.json',config)
    write('provenance.json',dict(source_sha256=preserved,source_count=len(preserved),
        proposal_fingerprint=reference,contract_fingerprint=contract['fingerprint'],
        checkpoint_files_hashed_only=[p for p in preserved if p.endswith('.pkl.gz')],
        development_source_metadata_only=True,protected_data_access=False))


def verify_context(builder, snapshot, origin):
    c=builder.build(origin,snapshot);g=builder.geometry;h=builder.hops
    assert c['state'].shape==(18*h,) and np.isfinite(c['state']).all()
    assert len(c['layout'])==9*h
    index={grid:i for i,grid in enumerate(snapshot.grid_ids)}
    geographic=np.array([a==0 or a in g.topology.edges[origin] for a in range(9)])
    prices=np.zeros(9,bool)
    for a in np.flatnonzero(geographic):
        dest=origin if a==0 else g.topology.edges[origin][a]
        prices[a]=np.isfinite(snapshot.statistics[index[dest]]).all()
    np.testing.assert_array_equal(c['geographic_action_mask'],geographic)
    np.testing.assert_array_equal(c['causal_price_support_mask'],prices)
    np.testing.assert_array_equal(c['utility_evaluable_action_mask'],geographic & prices)
    reached,frontier={origin},{origin}
    for _ in range(h):
        frontier={dest for k in frontier for dest in g.topology.edges[k].values()}-reached;reached |= frontier
    for i,r in enumerate(c['layout']):
        assert (r['dr'],r['dc'])==tuple(builder.contract['ordered_offsets'][str(h)][i])
        assert r['reachable']==(r['grid'] in reached)
        if r['reachable']:
            endpoint=origin
            for a in r['path']:endpoint=g.topology.edges[endpoint][a]
            assert endpoint==r['grid'] and len(r['path'])<=h
            assert r['next_grid'] in {origin,*g.topology.edges[origin].values()}
        if r['observed']:
            np.testing.assert_array_equal(c['raw'][i],snapshot.statistics[index[r['grid']]])
            np.testing.assert_allclose(c['state'][2*i:2*i+2],c['raw'][i]/builder.scale.bounds,rtol=1e-7)
        else:
            assert np.isnan(c['raw'][i]).all()
            np.testing.assert_array_equal(c['state'][2*i:2*i+2],[0.,0.])
    return c


def independent_decision(context,pmin):
    rows=[]
    for i,r in enumerate(context['layout']):
        a=r['first_action']
        if r['observed'] and a is not None and context['utility_evaluable_action_mask'][a]:
            mean,sd=context['raw'][i]
            value=.5*math.erfc((pmin-mean)/(math.sqrt(2)*max(sd,1e-6)))
            rows.append((i,value,a,r['grid']))
    if not rows:raise ValueError('No eligible independent candidate')
    # Independent scan; update on strict improvement only.
    best=rows[0]
    for row in rows[1:]:
        if row[1]>best[1]:best=row
    actual=proposed_utility_decision(context,pmin)
    assert (actual['selected_position'],actual['action'],actual['target_grid'])==(best[0],best[2],best[3])
    assert math.isclose(actual['target_u1'],best[1],rel_tol=1e-13,abs_tol=1e-15)
    return actual


def static_validation():
    contract=json.loads((OUT/'scientific_contract.json').read_text());g=geometry()
    builders={h:BoundMembershipBuilder(g,contract,h) for h in (1,2,3)}
    values=np.column_stack((20+np.arange(142)/7,5+np.arange(142)/101))
    snap=PriceSnapshot(g.topology.ids,values,'2026-01-06T05:00Z','2026-01-06T05:00Z',contract['price_source']['sha256'])
    layouts=0;decisions=0
    for builder in builders.values():
        for origin in g.topology.ids:
            c=verify_context(builder,snap,origin);layouts+=1
            for p in (11.177099221195228,22.354198442390455,33.53129766358568):
                independent_decision(c,p);decisions+=1
    write('all_origin_validation.json',dict(status='PASS',origins=142,layouts=layouts,
        fixture_utility_decisions=decisions,dimensions=[18,36,54],physical_actions=9,
        independent_graph_reachability=True,mean_sd_order_verified=True,boundary_and_support_masks_verified=True,
        independent_erfc_and_first_max_verified=True,model_construction_or_inference=False))


def january_validation():
    contract=json.loads((OUT/'scientific_contract.json').read_text());g=geometry()
    manifest=json.loads((BASE/'training_population_manifest.json').read_text())
    origins,times,cut,stats=load_january(BASE/'inputs/training_memory.npz',BUNDLE,manifest['training_times'],g.topology.ids)
    identity=json.loads((E7/'source_identity.json').read_text())['scientific_array_hashes']
    names=['raw','x','masks','utilities','y','pmin','preference_multipliers','grids','selected_target','executed_next_grid']
    with np.load(BASE/'inputs/training_memory.npz',allow_pickle=False) as f:data={k:f[k] for k in names}
    for k,v in data.items():
        if hashlib.sha256(v.tobytes()).hexdigest()!=identity[k]:raise ValueError('Saved array identity: '+k)
    prefs=data['preference_multipliers'];pmins=data['pmin']
    assert dict(zip(*np.unique(prefs,return_counts=True)))=={.5:500,1.:250,1.5:250}
    expected=np.array([.5]*500+[1.]*250+[1.5]*250);np.random.default_rng(42).shuffle(expected)
    np.testing.assert_array_equal(prefs,expected)
    np.testing.assert_array_equal(pmins,prefs*22.354198442390455)
    builders={h:BoundMembershipBuilder(g,contract,h) for h in (1,2,3)}
    counts={h:dict(hops=h,unique_contexts=0,actual_context_preference_pairs=0,client_slot_records=0,
        exact_ties_client_records=0,first_max_vs_old_tie_action_changes=0,first_max_vs_old_tie_target_changes=0,
        expanded_vs_saved_onehop_action_changes=0,normalized_above_one_scalar_features=0,eligible_target_pairs=0) for h in (1,2,3)}
    matched=0;examples=[];state_checks=0
    for slot,origin,multiplicity in unique_contexts(origins):
        slot=int(slot);origin=int(origin);clients=np.flatnonzero(origins[slot]==origin)
        assert len(clients)==multiplicity
        snap=PriceSnapshot(g.topology.ids,stats[slot],times[slot],cut[slot],contract['price_source']['sha256'])
        contexts={h:builders[h].build(origin,snap) for h in (1,2,3)}
        c=contexts[1]
        np.testing.assert_array_equal(data['raw'][slot,clients],np.broadcast_to(c['raw'],(len(clients),9,2)))
        np.testing.assert_array_equal(data['x'][slot,clients],np.broadcast_to(c['state'],(len(clients),18)))
        np.testing.assert_array_equal(data['masks'][slot,clients],np.broadcast_to(c['utility_evaluable_action_mask'],(len(clients),9)))
        expected_grids=np.array([-1 if r['grid'] is None else r['grid'] for r in c['layout']])
        np.testing.assert_array_equal(data['grids'][slot,clients],np.broadcast_to(expected_grids,(len(clients),9)))
        state_checks+=len(clients)
        for h,c in contexts.items():
            counts[h]['unique_contexts']+=1
            counts[h]['normalized_above_one_scalar_features']+=c['normalized_above_one']
            np.testing.assert_array_equal(c['utility_evaluable_action_mask'],contexts[1]['utility_evaluable_action_mask'])
        for pref in np.unique(prefs[clients]):
            chosen=clients[prefs[clients]==pref];pmin=float(pmins[chosen[0]])
            for h,c in contexts.items():
                d=independent_decision(c,pmin);n=len(chosen);count=counts[h]
                count['actual_context_preference_pairs']+=1;count['client_slot_records']+=n
                count['exact_ties_client_records']+=n*(d['exact_maximum_ties']>1)
                count['first_max_vs_old_tie_action_changes']+=n*(d['action']!=d['historical_tie_action'])
                count['first_max_vs_old_tie_target_changes']+=n*(d['target_grid']!=d['historical_tie_target'])
                count['expanded_vs_saved_onehop_action_changes']+=int((data['y'][slot,chosen]!=d['action']).sum())
                count['eligible_target_pairs']+=sum(r['eligible'] for r in d['candidates'])
                if h==1:
                    values=np.array([r['target_u1'] if r['eligible'] else np.nan for r in d['candidates']])
                    np.testing.assert_array_equal(data['utilities'][slot,chosen],np.broadcast_to(values,(n,9)))
                    np.testing.assert_array_equal(data['y'][slot,chosen],np.full(n,d['action']))
                    np.testing.assert_array_equal(data['selected_target'][slot,chosen],np.full(n,d['target_grid']))
                    np.testing.assert_array_equal(data['executed_next_grid'][slot,chosen],np.full(n,d['next_grid']))
                    matched+=n
                # Small restricted diagnostic examples, never a replacement memory/label dataset.
                if slot==0 and origin in (0,61,141) or (d['action']!=d['historical_tie_action'] and sum(r.get('tie_diff',False) for r in examples)<6):
                    if len(examples)<90:
                        examples.append(dict(timestamp_utc=times[slot].isoformat(),origin=origin,hops=h,
                            preference_multiplier=float(pref),private_pmin_usd=pmin,selected_position=d['selected_position'],
                            target=d['target_grid'],first_action=d['action'],next_grid=d['next_grid'],path=str(d['path']),
                            target_u1=d['target_u1'],immediate_u1=d['immediate_u1'],exact_ties=d['exact_maximum_ties'],
                            old_tie_action=d['historical_tie_action'],old_tie_target=d['historical_tie_target'],
                            tie_diff=d['action']!=d['historical_tie_action']))
    assert matched==state_checks==192000
    table('january_utility_summary.csv',list(counts.values()))
    table('restricted_utility_examples.csv',examples);(OUT/'restricted_utility_examples.csv').chmod(0o600)
    write('january_source_validation.json',dict(status='PASS',source_records=192000,unique_contexts=1754,
        exact_saved_onehop_labels_matched=matched,exact_saved_raw_utility_rows_matched=matched,
        exact_saved_states_masks_grids_matched=state_checks,clients=1000,preference_composition=[500,250,250],
        original_array_hashes_verified={k:identity[k] for k in names},preference_assignment_seed42_exact=True,
        first_utc=times[0].isoformat(),last_utc=times[-1].isoformat(),cutoffs_causal=bool((cut<=times).all()),
        validation='Read-only verification of saved January rows and static proposed decisions; no historical data regeneration',
        new_training_memories_written=False,development_contexts_read=False,protected_labels_read=False,
        trained_models_loaded=False,per_hop_summary=list(counts.values())))


def finish():
    from tests.test_recording18_multihop_contract import ContractTests
    from tests.test_recording18_multihop_dimensions import DimensionTests
    from tests.test_recording18_multihop_geometry import GeometryTests
    suite=unittest.TestSuite();ids=[]
    for cls in (ContractTests,DimensionTests,GeometryTests):
        group=unittest.defaultTestLoader.loadTestsFromTestCase(cls)
        ids.extend(t.id() for t in group);suite.addTests(group)
    stream=io.StringIO();result=unittest.TextTestRunner(stream=stream,verbosity=2).run(suite)
    (OUT/'tests.log').write_text(stream.getvalue())
    write('tests.json',dict(status='PASS' if result.wasSuccessful() else 'FAIL',tests_run=result.testsRun,
        failures=len(result.failures),errors=len(result.errors),test_ids=ids,
        scope='Static geometry, raw utility, masks, contract/checkpoint metadata; no model or optimizer constructed'))
    if not result.wasSuccessful():raise ValueError(stream.getvalue())
    c=json.loads((OUT/'scientific_contract.json').read_text());v=json.loads((OUT/'january_source_validation.json').read_text())
    rows=v['per_hop_summary'];summary='\n'.join(
        f"| {r['hops']} | {r['expanded_vs_saved_onehop_action_changes']:,} | {r['first_max_vs_old_tie_action_changes']:,} | {r['first_max_vs_old_tie_target_changes']:,} | {r['normalized_above_one_scalar_features']} |" for r in rows)
    decision_rows=[
        dict(item='Membership',status='CONFIRMED',definition='Exact ordered proposal arrays retained: 9/18/27, R13/R36, nested membership; no additional offsets'),
        dict(item='Observation versus teacher scope',status='PROPOSED_NOT_APPROVED',definition='Use the same selected ordered positions as teacher destination candidates; expanded observations alone do not imply this approval'),
        dict(item='Action indexing',status='PROPOSED_NOT_APPROVED',definition='Preserve STAY,N,NE,E,SE,S,SW,W,NW; no silent master left-first remapping'),
        dict(item='Utility tie',status='PROPOSED_NOT_APPROVED',definition='First eligible exact maximum raw U1 in ordered destination list; no shortest-path secondary priority across targets, rounding or tolerance ties'),
        dict(item='Path and first-hop tie',status='PROPOSED_NOT_APPROVED',definition='Fewest graph edges, then lexicographic full north-first action sequence; execute first hop only; valid intermediate graph cells may be unrepresented'),
        dict(item='Support and missing values',status='PROPOSED_NOT_APPROVED',definition='Target AND first-hop causal price support; separate geographic/price/evaluable/observation masks; no price-based rerouting; raw NaN and masked zero encoding'),
        dict(item='Normalization',status='PROPOSED_NOT_APPROVED',definition='Reuse exact January E7 channel scales without quantization, clipping or refit; retain and log finite range exceedances'),
        dict(item='36D learner/evaluation adapter',status='PENDING_ENGINEERING',definition='Current E7 model, compiled step, memory shape checks, logits and evaluation are hard-coded18D; prepare separate version preserving historical code'),
        dict(item='36D recovery and execution',status='NOT_READY',definition='Future bounded technical pilot/full-state resume checks and explicit launch authorization required; current validation checks metadata only')]
    table('decision_register.csv',decision_rows)
    coords={h:str(c['ordered_offsets'][str(h)]) for h in (1,2,3)}
    (OUT/'README.md').write_text(f'''# Recording 18 confirmed multi-hop membership and pending conventions

**Membership CONFIRMED. Static validation PASS. Complete experimental conventions NOT_APPROVED. First 36D training run NOT_READY.** No training, inference, physical simulation, privacy experiment, development-data decoding or protected-label access occurred.

## Exact ordered membership

These are the original proposal arrays, unchanged and bound to the strict configurable builders. Their feature dimensions are 18/36/54, never historical 50/98.

- **18D / 9 positions:** {', '.join(c['ordered_reference_ids']['1'])}.
- **36D / 18 positions:** {', '.join(c['ordered_reference_ids']['2'])}.
- **54D / 27 positions:** {', '.join(c['ordered_reference_ids']['3'])}.

```text
18D ordered (dr,dc): {coords[1]}
36D ordered (dr,dc): {coords[2]}
54D ordered (dr,dc): {coords[3]}
```

Rows increase south; columns east. GridID translation uses the existing 142-grid raster lookup, never GridID arithmetic. See [coordinate and feature indices](ordered_offsets.csv) and [complete versioned contract](scientific_contract.json). Each position contributes raw mean USD followed by raw population SD USD (ddof=0), normalized in that same order. No private Pmin/client identifier enters public inputs. Architectures are input → 128 ReLU → 64 ReLU → 9 logits; parameter counts 11,273 / 13,577 / 15,881 are arithmetic specifications, not instantiated models.

## Three distinct domains

1. **Observations:** exactly the selected 9/18/27 positions. Missing positions retain their feature slots and explicit masks.
2. **Teacher destinations:** this contract **proposes** using those same selected positions as expanded utility candidates. Membership confirmation does not alone approve teacher expansion. It changes learning labels as well as inputs.
3. **Executable actions:** always nine immediate relative moves including STAY, with invalid/unsupported moves masked. A farther selected destination is reached through a graph path; the emitted label is only its first action, never a jump.

## Proposed conventions requiring explicit approval

The [decision register](decision_register.csv) separates confirmed membership from pending rules. The proposed convention bundle preserves north-first indexing; chooses the **first eligible maximum raw U1 in the explicit destination order**; maps the chosen target through the historical fewest-edge/lexicographic graph path; requires causal prices at target AND first hop; and preserves boundary/missing masks. Exact utility comparisons are unquantized, with no rounding/tolerance ties. Intermediate path cells must exist and may be outside the represented observation set. No support-driven rerouting is introduced.

**Tie distinction:** equal paths to one target use shortest-edge/lexicographic path order. Equal utility between different targets uses first maximum in the ordered membership list. The earlier multi-hop proposal used shortest-path/lexicographic priority between equal-utility targets, so this is a separately versioned proposed convention. The unchanged historical `APPROVED_ACTION_SUPPORT_V1` fingerprint includes that older target tie as well as mask rules. This contract cites it as a source; it does **not** claim full fingerprint equivalence or modify the historical implementation.

For example, equally useful R14 and R13 choose R14 under first-maximum membership order, but R13 under the historical cross-target path-priority tie. Both paths remain physically valid. The focused fixture verifies the resulting NE versus N first actions.

Private raw utility remains `U1 = 0.5 × erfc((Pmin − mean)/(sqrt(2) × max(population_SD, 1e−6)))`. E7's raw floating-point calculation is reused. Zero SD uses the existing safeguard; normalized inputs never determine utility. Target U1 and immediately achieved first-hop U1 remain separate diagnostic fields. Utility is modeled preference satisfaction, not observed satisfaction or a performance result.

## Validation evidence

- [All-origin validation](all_origin_validation.json): **142 origins × 3 dimensions = 426 layouts**, plus **1,278** independent formula/first-maximum fixture decisions. Ordered features, independent graph connectivity, physical first-hop reachability and each separate mask pass.
- [January source verification](january_source_validation.json): all **192,000 saved client-slot rows** exactly match one-hop raw features, normalized states, masks, grids, raw utilities, labels and selected/next grid evidence. Saved preference assignments match seed42 and 500/250/250 clients with Pmin = Pbase × 0.5/1/1.5. Array hashes match E7's saved source manifest. Historical memories and labels are not rewritten or regenerated as datasets.
- The January evidence has **1,754 unique timestamp-origin contexts** and **4,801 actually present context/preference combinations**. Each higher-hop calculation is a static diagnostic on this same source population; no replacement training memory/label artifact is produced. Snapshot decisions span January6–17, and all observation cutoffs are no later than decisions. February evaluation metadata is referenced only; its data are not decoded.

| Hop | Proposed action differs from saved one-hop (of192,000) | First-max vs old target-tie action changes | First-max vs old target-tie destination changes | Normalized scalar features >1 |
|---|---:|---:|---:|---:|
{summary}

These counts quantify convention/teacher-scope effects, not accuracy or improvement. The first-max versus old-tie comparison holds each selected membership set fixed; the one-hop comparison also changes the candidate destinations. Range counts use unique context scalar features, not client-weighted records. Existing January scales `[145.0, 166.36326585217066]` are reused unchanged; finite exceedances are retained, not clipped. No new fit or alternate normalization was chosen.

[Aggregate utility checks](january_utility_summary.csv) are public diagnostic evidence. [Restricted utility examples](restricted_utility_examples.csv) include private threshold values for bounded validation only (file mode0600; directory0700); they are not platform/network inputs. Each CSV row is a diagnostic, not a new historical or training label record.

## 36D experiment preparation and checkpoint compatibility

[Prepared configuration](experiment_36d_config.json) reuses E7's NONPRIVATE, seed42, 1,000 clients, batch64, Adam0.001, one local update/client/round, persistent local moments, equal-client FedAvg, and exactly500 rounds. Expected accounting remains500,000 local updates /32,000,000 presentations. Source record identities, chronological memories, preference assignment and per-client sampling protocol are preserved. Higher-hop states and labels are **not** yet materialized. The intended 7,384 development contexts are source-bound by metadata; utilities/responses would need the approved expanded-candidate evaluator.

Resource guards remain E7's: minimum free disk5GiB, maximum RSS6GiB, output4GiB, worker time86,400s. Future initialization must be fresh and dimension-specific; no E7 weights can serve as 36D weights. No launch command or executable worker is supplied.

Static checkpoint metadata binds the complete new contract, ordered offsets, dimension, path/tie rules, source memory/prices and normalization. Tests reject E7/18D metadata and mismatches. **Actual 36D learner checkpoint/resume is not yet validated:** E7's existing model, compiled step, training input checks and logits are hard-coded18D. A separate dimension-aware learner/memory/evaluation adapter and bounded recovery pilot are required after approval. Historical E7 code remains untouched.

The new scientific fingerprint is `{c['fingerprint']}`. Membership is fixed; an explicit later approval must create an approved contract identity rather than toggle a flag inside this pending static version.

## Preservation, tests and next step

See [tests](tests.json), [test log](tests.log), [provenance](provenance.json), and [final validation](final_validation.json). Existing E1/E4/E7, seed replication checkpoints, old geometry/source artifacts, master documents, approved support code, pricing DQN and integrated MD3 are preserved. Existing 57 focused/broader tests run without model construction or optimizer updates. Files added for this task are `src/routing_study/multihop_contract.py`, `tests/test_recording18_multihop_contract.py`, `scripts/validate_recording18_contract.py`, and this versioned evidence directory; existing builder implementations are reused unchanged.

Remaining qualifications: directional asymmetry is intentional membership; historical raster lineage includes Jan–Mar; causal completed-trip fare availability remains a research assumption; master left-first versus historical north-first discrepancy and the previously reported5,720 affected historical labels are preserved. No useful learning convergence or higher-hop utility improvement has been demonstrated by this static task.

**Next:** explicitly approve the complete teacher-scope/path/tie/mask/normalization bundle in the decision register. Then implement and validate the separate 36D E7-protocol adapter and recovery/evaluation paths before requesting a training launch. This contract cannot start training.

Reproduce in a fresh identical checkout/output directory with `PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=/private/tmp/recording18_geometry_mpl /Users/prajwalhk/miniconda3/envs/ridehailing-phd/bin/python scripts/validate_recording18_contract.py`. The script refuses to overwrite an existing contract directory. The `--finish` option only reruns bounded static tests/documentation/preservation checks on existing evidence.
''')
    p=json.loads((OUT/'provenance.json').read_text())
    for name,h in p['source_sha256'].items():
        if sha(ROOT/name)!=h:raise ValueError('Preservation mismatch: '+name)
    new=['src/routing_study/multihop_contract.py','tests/test_recording18_multihop_contract.py','scripts/validate_recording18_contract.py']
    p['new_source_sha256']={name:sha(ROOT/name) for name in new};p['source_hashes_unchanged']=len(p['source_sha256'])
    p['no_model_or_checkpoint_deserialization']=True;write('provenance.json',p)
    config=json.loads((OUT/'experiment_36d_config.json').read_text());digest=config.pop('fingerprint')
    assert fingerprint(config)==digest and verify_contract(c)==c['fingerprint']
    blocked=False
    try:require_training_approval(c)
    except ValueError:blocked=True
    assert blocked
    links=re.findall(r'\]\(([^)]+)\)',(OUT/'README.md').read_text())
    for link in links:
        if link!='final_validation.json' and not (OUT/link).exists():raise ValueError('Missing link: '+link)
    write('final_validation.json',dict(status='STATIC_CONTRACT_VALIDATION_PASSED',membership_status='CONFIRMED',
        convention_status='PROPOSED_NOT_APPROVED',training_readiness='NOT_READY',training_authorized=False,
        scientific_contract_fingerprint=c['fingerprint'],config_fingerprint=digest,
        tests_passed=result.testsRun,all_origin_layouts=426,original_january_rows_verified=192000,
        exact_saved_onehop_labels_verified=192000,preservation_hashes_checked=len(p['source_sha256']),
        historical_checkpoint_hashes_checked=len(p['checkpoint_files_hashed_only']),
        model_or_checkpoint_objects_loaded=0,inference_calls=0,optimizer_updates=0,training_runs=0,
        protected_label_access=False,history_rewritten=False,full_state_resume_validated=False,
        missing=['Complete convention approval','36D learner/memory/frozen-evaluation adapter and bounded recovery validation','Training launch authorization'],
        links_checked=len(links),artifacts={f.name:sha(f) for f in OUT.iterdir() if f.is_file() and f.name!='final_validation.json'}))
    assert all((OUT/link).exists() for link in links)
    print(json.dumps(dict(status='STATIC_CONTRACT_VALIDATION_PASSED',tests=result.testsRun,
        preserved_hashes=len(p['source_sha256']),training='NOT_READY')))


if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='--finish':finish()
    else:prepare();static_validation();january_validation();finish()
