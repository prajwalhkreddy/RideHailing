"""One isolated full-client 54D preflight; never launches a campaign."""
from pathlib import Path
import copy
import gzip
import io
import json
import os
import re
import subprocess
import sys
import time
import traceback
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from scripts.recording18_36d_campaign import (BASE, BUNDLE, MEMBERSHIP, E7,
    read, js, table, geometry, environment_identity)
from src.routing_study.core import ACTIONS, fingerprint
from src.routing_study.multihop_contract import BoundMembershipBuilder, verify_contract, PATH
from src.routing_study.multihop_candidate import PriceSnapshot
from src.routing_study.offset_proposal import load_january, unique_contexts
from src.routing_study.recording17_recovery import utc_strings
from src.routing_study.recording18_multihop import HISTORICAL, decision, sha, verify_sources, guards
from src.routing_study.recording18_campaign import state_digest
from src.routing_study.recording18_threehop import memory_fingerprint, evaluate_frozen
from src.routing_study.recording18_multihop_evaluation import utility_responses, GROUPS
from src.routing_study.recording18_full_client_preflight import (VERSION, SCIENTIFIC_VERSION,
    pilot_binding, FullClientPilot, FrozenFullClientPolicy, save, load, recovery_mode,
    initialization_digest, verify_proposal)

PARENT = ROOT / 'results_v2/routing_policy'
MATCHED = PARENT / 'recording_18_18d_36d_matched_comparison_v1'
PRIOR = PARENT / 'recording_18_multihop_54d_preflight_v1'
CAMPAIGN36 = PARENT / 'recording_18_multihop_36d_campaign_v1'
OUT = PARENT / 'recording_18_multihop_54d_full_client_preflight_v1'
REQUEST = Path('/Users/prajwalhk/.codex/attachments/3199b888-d30e-4985-872d-efba1977df4f/pasted-text.txt')
CODE = ['src/routing_study/recording18_full_client_preflight.py',
        'scripts/validate_recording18_54d_full_client.py',
        'tests/test_recording18_full_client_preflight.py']


def checked_inputs():
    hashes = {}
    checks = []
    for p, expected in [(MATCHED, 'MATCHED_COMPARISON_VALIDATED'),
                        (PRIOR, 'TECHNICAL_PREFLIGHT_VALIDATED_CAMPAIGN_NOT_AUTHORIZED')]:
        final, tests, provenance = [read(p / n) for n in
            ['final_validation.json', 'tests.json', 'provenance.json']]
        if (final['status'] != expected or final['tests_passed'] != 139
                or tests['tests_run'] != 139 or tests['failures'] or tests['errors']
                or tests['skips'] or provenance['source_hashes'] != read(p / 'source_preservation.json')['source_hashes']):
            raise ValueError('Prior completion report mismatch')
        entries = {**provenance['source_hashes'], **provenance['new_code_sha256']}
        entries.update({str((p / k).relative_to(ROOT)): v for k, v in final['artifacts'].items()})
        # Snapshot all files of these two bounded packages, including READMEs.
        for q in p.rglob('*'):
            if q.is_file() and q.name != '.DS_Store':
                key = str(q.relative_to(ROOT))
                if key not in entries:
                    entries[key] = sha(q)
        for key, value in entries.items():
            if key in hashes and hashes[key] != value:
                raise ValueError('Conflicting prior source identity: ' + key)
            hashes[key] = value
        checks.append(dict(package=str(p.relative_to(ROOT)), status=expected,
                           tests=139, verified_manifest_entries=len(entries)))
    prior = read(PRIOR / 'technical_contract.json')
    body = prior['technical_binding']
    if (fingerprint(body) != prior['technical_fingerprint']
            or prior['technical_fingerprint'] != 'b884aa4627d68941fd908ec606a2e2c9fc4be6791789c9f7132923679bae88c1'):
        raise ValueError('Prior technical identity')
    r = read(PRIOR / 'pilot_recovery_validation.json')
    if (r['clients'], r['logical_rounds'], r['actual_updates_including_recovery_replay']) != (3, 2, 9):
        raise ValueError('Prior pilot scope mismatch')
    checkpoint = PRIOR / 'pilot_checkpoints' / r['checkpoint']['file']
    if sha(checkpoint) != r['checkpoint']['sha256']:
        raise ValueError('Prior checkpoint hash')
    compat = read(MATCHED / 'estimand_compatibility.json')
    if compat['contexts'] != 7384 or not compat['identical_native_masks'] or not compat['same_sampling_all500_rounds']:
        raise ValueError('Matched comparison scope mismatch')
    differences = pd.read_csv(MATCHED / 'utility_differences.csv')
    numeric = differences.select_dtypes(include='number')
    if numeric.shape != (4, 2) or not (numeric.to_numpy() < 0).all():
        raise ValueError('Matched immediate utility conclusion mismatch')
    c = read(MEMBERSHIP / 'scientific_contract.json'); verify_contract(c)
    if prior['ordered_offsets'] != c['ordered_offsets']['3']:
        raise ValueError('Prior ordered membership mismatch')
    c36 = read(CAMPAIGN36 / 'approved_contract.json')
    if fingerprint({k: v for k, v in c36.items() if k != 'fingerprint'}) != c36['fingerprint']:
        raise ValueError('36D contract fingerprint')
    for name in CODE:
        hashes[name] = sha(ROOT / name)
    hashes[str(REQUEST)] = sha(REQUEST)
    verify_sources(ROOT, hashes)
    return hashes, c, c36, checks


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


def run_tests():
    selection = read(PRIOR / 'tests.json')['selection'] + ['tests.test_recording18_full_client_preflight']
    log = io.StringIO(); start = time.monotonic()
    result = unittest.TextTestRunner(stream=log, verbosity=1).run(unittest.defaultTestLoader.loadTestsFromNames(selection))
    (OUT / 'tests.log').write_text(log.getvalue())
    report = dict(status='PASS' if result.wasSuccessful() and not result.skipped else 'FAIL',
        tests_run=result.testsRun, failures=len(result.failures), errors=len(result.errors), skips=len(result.skipped),
        seconds=time.monotonic() - start, selection=selection,
        code_sha256={p: sha(ROOT / p) for p in CODE})
    js(OUT / 'tests.json', report)
    if report['status'] != 'PASS':
        raise ValueError('Focused/broader regression gate failed; see tests.log')
    return report


def run():
    if OUT.exists():
        raise ValueError('Preserve existing versioned preflight; do not overwrite or rerun silently')
    sources, membership, c36, checks = checked_inputs()
    environment = environment_identity()
    if any(v != '1' for v in environment['thread_limits'].values()):
        raise ValueError('Frozen single-thread CPU resource settings required')
    if environment != c36['execution_environment']:
        raise ValueError('Validated 36D execution environment changed')
    OUT.mkdir(mode=0o700)
    js(OUT / 'status.json', dict(status='PREFLIGHT_RUNNING', campaign_authorized=False))
    start = time.monotonic(); limits = c36['resource_guards']; guard_samples = []
    def guard(stage):
        value = guards(OUT, limits, start)
        guard_samples.append(dict(stage=stage, elapsed_seconds=time.monotonic()-start, **value))
        return value
    guard('before_tests'); tests = run_tests(); guard('after_tests')
    x, y, masks = prepare_memories(membership, c36)
    sources.update({str((OUT/'input_validation.json').relative_to(ROOT)): sha(OUT/'input_validation.json')})
    contract = dict(version=SCIENTIFIC_VERSION, status='PROPOSED_54D', campaign_authorized=False,
        membership_status='CONFIRMED', membership_fingerprint=membership['fingerprint'],
        geometry_identity=membership['geometry_identity'], ordered_reference_ids=membership['ordered_reference_ids']['3'],
        ordered_offsets=membership['ordered_offsets']['3'], feature_order='Interleaved raw price mean / population SD, normalized by frozen channel scales',
        architecture=[54,128,64,9], parameters=15881, action_order=list(ACTIONS), private_network_features=[],
        teacher_rule=HISTORICAL, teacher_targets='Exactly the selected 27 observation positions',
        teacher_utility='Original unquantized raw U1; exact float64 ties, no tolerance or rounding',
        path_rule=PATH, physical_execution='STAY or first actual graph edge only; never jump to a farther target',
        support='Causal price support at BOTH target and executed first hop; no price-based rerouting',
        missing=membership['missing'], normalization=membership['normalization'],
        clients=1000, preference_counts=[500,250,250], preference_multipliers=[.5,1.,1.5], Pbase=c36['Pbase'],
        memory_slots=192, original_examples=192000, memory_digest=memory_fingerprint(x,y,masks),
        loss='Routing-only Equation (19), stable masked logit cross-entropy, Y labels, no Z',
        learning_rate=.001, batch_size=64, persistent_local_adam=True,
        adam=dict(beta_1=.9,beta_2=.999,epsilon=1e-7,amsgrad=False), local_steps_per_client_round=1,
        aggregation='All participating clients equally weighted; float64 parameter accumulation then float32',
        broadcast='Global weights before each client; private Adam moments persist', privacy='NONPRIVATE',
        intended_campaign_rounds=500, intended_campaign_seed=42, sampling_seed=42,
        pilot_initialization_seed=43, pilot_round_limit=1, pilot_weights_eligible_for_campaign=False,
        development_contexts=7384, evaluation_purpose='Technical adapter validation, not campaign performance',
        resource_guards=limits, environment=environment, execution_source_hashes=sources,
        known_limitations=['North-first action/tie order retained; master left-first discrepancy (5720 historical labels)',
            'Raster has historical January–March lineage; no protected March labels accessed',
            'Expanded observations AND expanded teacher destinations; no guarantee of higher immediate utility'],
        approval_required='Explicit separate approval of PROPOSED_54D conventions and fresh 500-round execution')
    contract['fingerprint'] = fingerprint(contract); verify_proposal(contract)
    js(OUT/'proposed_54d_contract.json', contract)
    js(OUT/'scientific_fingerprint.json', dict(status='PROPOSED_54D', fingerprint=contract['fingerprint'],
        contract_sha256=sha(OUT/'proposed_54d_contract.json'), campaign_authorized=False))
    binding_sources = {**sources, str((OUT/'proposed_54d_contract.json').relative_to(ROOT)): sha(OUT/'proposed_54d_contract.json')}
    b = pilot_binding(contract, membership, binding_sources); js(OUT/'pilot_execution_contract.json', b)
    # Future seed42 initialization verified without any optimizer/inference/saved model.
    seed42 = initialization_digest(42)
    if seed42 != initialization_digest(42):
        raise ValueError('Future fresh seed42 initialization is nondeterministic')
    a = FullClientPilot(b); initial_digest = state_digest(a.global_weights)
    if seed42 == initial_digest:
        raise ValueError('Pilot and future campaign initialization unexpectedly identical')
    initial_receipt = save(OUT/'pilot_checkpoints', a, {})
    sums = [np.zeros_like(v, dtype=np.float64) for v in a.global_weights]; step = a.step; seen = [0]
    def observed_step(*args):
        result = step(*args)
        for total, w in zip(sums, a.model.get_weights()): total += w
        seen[0] += 1
        if seen[0] % 100 == 0: guard(f'reference_client_{seen[0]}')
        return result
    a.step = observed_step
    record, clients, indices = a.train_round(x,y,masks)
    if seen[0] != 1000: raise ValueError('Actual local step count')
    for actual, total in zip(a.global_weights,sums):
        np.testing.assert_array_equal(actual,(total/1000).astype(np.float32))
    expected_indices = read_gzip(E7/'rounds/round_0001.json.gz')['batch_indices']
    np.testing.assert_array_equal(indices,expected_indices)
    reference_digest = state_digest(a.state())
    mode, initial = recovery_mode(OUT/'pilot_checkpoints',b,ROOT)
    if mode != 'RESUME_COMMITTED_INITIAL_STATE': raise ValueError('Initial recovery mode')
    recovered = FullClientPilot(b); recovered.restore(initial['state']); replay_step = recovered.step; replay_seen = [0]
    def replay_guard(*args):
        result = replay_step(*args); replay_seen[0] += 1
        if replay_seen[0] % 100 == 0: guard(f'recovery_client_{replay_seen[0]}')
        return result
    recovered.step = replay_guard
    rr, cc, ii = recovered.train_round(x,y,masks)
    if (replay_seen[0] != 1000 or rr != record or cc != clients or not np.array_equal(ii,indices)
            or state_digest(recovered.state()) != reference_digest):
        raise ValueError('Full-client uninterrupted/resumed mismatch')
    receipt = save(OUT/'pilot_checkpoints',recovered,dict(record=rr,clients=cc,indices=ii))
    mode, payload = recovery_mode(OUT/'pilot_checkpoints',b,ROOT)
    fresh = FullClientPilot(b); fresh.restore(payload['state'])
    if mode != 'EVALUATION_ONLY' or state_digest(fresh.state()) != reference_digest:
        raise ValueError('Nonzero Adam/RNG restore')
    try: fresh.train_round(x,y,masks)
    except ValueError as error:
        if 'HARD_STOP' not in str(error): raise
    else: raise ValueError('One-round hard stop failed')
    table(OUT/'pilot_client_metrics.csv', clients); table(OUT/'pilot_round_history.csv',[record])
    js(OUT/'recovery_validation.json',dict(status='PASS',initial_checkpoint=initial_receipt,checkpoint=receipt,
        exact_round_records=True,exact_client_records=True,exact_indices=True,exact_full_state=True,
        full_state_digest=reference_digest,nonzero_1000_client_adam_restored=True,python_numpy_tensorflow_rng_restored=True,
        terminal_recovery_mode=mode,additional_full_round_rejected=True,
        subsequent_nonzero_adam_update_equivalence='Covered by preserved three-client/two-round evidence and regression tests; no second full-client round'))
    guard('before_evaluation')
    contexts, ids, times, dev_sha = frozen_contexts(membership)
    policy = FrozenFullClientPolicy(payload['state'],b)
    evaluation = evaluate_frozen(policy,contexts,ids,times)
    # Separate target opportunity and selected teacher first-hop from policy immediate U1.
    raw = [utility_responses(q,rule=HISTORICAL) for q in contexts]
    utility_summary = []
    for group,w in GROUPS.items():
        rows = [r for r in evaluation['rows'] if r['group']==group]
        for i,row in enumerate(rows):
            p=np.array([row[f'predicted_{j}'] for j in range(9)]); r=raw[i]
            row.update(teacher_target_u1=float(np.dot(w,r['teacher_target'])),
                teacher_firsthop_u1=float(np.dot(w,r['teacher_immediate'])),
                policy_expected_immediate_u1=float(p @ (np.asarray(w) @ r['immediate'])),
                policy_greedy_immediate_u1=float((np.asarray(w) @ r['immediate'])[p.argmax()]),
                policy_expected_target_opportunity_u1=float(p @ (np.asarray(w) @ r['target'])),
                policy_greedy_target_opportunity_u1=float((np.asarray(w) @ r['target'])[p.argmax()]))
        keys=['teacher_target_u1','teacher_firsthop_u1','policy_expected_immediate_u1','policy_greedy_immediate_u1',
              'policy_expected_target_opportunity_u1','policy_greedy_target_opportunity_u1']
        utility_summary.append(dict(group=group,**{k:float(np.mean([r[k] for r in rows])) for k in keys}))
    table(OUT/'pilot_evaluation_metrics.csv', evaluation['summaries'])
    table(OUT/'pilot_response_distributions.csv', evaluation['rows'])
    table(OUT/'pilot_utility_metrics.csv', utility_summary)
    if state_digest(payload['state']) != reference_digest or evaluation['updates'] != 0:
        raise ValueError('Frozen evaluation mutated state')
    # CSV reload checks include every finite probability and utility value.
    exported=pd.read_csv(OUT/'pilot_response_distributions.csv')
    if len(exported)!=29536 or not np.isfinite(exported.select_dtypes(include='number')).all().all():
        raise ValueError('Nonfinite/incomplete frozen export')
    for prefix in ['predicted','empirical']:
        np.testing.assert_allclose(exported[[f'{prefix}_{j}' for j in range(9)]].sum(axis=1),1,atol=2e-15,rtol=0)
    js(OUT/'evaluation_adapter_validation.json',dict(status='PASS',purpose='FULL_TECHNICAL_EXPORT_ONLY',
        contexts=7384,groups=list(GROUPS),export_rows=29536,source_sha256=dev_sha,
        context_identity=state_digest([ids,times]),finite_metrics=True,nine_action_masks_match_E7=True,
        raw_unquantized_teacher=True,utility_estimands_separated=True,optimizer_updates=0,
        checkpoint_unchanged=True,protected_data_access=False))
    resources=guard('after_evaluation')
    js(OUT/'full_client_pilot_validation.json',dict(status='PASS',scientific_fingerprint=contract['fingerprint'],
        execution_identity=fingerprint(b),clients=1000,preference_counts=[500,250,250],architecture=[54,128,64,9],parameters=15881,
        logical_technical_rounds=1,unique_committed_updates=1000,committed_presentations=64000,
        actual_local_updates_including_recovery_replay=2000,actual_presentations_including_recovery_replay=128000,
        regression_fixture_updates='Separate bounded unit tests, excluded from pilot counts; see tests.json',
        all_client_updates_finite=True,exact_equal_client_average=True,exact_E7_first_round_indices=True,
        mean_local_ce=record['mean_local_ce'],sd_local_ce=record['std_local_ce'],
        maximum_gradient_l2=max(r['gradient_l2'] for r in clients),pilot_initial_seed=43,sampling_seed=42,
        pilot_initial_weight_digest=initial_digest,proposed_seed42_initial_weight_digest=seed42,
        seed42_deterministic_initialization=True,pilot_checkpoint=receipt,pilot_weights_eligible_for_campaign=False,
        campaign_rounds=0,campaign_authorized=False))
    js(OUT/'resource_validation.json',dict(status='PASS',unchanged_36d_limits=limits,
        thread_limits=environment['thread_limits'],check_cadence='Before/after stages and every100 local updates in each pass',
        observations=guard_samples,final=resources,elapsed_seconds=time.monotonic()-start,
        violation_behavior='Raise fatal error; preserve committed generation; never auto-restart from scratch'))
    verify_sources(ROOT,sources)
    js(OUT/'source_preservation.json',dict(status='PASS',source_hashes=sources,verified_files=len(sources),
        prior_packages=checks,historical_weights_loaded=False,historical_results_modified=False,
        protected_data_access=False,git_head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        new_code_sha256={p:sha(ROOT/p) for p in CODE}))
    write_readme(contract,tests,resources)
    js(OUT/'status.json',dict(status='TECHNICAL_PREFLIGHT_COMPLETE',campaign_authorized=False,
        scientific_status='PROPOSED_54D',logical_technical_rounds=1))
    links=re.findall(r'\]\(([^)]+)\)',(OUT/'README.md').read_text())
    if any(not (OUT/link).exists() for link in links): raise ValueError('README link missing')
    artifacts={str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*') if p.is_file() and p.name!='final_validation.json'}
    js(OUT/'final_validation.json',dict(status='FULL_CLIENT_TECHNICAL_PREFLIGHT_VALIDATED_APPROVAL_REQUIRED',
        scientific_fingerprint=contract['fingerprint'],tests_passed=tests['tests_run'],
        full_client_pilot=True,recovery=True,frozen_evaluation=True,source_preservation=True,
        linked_files=len(links),artifacts=artifacts,campaign_authorized=False,campaign_launched=False,
        remaining=['Explicit approval of proposed 54D scientific conventions',
                   'Separate fresh 500-round execution authorization and versioned campaign lifecycle binding; pilot endpoint rejects campaign execution']))
    print(json.dumps(dict(status='PREFLIGHT_COMPLETE_NO_CAMPAIGN',fingerprint=contract['fingerprint'],
        tests=tests['tests_run'],clients=1000,logical_rounds=1,actual_updates=2000,evaluation_contexts=7384,
        **resources)),flush=True)


def read_gzip(path):
    return json.loads(gzip.decompress(Path(path).read_bytes()))


def write_readme(c,tests,resources):
    (OUT/'README.md').write_text(f'''# Recording 18 three-hop 54D full-client technical preflight

**Technical preflight passed. Scientific status: PROPOSED_54D. No 500-round campaign is authorized or launched.**

[Proposed contract](proposed_54d_contract.json) · [Scientific fingerprint](scientific_fingerprint.json) · [Pilot results](full_client_pilot_validation.json) · [Recovery](recovery_validation.json) · [Frozen export validation](evaluation_adapter_validation.json) · [Resource checks](resource_validation.json) · [Tests](tests.json) · [Preservation](source_preservation.json) · [Final validation](final_validation.json)

Proposed scientific fingerprint: `{c['fingerprint']}`.

Exactly 27 confirmed ordered positions, ending in R36 (-1,+3), produce interleaved mean/population-SD inputs. Architecture: 54→128 ReLU→64 ReLU→9 logits, 15,881 parameters. Historical maximum-raw-U1/shortest/lexicographic target ties and fewest-edge lexicographic paths are retained as **proposed 54D** conventions. Outputs remain STAY,N,NE,E,SE,S,SW,W,NW; only the first graph edge executes. Both target and first hop require causal prices. Boundary, missing-price and utility-evaluable masks remain distinct. No private preference enters the public input.

The original January population has 192,000 client-slot examples, 1,000 identities and 500/250/250 private preferences. All 142 origins and 1,754 unique January public contexts validate. The first 18 normalized features and nine physical masks match original data; the three prior pilot clients match byte for byte. Raw 27-target labels differ from historical one-hop labels in 46,295 cases; historical labels were not rewritten. Frozen January-fitted E7 channel scales are reused without refit, clipping or quantization. [Input checks](input_validation.json) · [Origin layouts](all_origin_layouts.csv) · [Utility examples](raw_utility_examples.csv)

One logical seed43 technical round performs 1,000 genuine local Adam updates and 64,000 presentations. Exact replay from the committed initial checkpoint adds 1,000 recovery-test updates: **2,000 actual updates / 128,000 actual presentations**, with only 1,000 unique updates committed. All-client equal parameter averaging is independently checked. Full weights, 1,000 persistent Adam states, memory orders/cursor and Python/NumPy/TensorFlow RNG restore exactly. A second full-client round is rejected; terminal recovery permits evaluation only. The preserved two-round three-client tests additionally cover updates using restored nonzero moments. No pilot weights may initialize a future campaign.

The preserved 54D kernel has an internal two-round ceiling; a separately fingerprinted execution envelope imposes a stricter one-round limit. Checkpoints bind both identities and reject E7/36D or different pilot contracts. Existing recovery and atomic generation code is reused unchanged. Proposed fresh seed42 initialization is deterministic and distinct from pilot weights; initialization checks perform no optimizer update or inference.

Frozen export validation covers the identical 7,384 February16–28 development contexts and four preference groups (29,536 rows), with zero optimizer updates. These are one-round **technical** diagnostics, not trained-campaign findings. Nine model probabilities and independent utility-response frequencies are exported separately. [Client losses](pilot_client_metrics.csv) · [Technical metrics](pilot_evaluation_metrics.csv) · [Response distributions](pilot_response_distributions.csv) · [Utility metrics](pilot_utility_metrics.csv)

Target opportunity, selected teacher target, selected teacher first-hop, policy-expected immediate and policy-greedy immediate U1 are distinct. Mixed teacher utility retains each private group's own action/utility pairing. The completed [matched 18D/36D comparison](../recording_18_18d_36d_matched_comparison_v1/README.md) found lower immediate modeled U1 for 36D in every group: mixed expected Δ=-0.0112981853 and greedy Δ=-0.0272962740. A larger neighbourhood does not guarantee higher immediate utility. No objective, teacher or reward was changed for this preflight.

{tests['tests_run']} focused and applicable regression tests pass. Existing physical-disk (5 GiB minimum), RSS (6 GiB), output (4 GiB) and wall-clock (86,400s) guards are unchanged; CPU library threads remain one. Measured peak RSS: {resources['peak_rss_bytes']:,} bytes. Resource or scientific violations fail closed and preserve the last committed checkpoint.

Remaining limitations: proposed 54D conventions need explicit approval; fresh 500-round execution needs separate authorization and a versioned campaign lifecycle binding. This technical endpoint cannot launch it. North-first indexing retains the documented master-left-first discrepancy (5,720 historical labels). Historical raster lineage is not a prospective January-only construction claim. No protected March labels, E7/36D retraining, DP, pricing-DQN, integrated MD3 changes or campaign execution occurred.
''')


if __name__ == '__main__':
    # Never replace an earlier run's status/failure evidence on accidental rerun.
    existed = OUT.exists()
    try:
        run()
    except Exception as error:
        if OUT.exists() and not existed:
            (OUT/'failure_traceback.txt').write_text(traceback.format_exc())
            js(OUT/'status.json',dict(status='FAILED',error_type=type(error).__name__,error=str(error),campaign_authorized=False))
        raise
