"""Bounded static candidate validation; no training, inference or trajectories."""
from pathlib import Path
import sys
import csv
import hashlib
import io
import json
import re
import subprocess
import unittest
from zipfile import ZipFile
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.routing_study.core import Topology, ACTIONS, OFFSETS, Normalizer, fingerprint
from src.routing_study.action_support import supported_decision, FINGERPRINT
from src.routing_study.multihop_candidate import (
    VERSION, CandidateGeometry, historical_templates, PriceSnapshot, FrozenScale,
    public_state, candidate_teacher, require_training_approval)

OUT = ROOT/'results_v2/routing_policy/recording_18_multihop_geometry_v1'
SPATIAL = ROOT/'data/processed/spatial_3km_jan_mar_2026'
BASE = ROOT/'results_v2/routing_policy/recording_17_eq19_routing_v1'
INPUT = ROOT/'results_v2/routing_policy/recording_16_standalone_study/action_support_v1/activation_v1'
PACKET = ROOT/'results_v2/publication/recording_18_multihop_decision_v1'
EWMA = ROOT/'results_v2/routing_policy/recording_18_ewma_validation_v1'
DOC = ROOT/'notebooks/plan/masterdocument'
hashes, checks = {}, []


def rel(p):
    return str(Path(p).relative_to(ROOT))


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(1024*1024), b''):
            h.update(b)
    return h.hexdigest()


def track(p):
    p = Path(p)
    hashes[rel(p)] = sha(p)
    return p


def read(p):
    return json.loads(track(p).read_text())


def check(name, value):
    if not bool(value):
        raise AssertionError(name)
    checks.append(name)


def write(name, data):
    (OUT/name).write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')


def table(name, rows):
    with (OUT/name).open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    old_code = ['src/routing_study/core.py','src/routing_study/action_support.py',
                'src/routing_study/recording17.py','src/routing_study/recording17_quantization.py',
                'src/routing_study/checkpoint.py','src/routing_study/learning.py',
                'src/routing/operational_interface.py','src/routing_study/ewma_validation.py',
                'src/simulation/corrected_md3_campaign.py','src/simulation/master_od_contract.py',
                'tests/test_recording16_routing_study.py','tests/test_recording16_action_support.py',
                'tests/test_recording17_routing_study.py','tests/test_recording16_price_bundle.py']
    for p in old_code:
        track(ROOT/p)
    anchor = read(PACKET/'provenance.json')['source_sha256']
    for p in [PACKET/'scientific_decisions.md',PACKET/'first_hop_examples.md',
              PACKET/'frozen_multihop_contract_template.json',EWMA/'decision_reconciliation.md',
              EWMA/'eq05_eq06_contract.json',EWMA/'validation.json',
              BASE/'geometry_decision.json',BASE/'geometry_validation.json',BASE/'scientific_contract.json']:
        track(p)
    for d in ['recording_18_distribution_validation_v1','recording_18_seed_replication_v1','recording_18_learning_rate_v1']:
        track(ROOT/'results_v2/routing_policy'/d/'final_validation.json')
    # Hash only: never deserialize weights or construct models.
    checkpoint_checks = []
    for arm in ['', 'e4_normalized_quantized_10bin_v1','e7_normalized_capacity_128_64_v1']:
        p = BASE/arm
        v = read(p/'final_validation.json')
        check('completed unchanged reference '+(arm or 'E1'), v['status']=='COMPLETE' and v['rounds']==500)
        cp = track(p/'checkpoints'/v['checkpoint']['file'])
        check('saved checkpoint hash '+(arm or 'E1'), sha(cp)==v['checkpoint']['sha256'])
        checkpoint_checks.append(dict(arm=arm or 'E1', path=rel(cp), sha256=sha(cp), loaded=False))
    source_rows = []
    ns = {'w':'http://schemas.openxmlformats.org/wordprocessingml/2006/main'}
    doc_fields = [
        ('FINAL_COMBINED_MASTER_DOCUMENT_NO_CONTENT_OMITTED.docx',[50]),
        ('Final_Implementation_Decisions_Six_Pending_Questions.docx',list(range(17,34))),
        ('Three_Recordings_Detailed_Explanation_Updated.docx',list(range(84,97))),
        ('Final_Routing_Policy_Implementation_Guidelines_Recordings_17_Equation19.docx',list(range(69,90)))]
    for filename, indices in doc_fields:
        p = track(DOC/filename)
        with ZipFile(p) as z:
            root = ET.fromstring(z.read('word/document.xml'))
        text = [''.join(t.text or '' for t in x.findall('.//w:t',ns)) for x in root.findall('.//w:p',ns)]
        source_rows.append(dict(path=rel(p), sha256=sha(p), paragraphs={str(i):text[i] for i in indices if text[i]}))
    check('master left-first source', 'clockwise starting from the left' in source_rows[0]['paragraphs']['50'])
    check('six decisions unresolved geometry', 'unresolved' in source_rows[1]['paragraphs']['18'])
    check('first physical hop required', 'cannot jump' in source_rows[2]['paragraphs']['87'])
    check('guide counts not offsets', source_rows[3]['paragraphs']['80']=='18' and source_rows[3]['paragraphs']['84']=='27')

    edges = pd.read_parquet(track(SPATIAL/'neighbour_map.parquet'))
    raster = pd.read_parquet(track(SPATIAL/'grid_raster_mapping.parquet'))
    lookup = pd.read_parquet(track(SPATIAL/'grid_lookup.parquet'), columns=['GridID','Row','Column','LatticeID','ValidMask'])
    meta = read(SPATIAL/'grid_metadata.json')
    ids = sorted(lookup.GridID.tolist())
    top = Topology(edges, ids)
    geo = CandidateGeometry(top, raster, shape=(meta['raster_rows'],meta['raster_columns']),
                            cell_size_m=meta['grid_cell_size_m'], templates=historical_templates(top))
    check('actual grid counts',len(ids)==142 and len(raster)==256 and len(edges)==958)
    for r in lookup.itertuples(index=False):
        check('lookup/raster '+str(r.GridID),geo.coordinates[r.GridID]==(r.Row,r.Column) and r.LatticeID==r.Row*16+r.Column and r.ValidMask)
    for r in edges.itertuples(index=False):
        dr,dc=OFFSETS[r.ActionIndex]
        check('edge metres '+str(r.GridID)+' '+str(r.ActionIndex),np.isclose(r.DistanceMeters,3000*np.hypot(dr,dc),atol=1e-6,rtol=0))
    source_identity = read(BASE/'source_identity.json')['hashes']
    for p in [SPATIAL/'neighbour_map.parquet', ROOT/'src/routing_study/core.py', ROOT/'src/routing_study/action_support.py']:
        check('existing identity '+rel(p),sha(p)==source_identity[rel(p)])
    for p,h in list(hashes.items()):
        if p in anchor:
            check('prior published identity '+p,h==anchor[p])
    approved = read(INPUT/'approved_contract.json')
    check('support identity unchanged',approved['fingerprint']==FINGERPRINT)
    bundle = read(INPUT/'bundle_manifest.json')
    data = track(INPUT/'fixed_inputs_source_verified.npz')
    check('price bundle identity',sha(data)==source_identity[rel(data)])
    check('raw population SD and no protected labels',bundle['statistic']=='POPULATION_SD_DDOF0' and not bundle['protected_labels_used'])
    n = read(BASE/'normalization_bounds.json')
    check('E1 train-only scales',n['fit_population']=='192000 fixed Jan6-17 training experiences' and not n['retrospective_feb15_scaling_reused'])
    scale = FrozenScale(tuple(n['bounds']), n['fit_end'], sha(BASE/'normalization_bounds.json'))
    pref = read(BASE/'preference_protocol.json')
    # One fixed earliest historical window only; no new calibration or resampling.
    with np.load(data, allow_pickle=False) as z:
        snapshot = PriceSnapshot(tuple(ids),z['statistics'][0],str(z['times'][0]),str(z['observation_cutoffs'][0]),sha(data))
    check('fixed unprotected selection',str(snapshot.decision_time)=='2026-01-06 05:00:00+00:00')

    offsets = []
    for h in (1,2,3):
        for i,(dr,dc) in enumerate(geo.templates[h]):
            offsets.append(dict(hop=h,position_index=i,relative_row=dr,relative_column=dc,
                                chebyshev_radius=max(abs(dr),abs(dc)),centre_distance_m=3000*np.hypot(dr,dc),
                                mean_feature_index=2*i,population_sd_feature_index=2*i+1,
                                immediate_action_index=i if i<9 else '',immediate_action=ACTIONS[i] if i<9 else '',
                                classification='HISTORICAL_TEMPLATE_PROPOSED_FOR_NEW_STUDY'))
    table('offset_maps.csv',offsets)
    boundary, examples, teacher_examples = [], [], []
    compared = 0
    normalized_exceedances = 0
    support_counts = {}
    legacy_norm = Normalizer(scale.bounds,scale.fit_end,'historical-comparison-only')
    for h in (1,2,3):
        support_counts[h] = dict(origins=0,empty_evaluable=0,supported_targets=0,eligible_targets=0,firsthop_price_exclusions=0)
        for g in ids:
            c = public_state(geo,g,h,snapshot,scale)
            rows=c['layout']
            boundary.append(dict(hop=h,origin_grid=g,row=geo.coordinates[g][0],column=geo.coordinates[g][1],
                                 positions=len(rows),input_dimension=len(c['state']),existing_cells=sum(r['exists'] for r in rows),
                                 reachable_cells=sum(r['reachable'] for r in rows),
                                 outside_raster=sum(r['reason']=='OUTSIDE_RASTER' for r in rows),
                                 unused_cells=sum(r['reason']=='UNUSED_CELL' for r in rows),
                                 unreachable_existing=sum(r['exists'] and not r['reachable'] for r in rows),
                                 observed_price_pairs=int(c['candidate_observation_mask'].sum()),
                                 geographic_actions=int(c['geographic_action_mask'].sum()),
                                 price_supported_actions=int(c['causal_price_support_mask'].sum()),
                                 evaluable_actions=int(c['utility_evaluable_action_mask'].sum()),
                                 zero_encoded_missing_pairs=int((~c['candidate_observation_mask']).sum()),
                                 duplicate_grid_assignments=0,graph_raster_agreement=True))
            check(f'dimension {h} {g}',len(c['state'])==2*(2*h+1)**2)
            check(f'mask identity {h} {g}',np.array_equal(c['utility_evaluable_action_mask'],c['geographic_action_mask'] & c['causal_price_support_mask']))
            normalized_exceedances+=c['normalized_above_one']
            support_counts[h]['origins']+=1
            support_counts[h]['supported_targets']+=sum(r['observed'] for r in rows)
            support_counts[h]['eligible_targets']+=sum(bool(r['observed'] and c['utility_evaluable_action_mask'][r['first_action']]) for r in rows)
            support_counts[h]['firsthop_price_exclusions']+=sum(bool(r['observed'] and not c['utility_evaluable_action_mask'][r['first_action']]) for r in rows)
            if not c['utility_evaluable_action_mask'].any():
                support_counts[h]['empty_evaluable']+=1
                try:
                    candidate_teacher(c,pref['Pbase'])
                except ValueError as e:
                    check(f'empty fails {h} {g}','NO_UTILITY_EVALUABLE' in str(e))
                else:
                    raise AssertionError('Empty support not rejected')
                continue
            # Static utility comparisons, not learned policy inference or new memory labels.
            if g in (0,10,61,141):
                for multiplier in pref['multipliers']:
                    pmin=pref['Pbase']*multiplier
                    d=candidate_teacher(c,pmin)
                    old=supported_decision(top,g,h,snapshot.statistics,pmin,legacy_norm)
                    check(f'historical label equivalence {h} {g} {multiplier}',
                          (d['candidate_label'],d['target_grid'],d['next_grid'])==(old['label'],old['best_destination'],old['next_grid']))
                    check(f'historical state equivalence {h} {g} {multiplier}',np.array_equal(c['state'],old['state']))
                    check(f'historical utility equivalence {h} {g} {multiplier}',d['target_u1']==old['target_u1'] and d['executed_first_hop_u1']==old['achieved_label_u1'])
                    compared+=1
                    teacher_examples.append(dict(hop=h,origin_grid=g,preference_multiplier=multiplier,pmin_usd=pmin,
                                                 **{k:d[k] for k in ['candidate_label','next_grid','target_grid','target_u1','executed_first_hop_u1','immediate_regret','target_regret','target_minus_immediate_gap']},
                                                 path=list(d['path']),status=d['status'],historical_equivalent=True))
    table('boundary_validation.csv',boundary)
    paths3=top.paths(0,3)
    triple=min(g for g,p in paths3.items() if len(p)==3)
    for h,target in [(1,1),(2,10),(3,triple)]:
        row=next(r for r in geo.layout(0,h) if r['grid']==target)
        examples.append(dict(example='ACTUAL_RASTER_HISTORICAL_CANDIDATE',origin_grid=0,target_grid=target,hop_limit=h,
                             action_path=json.dumps(row['path']),grid_path=json.dumps(grid_path(top,0,row['path'])),
                             first_action_index=row['first_action'],first_action=ACTIONS[row['first_action']],
                             next_grid=row['next_grid'],edge_count=len(row['path']),path_distance_m=row['path_distance_m'],
                             centre_distance_m=row['centre_distance_m'],selected_by_candidate_rule=True,
                             new_scientific_approval=False,price_evaluation='NONE_GEOMETRY_ONLY'))
    examples.append(dict(examples[1],example='ACTUAL_GRID0_GRID10_EQUAL_ALTERNATIVE',action_path='[5, 4]',grid_path='[0, 3, 10]',
                         first_action_index=5,first_action='S',next_grid=3,selected_by_candidate_rule=False))
    check('actual alternate path',grid_path(top,0,(5,4))==[0,3,10])
    table('first_hop_examples.csv',examples)

    # Explicitly select only pure/static regression tests; excluded learner and
    # worker suites perform optimizer steps or inference and are unauthorized here.
    selected=['tests.test_recording18_multihop_geometry', 'tests.test_recording16_price_bundle',
              'tests.test_recording17_routing_study.ScientificTests',
              'tests.test_recording16_activation.ActivationTests.test_binding_rejects_old_and_mixed']
    loader=unittest.TestLoader()
    from tests.test_recording16_routing_study import CoreTests
    from tests.test_recording16_action_support import SupportTests
    selected += ['tests.test_recording16_routing_study.CoreTests.'+s for s in loader.getTestCaseNames(CoreTests) if s!='test_accountant_closed_form']
    selected += ['tests.test_recording16_action_support.SupportTests.'+s for s in loader.getTestCaseNames(SupportTests) if s!='test_boundary_and_consistent_loss_mask']
    stream=io.StringIO()
    result=unittest.TextTestRunner(stream=stream,verbosity=2).run(unittest.TestSuite(loader.loadTestsFromName(n) for n in selected))
    (OUT/'tests.log').write_text(stream.getvalue())
    write('tests.json',dict(tests_run=result.testsRun,failures=len(result.failures),errors=len(result.errors),selected=selected,
                           execution='static only; no optimizer, model inference, worker or simulator tests'))
    check('focused and applicable broader static tests',result.wasSuccessful())
    try:
        require_training_approval()
    except ValueError as e:
        check('training approval gate','D1-D6' in str(e))
    else:
        raise AssertionError('Candidate training gate open')

    contract=geo.contract()
    contract.update(status='STATIC_CANDIDATE_VALIDATED',geometry_fingerprint=geo.identity,
                    scope='historically supported cumulative-square candidates only; not 36D/54D compliance',
                    normalization=dict(bounds=scale.bounds,fit_end=str(scale.fit_end),source_sha256=scale.source_sha256,
                                       qualification='reuse E1 Jan6-17 channel scales for static comparison; not newly fitted higher-hop normalization',
                                       exceedance='retain finite values and count; no clipping, quantization or refit'),
                    utility=dict(formula='1-Phi((Pmin-mu)/max(population_sd,1e-6))',population_sd='ddof0, USD',
                                 sigma_floor=1e-6,private_preference_in_public_state=False,
                                 EWMA_absolute_deviation_substituted=False,other_utilities_or_costs=False),
                    support=dict(target_and_executed_first_hop_required=True,empty='explicit failure; no invented STAY',
                                 missing='raw NaN; structural zero encoding with separate mandatory masks, not a measured zero fare'),
                    ties=dict(action_numbering='historical north-first 0..8',onehop_utility_priority='STAY,N,NE,E,SE,S,SW,W,NW',
                              target_tie='raw maximum, shortest path, lexicographic path; PROPOSED for new higher-hop study',
                              equal_path_tie='lexicographic action sequence; PROPOSED; no support-dependent rerouting',
                              master_directional_translation=[1,4,5,6,7,8,9,2,3],master_left_first_discrepancy=True,
                              historical_tie_sensitive_labels=5720,historical_label_population=192000,
                              original_labels_regenerated=False),
                    approvals={
                        'D1':'PENDING: exact ordered two-hop offsets',
                        'D2':'PENDING: exact ordered three-hop offsets',
                        'D3':'PENDING: approve 50D/98D or supply exact 36D/54D geometry',
                        'D4':'PENDING for new higher-hop conventions; preserve historical north-first one-hop ties',
                        'D5':'PENDING: approve path objective, target ties and equal-path ties',
                        'D6':'PENDING: approve boundary/price encoding, masks and empty support behaviour'},
                    checkpoint_policy='No historical model/checkpoint is loaded or accepted as candidate training initialization; training entry gate always rejects',
                    protected_data_access=False)
    contract['candidate_contract_fingerprint']=fingerprint(contract)
    write('candidate_geometry_contract.json',contract)
    write('action_mapping_validation.json',dict(status='PASS_STATIC_ONLY',physical_actions=list(ACTIONS),
          grid_count=142,raster_shape=[16,16],directed_edges=958,boundary_grids=int(sum(len(top.edges[g])<8 for g in ids)),
          all_origins_all_hops_checked=len(boundary),first_hop_examples=examples,
          support_counts=support_counts,unsupported_firsthop_policy='exclude target; never silently reroute',
          decisions_require_scientific_approval=True,models_loaded=0))
    write('teacher_utility_validation.json',dict(status='PASS_STATIC_ONLY',saved_window=str(snapshot.decision_time),
          observation_cutoff=str(snapshot.observation_cutoff),source_bundle_sha256=sha(data),
          existing_builder_comparisons=compared,comparisons=teacher_examples,
          normalized_above_one_position_features=normalized_exceedances,
          population='Four fixed origins x three hops x three existing preferences; no client memories regenerated',
          fixtures='Analytical prices in unit tests are explicitly synthetic arithmetic fixtures, not observed fares or simulation',
          no_frozen_teacher_dataset_created=True,no_physical_utility_improvement_claim=True))

    (OUT/'source_reconciliation.md').write_text(source_report(source_rows,meta))
    (OUT/'README.md').write_text(readme(result.testsRun,compared,boundary,support_counts,triple))
    for p,h in hashes.items():
        check('preserved '+p,sha(ROOT/p)==h)
    new_files=['src/routing_study/multihop_candidate.py','tests/test_recording18_multihop_geometry.py','scripts/validate_recording18_multihop.py']
    write('provenance.json',dict(version=VERSION,source_sha256=hashes,source_hashes_unchanged=len(hashes),
          new_implementation_sha256={p:sha(ROOT/p) for p in new_files},
          checkpoints_hash_verified_not_loaded=checkpoint_checks,document_excerpts=source_rows,
          git_head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
          selected_price_window=str(snapshot.decision_time),geometry_fingerprint=geo.identity,
          topology_hash=top.identity,candidate_contract_fingerprint=contract['candidate_contract_fingerprint'],
          data_lineage_limit='Spatial metadata has historical Jan-Mar lineage; reused frozen topology, not a new January-prospective geometry claim. No underlying March trip labels opened.',
          reproduction='PYTHONDONTWRITEBYTECODE=1 TF_CPP_MIN_LOG_LEVEL=3 python scripts/validate_recording18_multihop.py'))
    # Materialize the referenced manifest before checking its relative link.
    # Never advertise success before the link/ artifact validation has completed.
    write('final_validation.json',dict(status='VALIDATING_LINKS',training_authorized=False))
    links=[]
    for p in [OUT/'README.md',OUT/'source_reconciliation.md']:
        for target in re.findall(r'\]\(([^)]+)\)',p.read_text()):
            check('link '+target,(p.parent/target).exists())
            links.append(dict(document=p.name,target=target))
    artifacts={p.name:sha(p) for p in OUT.iterdir() if p.is_file() and p.name not in ('final_validation.json','failure.json')}
    write('final_validation.json',dict(status='STATIC_CANDIDATE_VALIDATED',scientifically_approved=False,
          dimensions={'1hop_reference':18,'2hop_candidate':50,'3hop_candidate':98},
          geometry_36d_54d='BLOCKED_UNSPECIFIED_OFFSETS',training_authorized=False,
          tests_run=result.testsRun,failures=0,errors=0,static_checks_passed=len(checks),checks=checks,
          layout_rows=len(boundary),source_hashes_unchanged=len(hashes),checkpoint_hashes_verified=len(checkpoint_checks),
          candidate_contract_fingerprint=contract['candidate_contract_fingerprint'],links_checked=len(links),links=links,
          training=False,inference=False,simulation=False,protected_labels_accessed=False,
          integrated_md3_modified=False,historical_labels_regenerated=False,artifacts=artifacts))
    print(json.dumps(dict(status='STATIC_CANDIDATE_VALIDATED',tests=result.testsRun,layouts=len(boundary),
                          historical_comparisons=compared,hashes_preserved=len(hashes),output=rel(OUT))))


def grid_path(top, origin, path):
    result=[origin]
    for a in path:
        result.append(top.edges[result[-1]][a])
    return result


def source_report(documents,meta):
    lines=['# Source reconciliation','',
      'This task authorizes static candidates; it does not resolve the existing higher-hop scientific approval gate.', '',
      '| Classification | Verified definition | Implementation treatment |',
      '|---|---|---|',
      '| APPROVED existing scientific definition | Raw U1 uses price mean and population SD, private Pmin, floor 1e-6; target and executed first-hop causal support. | Reuse the utility and support definitions; no U2/U3/cost/charging. |',
      '| HISTORICALLY IMPLEMENTED | Nine north-first actions; cumulative 9/25/49 layouts; BFS fewest edges then lexicographic action paths. | Exact existing `Topology.offsets` and `Topology.paths` reused and checked against the real raster. |',
      '| PROPOSED for new study | 50D/98D layouts, historical higher-hop path/target ties, masked structural zero encoding and E1 channel scaling. | `STATIC_CANDIDATE_VALIDATED` only. Not scientific approval or 36D/54D compliance. |',
      '| UNRESOLVED | Exact 18/27-position lists and scientific D1-D6 selections. | No guessed/truncated/repeated offsets, no training or frozen campaign labels. |','',
      '## Direct local source evidence','',
      'DOCX locators below are zero-based XML paragraph indices, including table paragraphs. No original-paper verification is claimed.']
    for d in documents:
        indices=', '.join(d['paragraphs'])
        lines+=['',f"- `{d['path']}`: paragraphs {indices}; SHA256 `{d['sha256']}`."]
    lines+=['','The guide explicitly lists 9/18/27 positions and 18D/36D/54D. The six-decision document §§3-4 and the latest guidance paragraphs 87-96 leave higher-hop geometry/path/boundary details unresolved while preserving the one-hop teacher rule. The combined master paragraph 50 starts numbering from the left. These facts are not reconciled by silently permuting outputs.', '',
      '## Topology and path identity','',
      'The frozen 16×16 raster has 142 valid cells, 114 unused cells and 958 directed eight-way links. GridID is a compact lookup key; LatticeID = row×16+column. Rows increase south and columns east. Cell width is 3,000 m; diagonal edges are 3,000√2 m. Valid-grid lookup, full raster mapping and every action/distance edge were cross-checked.', '',
      'The static adapter uses explicit raster coordinates even for disconnected components. A present cell is not automatically reachable. The historical graph, not a square-distance shortcut, decides reachability. Offset arrays remain fixed at 9/25/49 slots; no cells or prices are invented to fill holes.', '',
      'The reused standalone BFS minimizes **edge count**, then the full north-first action sequence; it does not minimize metres or maximize immediate utility. The separate integrated `OperationalRouting.paths` minimizes metric length and has charging semantics; it is neither reused nor changed here. For Grid 0→10, (SE,S) and (S,SE) are valid equal-length alternatives. The candidate takes (SE,S), first Grid 4. If that first-hop price is unavailable, the target is excluded even when the alternative through Grid 3 is supported. This no-rerouting rule is historical support behaviour, still proposed for the new higher-hop study.', '',
      '## State, causal support and normalization','',
      'Raw inputs remain USD mean and **population SD ddof0**, not master Eq6 EWMA absolute deviation. The separate completed [EWMA validation](../recording_18_ewma_validation_v1/README.md) does not change this channel definition. Pmin is supplied only to the private static utility helper, never to the public-state builder.', '',
      'One earliest saved window (2026-01-06 05:00 UTC) was read from the existing hash-verified causal price bundle, including its observation cutoff. No TLC data were regenerated. Completed-trip availability is the existing research assumption, not verified publication latency. Metadata checks enforce cutoff≤decision and the existing Jan-Feb boundary; they cannot independently prove upstream collection latency.', '',
      'E1 normalization channel maxima [145.0, 166.36326585217066] and its Jan6-Jan17 training fit are reused without fitting or clipping. The retained finite exceedance count is explicit. This is training-fitted preprocessing, not a claim of prospective normalization availability on January 6, and not approval of normalization for a future expanded-population experiment.', '',
      'Frozen spatial metadata itself records Jan-Mar lineage. This task reads only established topology and a January price window; it does not access protected March labels or claim a new prospective January-only spatial fit.', '',
      '## Separate scientific and implementation gates','',
      'Action numbering, one-hop utility ties, higher-hop target ties and equal-path ties are separate fields in the candidate contract. The master left-first discrepancy and 5,720/192,000 previously identified tie-sensitive labels remain documented; the labels are not regenerated.', '',
      'D1-D6 here refer to the six **geometry** approval fields in the [existing decision sheet](../../publication/recording_18_multihop_decision_v1/scientific_decisions.md), not the separate December six research questions. The negative learning-rate control and completed two-seed conclusion are unchanged.']
    return '\n'.join(lines)+'\n'


def readme(test_count,compared,boundary,support,triple):
    return f'''# Recording 18: static multi-hop geometry candidates

**Status: STATIC_CANDIDATE_VALIDATED. Scientific approval and training remain blocked.**

Implemented separately versioned 25-position/50D and 49-position/98D public-state and private teacher-diagnostic builders. The 9-position/18D historical layout is retained as a reference. All variants keep nine immediate physical actions: STAY, N, NE, E, SE, S, SW, W, NW. These candidates are not the unspecified 36D/54D layouts.

## Implementation and evidence

- [New static builders](../../../src/routing_study/multihop_candidate.py), [tests](../../../tests/test_recording18_multihop_geometry.py), [reproduction script](../../../scripts/validate_recording18_multihop.py).
- [Source reconciliation](source_reconciliation.md) and [candidate geometry contract](candidate_geometry_contract.json): exact ordered offsets, action translation, source identities, path/target tie rules and unresolved approvals.
- [Offset maps](offset_maps.csv): interleaved mean/population-SD feature indices and centre distances.
- [First-hop examples](first_hop_examples.csv): actual Grid 0→1, Grid 0→10, Grid 0→{triple}, and the Grid 0→3→10 alternative. Geometry only; no invented fare or vehicle trajectory.
- [Boundary validation](boundary_validation.csv): {len(boundary)} origin/hop layouts, covering all 142 grids and all three radii.
- [Action/mask validation](action_mapping_validation.json) and [private teacher utility diagnostics](teacher_utility_validation.json): separate target and immediate U1, immediate regret, target regret and horizon gap.
- [Test results](tests.json), [test log](tests.log), [provenance](provenance.json), [final validation](final_validation.json).

## Findings

**{test_count} tests passed.** Every reachable target maps to STAY or an actual neighbour. No duplicate grids or off-raster physical moves occur. Missing, unused and disconnected positions stay raw NaN; model zeros are structural placeholders accompanied by explicit geometry/observation masks, never fabricated zero fares. Genuine observed zero-valued statistics remain distinct.

The candidate retains the historical fewest-edge, lexicographic path. Grid 0→10 selects SE then S (0→4→10). S then SE (0→3→10) is an equal-length alternative but not silently substituted. Supported targets with unsupported deterministic first-hop prices are ineligible. Empty masks fail closed; no fallback STAY is invented.

{compared} static comparisons against the existing supported builder match states, candidate actions, destinations and raw utilities. These use only four fixed origins and the three existing preference multipliers from one saved January window; they are not a new teacher dataset, model evaluation or performance experiment. No learned model is loaded. Counts for all-grid causal support are in the action validation JSON; absence of support is reported rather than filled.

Utility uses original unquantized U1 and population SD with the existing 1e-6 safeguard. Public state construction accepts no Pmin. Normalization reuses E1 training-fitted channel scales, retaining finite out-of-range values and counting them. Master Eq6 absolute deviation is not substituted for SD. No U2/U3, cost, charging or DQN pricing is introduced.

## Approval and preservation

The contract freezes the candidate's identity for reproducible static inspection, not scientific adoption. D1/D2 ordered higher-hop geometry, D3 dimensions, D4 indexing/ties, D5 path/target ties and D6 boundary/support rules still require explicit approval. Historical north-first one-hop behavior and the master left-first discrepancy (5,720 tie-sensitive historical labels) are preserved. No random ties, truncation or duplicate-cell filling are introduced.

Existing sources, evidence and E1/E4/E7 final checkpoint hashes are verified unchanged; weights are hashed only, never deserialized. No training, inference, simulation, new seeds, learning-rate experiment, DP, protected labels or integrated MD3 changes. The training gate rejects this candidate contract.

Next single task: obtain explicit D1-D6 approval using these exact arrays and path examples, then bind the approved version to future input/checkpoint compatibility gates. Do not launch a higher-hop experiment before that approval.
'''


if __name__ == '__main__':
    try:
        main()
    except Exception:
        import traceback
        OUT.mkdir(parents=True, exist_ok=True)
        write('failure.json',dict(status='FAILED_STATIC_VALIDATION',traceback=traceback.format_exc(),training=False))
        raise
