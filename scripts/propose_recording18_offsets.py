"""Reproducible static proposal; no model, labels, inference or experiment runs."""
from pathlib import Path
import csv
import hashlib
import json
import os
import sys
import subprocess
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.routing_study.core import Topology, ACTIONS, fingerprint
from src.routing_study.multihop_candidate import CandidateGeometry, historical_templates
from src.routing_study.offset_proposal import load_january, unique_contexts, measure, choose, proposal_arrays

OUT = ROOT/'results_v2/routing_policy/recording_18_multihop_offset_proposal_v1'
PRIOR = ROOT/'results_v2/routing_policy/recording_18_multihop_dimensions_v1'
BASE = ROOT/'results_v2/routing_policy/recording_17_eq19_routing_v1'
SPATIAL = ROOT/'data/processed/spatial_3km_jan_mar_2026'
BUNDLE = ROOT/'results_v2/routing_policy/recording_16_standalone_study/action_support_v1/activation_v1/fixed_inputs_source_verified.npz'


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def js(name, obj):
    (OUT/name).write_text(json.dumps(obj, indent=2, allow_nan=False)+'\n')


def csv_write(name, rows):
    with (OUT/name).open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)


def geometry():
    raster = pd.read_parquet(SPATIAL/'grid_raster_mapping.parquet')
    top = Topology(pd.read_parquet(SPATIAL/'neighbour_map.parquet'),
                   sorted(raster.loc[raster.ValidMask, 'GridID'].astype(int)))
    return CandidateGeometry(top, raster, shape=(16,16), cell_size_m=3000,
                             templates=historical_templates(top))


def analyze():
    if (OUT/'proposal_contract.json').exists():
        raise ValueError('Refuse to overwrite an existing proposal; use a separate version/copy')
    plan_hash = sha(OUT/'selection_plan.json')
    plan = json.loads((OUT/'selection_plan.json').read_text())
    prior = json.loads((PRIOR/'provenance.json').read_text())
    original = {**prior['source_sha256'], **prior['new_source_sha256']}
    for p in PRIOR.iterdir():
        if p.is_file(): original[str(p.relative_to(ROOT))] = sha(p)
    identity = json.loads((BASE/'source_identity.json').read_text())['hashes']
    inputs = [BASE/'inputs/training_memory.npz', BUNDLE,
              BUNDLE.parent/'bundle_manifest.json', BASE/'normalization_bounds.json',
              BASE/'training_population_manifest.json']
    for p in inputs:
        original[str(p.relative_to(ROOT))] = identity[str(p.relative_to(ROOT))]
    original[str((BASE/'source_identity.json').relative_to(ROOT))] = sha(BASE/'source_identity.json')
    for p, expected in original.items():
        if sha(ROOT/p) != expected: raise ValueError('Historical/source fingerprint mismatch: '+p)
    g = geometry()
    manifest = json.loads((BASE/'training_population_manifest.json').read_text())
    origins, times, cut, stats = load_january(inputs[0], BUNDLE, manifest['training_times'], g.topology.ids)
    contexts = unique_contexts(origins)
    # Cross-check reference IDs against the published numbered-grid table.
    ref = pd.read_csv(PRIOR/'spatial_reference_cells.csv')
    ref = ref[ref.region_hops==3]
    if ref.reference.tolist() != [f'R{k:02d}' for k in range(1,50)]:
        raise ValueError('Numbered reference identity mismatch')
    if list(zip(ref.relative_row,ref.relative_column)) != list(g.templates[3]):
        raise ValueError('Published reference coordinate mismatch')
    rows, support, first, status = measure(g, contexts, stats)
    selected2 = choose(rows, plan['two_hop_remaining_candidate_ids'])
    selected3 = choose(rows, plan['three_hop_remaining_candidate_ids'])
    arrays = proposal_arrays(plan, selected2, selected3, g.templates[3])
    contexts_rows = [dict(context_index=i, slot_index=int(s), timestamp_utc=times[s].isoformat(),
                          origin_grid=int(o), client_record_multiplicity=int(m))
                     for i,(s,o,m) in enumerate(contexts)]
    csv_write('january_context_population.csv', contexts_rows)
    csv_write('all_reference_support.csv', rows)
    candidates = []
    for h, selected, key in [(2,selected2,'two_hop_remaining_candidate_ids'),
                              (3,selected3,'three_hop_remaining_candidate_ids')]:
        for rank, k in enumerate(sorted(plan[key], key=lambda k: (-rows[k-1]['causal_price_supported_contexts'], k)), 1):
            candidates.append(dict(rows[k-1], rank_within_ring=rank, recommended=k==selected))
    csv_write('candidate_support.csv', candidates)
    comparisons = []
    for h, selected, key in [(2,selected2,'two_hop_remaining_candidate_ids'),
                              (3,selected3,'three_hop_remaining_candidate_ids')]:
        base = arrays[h][:-1]
        base_mask = support[:, np.asarray(base)-1]
        for k in plan[key]:
            a, b = support[:,selected-1], support[:,k-1]
            full = np.column_stack((base_mask, b))
            delta = int(b.sum())-int(a.sum())
            comparisons.append(dict(ring=h, recommended=f'R{selected:02d}', alternative=f'R{k:02d}',
                supported_unique_contexts=int(b.sum()), delta_support_contexts_vs_recommended=delta,
                delta_support_percentage_points=100*delta/len(contexts),
                lost_contexts_vs_recommended=int((a&~b).sum()), gained_contexts_vs_recommended=int((b&~a).sum()),
                paired_changed_contexts=int((a!=b).sum()),
                layout_positions=len(base)+1, supported_position_context_pairs=int(full.sum()),
                layout_pair_coverage=float(full.mean()),
                delta_layout_pair_coverage_percentage_points=100*delta/(len(contexts)*full.shape[1]),
                contexts_all_positions_supported=int(full.all(1).sum()),
                contexts_any_position_supported=int(full.any(1).sum()),
                incremental_contexts_with_any_outer_ring_support=int((b&~support[:,np.asarray(base[9:])-1].any(1)).sum()) if h==2 else int((b&~support[:,np.asarray(base[18:])-1].any(1)).sum())))
    csv_write('alternative_coverage.csv', comparisons)
    ordered = []
    for h, ids in arrays.items():
        for pos, k in enumerate(ids):
            dr, dc = g.templates[3][k-1]
            ordered.append(dict(hops=h, input_dimension=2*len(ids), position_one_based=pos+1,
                reference_id=f'R{k:02d}', dr=dr, dc=dc, mean_feature_index_zero_based=2*pos,
                population_sd_feature_index_zero_based=2*pos+1))
    csv_write('ordered_offsets.csv', ordered)
    path = dict(status='PROPOSED_NOT_APPROVED', objective='fewest actual directed graph edges within hop budget',
        equal_paths='lexicographically smallest complete north-first action sequence',
        target_utility_tie='maximum raw U1, then fewest path edges, then lexicographic action sequence; exact unrounded comparison',
        execute='Only the first action of that path; STAY for the origin',
        intermediate_cells='Must exist and follow valid graph edges; need not be selected input positions',
        support='Target and executed first-hop grid must both have causal price support; no price-driven rerouting',
        selection_score='Target support only; first-hop-support counts separately reported; no utility/teacher computations')
    contract = dict(version=plan['version'], approval_status='NOT_APPROVED', training_authorized=False,
        dimension_authority='Selected 9/18/27 dimensions; fixed rays proposed in current user instruction',
        selection_plan_sha256=plan_hash, selected_extra_ids=[f'R{selected2:02d}',f'R{selected3:02d}'],
        ordered_reference_ids={str(h):[f'R{k:02d}' for k in ids] for h,ids in arrays.items()},
        ordered_offsets={str(h):[list(g.templates[3][k-1]) for k in ids] for h,ids in arrays.items()},
        feature_order='For each ordered position: raw mean USD, raw population SD (ddof=0) USD; model uses the same interleaving after normalization',
        private_features=[], network={str(h):dict(input=2*len(ids),hidden=[128,64],output_logits=9,masked_softmax_count=1) for h,ids in arrays.items()},
        output_actions=list(ACTIONS), geometry_identity=g.identity, candidate_path_and_tie_rule=path,
        masking=dict(geographic='Valid immediate graph actions',price='Finite nonnegative mean/SD at immediate action grid',
                     utility_evaluable='Geographic AND causal price support, inherited approved support semantics',
                     observation='Selected cell exists, graph-reachable within hop limit and price-supported',
                     raw_missing='Both NaN; retain explicit masks and reason; no replacement cell',
                     model_missing='Zero encoding with separate mandatory masks; zero is not an observed price',
                     dimensions='Keep each explicit feature slot even at a boundary; no padding with fabricated grid identities'),
        normalization=dict(status='Reuse E1 January-fitted channel scales proposed; no refit performed',
            source='results_v2/routing_policy/recording_17_eq19_routing_v1/normalization_bounds.json',
            sha256=sha(BASE/'normalization_bounds.json'), bounds=json.loads((BASE/'normalization_bounds.json').read_text())['bounds'],
            out_of_range='Retain and report, no clipping; higher-hop full-population scale adequacy not evaluated here'),
        limitations=['Directionally asymmetric: one extra off-ray point in each outer ring',
            'January saved vehicle-occupancy population is not observed taxi request-count weighting',
            'Historical raster has Jan-Mar lineage; not newly fitted prospective January-only geometry',
            'Causal completed-trip fare availability is a research assumption',
            'North-first indexing preserved; master left-first discrepancy and 5720 historical tie-sensitive labels unchanged',
            'Coverage does not establish utility, learnability or development generalization'])
    contract['fingerprint'] = fingerprint(contract)
    js('proposal_contract.json', contract)
    js('population_reconciliation.json', dict(source_client_slot_records=int(origins.size),
        clients=origins.shape[1], slots=origins.shape[0], unique_time_origin_contexts=len(contexts),
        distinct_training_origin_grids=len(np.unique(origins)), multiplicity_sum=int(contexts[:,2].sum()),
        min_multiplicity=int(contexts[:,2].min()), max_multiplicity=int(contexts[:,2].max()),
        start_utc=times[0].isoformat(), end_utc=times[-1].isoformat(),
        start_new_york=times[0].tz_convert('America/New_York').isoformat(),
        end_new_york=times[-1].tz_convert('America/New_York').isoformat(),
        price_window_minutes=180, price_units='USD; raw mean and population SD ddof0',
        cutoffs_no_later_than_decisions=bool((cut<=times).all()),
        decoded_memory_members=['origins','times'], decoded_price_rows=[0,191],
        ignored_bundle_rows=624, teacher_or_private_members_decoded=False,
        february_prices_or_labels_used=False, original_identities_preserved=True))
    if sha(OUT/'selection_plan.json') != plan_hash: raise ValueError('Selection plan changed during counting')
    for p, expected in original.items():
        if sha(ROOT/p) != expected: raise ValueError('Historical/source changed: '+p)
    js('provenance.json', dict(source_sha256=original, unchanged_sources=len(original),
        preserved_checkpoint_count=sum(p.endswith('.pkl.gz') for p in original),
        selection_plan_sha256=plan_hash, proposal_fingerprint=contract['fingerprint'],
        git_head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        january_loader='Only origins/times members, then first 192 NPY rows of times/cutoffs/statistics; no decoding of later price values or labels',
        authority='Current user proposes fixed rays; prior source-reconciliation and numbered reference reused unchanged',
        source_code_references=['scripts/recording17_routing_study.py:69-105','src/routing_study/core.py:price_statistics',
                                'src/routing_study/multihop_candidate.py:CandidateGeometry.layout',
                                'src/routing_study/multihop_dimensions.py:ConfigurableBuilder'],
        reproducibility='Run this script in an identical source checkout with a fresh proposal directory containing the identical selection_plan.json; script refuses existing proposal overwrite'))
    print(json.dumps(dict(selected=contract['selected_extra_ids'],unique_contexts=len(contexts),
        counts=[rows[k-1]['causal_price_supported_contexts'] for k in [selected2,selected3]],
        source_hashes_verified=len(original))))


if __name__ == '__main__':
    analyze()
