"""Tables, decision record, static tests and PDF for the saved offset counts."""
from pathlib import Path
import sys, io, json, re, unittest
from unittest.mock import patch
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.propose_recording18_offsets import OUT, PRIOR, sha, js, geometry
from src.routing_study.core import fingerprint


def tests():
    from tests.test_recording18_offset_proposal import ProposalTests
    from tests.test_recording18_multihop_dimensions import DimensionTests
    from tests.test_recording18_multihop_geometry import GeometryTests
    dimension_methods=['selected_architecture_not_old_widths','explicit_order_and_mean_sd_interleaving',
        'no_automatic_subset_or_padding','duplicate_noninteger_and_out_of_radius_rejected',
        'firstnine_feature_positions_not_action_assumption','all_grid_boundaries_and_missing_masks',
        'zero_observation_and_missing_are_distinct','path_rule_mandatory',
        'unique_shortest_does_not_resolve_equal_paths','explicit_alternative_path_is_respected',
        'invalid_or_missing_explicit_path_rejected','identity_and_rng_reproduction','training_gate_dimensions_not_approval']
    geometry_methods=['exact_historical_offsets','dimensions_and_nine_actions','all_origins_boundaries_and_graph',
        'grid0_grid10_alternative_paths','missing_zero_and_outside_distinct','invalid_and_future_price_inputs',
        'grid_order_and_geometry_identity_rejection','wrong_direction_edge_rejected','training_gate_and_unsupported_dimension']
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(ProposalTests)
    suite.addTests(DimensionTests('test_'+n) for n in dimension_methods)
    suite.addTests(GeometryTests('test_'+n) for n in geometry_methods)
    ids=[t.id() for t in suite];log=io.StringIO()
    # Fail if any selected regression accidentally attempts new teacher generation.
    from contextlib import ExitStack
    targets=['src.routing_study.multihop_dimensions.static_teacher',
             'src.routing_study.multihop_candidate.candidate_teacher',
             'tests.test_recording18_multihop_dimensions.static_teacher',
             'tests.test_recording18_multihop_dimensions.candidate_teacher',
             'tests.test_recording18_multihop_geometry.candidate_teacher']
    with ExitStack() as stack:
        for target in targets: stack.enter_context(patch(target,side_effect=AssertionError('Teacher generation prohibited')))
        result=unittest.TextTestRunner(stream=log,verbosity=2).run(suite)
    (OUT/'tests.log').write_text(log.getvalue())
    js('tests.json',dict(status='PASS' if result.wasSuccessful() else 'FAIL',tests_run=result.testsRun,
        failures=len(result.failures),errors=len(result.errors),test_ids=ids,
        scope='12 focused tests and 22 unchanged existing static geometry/interface regressions; teacher-producing tests excluded rather than run or weakened',
        teacher_generation_guarded=True))
    if not result.wasSuccessful(): raise ValueError(log.getvalue())


def documents():
    c=json.loads((OUT/'proposal_contract.json').read_text());p=json.loads((OUT/'population_reconciliation.json').read_text())
    s=pd.read_csv(OUT/'candidate_support.csv');a=pd.read_csv(OUT/'alternative_coverage.csv')
    chosen=s[s.recommended].to_dict('records')
    ordered={h:', '.join(ids) for h,ids in c['ordered_reference_ids'].items()}
    table='\n'.join(f"| {r['reference_id']} | ({r['dr']:+d},{r['dc']:+d}) | {r['causal_price_supported_contexts']:,} / 1,754 ({100*r['causal_price_support_coverage']:.4f}%) | {r['first_hop_and_target_supported_contexts']:,} | {r['client_slot_supported_records']:,} / 192,000 |" for r in chosen)
    (OUT/'README.md').write_text(f'''# Recording 18: January-supported offset proposal

**NOT_APPROVED. Static proposal validated; training remains blocked.** Dimensions 9/18/27 and 18D/36D/54D are already selected. The compass-ray observation design, two extra offsets and path/tie rules below are proposals requiring scientific approval.

## Recommendation

| Extra position | (row, column) | Target-supported unique contexts | Target + first hop, historical path | Supported client-slot records |
|---|---|---|---|---|
{table}

The [predeclared selection plan](selection_plan.json) maximizes the number of unique January **(UTC timestamp, origin GridID)** contexts with a valid, graph-reachable, causally price-supported target. Exact support-count ties use ascending numeric reference ID. Neither selected maximum is tied. Counts do not use labels, utility, private preferences, inference or development performance. [All 24 alternatives](candidate_support.csv) retain their actual counts.

**Ordered 18:** {ordered['2']}.

**Ordered 27:** {ordered['3']}.

The second array begins with the entire ordered 18-position array. See the [exact JSON contract](proposal_contract.json), [coordinate/feature-index CSV](ordered_offsets.csv), and [two-page numbered proposal diagram](numbered_offset_proposal.pdf). Each position contributes `(raw mean USD, raw population SD USD, ddof=0)`, interleaved; no private Pmin or vehicle identity is in public inputs. Network specification remains 18/36/54 → 128 → 64 → 9 logits and one masked softmax. No network was instantiated here.

## Evidence population and causal boundary

The original saved population reconciles to **192,000 client-slot records**, 1,000 clients × 192 slots, spanning January 6–17, 2026, 00:00–07:30 New York on each source day (first/last UTC: {p['start_utc']} / {p['end_utc']}). There are **1,754 distinct timestamp-origin contexts**, covering 142 origin GridIDs across the period. Context multiplicities range from 1 to 711. These are saved vehicle occupancy contexts, not observed taxi-request counts, independent statistical samples, or new physical trajectories.

The [context index](january_context_population.csv) preserves slot/time/origin and client multiplicity without private client data. [Population reconciliation](population_reconciliation.json) records the input boundaries. Only `origins` and `times` were decoded from the original training-memory archive. Only the leading 192 price/timestamp/cutoff rows were decoded from the 816-row bundle; the remaining 624 rows were not used. The original archive bytes, including labels, were hashed for integrity without decoding label members. No February labels or price rows selected offsets; no protected data was accessed.

Price snapshots reuse the verified 180-minute completed-trip fare bootstrap: pickup in the preceding window, pickup before decision, drop-off no later than decision, raw fare mean and population SD. Availability at trip completion is a research assumption, not verified TLC publication latency. Spatial topology is the unchanged 142-grid/16×16 raster with historical Jan–Mar construction lineage; this task does not establish a prospective January-only spatial fit. Source-level price causality is inherited from the verified bundle, not regenerated from trip data.

## Sensitivity to the final position

- Two-hop runner-up **R16** has 1,112 supported contexts, 33 fewer than R13: **1.8814 percentage points** of candidate coverage, but only **0.1045 points** of all 18-position feature-pair coverage. Switching loses 299 R13-supported contexts and gains 266 different contexts (565 change support).
- Three-hop runner-up **R28** has 1,087 supported contexts, 135 fewer than R36: **7.6967 points** of candidate coverage and **0.2851 points** of all 27-position feature-pair coverage. Switching loses 456 contexts and gains 321 (777 change support).
- Across all remaining alternatives, the worst reductions are 479 contexts / 27.3090 candidate-coverage points for ring 2 and 798 / 45.4960 points for ring 3. Full-layout pair-coverage reductions are at most 1.5172 and 1.6850 points. These are descriptive differences, not a significance or utility threshold.
- All 1,754 contexts retain at least one observed position for every alternative. With the recommendations, only **59** contexts have all 18 positions supported, and only **3** have all 27. Missing masks are essential. Neither selected extra adds a context with its first supported outer-ring cell; the fixed rays already cover those contexts. The score measures an additional supported feature pair, not newly admitted samples.

The [paired alternative comparison](alternative_coverage.csv) separates net counts from changed context identities. Small aggregate feature-coverage changes do not imply interchangeable information. No routing or generalization benefit is established.

**Denominator and execution qualifications:** weighting all client records would instead prefer **R11** (160,528 records) and **R28** (147,126 records). The predeclared unique-context rule does not use that weighting. Under the proposed historical path, R13 has 941 target-plus-first-hop-supported contexts, while R16 has 1,103; R36 retains 1,212. Thus the ring-2 maximum for observable target support is not the maximum for immediately executable target support. This tradeoff must be accepted explicitly; it is not hidden or used to change the selection after counting.

## Direction, paths, masks and normalization

R13 is north/northeast `(−2,+1)` and R36 east/northeast `(−1,+3)`. The eight compass rays in each ring are symmetric, but adding one off-ray point per ring breaks rotational symmetry and introduces directional emphasis. No symmetry, geographic neutrality, or externally validated optimality claim is made.

Proposed path rule: fewest actual directed graph edges within the hop budget; resolve equal-length paths by lexicographic **STAY,N,NE,E,SE,S,SW,W,NW** action order; execute only the first physical hop. Intermediate cells must be valid graph cells and may be outside the selected observation positions. Proposed target tie rule: maximum unquantized raw U1, then shortest path, then lexicographic action sequence. No labels were generated to assess this proposal. Historical north-first indexing and the master left-first discrepancy affecting 5,720 previously identified labels remain unchanged. Input-reference ordering never replaces action/tie ordering.

The existing geographic, causal-price and utility-evaluable nine-action masks remain distinct. Target and executed first-hop prices must both be supported before a target is utility-evaluable; do not reroute solely to obtain price support. Outside-raster, unused, graph-unreachable and missing-price cases remain separate. Unobserved raw pairs remain NaN; model encoding uses zeros with mandatory separate masks, not fabricated cells or observed-zero prices. Proposed normalization reuses January-fitted E1 scales `[145.0, 166.36326585217066]` with no refitting or clipping. Its applicability/range for all future higher-hop training inputs must be bound before training; no normalization treatment is activated here.

## Approval record and verification

See [scientific decisions](approval_decisions.md) and the [machine-readable decision table](approval_decisions.csv). All selections and rules stay NOT_APPROVED. The proposed fingerprint is `{c['fingerprint']}`; it is an evidence identity, not a training/checkpoint authorization.

The [validation](final_validation.json), [tests](tests.json), [test log](tests.log), [source manifest](provenance.json), and [PDF inspection](pdf_validation.json) document static verification and preservation. No existing implementation, models, source data, experiment results, labels, corrected MD3 or action-support contract was edited. New analysis code only reads data and generates this separate proposal.

Reproduction: run `scripts/propose_recording18_offsets.py` in an identical checkout with a fresh output directory containing this exact selection plan, then `scripts/publish_recording18_offset_proposal.py`. The analysis refuses to overwrite an existing proposal. Numeric tables and the contract are deterministic; wall-clock test timings are not scientific outputs.

Next: obtain explicit approval of the exact arrays/order and the decisions below, then bind a complete versioned geometry/path/support/normalization contract. This task authorizes no training launch.
''')
    decisions=[
        ('D1','Observation design and exact order','Approve core + eight compass rays + R13 for 18; append eight third-ring rays + R36 for 27; accept directional asymmetry.'),
        ('D2','Support objective and denominator','Approve distinct January timestamp-origin target-support ranking; accept that client-weighted and target-plus-first-hop rankings differ.'),
        ('D3','Graph path and utility ties','Approve fewest-edge then north-first lexicographic paths; raw-U1/shortest/lexicographic target ties; valid intermediate cells may be unrepresented; no price-driven rerouting.'),
        ('D4','Masks and unavailable cells','Bind separate geography/price/evaluable and observation masks; target plus executed-first-hop support; NaN raw/zero masked encoding without invented observations.'),
        ('D5','Normalization and compatibility gate','Bind January E1 scale identity or separately authorize a training-only alternative before use; audit higher-hop range, keep explicit no-clipping rule, reject prior incompatible checkpoint contracts.')]
    import csv
    with (OUT/'approval_decisions.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['decision','subject','proposed_decision','status'])
        w.writerows((k,title,body,'NOT_APPROVED') for k,title,body in decisions)
    text='# Scientific approval decisions\n\nDimensions are already selected. These remaining decisions are proposals, not adopted methodology. Training remains blocked.\n\n'
    for key,title,body in decisions:text+=f'## {key}. {title}\n\n**NOT_APPROVED.** {body}\n\n'
    text+='Approve the exact version/fingerprint in [proposal_contract.json](proposal_contract.json), not merely the feature counts. No checkpoints, learner or active experiment consume this proposal. No new labels have been generated.\n'
    (OUT/'approval_decisions.md').write_text(text)
    (OUT/'data_dictionary.md').write_text('''# Coverage table definitions

`january_context_population.csv`: `context_index` is the stable sorted context index; `slot_index` is the zero-based original training slot; `timestamp_utc` is the aware UTC decision instant; `origin_grid` is the existing compact GridID; `client_record_multiplicity` counts original client records sharing that context. Summing multiplicities gives 192,000. No client IDs or preferences are exported.

`candidate_support.csv` contains 8 ring-2 and 16 ring-3 remaining candidates, sorted by descending score then numeric ID. `all_reference_support.csv` additionally includes the fixed rays/core (49 rows). `reference_id` maps exactly to the validated numbered reference; `ring` and `chebyshev_radius` are max(abs(dr),abs(dc)); `dr` increases south, `dc` east. `centre_distance_m` is 3,000 × sqrt(dr²+dc²), not shortest path length.

`all_spatial_origins` is 142; `all_spatial_valid_grid_count/rate` count translated valid cells across the complete raster origin population. All other context counts use the 1,754 unique January timestamp-origin units; `source_client_slot_records` is 192,000. `valid_grid_contexts/coverage` include a real destination grid even if graph-unreachable. `reachable_contexts/coverage` additionally require a valid graph path within the ring budget. `causal_price_supported_contexts/coverage` additionally require a finite nonnegative mean/SD pair at the target and causal cutoff, and are the primary score/rate.

`outside_raster_contexts` and `unused_cell_contexts` are distinct; their sum is `boundary_absent_contexts` and its rate uses 1,754. `unreachable_valid_contexts/rate` counts existing cells lacking a path within budget. `missing_price_reachable_contexts` counts graph-reachable targets with no price pair; `missing_price_rate` divides by 1,754, while `missing_price_given_reachable_rate` divides by reachable count (null when none). These categories plus supported contexts reconcile exactly. Zero observed mean/SD is finite support, not missing.

`first_hop_and_target_supported_contexts` adds price support at the executed first-hop cell using the explicit historical shortest-edge/lexicographic candidate rule; it is not the selection score. `client_slot_supported_records/coverage` weights support by original client multiplicity, denominator 192,000. `rank_within_ring` and `recommended` record the predeclared selection result only, not scientific approval. All rates are fractions in CSV (multiply by 100 for percent); all counts are exact integers.

`alternative_coverage.csv` replaces only the last offset in the given ring's proposed layout; ring 3 holds the recommended ordered 18-position prefix fixed. `delta_support_contexts_vs_recommended` = gained − lost; percentage-point deltas multiply by 100. `paired_changed_contexts` = gained + lost. `supported_position_context_pairs` counts true observation-mask entries across contexts × positions; `layout_pair_coverage` divides by that product. `contexts_all_positions_supported` and `contexts_any_position_supported` describe mask completeness, not sample inclusion. `incremental_contexts_with_any_outer_ring_support` counts contexts newly obtaining any supported cell in the corresponding outer ring. None are performance metrics.

`ordered_offsets.csv` gives each one-based position, reference ID and signed offsets, plus zero-based mean and population-SD feature indices. Raw units are USD; model features divide by separately frozen channel scales. `approval_decisions.csv` is the explicit pending decision register. Source/output SHA256 values are in the provenance and validation manifests. No labels or utility values are computed in this package.
''')
    # Include dictionary in README navigation.
    with (OUT/'README.md').open('a') as f:f.write('\nColumn definitions and denominators: [data dictionary](data_dictionary.md).\n')


def pdf():
    sys.path.append('/private/tmp/recording18_publication_deps')
    from reportlab.pdfgen import canvas
    from reportlab.lib.pagesizes import A4,landscape
    from reportlab.lib.colors import HexColor,white
    from reportlab.platypus import Paragraph
    from reportlab.lib.styles import ParagraphStyle
    import pymupdf
    contract=json.loads((OUT/'proposal_contract.json').read_text());g=geometry()
    width,height=landscape(A4);c=canvas.Canvas(str(OUT/'numbered_offset_proposal.pdf'),pagesize=(width,height),invariant=1)
    c.setTitle('Recording 18 | January-supported offset proposal | NOT APPROVED')
    navy=HexColor('#18334A');blue=HexColor('#DCE9F4');teal=HexColor('#D7EFEB');amber=HexColor('#F5D995');grey=HexColor('#F1F3F5')
    def txt(x,y,w,s,size=10):
        p=Paragraph(s,ParagraphStyle('p',fontName='Helvetica',fontSize=size,leading=size*1.35,textColor=navy))
        _,h=p.wrap(w,2000);p.drawOn(c,x,y-h);return y-h
    def header(title,page):
        c.setFillColor(navy);c.rect(0,height-12,width,12,stroke=0,fill=1)
        c.setFont('Helvetica-Bold',10);c.drawString(36,height-40,'RECORDING 18  /  PROPOSED OBSERVATION DESIGN  /  NOT APPROVED')
        c.setFont('Helvetica-Bold',21);c.drawString(36,height-73,title)
        c.setFont('Helvetica',8);c.drawString(36,21,'January-only support analysis. No training, inference, simulation or teacher-label generation.')
        c.drawRightString(width-36,21,f'{page} / 2')
    header('Exact 18 / 27-position proposal',1)
    selected=set(contract['ordered_reference_ids']['3']);x0,y0,cell=38,126,48
    for i,(dr,dc) in enumerate(g.templates[3],1):
        name=f'R{i:02d}';x=x0+(dc+3)*cell;y=y0+(3-dr)*cell
        color=amber if name in contract['selected_extra_ids'] else blue if i<=9 else teal if name in selected else grey
        c.setFillColor(color);c.setStrokeColor(white);c.rect(x,y,cell,cell,fill=1,stroke=1)
        c.setFillColor(navy);c.setFont('Helvetica-Bold',11);c.drawCentredString(x+cell/2,y+29,name)
        c.setFont('Helvetica',9);c.drawCentredString(x+cell/2,y+14,f'({dr:+d},{dc:+d})')
    txt(38,487,350,'NORTH / row decreases; EAST / column increases',9)
    txt(38,111,345,'<b>Blue:</b> core R01-R09. <b>Green:</b> fixed compass rays.<br/><b>Amber:</b> January maximum-support extra positions.<br/>Grey cells are unselected candidates, not missing grids.',9)
    x=410;w=width-x-35;y=height-104
    y=txt(x,y,w,'<b>18 positions / 36D</b><br/>'+', '.join(contract['ordered_reference_ids']['2']),11)-14
    y=txt(x,y,w,'<b>27 positions / 54D</b><br/>The entire ordered 18 above, followed by:<br/>'+', '.join(contract['ordered_reference_ids']['3'][18:]),11)-14
    y=txt(x,y,w,'<b>Selected extras</b><br/>R13 (-2,+1): 1,145 / 1,754 contexts (65.2794%).<br/>R36 (-1,+3): 1,222 / 1,754 contexts (69.6693%).<br/>Score: graph-reachable target with causal mean/SD.',10)-14
    y=txt(x,y,w,'<b>Feature order</b><br/>[mean(R01), SD(R01), mean(R02), SD(R02), ...].<br/>Raw USD; population SD. No private Pmin.<br/>Nine immediate actions; farther targets never imply jumps.',10)-14
    y=txt(x,y,w,'<b>Decisions still required</b><br/>Approve exact arrays and denominator; accept directional asymmetry; freeze path/utility ties, masks and normalization. Historical north-first paths are proposed, not newly approved.',10)
    if y<65:raise ValueError('PDF page 1 text exceeds layout')
    c.showPage();header('Candidate evidence and selection tradeoffs',2)
    txt(36,height-89,width-72,'1,754 unique January timestamp-origin contexts; 192,000 original client records. Primary ranking uses target support, not client multiplicity or first-hop support. All percentages below use unique contexts.',9)
    data=pd.read_csv(OUT/'candidate_support.csv');y=height-135
    columns=[(38,'ID'),(91,'(dr,dc)'),(171,'Valid grid %'),(267,'Target n'),(337,'Target %'),(419,'Absent %'),(503,'No price %'),(596,'Target+hop n'),(710,'Client records')]
    c.setFillColor(navy);c.setFont('Helvetica-Bold',8)
    for x,t in columns:c.drawString(x,y,t)
    y-=18
    for i,r in enumerate(data.itertuples()):
        if r.recommended:c.setFillColor(amber);c.rect(35,y-4,width-70,14,fill=1,stroke=0)
        elif i%2==0:c.setFillColor(grey);c.rect(35,y-4,width-70,14,fill=1,stroke=0)
        c.setFillColor(navy);c.setFont('Helvetica-Bold' if r.recommended else 'Helvetica',8)
        values=[r.reference_id,f'({r.dr:+d},{r.dc:+d})',f'{100*r.valid_grid_coverage:.2f}',str(r.causal_price_supported_contexts),
                f'{100*r.causal_price_support_coverage:.2f}',f'{100*r.boundary_absent_rate:.2f}',f'{100*r.missing_price_rate:.2f}',
                str(r.first_hop_and_target_supported_contexts),f'{r.client_slot_supported_records:,}']
        for (x,_),v in zip(columns,values):c.drawString(x,y,v)
        y-=14
    y-=8
    y=txt(36,y,width-72,'<b>Qualifications:</b> R16 has 33 fewer target-supported contexts than R13, but more target-plus-first-hop support (1,103 vs 941). Client-weighted selection would favor R11 / R28. One extra off-ray cell per ring breaks rotational symmetry. Full detail and separate unreachable counts: candidate_support.csv.',9)
    if y<35:raise ValueError('PDF page 2 text exceeds layout')
    c.save()
    render=Path('/private/tmp/recording18_offset_proposal_pdf_review');render.mkdir(exist_ok=True)
    doc=pymupdf.open(OUT/'numbered_offset_proposal.pdf');pages={}
    for i,page in enumerate(doc):
        path=render/f'page-{i+1}.png';page.get_pixmap(matrix=pymupdf.Matrix(1.5,1.5)).save(path);pages[str(path)]=sha(path)
    extracted='\n'.join(page.get_text() for page in doc)
    assert len(doc)==2 and all(f'R{k:02d}' in extracted for k in range(1,50))
    js('pdf_validation.json',dict(status='RENDERED_AWAITING_VISUAL_INSPECTION',pages=len(doc),
        pdf_sha256=sha(OUT/'numbered_offset_proposal.pdf'),rendered_pages=pages,
        numbered_cells_present=49,expected_candidate_rows=24,table_source_sha256=sha(OUT/'candidate_support.csv'),
        renderer='PyMuPDF fallback; Poppler unavailable; existing isolated publication dependencies reused'))


def finalize():
    qa=json.loads((OUT/'pdf_validation.json').read_text())
    if qa['status']!='VISUALLY_VERIFIED':raise ValueError('Inspect rendered pages before final validation')
    assert sha(OUT/'numbered_offset_proposal.pdf')==qa['pdf_sha256']
    for p,h in qa['rendered_pages'].items():assert sha(p)==h
    provenance=json.loads((OUT/'provenance.json').read_text())
    for p,h in provenance['source_sha256'].items():
        if sha(ROOT/p)!=h:raise ValueError('Preservation mismatch: '+p)
    new=['src/routing_study/offset_proposal.py','scripts/propose_recording18_offsets.py',
         'scripts/publish_recording18_offset_proposal.py','tests/test_recording18_offset_proposal.py']
    provenance['new_code_sha256']={p:sha(ROOT/p) for p in new}
    js('provenance.json',provenance)
    links=[]
    for p in OUT.glob('*.md'):
        for link in re.findall(r'\]\(([^)]+)\)',p.read_text()):
            dest=p.parent/link.split('#')[0]
            if not dest.exists() and dest != OUT/'final_validation.json':
                raise ValueError('Missing link: '+str(dest))
            links.append(dict(document=p.name,target=link))
    c=json.loads((OUT/'proposal_contract.json').read_text());claim=c.pop('fingerprint')
    assert fingerprint(c)==claim and c['selection_plan_sha256']==sha(OUT/'selection_plan.json')
    test=json.loads((OUT/'tests.json').read_text());assert test['status']=='PASS'
    js('final_validation.json',dict(status='PROPOSAL_STATIC_VALIDATION_PASSED',approval_status='NOT_APPROVED',
        training_authorized=False,selected_extra_ids=c['selected_extra_ids'],proposal_fingerprint=claim,
        tests_passed=test['tests_run'],source_hashes_unchanged=provenance['unchanged_sources'],
        preserved_checkpoints_hash_verified=provenance['preserved_checkpoint_count'],
        january_client_records=192000,unique_timestamp_origin_contexts=1754,
        all_grid_static_layouts_checked=426,unique_ordered_positions=[9,18,27],
        selection_population_month='January 2026 New York',february_selection_data_access=False,
        teacher_labels_generated=0,models_loaded=0,inference_calls=0,training_runs=0,
        protected_labels_accessed=False,links_checked=len(links),links=links,pdf_visually_verified=True,
        artifacts={p.name:sha(p) for p in OUT.iterdir() if p.is_file() and p.name!='final_validation.json'}))
    for row in links:
        assert (OUT/row['target'].split('#')[0]).exists()
    print(json.dumps(dict(status='PROPOSAL_STATIC_VALIDATION_PASSED',tests=test['tests_run'],links=len(links))))


if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='--finalize':finalize()
    else:tests();documents();pdf()
