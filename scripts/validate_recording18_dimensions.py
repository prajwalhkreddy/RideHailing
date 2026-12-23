"""Static configurable-builder validation and numbered PDF decision reference."""
from pathlib import Path
import sys, os, json, hashlib, csv, io, re, unittest, subprocess
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.routing_study.core import OFFSETS,ACTIONS,fingerprint
from src.routing_study.multihop_dimensions import VERSION,architecture
from tests.test_recording18_multihop_geometry import actual_geometry

OUT=ROOT/'results_v2/routing_policy/recording_18_multihop_dimensions_v1'
PREV=ROOT/'results_v2/routing_policy/recording_18_multihop_geometry_v1'
BASE=ROOT/'results_v2/routing_policy/recording_17_eq19_routing_v1'
RENDER=Path('/private/tmp/recording18_dimensions_pdf_review')
DEPENDENCIES=Path(os.environ.get('PUBLICATION_DEPENDENCIES','/private/tmp/recording18_publication_deps'))


def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()


def write(name,obj):
    (OUT/name).write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')


def csv_write(name,rows):
    with (OUT/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def make_pdf(geo):
    # Existing isolated publication dependency directory; scientific environment unchanged.
    sys.path.append(str(DEPENDENCIES))
    from reportlab.pdfgen import canvas
    from reportlab.lib.colors import HexColor, white
    from reportlab.platypus import Paragraph
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.pagesizes import A4, landscape
    width,height=landscape(A4)
    c=canvas.Canvas(str(OUT/'numbered_grid_reference.pdf'),pagesize=(width,height),invariant=1)
    c.setTitle('Recording 18 | Selected dimensions and spatial offset decision reference')
    c.setAuthor('Research implementation static validation')
    navy=HexColor('#142C42'); teal=HexColor('#067F83'); muted=HexColor('#536676')
    pale=HexColor('#EDF5F5'); blue=HexColor('#D6E9F2'); amber=HexColor('#A76716')
    style=ParagraphStyle('body',fontName='Helvetica',fontSize=10,leading=15,textColor=navy)

    def text(x,y,w,content,size=10):
        s=ParagraphStyle('paragraph',parent=style,fontSize=size,leading=size*1.45)
        p=Paragraph(content,s);_,h=p.wrap(w,1000);p.drawOn(c,x,y-h);return y-h

    def header(page,title,kicker):
        c.setFillColor(navy);c.rect(0,height-16,width,16,fill=1,stroke=0)
        c.setFont('Helvetica-Bold',10);c.drawString(36,height-45,'RECORDING 18  /  STATIC GEOMETRY DECISION REFERENCE')
        c.setFont('Helvetica-Bold',23);c.drawString(36,height-78,title)
        text(36,height-90,width-72,kicker,10)
        c.setStrokeColor(HexColor('#CFD9DF'));c.line(36,34,width-36,34)
        c.setFont('Helvetica',8);c.setFillColor(muted)
        c.drawString(36,20,'Dimensions selected. Exact higher-hop offsets and path rules remain unapproved. No training.')
        c.drawRightString(width-36,20,f'{page} / 3')

    def relative(h,x,y,cell):
        template=geo.templates[h];n=2*h+1
        for i,(dr,dc) in enumerate(template):
            xx=x+(dc+h)*cell;yy=y+(h-dr)*cell
            c.setFillColor(teal if i==0 else blue if i<9 else pale)
            c.setStrokeColor(white);c.rect(xx,yy,cell,cell,fill=1,stroke=1)
            c.setFillColor(white if i==0 else navy)
            c.setFont('Helvetica-Bold',12);c.drawCentredString(xx+cell/2,yy+cell*.67,f'R{i+1:02d}')
            c.setFont('Helvetica',10);c.drawCentredString(xx+cell/2,yy+cell*.43,f'({dr:+d}, {dc:+d})')
            c.setFont('Helvetica',8);c.drawCentredString(xx+cell/2,yy+cell*.19,ACTIONS[i] if i<9 else 'candidate')
        c.setFillColor(muted);c.setFont('Helvetica',9)
        c.drawString(x,y+n*cell+10,'NORTH / decreasing row')
        c.drawString(x,y-17,'WEST  <  column  >  EAST; rows increase south')

    header(1,'Two-hop selection: 18 positions / 36D',
           'The 25-cell map is the complete relative candidate region. It is not a selected 18-position state.')
    relative(2,40,135,62)
    x=395;y=height-145;w=width-x-40
    y=text(x,y,w,'<b>Selected network contract</b><br/>36 inputs &rarr; 128 ReLU &rarr; 64 ReLU &rarr; 9 logits.<br/>Each position contributes raw mean and population SD, interleaved. Normalized model features retain that order.')-18
    y=text(x,y,w,'<b>How to specify the state</b><br/>Supply an ordered list of exactly 18 unique reference IDs or (row, column) pairs. List order determines feature order. No automatic truncation, filling or directional sampling is allowed.')-18
    y=text(x,y,w,'<b>Unresolved selection</b><br/>No 18-position set has authoritative support yet. Whether all immediate neighbours and the origin must be included also needs an explicit choice; the physical action masks are independent of feature order.')-18
    y=text(x,y,w,'<b>Reference numbering only</b><br/>R01 is the origin. R02-R09 are N, NE, E, SE, S, SW, W, NW. Outer reference IDs reuse the verified historical offset order. They are not model actions or approval of that full layout.')
    text(40,86,width-80,'<b>Approval entry:</b> ordered 18 reference IDs: ________________________________________________<br/>Source / approver / date: ____________________  Origin and immediate-neighbour inclusion: ____________________',10)
    c.showPage()
    header(2,'Three-hop selection: 27 positions / 54D',
           'All 49 relative candidates are shown. Selecting 27 positions requires a separate explicit ordered specification.')
    relative(3,40,100,49)
    x=415;y=height-145;w=width-x-40
    y=text(x,y,w,'<b>Selected network contract</b><br/>54 inputs &rarr; 128 ReLU &rarr; 64 ReLU &rarr; 9 logits. Output actions remain immediate moves; a farther target never becomes a direct movement action.')-18
    y=text(x,y,w,'<b>No scientifically justified subset is supplied</b><br/>The documents establish the count, but not the 27 offsets or their order. Arbitrary unit-test layouts only verify configurable code. They are not proposals or research selections.')-18
    y=text(x,y,w,'<b>Counts are distinct from physical reachability</b><br/>Offsets indicate candidate raster cells. The actual graph must contain a path within three edges. Missing or disconnected positions retain their feature slots and masks; no replacement cells or prices are invented.')-18
    text(x,y,w,'<b>Required before training</b><br/>Freeze ordered offsets, target/first-hop mapping, equal-path and target-utility ties, missing-cell representation and approved normalization lineage. The current builder has no training authorization.')
    text(40,65,width-80,'<b>Approval entry:</b> ordered 27 reference IDs: ______________________________________________________________',10)
    c.showPage()

    def actual(origin,h,x,y,cell):
        rows=geo.layout(origin,h);bygrid={r['grid']:r for r in rows if r['exists']}
        def centre(r):return x+(r['dc']+h+.5)*cell,y+(h-r['dr']+.5)*cell
        for r in rows:
            xx,yy=centre(r)
            c.setFillColor(white if r['exists'] else HexColor('#E4E7EB'))
            c.setStrokeColor(HexColor('#D1D9DF'));c.rect(xx-cell/2,yy-cell/2,cell,cell,fill=1,stroke=1)
        # Draw exactly the source edges between visible existing grids.
        for g,r in bygrid.items():
            for d in geo.topology.edges[g].values():
                if d in bygrid and g<d:
                    c.setStrokeColor(HexColor('#A5B8C2'));c.setLineWidth(.65)
                    c.line(*centre(r),*centre(bygrid[d]))
        if origin==0:
            for path,color in [([0,3,10],amber),([0,4,10],teal)]:
                c.setStrokeColor(color);c.setLineWidth(2.5)
                for a,b in zip(path,path[1:]):c.line(*centre(bygrid[a]),*centre(bygrid[b]))
        for r in rows:
            xx,yy=centre(r);i=geo.templates[h].index((r['dr'],r['dc']))
            if r['exists']:
                c.setFillColor(teal if r['grid']==origin else navy if r['reachable'] else amber)
                c.circle(xx,yy+3,11,fill=1,stroke=0)
                c.setFillColor(white);c.setFont('Helvetica-Bold',8);c.drawCentredString(xx,yy,f"{r['grid']}")
                c.setFillColor(navy);c.setFont('Helvetica',7);c.drawCentredString(xx,yy-cell*.34,f'R{i+1:02d}')
            else:
                c.setFillColor(muted);c.setFont('Helvetica',7)
                c.drawCentredString(xx,yy+3,'outside' if r['reason']=='OUTSIDE_RASTER' else 'unused')
                c.drawCentredString(xx,yy-8,f'R{i+1:02d}')
        c.setLineWidth(1)

    header(3,'Actual raster, graph edges and path decisions',
           '142 valid grids / 16 x 16 raster / 958 directed links. Diagrams are static topology, not simulated trajectories.')
    text(42,470,330,'<b>Boundary example: Grid 0, two-hop region</b><br/>Grid 0 is raster (0,9); Grid 10 is (2,10).',10)
    actual(0,2,45,165,49)
    text(397,470,395,'<b>Grid 61, three-hop region</b><br/>All existing cells and graph edges within the displayed region.',10)
    actual(61,3,407,130,40)
    text(45,143,325,'Teal: 0 &rarr; 4 &rarr; 10 (SE, S).<br/>Amber: 0 &rarr; 3 &rarr; 10 (S, SE).<br/>Both: 2 edges and 7,242.641 m.',9)
    text(705,415,100,'<b>Legend</b><br/>Circle: actual GridID<br/><br/>Rxx: relative reference<br/><br/>Grey line: existing link<br/><br/>Grey cell: no grid<br/><br/>Amber node: not reachable in budget',8)
    text(397,108,395,'<b>No silent tie selection:</b> strict mode rejects multiple shortest paths. The historical lexicographic option selects SE,S only when explicitly requested as a historical candidate. An external full path table may specify the other route, subject to validation.',9)
    text(45,64,740,'<b>Source:</b> frozen spatial_3km_jan_mar_2026 raster, lookup and neighbour map; hashes in provenance.json. Physical spacing is 3 km (diagonals 3 sqrt(2) km). Causal price support is a separate mask and is not asserted by these diagrams.',8)
    c.save()
    import pymupdf
    pdf=pymupdf.open(OUT/'numbered_grid_reference.pdf')
    assert len(pdf)==3
    RENDER.mkdir(parents=True,exist_ok=True)
    render_hashes={}
    for i,page in enumerate(pdf):
        p=RENDER/f'page-{i+1}.png';page.get_pixmap(matrix=pymupdf.Matrix(1.5,1.5)).save(p)
        render_hashes[str(p)]=sha(p)
    return dict(pages=len(pdf),renderer='PyMuPDF; system Poppler unavailable',render_scale=1.5,
                rendered_pages=render_hashes,pdf_sha256=sha(OUT/'numbered_grid_reference.pdf'),
                visual_inspection='PENDING',publication_dependencies=str(DEPENDENCIES))


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    previous=json.loads((PREV/'provenance.json').read_text())
    old=dict(previous['source_sha256'])
    # Preserve the prior static candidate implementation and all published artifacts.
    for p in ['src/routing_study/multihop_candidate.py','tests/test_recording18_multihop_geometry.py','scripts/validate_recording18_multihop.py']:
        old[p]=previous['new_implementation_sha256'][p]
    for p in PREV.iterdir():
        if p.is_file():old[str(p.relative_to(ROOT))]=sha(p)
    seed=ROOT/'results_v2/routing_policy/recording_18_seed_replication_v1'
    for arm in ['R1','R2']:
        p=seed/arm/'final_validation.json';v=json.loads(p.read_text());old[str(p.relative_to(ROOT))]=sha(p)
        cp=seed/arm/'checkpoints'/v['checkpoint']['file'];old[str(cp.relative_to(ROOT))]=v['checkpoint']['sha256']
    for p,h in old.items():
        if sha(ROOT/p)!=h:raise ValueError('Historical source identity mismatch: '+p)
    geo=actual_geometry()
    tests=['tests.test_recording18_multihop_dimensions']+json.loads((PREV/'tests.json').read_text())['selected']
    loader=unittest.TestLoader();stream=io.StringIO()
    result=unittest.TextTestRunner(stream=stream,verbosity=2).run(unittest.TestSuite(loader.loadTestsFromName(n) for n in tests))
    (OUT/'tests.log').write_text(stream.getvalue())
    write('tests.json',dict(tests_run=result.testsRun,failures=len(result.failures),errors=len(result.errors),selected=tests,
                           scope='Static geometry/utility/interface regression only; no learner, optimizer, inference, runtime or worker tests'))
    if not result.wasSuccessful():raise ValueError('Static tests failed')
    contract=dict(version=VERSION,status='DIMENSIONS_SELECTED_OFFSETS_AND_PATHS_PENDING',
        authority='Explicit user scientific decision in this task, 21 December 2026',
        position_counts={'1hop':9,'2hop':18,'3hop':27},input_dimensions={'1hop':18,'2hop':36,'3hop':54},
        networks={str(h):architecture(h) for h in (1,2,3)},
        feature_order='For each explicitly ordered position: raw mean USD, raw population SD ddof0 USD; normalized model pairs preserve this order',
        private_preference_in_public_state=False,output_actions=list(ACTIONS),
        onehop_ordered_offsets=OFFSETS,twohop_ordered_offsets=None,threehop_ordered_offsets=None,
        historical_50d_98d_substitution=False,automatic_subset_selection=False,
        representation='raw missing pairs NaN; fixed zero-encoded model slots plus separate mandatory observation/geometry masks',
        physical_support='Nine physical actions computed independently of represented offset order; target AND executed first-hop causal support',
        input_normalization='Reuse frozen PriceSnapshot/FrozenScale interfaces; no fitting, clipping or quantization. Future higher-hop normalization protocol still requires explicit binding.',
        path_rules_available=['UNIQUE_SHORTEST_ONLY (reject ties)','HISTORICAL_FEWEST_EDGES_LEXICOGRAPHIC (explicit opt-in, not new approval)',
                              'EXPLICIT_GRAPH_PATHS (full origin/target path entries, all edges checked)'],
        approved_higherhop_path_rule=None,approved_target_tie_rule=None,
        utility='Original raw U1 = 1-Phi((Pmin-mean)/max(population_sd,1e-6)); no U2/U3 or cost',
        onehop_history='North-first deterministic labels unchanged; master left-first discrepancy and historical 5720 tie-sensitive labels retained',
        training_authorized=False,model_constructed=False,
        remaining=['Exact ordered 18 offsets','Exact ordered 27 offsets','Origin/immediate-neighbour inclusion',
                   'First-hop path objective and equal-path ties','Target-utility tie priority','Boundary/missing-price and normalization binding'])
    contract['fingerprint']=fingerprint(contract)
    write('dimension_contract.json',contract)
    offsets=[]
    for h in (2,3):
        for i,(r,c) in enumerate(geo.templates[h]):
            offsets.append(dict(region_hops=h,reference=f'R{i+1:02d}',relative_row=r,relative_column=c,
                                centre_distance_m=geo.cell_size_m*np.hypot(r,c),
                                immediate_direction=ACTIONS[i] if i<9 else '',selected=False))
    csv_write('spatial_reference_cells.csv',offsets)
    spatial=ROOT/'data/processed/spatial_3km_jan_mar_2026'
    edges=pd.read_parquet(spatial/'neighbour_map.parquet')
    csv_write('grid_connectivity.csv',edges.to_dict('records'))
    validation=dict(status='PASS_STATIC_CONFIGURABLE_BUILDERS',tests=result.testsRun,
        dimensions={str(h):architecture(h)['input'] for h in (1,2,3)},actual_grid_count=142,
        fixture_origin_hop_cases=426,fixture_note='Hand-authored unit-test permutations only. No 18/27 research offsets proposed, selected or inferred.',
        strict_rejection=['Missing offsets','Wrong count including 25/49 substitution','Duplicates','Noninteger/out-of-radius offsets',
                          'Missing path rule','Ambiguous shortest paths in strict mode','Missing/invalid explicit paths','Unspecified utility tie priority'],
        preserved_interfaces=['PriceSnapshot','FrozenScale','CandidateGeometry','historical public_state','raw u1'],
        separate_physical_action_masks=True,private_pmin_not_in_state=True,
        model_construction=False,training=False,inference=False,simulation=False,
        actual_grid0_grid10=dict(historical_path=[0,4,10],alternative_path=[0,3,10],strict_mode='AMBIGUOUS_SHORTEST_PATH',
                                chosen_for_new_study=None),source_hashes_unchanged=True)
    write('configurable_builder_validation.json',validation)
    (OUT/'README.md').write_text(readme(result.testsRun))
    (OUT/'spatial_offset_selection.md').write_text(selection())
    qa=make_pdf(geo);write('pdf_validation.json',qa)
    for p,h in old.items():
        if sha(ROOT/p)!=h:raise ValueError('Historical source changed: '+p)
    new=['src/routing_study/multihop_dimensions.py','tests/test_recording18_multihop_dimensions.py','scripts/validate_recording18_dimensions.py']
    write('provenance.json',dict(version=VERSION,source_sha256=old,source_hashes_unchanged=len(old),
        new_source_sha256={p:sha(ROOT/p) for p in new},geometry_identity=geo.identity,dimension_contract_fingerprint=contract['fingerprint'],
        historical_checkpoint_files_hashed_only=[p for p in old if p.endswith('.pkl.gz')],
        local_authorities='Four actual DOCX files and verified static candidate sources from prior provenance; all checked unchanged. Current user selects dimensions only.',
        source_limitations='Reuse frozen raster with historical Jan-Mar lineage; no underlying March trip labels opened. Causal price timing retains existing availability assumptions.',
        git_head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        publication_dependencies=str(DEPENDENCIES),scientific_environment_modified=False,
        reproduce='PYTHONDONTWRITEBYTECODE=1 TF_CPP_MIN_LOG_LEVEL=3 python scripts/validate_recording18_dimensions.py'))
    write('final_validation.json',dict(status='PENDING_DOCUMENT_CHECKS'))
    links=[]
    for doc in ['README.md','spatial_offset_selection.md']:
        for target in re.findall(r'\]\(([^)]+)\)',(OUT/doc).read_text()):
            if not (OUT/target).exists():raise ValueError('Missing relative link '+target)
            links.append(dict(document=doc,target=target))
    artifacts={p.name:sha(p) for p in OUT.iterdir() if p.is_file() and p.name!='final_validation.json'}
    write('final_validation.json',dict(status='STATIC_VALIDATED_PENDING_VISUAL_QA',tests_passed=result.testsRun,failures=0,
        selected_dimensions=[18,36,54],exact_higherhop_offsets_frozen=False,training_authorized=False,
        source_hashes_unchanged=len(old),historical_checkpoints_hash_verified=5,
        links_checked=len(links),links=links,pdf_pages=3,artifacts=artifacts,
        training=False,inference=False,simulation=False,protected_label_access=False,integrated_md3_modified=False))
    print(json.dumps(dict(status='STATIC_VALIDATED_PENDING_VISUAL_QA',tests=result.testsRun,pages=3,render_directory=str(RENDER))))


def readme(tests):
    return f'''# Recording 18: selected multi-hop dimensions and strict builders

**Dimensions frozen: 18D / 36D / 54D. Configurable static builders validated. Exact higher-hop offsets and path rules remain pending; training is blocked.**

| Hop | Represented positions | Network |
|---|---:|---|
| 1 | 9 | 18 -> 128 -> 64 -> 9 logits |
| 2 | 18 | 36 -> 128 -> 64 -> 9 logits |
| 3 | 27 | 54 -> 128 -> 64 -> 9 logits |

Hidden activations are ReLU; the contract specifies one masked softmax over nine immediate actions. Parameter counts are 11,273 / 13,577 / 15,881. These are static architecture specifications, not constructed or trained models. Each position has raw price mean and population SD (USD), interleaved in the explicitly supplied order. Private Pmin never enters the network input.

## Implementation

[Configurable builders](../../../src/routing_study/multihop_dimensions.py) reuse the verified raster, graph, state encoding, price/normalization interfaces and raw U1. Callers must provide a complete `OffsetSpecification` and `PathRule`. Missing, duplicate, wrong-count or physically out-of-radius offsets fail; no historical 25/49-position layout is substituted or truncated.

The ordered feature positions are independent of the nine physical action indices. Higher-hop callers can explicitly order represented cells without silently reordering actions. The inclusion of origin/all immediate cells is not assumed; it is an outstanding selection decision. Separate immediate-grid price diagnostics support physical masks and first-hop utility but are never appended to the 36D/54D network state. Missing cells/prices retain raw NaN and masked zero-encoded slots, distinct from observed zero statistics.

Path handling is explicit: unique-shortest mode rejects equal paths, historical shortest/lexicographic mode is named opt-in, and an external full-path table is checked edge by edge. No rule is silently approved. Target-utility ties likewise require an explicit policy. Raw U1 uses the existing 1e-6 population-SD safeguard and unquantized prices; target and first-hop utilities remain separate.

## Validation and spatial selection

**{tests} tests passed.** Tests include all 142 grid origins for each fixture radius, 18D/36D/54D sizes, arbitrary explicit feature order, independent masks, physical paths, boundary/missing data, raw utility, private-preference exclusion, deterministic identity and historical regressions. Higher-hop test arrays are intentionally arbitrary **test-only fixtures**, not proposed or approved scientific layouts.

- [Numbered spatial reference PDF](numbered_grid_reference.pdf): complete 25/49 candidate regions, offset coordinates, real-grid connectivity and the Grid 0-to-10 path ambiguity.
- [Exact missing decisions and entry instructions](spatial_offset_selection.md).
- [Dimension contract](dimension_contract.json), [builder validation](configurable_builder_validation.json), [tests](tests.json), [test log](tests.log).
- [Reference-cell CSV](spatial_reference_cells.csv) and [actual graph edges](grid_connectivity.csv). Reference IDs are lookup labels, not selected feature indices or output actions.
- [Provenance](provenance.json), [PDF inspection](pdf_validation.json), [final validation](final_validation.json), [reproduction script](../../../scripts/validate_recording18_dimensions.py).

## Preservation and next step

Historical 50D/98D candidates remain unchanged and serve only as verified geometry infrastructure. E1/E4/E7 and seed42/43 checkpoints are hashed, never loaded. No training, inference, simulation, protected-label access, DP, pricing-DQN or integrated MD3 changes occur. Historical north-first ties and the master left-first discrepancy (5,720 previously identified tie-sensitive labels) are retained.

Next: supply and approve the ordered 18/27 offsets together with first-hop/path-tie, utility-tie, boundary and normalization rules. Then bind that complete contract to future input/checkpoint compatibility gates. Selected dimensions alone do not authorize a 500-round experiment.
'''


def selection():
    return '''# Ordered-offset and path decisions still required

The current user decision resolves dimensions: 9/18/27 represented positions and 18D/36D/54D inputs. It does not identify exact higher-hop positions. The historical geometry decision sheet's dimensional choice is therefore resolved; its remaining spatial/path decisions are not.

## Use the numbered reference

Read the [three-page PDF](numbered_grid_reference.pdf) and [machine-readable reference cells](spatial_reference_cells.csv). R01 denotes origin; R02-R09 denote N, NE, E, SE, S, SW, W, NW. Remaining IDs retain historical radius/row/column reference order. The two-hop region has R01-R25; the three-hop region R01-R49. These complete regions are selection aids, not 50D/98D network alternatives for this task.

Provide an **ordered list** of exactly 18 distinct two-hop pairs and 27 distinct three-hop pairs, or their reference IDs. List order defines `(mean, population SD)` feature order. Do not repeat, pad, round or automatically truncate cells. Specify whether origin and all immediate neighbours must be represented. The builder intentionally does not guess this requirement for higher hops.

No proposed 18/27-position subset is supplied: the local documents provide no scientific rationale for one specific subset. Arbitrary fixtures in the tests validate the parameterized interface only and must not become a research selection.

## Rules needing explicit evidence or approval

| Field | Current state | Required decision |
|---|---|---|
| Dimensions / architecture | SELECTED | 18/36/54 -> 128 -> 64 -> 9; no further dimension approval needed |
| Ordered two-hop set | MISSING | 18 distinct `(dr,dc)` pairs, order and source |
| Ordered three-hop set | MISSING | 27 distinct pairs, order and source |
| Origin / immediate-cell inclusion | UNSPECIFIED | State explicit inclusion or exclusion policy |
| First-hop mapping | CONFIGURABLE, NOT APPROVED | Path objective or explicit origin-target action-path table |
| Equal-path ties | UNRESOLVED | Strict rejection until an approved deterministic rule is supplied |
| Target-utility ties | Historical rule preserved; new contract unbound | Approve exact raw-U1 priority; no random or rounded ties introduced |
| Boundary / price support | Existing utilities reused | Bind masks, missing encoding and target/first-hop support to new contract |
| Normalization | Existing frozen interface reused | Bind training-source scales; no automatic new fit or clipping |

For Grid 0 at raster `(0,9)` and Grid 10 at `(2,10)`, two equal two-edge routes exist: `[SE,S]` via Grid 4 and `[S,SE]` via Grid 3. Historical shortest-edge/lexicographic selection uses `[SE,S]`. The new strict unique-shortest mode raises `AMBIGUOUS_SHORTEST_PATH`; explicit-table mode can accept either physically valid route only when supplied. Neither is adopted as a newly approved path by this package. Target and executed first-hop prices must both be supported; support does not silently reroute a target.

Grid identifiers are lookup keys, not coordinate arithmetic. Rows increase south and columns east. The frozen 16x16 raster has 142 valid cells, 114 unused cells and 958 directed links. Existing cells can still be unreachable within a given graph-hop budget. Graph paths may traverse valid intermediate cells not represented in the selected input; whether such traversal requires additional observation constraints must be stated when approving the rule.

## Source reconciliation

The actual local combined master, Recording 17 Equation (19) guide, final six-decision DOCX and updated Recording 18 meeting guidance remain hash-identical to the preceding source audit. They establish interleaved mean/population-SD inputs, immediate physical actions, the 9/18/27 counts and the unresolved exact offsets. The current user instruction is the authority selecting those dimensions and 128/64 hidden widths.

Public features remain population SD, not master Eq6 EWMA absolute deviation. Source price availability and frozen normalization retain their documented research assumptions. Existing spatial metadata has historical Jan-Mar lineage; this task reads topology only and does not claim a newly fitted prospective January-only geometry.

The active action order stays STAY,N,NE,E,SE,S,SW,W,NW. Master left-first numbering is a separate documented discrepancy. The 5,720 tie-sensitive historical labels are not regenerated, and a reference-ID order is never treated as a replacement action/tie order.

## Next implementation gate

Once ordered offsets and path/tie rules are explicitly approved, create a source-bound complete contract and enforce it at future data/checkpoint boundaries. Keep training blocked until that contract is frozen. No default higher-hop selection or launch configuration is produced here.
'''


def finalize_visual_qa():
    # Call only after inspecting all rendered PNGs. Does not rerun scientific tests.
    qa=json.loads((OUT/'pdf_validation.json').read_text())
    assert sha(OUT/'numbered_grid_reference.pdf')==qa['pdf_sha256']
    for p,h in qa['rendered_pages'].items():assert sha(p)==h
    qa.update(visual_inspection='PASS',pages_visually_inspected=[1,2,3],
              findings='All three rendered pages inspected: labels, coordinates, diagrams, source notes and page boundaries legible; no clipping or overlap.')
    write('pdf_validation.json',qa)
    v=json.loads((OUT/'final_validation.json').read_text())
    assert v['tests_passed']>0 and v['failures']==0
    provenance=json.loads((OUT/'provenance.json').read_text())
    for p,h in {**provenance['source_sha256'],**provenance['new_source_sha256']}.items():assert sha(ROOT/p)==h
    v['status']='DIMENSIONS_FROZEN_CONFIGURABLE_BUILDERS_VALIDATED'
    v['visual_qa']='PASS'
    v['artifacts']={p.name:sha(p) for p in OUT.iterdir() if p.is_file() and p.name!='final_validation.json'}
    write('final_validation.json',v)
    print(json.dumps(dict(status=v['status'],tests=v['tests_passed'],links=v['links_checked'],sources=v['source_hashes_unchanged'])))


if __name__=='__main__':
    if sys.argv[1:]==['--finalize-visual-qa']:finalize_visual_qa()
    elif not sys.argv[1:]:main()
    else:raise SystemExit('Only --finalize-visual-qa is supported')
