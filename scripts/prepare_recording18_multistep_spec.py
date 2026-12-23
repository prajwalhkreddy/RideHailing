"""Static source/timing/support checks only: no policy, teacher or vehicle execution."""
from pathlib import Path
import hashlib
import json
import math
import sys
from zipfile import ZipFile
from xml.etree import ElementTree as ET

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.routing_study.core import Topology, fingerprint
from src.routing_study.multihop_candidate import CandidateGeometry, historical_templates
from src.simulation.master_od_contract import arrival_slot

BASE = ROOT/'results_v2/routing_policy'
PRIOR = ROOT/'results_v2/publication/recording_18_three_hop_comparison_v1'
OUT = BASE/'recording_18_multistep_evaluation_spec_v1'
START = pd.Timestamp('2026-02-16T05:00:00Z')
END = pd.Timestamp('2026-03-01T05:00:00Z')
ARMS = {'18D':BASE/'recording_17_eq19_routing_v1/e7_normalized_capacity_128_64_v1',
        '36D':BASE/'recording_18_multihop_36d_campaign_v1',
        '54D':BASE/'recording_18_multihop_54d_campaign_v1'}


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()


def read(path):return json.loads(Path(path).read_text())
def write(path,value):Path(path).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')


def instant(value):
    t=pd.Timestamp(value)
    if pd.isna(t) or t.tz is None:raise ValueError('Explicit aware event timestamp required')
    return t.tz_convert('UTC')


def development_time(value):
    t=instant(value)
    if not START<=t<END:raise ValueError('Outside original February development boundary')
    return t


def exact_snapshot(times,cutoffs,event):
    """No interpolation, forward fill, nearest/ceiling lookup or fabricated observation."""
    t=development_time(event)
    times=pd.DatetimeIndex([instant(x) for x in times])
    cutoffs=pd.DatetimeIndex([instant(x) for x in cutoffs])
    if len(times)!=len(cutoffs) or times.has_duplicates:raise ValueError('Invalid snapshot index')
    indices=np.flatnonzero(times==t)
    if len(indices)!=1:raise ValueError('EXACT_DECISION_SNAPSHOT_UNAVAILABLE')
    index=int(indices[0])
    if cutoffs[index]>t:raise ValueError('Future observation cutoff')
    return index


def edge_schedule(edges,origin,action,destination,start,*,speed_kmph,interval_minutes):
    """Validate one edge and calculate timestamps; never move a vehicle or choose an action."""
    t=development_time(start)
    if t!=t.floor('30min'):raise ValueError('Proposed action start requires an exact half-hour boundary')
    if not math.isfinite(speed_kmph) or speed_kmph<=0 or not math.isfinite(interval_minutes) or interval_minutes<=0:
        raise ValueError('Explicit positive source timing parameters required')
    if origin not in edges or type(action) is not int or not 0<=action<9:
        raise ValueError('Unknown origin/action')
    if action==0:
        if destination!=origin:raise ValueError('STAY cannot move')
        distance=0.
    else:
        if action not in edges[origin] or edges[origin][action][0]!=destination:
            raise ValueError('Not an immediate physical graph edge')
        distance=float(edges[origin][action][1])
        if not math.isfinite(distance) or distance<=0:raise ValueError('Invalid edge distance')
    duration=distance/1000/speed_kmph*60
    if duration>interval_minutes:raise ValueError('Travel exceeds proposed action interval')
    arrival,_=arrival_slot(t,duration)
    next_decision=development_time(t+pd.Timedelta(minutes=interval_minutes))
    return dict(distance_m=distance,physical_travel_minutes=duration,
                residual_hold_minutes=interval_minutes-duration,physical_arrival=arrival,
                next_decision=next_decision,action_interval_minutes=interval_minutes)


def reachable_prefixes(edges,origin,horizon=3):
    """Graph sets only, including STAY; not a policy trajectory or rollout."""
    if origin not in edges or horizon not in (1,2,3):raise ValueError('Unknown origin/horizon')
    reached={origin};out=[]
    for _ in range(horizon):
        reached=reached|{dest for g in reached for dest in edges[g].values()}
        out.append(frozenset(reached))
    return out


def support_envelope(edges,origin,supports):
    if len(supports)!=3:raise ValueError('Exactly three source support snapshots required')
    missing=[]
    for vertices,support in zip(reachable_prefixes(edges,origin),supports):
        missing.append(tuple(sorted(g for g in vertices if not support.get(g,False))))
    return not any(missing),missing


def assert_execution_approved(contract):
    if contract.get('status')!='APPROVED' or not contract.get('execution_authorized') or contract.get('pending_decisions'):
        raise ValueError('SPECIFICATION_ONLY: explicit approval and execution authorization required')


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    sources={}
    def track(p,expected=None):
        digest=sha(p)
        if expected is not None and digest!=expected:raise ValueError(f'Source mismatch: {p}')
        sources[str(Path(p).relative_to(ROOT))]=digest
        return p
    old=read(track(PRIOR/'final_validation.json'))
    for name in ('future_multistep_evaluation_protocol.md','causal_source_availability.json','tables/future_price_availability.csv','provenance.json'):
        track(PRIOR/name,old['artifacts'][name])
    previous_sources=read(PRIOR/'provenance.json')['source_hashes']
    config=yaml.safe_load(track(ROOT/'config/config.yaml').read_text())
    speed=float(config['routing']['speed_kmph']);interval=float(config['simulation']['main_slot_minutes'])
    assert speed==15. and interval==30. and config['simulation']['mini_slot_minutes']==2
    membership=read(track(BASE/'recording_18_multihop_contract_v1/scientific_contract.json'))
    track(ROOT/membership['normalization']['source'],membership['normalization']['sha256'])
    arm_ids={}
    for name,folder in ARMS.items():
        final=read(track(folder/'final_validation.json',previous_sources[str((folder/'final_validation.json').relative_to(ROOT))]))
        assert final.get('rounds',final.get('completed_rounds'))==500
        file='frozen_experiment_contract.json' if name=='18D' else 'approved_contract.json'
        c=read(track(folder/file,previous_sources.get(str((folder/file).relative_to(ROOT)))))
        if name!='18D':assert c['status']=='APPROVED'
        s=c.get('specification',c)
        pointer=folder/'checkpoints/current.json'
        checkpoint=read(track(pointer,previous_sources[str(pointer.relative_to(ROOT))]))
        assert checkpoint['round']==500
        track(folder/'checkpoints'/checkpoint['file'],checkpoint['sha256'])
        arm_ids[name]=dict(scientific_identity=final.get('identity',final.get('scientific_fingerprint')),
                          checkpoint_sha256=checkpoint['sha256'],contract_path=str((folder/file).relative_to(ROOT)),
                          contract_sha256=sha(folder/file),dimension=int(name[:-1]),hidden=[128,64],actions=9,
                          teacher_rule=s.get('teacher_rule','Historical one-hop raw U1; north-first action ties'))
    spatial=ROOT/'data/processed/spatial_3km_jan_mar_2026'
    oldgeo=read(track(BASE/'recording_18_multihop_geometry_v1/provenance.json'))
    for f in ('neighbour_map.parquet','grid_raster_mapping.parquet','grid_metadata.json'):
        path=spatial/f;track(path,oldgeo['source_sha256'][str(path.relative_to(ROOT))])
    neighbours=pd.read_parquet(spatial/'neighbour_map.parquet')
    raster=pd.read_parquet(spatial/'grid_raster_mapping.parquet')
    top=Topology(neighbours,sorted(raster.loc[raster.ValidMask,'GridID'].astype(int)))
    geometry=CandidateGeometry(top,raster,shape=(16,16),cell_size_m=3000,templates=historical_templates(top))
    assert geometry.identity==membership['geometry_identity']
    weighted={g:{} for g in top.ids}
    for r in neighbours.itertuples():weighted[int(r.GridID)][int(r.ActionIndex)]=(int(r.NeighbourGridID),float(r.DistanceMeters))
    bundle=ROOT/membership['price_source']['path']
    track(bundle,membership['price_source']['sha256'])
    track(bundle.parent/'bundle_manifest.json')
    support_contract=read(track(bundle.parent/'approved_contract.json'))
    assert support_contract['status']=='ACTIVATED' and support_contract['fingerprint']==membership['support']['source_fingerprint']
    with np.load(bundle,allow_pickle=False) as z:
        times=pd.DatetimeIndex(pd.to_datetime(z['times'].astype(str),utc=True))
        cutoffs=pd.DatetimeIndex(pd.to_datetime(z['observation_cutoffs'].astype(str),utc=True))
        stats=z['statistics'].copy()
    finite=np.isfinite(stats).all(2)
    if not (finite | np.isnan(stats).all(2)).all() or (stats[finite]<0).any():
        raise ValueError('Price pairs must be finite nonnegative or explicitly missing')
    assert times.is_monotonic_increasing and not times.has_duplicates and (cutoffs<=times).all()
    assert set(times.tz_convert('America/New_York').month)=={1,2}
    dev=BASE/'recording_17_eq19_routing_v1/evaluation_recovery_v1/inputs/development_contexts.npz'
    track(dev,'30cfa89c581681f631fa1472848d4dcc7079ff734ace0bed71f75e6fbbb63891')
    with np.load(dev,allow_pickle=False) as z:
        dt=pd.DatetimeIndex(pd.to_datetime(z['times'].astype(str),utc=True));origins=z['origins'].copy();masks=z['masks'].copy()
    assert len(dt)==7384 and masks.any(1).all()
    assert ((dt>=START)&(dt<END)).all()
    unique=dt.unique();lookup={t:i for i,t in enumerate(times)}
    assert len(unique)==52
    edge_rows=[];exact_arrival_matches=0;edge_count=0
    for r in neighbours.itertuples():
        first=None;matches=0
        for t in unique:
            e=edge_schedule(weighted,int(r.GridID),int(r.ActionIndex),int(r.NeighbourGridID),t,speed_kmph=speed,interval_minutes=interval)
            matches+=int(e['physical_arrival'] in lookup)
            assert e['next_decision'] in lookup
            if first is None:first=e
        edge_count+=len(unique);exact_arrival_matches+=matches
        edge_rows.append(dict(origin=int(r.GridID),destination=int(r.NeighbourGridID),action=int(r.ActionIndex),distance_m=float(r.DistanceMeters),
            physical_travel_minutes=first['physical_travel_minutes'],hold_to_next_snapshot_minutes=first['residual_hold_minutes'],
            decision_times=len(unique),exact_physical_arrival_snapshots=matches,next_slot_snapshots=len(unique)))
    pd.DataFrame(edge_rows).to_csv(OUT/'edge_timing_feasibility.csv',index=False)
    coverage=[];cohort=[]
    for t in unique:
        for k in range(4):
            target=t+pd.Timedelta(minutes=k*interval)
            i=exact_snapshot(times,cutoffs,target)
            coverage.append(dict(start_utc=t.isoformat(),prefix=k,decision_utc=target.isoformat(),cutoff_utc=cutoffs[i].isoformat(),
                                 finite_price_grids=int(np.isfinite(stats[i]).all(1).sum()),grids=142))
    pd.DataFrame(coverage).to_csv(OUT/'snapshot_coverage.csv',index=False)
    support_cache={t:[dict(zip(top.ids,np.isfinite(stats[lookup[t+pd.Timedelta(minutes=k*interval)]]).all(1))) for k in (1,2,3)] for t in unique}
    for t,g in zip(dt,origins):
        good,missing=support_envelope(top.edges,int(g),support_cache[t])
        cohort.append(dict(context_id=t.isoformat()+f'|origin={int(g)}',start_utc=t.isoformat(),local_day=t.tz_convert('America/New_York').date().isoformat(),
            origin=int(g),proposed_eligible=good,reason='COMPLETE_THREE_PREFIX_SUPPORT' if good else 'POTENTIAL_REACHABLE_GRID_PRICE_MISSING',
            missing_prefix1=len(missing[0]),missing_prefix2=len(missing[1]),missing_prefix3=len(missing[2])))
    cohort=pd.DataFrame(cohort);cohort.to_csv(OUT/'proposed_common_start_population.csv',index=False)
    day=cohort.groupby('local_day').agg(original=('origin','size'),proposed_eligible=('proposed_eligible','sum')).reset_index()
    day['excluded']=day.original-day.proposed_eligible;day.to_csv(OUT/'proposed_population_by_day.csv',index=False)
    source_code=('src/routing_study/core.py','src/routing_study/multihop_candidate.py','src/routing_study/multihop_dimensions.py',
        'src/routing_study/multihop_contract.py','src/routing_study/recording18_multihop.py','src/routing/operational_interface.py',
        'src/routing/baseline.py','src/simulation/master_od_contract.py','src/simulation/utc_od_state.py',
        'src/simulation/final_production.py','src/fleet/fleet.py','src/fleet/state.py')
    for f in source_code:track(ROOT/f,previous_sources.get(f))
    for f in ('results_v2/simulation/2026-11-17_utc_od_runtime/README.md','results_v2/simulation/2026-11-17_utc_od_runtime/validation.json'):
        track(ROOT/f)
    doc=ROOT/'notebooks/plan/masterdocument/FINAL_COMBINED_MASTER_DOCUMENT_NO_CONTENT_OMITTED.docx';track(doc)
    ns={'w':'http://schemas.openxmlformats.org/wordprocessingml/2006/main'}
    xml=ET.fromstring(ZipFile(doc).read('word/document.xml'))
    paragraphs=[''.join(t.text or '' for t in p.findall('.//w:t',ns)) for p in xml.findall('.//w:p',ns)]
    excerpts={str(i):paragraphs[i] for i in (48,580,727,728,813,815,816)}
    write(OUT/'source_timing_evidence.json',dict(master_path=str(doc.relative_to(ROOT)),paragraph_indices_zero_based=excerpts,
        config=dict(speed_kmph=speed,main_slot_minutes=interval,mini_slot_minutes=2),
        references=dict(physical_duration='src/routing/operational_interface.py:start_next_hop',
                        slot_routing_call='src/simulation/final_production.py:run_slot -> route_idle once per completed slot',
                        idle_elapsed_time='src/fleet/fleet.py:advance_time; src/fleet/state.py:advance_idle_wait',
                        utc='src/simulation/master_od_contract.py:arrival_slot; src/simulation/utc_od_state.py:instant'),
        source_status='15 km/h is an existing project assumption, not a numerical master requirement or observed speed',
        no_recording18_arrival_replanning_timing_approval=True))
    contract=dict(version='RECORDING18_SLOT_SYNCHRONIZED_THREE_ACTION_EVALUATION_PROPOSAL_V1',status='PROPOSED_NOT_APPROVED',execution_authorized=False,
        policies=arm_ids,source_geometry_identity=geometry.identity,price_source_sha256=sha(bundle),
        preference_multipliers=[.5,1.,1.5],preference_counts=[500,250,250],Pbase=22.354198442390455,
        max_actions=3,reported_prefixes=[1,2,3],development_boundary=dict(start_inclusive=START.isoformat(),end_exclusive=END.isoformat()),
        timing=dict(status='PROPOSED_TRANSFER_OF_EXISTING_SIMULATOR_PARAMETERS',speed_kmph=speed,interval_minutes=interval,
            definition='Each action is one immediate edge then residual stationary hold to t+30min; STAY holds for the entire30min',
            travel='DistanceMeters/1000/speed_kmph*60 elapsed minutes',decision='t_k=t_0+k*30 elapsed minutes',
            replanning='After each full action interval, not at sub-slot physical arrival',
            physical_arrival='Record separately; no new decision or U1 measurement at unsupported intermediate timestamp',
            cost_status='Distance/time recorded only; no monetary cost or net-cost claim'),
        snapshots=dict(lookup='Exact decision/evaluation timestamp; observation cutoff<=decision',
            no_interpolation=True,no_forward_fill=True,no_nearest_or_future_snapshots=True,
            missing='Unavailable, never zero or fabricated',latency='Assumed completed-trip availability, not verified publication latency'),
        estimands=dict(A='Greedy masked policy action; re-evaluate current state at each action boundary; historical north-first argmax ties',
            B='Independent native historical teacher selects target/path once at initial causal snapshot for each preference; execute successive path edges; STAY after reaching target',
            B_tie='Maximum full-precision raw U1, fewest edges, lexicographic north-first path; preserve existing one-hop tie rule',
            B_no_retarget_or_reroute=True,B_not_learned_policy=True,B_not_future_optimal_oracle=True),
        outcomes=dict(raw_u1='0.5*erfc((Pmin-raw_mean)/(sqrt(2)*max(raw_population_SD,1e-6)))',
            terminal='T_H=U1(x_H,t_H)',step_average='A_H=(1/H)*sum_{k=1..H} U1(x_k,t_k)',
            exclude_initial=True,measured_at_action_end=True,discount_parameter=None,monetary_cost_parameter=None,
            interpretation='Each U1 is a modeled probability; the arithmetic average is a dimensionless score, not a joint success probability; no cumulative probability'),
        population=dict(status='PROPOSED_CONSERVATIVE_PATH_INDEPENDENT_COMMON_COHORT',original_contexts=7384,
            proposed_eligible=int(cohort.proposed_eligible.sum()),excluded=int((~cohort.proposed_eligible).sum()),
            rule='At every k=1,2,3 require finite nonnegative mean/SD at every grid reachable in <=k physical edges including STAY. Reuse identical retained contexts for all arms, preferences, estimands and prefixes.',
            initial_rule='Original identical nonempty support masks; do not require origin price when a valid departure exists',
            bias='Conservative geographic conditioning on future support availability, not future price values or policy performance; retrospective cohort, not representative of all original contexts or known prospectively',
            membership_sha256=sha(OUT/'proposed_common_start_population.csv')),
        termination=dict(normal='Exactly3 action intervals; report prefixes1/2/3',early_target='B stays for remaining intervals',
            invalid='Fail closed on graph, source, timing, support or nonfinite mismatch; report record and invalidate comparative completion',
            protected='Reject decision/outcome at or beyond February boundary before source access',
            no_pairwise_deletion=True,no_fallback=True,no_auto_experiments=True),
        success=dict(status='PROPOSED_DIRECTIONAL_MODEL_UTILITY_CRITERION',
            primary='For A,36D or54D qualifies as directional modeled-utility improvement vs18D only if both paired mean T3 and A3 are >0 for MIXED and >=0 for each H05/H10/H15, with zero validity failures and identical cohort',
            secondary='Report all three arm pairs at H1/H2/H3 and every group for A and B separately, plus paired A-minus-B within each arm; no substitution of teacher performance for policy performance',
            no_practical_effect_threshold_defined=True,no_seed_robustness=True,no_significance_claim=True,
            temporal_uncertainty='Paired differences first, aggregate by New York calendar day; report equal-context mean plus equal-day mean, SD/IQR/range/sign counts. No independent-context confidence interval.'),
        pending_decisions=['M2_TIMING_TRANSFER','M3_GREEDY_AND_COMMITTED_TEACHER','M6_COMMON_SUPPORT_COHORT','M7_DIRECTIONAL_SUCCESS'],
        inherited_science='Raw U1, Equation19, models, source labels, normalized geometry/action contracts unchanged',
        execution_scope='Specification and static validation only; no rollout runner implemented')
    contract['fingerprint']=fingerprint(contract);write(OUT/'proposed_evaluation_contract.json',contract)
    feb=times[(times>=START)&(times<END)]
    diffs=(feb[1:]-feb[:-1]).total_seconds()/60
    summary=dict(status='STATIC_FEASIBILITY_VALIDATED_APPROVAL_REQUIRED',geographic_grids=142,directed_edges=len(neighbours),
        original_contexts=7384,unique_decision_times=52,source_february_snapshots=len(feb),snapshot_gap_minutes=sorted(set(map(float,diffs))),
        moving_edge_start_pairs=edge_count,exact_arrival_snapshot_pairs=exact_arrival_matches,
        immediate_arrival_replanning='BLOCKED: moving arrivals lack exact source snapshots; no approved positive STAY duration',
        proposed_slot_synchronized_timing='All physical edges finish before next30min boundary; exact snapshots exist for all four prefix times at all52 starts',
        cardinal_minutes=float(3000/1000/speed*60),diagonal_minutes=float(3000*math.sqrt(2)/1000/speed*60),
        proposed_eligible=int(cohort.proposed_eligible.sum()),excluded=int((~cohort.proposed_eligible).sum()),
        exclusion_reason='Potential reachable future grid lacks price support; no policy outputs used',
        finite_price_grid_pairs_at_original_times=int(sum(np.isfinite(stats[lookup[t]]).all(1).sum() for t in unique)),
        original_grid_time_pairs=7384,source_boundary='February local; March1 UTC before05:00 is February28 local',
        teacher_target_path='Independently definable using initial raw utility and approved graph paths; repeated execution and post-target STAY remain proposed',
        simulation=False,inference=False,training=False,new_teacher_labels=False,protected_label_access=False,
        contract_fingerprint=contract['fingerprint'])
    write(OUT/'source_feasibility.json',summary)
    assert all(sha(ROOT/f)==h for f,h in sources.items())
    write(OUT/'provenance.json',dict(source_hashes=sources,source_files_unchanged=True,checkpoints_verified_not_loaded=3,
        script=str(Path(__file__).relative_to(ROOT)),script_sha256=sha(Path(__file__)),contract_fingerprint=contract['fingerprint'],
        approval_authority='Current user request authorizes specification/static tests only; proposed temporal transfer is not execution approval'))
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
