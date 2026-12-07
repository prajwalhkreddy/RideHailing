"""Lossless per-slot review evidence, opt-in and separate from scientific policy."""
import gzip,json,os
from collections import Counter
from pathlib import Path
from contextlib import contextmanager
import numpy as np
import pandas as pd
from src.simulation.diagnostic_capture import packed,digest,file_hash,durable,syncdir,observer
from src.simulation import historical_request_replay as replay

VERSION='CORRECTED_MD3_COMPLETE_REVIEW_EVIDENCE_V1'
BUDGET=2*1024**3

def allocated(root):
    return sum(max(p.stat().st_size,p.stat().st_blocks*512) for p in Path(root).rglob('*') if p.is_file())

def budget(root,extra=0):
    n=sum(allocated(Path(root)/d) for d in ['review','diagnostics'])
    n+=sum(allocated(p) for p in Path(root).glob("aborted_*/.stage_*"))
    if n+extra>BUDGET:raise RuntimeError('Combined review/diagnostic 2 GiB budget exceeded; approval required')
    return n

@contextmanager
def capture(r):
    """Observe actual calls. Restore all hooks even on error; never sample again."""
    cap=observer(r)
    if cap is None:raise ValueError('Diagnostic capture required')
    data=dict(transitions=[],source=None,routing=np.zeros((142,9),dtype=np.int64),epsilon=float(r.learner.epsilon),ev_energy_start_kwh=sum(v.energy_level for v in r.engine.fleet.vehicles if v.is_ev))
    original_store=r.learner.store;original_read=replay.read_slot;original_route=cap.routing
    def store(*a,**kw):
        original_store(*a,**kw)
        data['transitions'].append((r.learner.identities[-1],r.learner.replay[-1]))
    def read(slot,*,utc_mode=False):
        actual=original_read(slot,utc_mode=utc_mode)
        t=replay._time(slot,utc_mode);end=t+pd.Timedelta(minutes=30)
        if utc_mode:t=t.tz_convert('America/New_York').tz_localize(None);end=end.tz_convert('America/New_York').tz_localize(None)
        full=pd.read_parquet(replay.SOURCE,filters=[('tpep_pickup_datetime','>=',t),('tpep_pickup_datetime','<',end)])
        pd.testing.assert_frame_equal(full[replay.COLUMNS],actual)
        if data['source'] is not None:raise ValueError('Multiple source reads in one slot')
        data['source']=full
        return actual
    def route(e,v,decision):
        data['routing'][v.current_grid,decision.action_index]+=1
        return original_route(e,v,decision)
    r.learner.store=store;replay.read_slot=read;cap.routing=route
    try:yield data
    finally:
        del r.learner.store;replay.read_slot=original_read;del cap.routing


def stage(root,r,rows,data,updates,identity):
    root=Path(root);seq=r.episode_offset+r.slots;key=f'{seq:06d}'
    budget(root,extra=len(data['source'])*8192+len(data['transitions'])*320+4*1024**2)
    folder=root/'review'/('.stage_'+key);folder.mkdir(parents=True,exist_ok=False,mode=0o700)
    public=json.loads((root/'diagnostics'/('.stage_'+key)/'public.json').read_text())
    source=data['source'].copy()
    report=r.demand_audit[-1]
    if report and (len(source)!=report['source_rows'] or len(rows)!=report['eligible_rows']):raise ValueError('Runtime/source population mismatch')
    ids=source.source_file_month.astype('int64')*10**12+source.source_prepared_row.astype('int64')
    if ids.duplicated().any():raise ValueError('Duplicate original identities')
    eligible={int(x['source_trip_id']):i for i,x in enumerate(rows)}
    if len(eligible)!=len(rows) or not set(eligible).issubset(set(ids)):raise ValueError('Passenger/source identity mismatch')
    civil={int(x['source_trip_id']):x for x in r.demand_audit[-1].get('civil_timestamp_exclusions',[])}
    reasons=[]
    for i,x in source.iterrows():
        sid=int(ids.loc[i])
        if sid in eligible:reasons.append(None);continue
        if sid in civil:reasons.append(json.dumps(civil[sid]['exclusion_reasons'],sort_keys=True));continue
        why=[]
        for f in ['trip_distance','fare_amount']:
            if not np.isfinite(x[f]) or x[f]<0:why.append('INVALID_'+f.upper())
        try:
            times=[pd.Timestamp(x[f]).tz_localize('America/New_York',ambiguous='raise',nonexistent='raise') if pd.Timestamp(x[f]).tzinfo is None else pd.Timestamp(x[f]) for f in ['tpep_pickup_datetime','tpep_dropoff_datetime']]
            duration=(times[1].tz_convert('UTC')-times[0].tz_convert('UTC')).total_seconds()
            if not np.isfinite(duration) or duration<=0:why.append('INVALID_TRIP_DURATION')
        except Exception as exc:raise ValueError('Civil exclusion missing authoritative audit') from exc
        if not why:raise ValueError('Unexplained excluded source row')
        reasons.append('|'.join(why))
    source['source_trip_id']=ids;source['source_order']=np.arange(len(source));source['eligible_order']=[eligible.get(int(x)) for x in ids]
    source['eligible']=[int(x) in eligible for x in ids];source['exclusion_reason']=reasons
    source['distance_km']=source.trip_distance*1.609344
    source.to_parquet(folder/'source.parquet',index=False,compression='zstd')
    durable(folder/'passengers.jsonl.gz',gzip.compress(b''.join(packed(x)+b'\n' for x in rows),mtime=0),private=True)
    ts=data['transitions']
    if len(ts)!=len(r.states) or len({tuple(i[1:]) for i,_ in ts})!=len(r.states):raise ValueError('Incomplete transition universe')
    if {tuple(i[1:]) for i,_ in ts}!=set(r.states):raise ValueError('Transition context mismatch')
    values=[v for _,v in ts];actions=np.asarray([v[1] for v in values],dtype=np.int64)
    factors=np.asarray(r.provider.contract['actions'])[actions]
    np.savez_compressed(folder/'transitions.npz',state=np.stack([v[0] for v in values]),action=actions,reward=np.asarray([v[2] for v in values]),next_state=np.stack([v[3] for v in values]),terminal=np.asarray([v[4] for v in values]),mask=np.stack([v[5] for v in values]),next_mask=np.stack([v[6] for v in values]),od=np.asarray([i[1:] for i,_ in ts],dtype=np.int64),factor=factors,offered_fare=factors*r.provider.contract['P_base'])
    raw=Counter(int(g) for g in source.PUGridID if pd.notna(g));demand=Counter(x['origin_grid'] for x in rows)
    starts={x['grid']:x for x in public['supply_start']};ends={x['grid']:x for x in public['supply_end']}
    grid=[]
    forecast=public['forecast']['predicted_demand_by_grid']
    for g in range(142):
        inflow=sum(x['count'] for x in public['grid_flows'] if x['to_grid']==g and x['from_grid']!=g)
        outflow=sum(x['count'] for x in public['grid_flows'] if x['from_grid']==g and x['to_grid']!=g)
        grid.append(dict(grid=g,predicted_demand=forecast[str(g)] if isinstance(forecast,dict) else forecast[g],source_pickups=raw[g],realized_eligible_demand=demand[g],eligible_request_demand=demand[g],start=starts[g],end=ends[g],inflow=inflow,outflow=outflow,dispatches=sum(x['origin_grid']==g and x['dispatch_outcome']=='ACCEPTED_AND_ASSIGNED' for x in rows),completion_count=sum(x['count'] for x in public['events'] if x['grid']==g and x['event']=='trip_completion'),events=[x for x in public['events'] if x['grid']==g],idle_minus_eligible=starts[g]['idle_available']-demand[g],routing_actions9=data['routing'][g]))
    durable(folder/'grids.json.gz',gzip.compress(packed(grid),mtime=0))
    learning=dict(updates=updates,replay_size=len(r.learner.replay),replay_positive_rewards=sum(v[2]>0 for v in r.learner.replay),replay_terminal=sum(v[4] for v in r.learner.replay),pricing_updates_total=r.learner.training_steps,reset=getattr(r,'reset_evidence',None),boundary_censoring=dict(passengers=len(r.engine.passengers),charging=len(r.engine.charging.vehicle_station),missions=len(r.engine.missions)) if r.slots==16 else None)
    if 'ev_energy_start_kwh' in data:
        end_energy=sum(v.energy_level for v in r.engine.fleet.vehicles if v.is_ev)
        added=public['summary']['energy_added_kwh']
        consumed=data['ev_energy_start_kwh']+added-end_energy
        if not np.isfinite([end_energy,added,consumed]).all() or consumed< -1e-8:raise ValueError('EV energy accounting')
        learning['ev_energy_accounting']=dict(start_kwh=data['ev_energy_start_kwh'],end_kwh=end_energy,charging_added_kwh=added,consumed_kwh=consumed,safety='Canonical runtime reserve/charging/fleet guards passed; no guard bypass')
    durable(folder/'learning.json',packed(learning))
    manifest=dict(version=VERSION,identity=identity,sequence=seq,episode=r.episode_offset//16+1,slot=r.slots,start=public['meta']['start_utc'],end=public['meta']['end_utc'],exploration_mode='epsilon_greedy',epsilon_at_slot_start=data['epsilon'],exploration_branch_per_context='NOT_RECORDED',source_rows=len(source),eligible=len(rows),excluded=len(source)-len(rows),contexts=len(ts),passenger_order_hash=digest(rows),diagnostic_public_hash=file_hash(root/'diagnostics'/('.stage_'+key)/'public.json'),components={p.name:file_hash(p) for p in folder.iterdir() if p.is_file()})
    durable(folder/'manifest.json',packed(manifest));validate(folder)
    for p in folder.iterdir():
        os.chmod(p,0o600)
        with p.open('rb') as f:os.fsync(f.fileno())
    syncdir(folder);budget(root)
    return file_hash(folder/'manifest.json')


def validate(folder):
    folder=Path(folder);m=json.loads((folder/'manifest.json').read_text())
    if m['version']!=VERSION or not 1<=m['sequence']<=32 or (m['episode']-1)*16+m['slot']!=m['sequence']:raise ValueError('Review horizon/schema')
    if set(m['components'])!={'source.parquet','passengers.jsonl.gz','transitions.npz','grids.json.gz','learning.json'}:raise ValueError('Missing review evidence family')
    for name,h in m['components'].items():
        if Path(name).name!=name or file_hash(folder/name)!=h:raise ValueError('Review component integrity')
    with gzip.open(folder/'passengers.jsonl.gz','rt') as f:rows=[json.loads(x) for x in f]
    source=pd.read_parquet(folder/'source.parquet')
    if len(source)!=m['source_rows'] or len(rows)!=m['eligible'] or m['source_rows']!=m['eligible']+m['excluded']:raise ValueError('Population mismatch')
    if source.source_trip_id.duplicated().any() or list(source.source_order)!=list(range(len(source))):raise ValueError('Source identity/order')
    eligible=source[source.eligible].sort_values('eligible_order')
    if list(eligible.source_trip_id)!=[int(x['source_trip_id']) for x in rows] or source.loc[~source.eligible,'exclusion_reason'].isna().any() or digest(rows)!=m['passenger_order_hash']:raise ValueError('Passenger identity/order/exclusion')
    for x in rows:
        if x['accepted']!=(x['P_offer']<=x['P_max']) or not np.isclose(x['P_offer'],x['factor']*x['P_base'],rtol=1e-13) or x['reward_contribution']!=(x['P_offer'] if x['dispatch_outcome']=='ACCEPTED_AND_ASSIGNED' else 0):raise ValueError('Passenger accounting')
    with np.load(folder/'transitions.npz',allow_pickle=False) as z:
        n=m['contexts']
        if z['state'].shape!=(n,18) or z['next_state'].shape!=(n,18) or z['mask'].shape!=(n,7) or z['next_mask'].shape!=(n,7) or z['od'].shape!=(n,3):raise ValueError('Transition shapes')
        if any(not np.isfinite(z[k]).all() for k in z.files):raise ValueError('Nonfinite transitions')
        if len(set(map(tuple,z['od'])))!=n or not z['mask'][np.arange(n),z['action']].all() or not (z['terminal']==(m['slot']==16)).all():raise ValueError('Transition masks/terminal/identity')
        totals=Counter()
        for x in rows:
            if not x['is_fallback']:totals[tuple(x['od_context'])]+=x['reward_contribution']
        if any(not np.isclose(z['reward'][i],totals[tuple(k)],rtol=1e-12,atol=1e-10) for i,k in enumerate(z['od'])):raise ValueError('Transition reward reconciliation')
    grids=json.loads(gzip.decompress((folder/'grids.json.gz').read_bytes()))
    if len(grids)!=142 or {x['grid'] for x in grids}!=set(range(142)) or sum(x['eligible_request_demand'] for x in grids)!=len(rows):raise ValueError('Grid coverage')
    return m
