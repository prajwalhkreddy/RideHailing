"""Opt-in external observer. Never serialized in the scientific runtime."""
import copy
import hashlib
import json
import os
import shutil
import weakref
from collections import Counter
from pathlib import Path
import numpy as np
from src.simulation.research_observability import VERSION, STATES, supply_snapshot, verify_supply_flow, ewma_reference

_OBSERVERS = weakref.WeakKeyDictionary()

def observer(obj):
    try:return _OBSERVERS.get(obj)
    except TypeError:return None

def native(x):
    from datetime import datetime, timezone
    if isinstance(x,datetime):
        if x.tzinfo is None:raise ValueError("Diagnostic datetime requires explicit timezone")
        return x.astimezone(timezone.utc).isoformat()
    if isinstance(x, dict): return {str(k): native(v) for k,v in x.items()}
    if isinstance(x, (list,tuple)): return [native(v) for v in x]
    if isinstance(x, np.ndarray): return native(x.tolist())
    if isinstance(x, np.generic): return native(x.item())
    if x is None or isinstance(x,(str,int,float,bool)): return x
    raise TypeError(type(x).__name__)

def packed(x): return json.dumps(native(x),sort_keys=True,allow_nan=False,separators=(',',':')).encode()
def digest(x): return hashlib.sha256(packed(x)).hexdigest()
def file_hash(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()

def durable(path,data,private=False):
    with open(path,'xb') as f:
        os.chmod(path,0o600 if private else 0o644);f.write(data);f.flush();os.fsync(f.fileno())

def syncdir(p):
    fd=os.open(p,os.O_RDONLY)
    try:os.fsync(fd)
    finally:os.close(fd)

def validate_payload(payload):
    required={'meta','forecast','supply_start','supply_end','grid_flows','events','ewma','pricing','summary','private_candidates'}
    if set(payload)!=required:raise ValueError('Diagnostic schema families mismatch')
    for name in ['supply_start','supply_end']:
        rows=payload[name]
        if len(rows)!=142 or {x['grid'] for x in rows}!=set(range(142)):raise ValueError('Supply grid schema mismatch')
        for x in rows:
            if any(not isinstance(x[s],int) or x[s]<0 for s in STATES) or sum(x[s] for s in STATES)!=x['fleet_total']:raise ValueError('Invalid supply counts')
    if sum(x['fleet_total'] for x in payload['supply_start'])!=sum(x['fleet_total'] for x in payload['supply_end']):raise ValueError('Fleet count changed')
    expected={(x['grid'],s):x[s] for x in payload['supply_start'] for s in STATES}
    for x in payload['grid_flows']:
        n=x['count']
        if not isinstance(n,int) or n<0:raise ValueError('Invalid event count')
        expected[x['from_grid'],x['from_state']]-=n;expected[x['to_grid'],x['to_state']]+=n
    if any(expected[x['grid'],s]!=x[s] for x in payload['supply_end'] for s in STATES):raise ValueError('Supply-flow schema mismatch')
    if len(payload['ewma'])!=568 or {(x['grid'],x['equation']) for x in payload['ewma']}!={(g,q) for g in range(142) for q in range(5,9)}:raise ValueError('EWMA grid/equation schema mismatch')
    if len(payload['pricing'])>8 or len(payload['private_candidates'])>556:raise ValueError('Unbounded diagnostic samples')
    for x in payload['pricing']:
        s=np.asarray(x['state18']);n=np.asarray(x['next_state18']);mask=np.asarray(x['mask7'])
        if s.shape!=(18,) or n.shape!=(18,) or mask.shape!=(7,) or not 0<=x['action']<7 or not mask[x['action']] or not np.isfinite([s,n]).all():raise ValueError('Pricing trace schema mismatch')
        if (s[3:12]<0).any() or not np.isclose(s[3:12].sum(),1):raise ValueError('Invalid routing response')
    public={k:v for k,v in payload.items() if k!='private_candidates'}
    forbidden={'price_preference','wait_tolerance_minutes','charging_tolerance_minutes','vehicle_id'}
    def walk(x):
        if isinstance(x,dict):
            if forbidden.intersection(x):raise ValueError('Private fields in public partition')
            for v in x.values():walk(v)
        elif isinstance(x,(list,tuple)):
            for v in x:walk(v)
    walk(public);packed(payload)

class PartitionStore:
    """Checkpoint-first two-phase publish. Missing evidence is a hard error."""
    def __init__(self, root, lineage, budget=2*1024**3):
        self.root=Path(root);self.root.mkdir(parents=True,exist_ok=True,mode=0o700)
        self.lineage=copy.deepcopy(native(lineage));self.identity=digest(self.lineage);self.budget=budget
        path=self.root/'lineage.json'
        if path.exists():
            if json.loads(path.read_text())!=self.lineage:raise ValueError('Diagnostic lineage mismatch')
        else:durable(path,packed(self.lineage))
        self.check_budget(0)
    def size(self):return sum(max(p.stat().st_size,p.stat().st_blocks*512) for p in self.root.rglob('*') if p.is_file())
    def check_budget(self, extra):
        if self.size()+extra>self.budget:raise ValueError('Diagnostic 2 GiB budget exceeded')
        if shutil.disk_usage(self.root).free<extra+64*1024**2:raise ValueError('Insufficient physical diagnostic disk space')
    def stage(self,key,payload):
        if not key or any(c not in '0123456789_' for c in key):raise ValueError('Invalid partition identity')
        p=self.root/('.stage_'+key)
        if p.exists() or (self.root/key).exists():raise ValueError('Duplicate or unresolved diagnostic slot')
        validate_payload(native(payload))
        if int(key)!=payload['meta']['exposure']:raise ValueError('Slot exposure mismatch')
        public=copy.deepcopy(payload);private=public.pop('private_candidates')
        data={'public.json':packed(public),'private_candidates.json':packed(private)}
        self.check_budget(sum(((len(b)+4095)//4096)*4096 for b in data.values())+8192)
        p.mkdir(mode=0o700)
        try:
            for name,b in data.items():durable(p/name,b,private=name.startswith('private'))
            m=dict(version=VERSION,key=key,lineage=self.identity,status='STAGED',files={n:hashlib.sha256(b).hexdigest() for n,b in data.items()},row_counts={k:len(v) for k,v in public.items() if isinstance(v,list)},payload_bytes=sum(map(len,data.values())))
            durable(p/'stage.json',packed(m));self.check_budget(0);syncdir(p);syncdir(self.root)
        except Exception:
            self.quarantine(p);raise
        return p
    def quarantine(self,p):
        if not p.exists():return
        q=self.root/('.quarantine_'+p.name.lstrip('.'))
        suffix=0
        while q.exists():
            suffix+=1;q=self.root/('.quarantine_'+p.name.lstrip('.')+f'_{suffix:03d}')
        os.rename(p,q);syncdir(self.root)
    def bind(self,key,checkpoint_manifest,checkpoint_path):
        p=self.root/('.stage_'+key);m=self.validate(p,key)
        binding=dict(checkpoint_path=str(Path(checkpoint_path).resolve()),checkpoint_manifest_sha256=file_hash(checkpoint_manifest),components=json.loads(Path(checkpoint_manifest).read_text())['components'],key=key,lineage=self.identity)
        manifest=json.loads(Path(checkpoint_manifest).read_text())
        if 'source_sha256' in self.lineage:
            if any(self.lineage['source_sha256'].get(n)!=h for n,h in manifest['sources'].items()) or manifest['information_contract']!=self.lineage['information_contract'] or manifest['sensitivity_contract']!=self.lineage['sensitivity']:raise ValueError('Checkpoint source/calibration/cutoff lineage mismatch')
            if any(file_hash(n)!=h for n,h in self.lineage['source_sha256'].items()):raise ValueError('Diagnostic source changed during execution')
        b=packed(binding);self.check_budget(((len(b)+4095)//4096)*4096+4096)
        durable(p/'binding.json',b);syncdir(p)
    def validate(self,p,key):
        m=json.loads((p/'stage.json').read_text())
        if m['key']!=key or m['lineage']!=self.identity or m['version']!=VERSION:raise ValueError('Partition lineage/identity mismatch')
        for n,h in m['files'].items():
            if n not in {'public.json','private_candidates.json'} or file_hash(p/n)!=h:raise ValueError('Corrupt diagnostic payload')
        public=json.loads((p/'public.json').read_text())
        if {k:len(v) for k,v in public.items() if isinstance(v,list)}!=m['row_counts']:raise ValueError('Diagnostic row count mismatch')
        validate_payload(dict(public,private_candidates=json.loads((p/'private_candidates.json').read_text())))
        if public['meta']['exposure']!=int(key):raise ValueError('Committed exposure mismatch')
        return m
    def publish(self,key,checkpoint):
        p=self.root/('.stage_'+key);committed=self.root/key
        if committed.exists():
            self.validate_committed(key,checkpoint);return
        m=self.validate(p,key);b=json.loads((p/'binding.json').read_text())
        self.verify_binding(b,key,checkpoint)
        receipt=packed(dict(status='COMPLETE',key=key,lineage=self.identity,checkpoint_manifest_sha256=b['checkpoint_manifest_sha256'],binding_sha256=file_hash(p/'binding.json'),stage_sha256=file_hash(p/'stage.json')))
        self.check_budget(0 if (p/'complete.json').exists() else ((len(receipt)+4095)//4096)*4096)
        if (p/'complete.json').exists():
            if (p/'complete.json').read_bytes()!=receipt:raise ValueError('Conflicting receipt')
        else:durable(p/'complete.json',receipt)
        syncdir(p);os.rename(p,committed);syncdir(self.root)
    def verify_binding(self,b,key,checkpoint):
        checkpoint=Path(checkpoint)
        if b['key']!=key or b['lineage']!=self.identity or file_hash(checkpoint/'manifest.json')!=b['checkpoint_manifest_sha256']:raise ValueError('Checkpoint/diagnostic mismatch')
        for n,h in b['components'].items():
            f=(checkpoint/n).resolve()
            if not f.is_relative_to(checkpoint.resolve()) or file_hash(f)!=h:raise ValueError('Checkpoint component corruption')
    def validate_committed(self,key,checkpoint=None):
        p=self.root/key;self.validate(p,key);r=json.loads((p/'complete.json').read_text())
        if r['status']!='COMPLETE' or r['lineage']!=self.identity or r['key']!=key or r['stage_sha256']!=file_hash(p/'stage.json') or r['binding_sha256']!=file_hash(p/'binding.json'):raise ValueError('Invalid commit receipt')
        if r['checkpoint_manifest_sha256']!=json.loads((p/'binding.json').read_text())['checkpoint_manifest_sha256']:raise ValueError('Receipt checkpoint mismatch')
        if checkpoint is not None:self.verify_binding(json.loads((p/'binding.json').read_text()),key,checkpoint)
    def recover(self,key,checkpoint):
        # All previously published slots must form a gap-free exposure chain.
        target=int(key);keys=sorted(p.name for p in self.root.iterdir() if p.is_dir() and p.name.isdigit())
        expected=[f'{i:06d}' for i in range(1,target)]
        if [k for k in keys if int(k)<target]!=expected:raise ValueError('Missing committed diagnostic evidence')
        for k in keys:
            if int(k)>target:raise ValueError('Diagnostics ahead of authoritative checkpoint')
            self.validate_committed(k)
        for p in sorted(self.root.glob('.stage_*')):
            if p.name!='.stage_'+key:self.quarantine(p)
        if (self.root/key).exists():self.validate_committed(key,checkpoint)
        elif (self.root/('.stage_'+key)/'binding.json').exists():self.publish(key,checkpoint)
        else:raise ValueError('Committed runtime has missing diagnostic evidence; cannot reconstruct')
        self.check_budget(0)

class DiagnosticCapture:
    def __init__(self,runtime,root,*,run_id,checkpoint=None,budget=2*1024**3):
        from src.pricing.distance_pricing import sensitivity_identity
        from src.simulation.distance_pricing_checkpoint import SOURCES
        from src.simulation.information_cutoff import validate_manifest
        validate_manifest(runtime.information_contract)
        sources={p:file_hash(p) for p in SOURCES+[__file__,'src/simulation/research_observability.py']}
        if hasattr(runtime,'review_contract'):
            sources.update({p:file_hash(p) for p in ['src/simulation/md3_two_episode_review.py','src/simulation/md3_review_evidence.py']})
        lineage=dict(version=VERSION,run_id=run_id,sensitivity=sensitivity_identity(),information_contract=runtime.information_contract,source_sha256=sources,state_dimension=18,action_masks=runtime.action_masks.tolist(),seed=runtime.seed)
        self.store=PartitionStore(root,lineage,budget);self.active=False;self.pending=None
        if getattr(runtime,'episode_offset',0)+runtime.slots:
            if checkpoint is None:raise ValueError('Resume requires authoritative checkpoint')
            self.store.recover(f'{getattr(runtime,"episode_offset",0)+runtime.slots:06d}',checkpoint)
        elif list(self.store.root.glob('[0-9]*')):raise ValueError('Fresh runtime cannot overwrite diagnostic history')
        else:
            for p in sorted(self.store.root.glob('.stage_*')):
                if (p/'binding.json').exists() and Path(json.loads((p/'binding.json').read_text())['checkpoint_path']).exists():raise ValueError('Recover committed checkpoint before restarting')
                self.store.quarantine(p)
        _OBSERVERS[runtime]=self;_OBSERVERS[runtime.engine]=self;_OBSERVERS[runtime.engine.driver_hierarchy]=self
    def begin(self,r):
        if self.active or self.pending:raise ValueError('Previous diagnostic slot not checkpoint-committed')
        e=r.engine
        if e.clock!=e.timestamp:raise ValueError('Not slot-start boundary')
        self.key=f'{getattr(r,"episode_offset",0)+r.slots+1:06d}';self.active=True
        self.meta=dict(run_id=self.store.lineage['run_id'],exposure=int(self.key),episode=getattr(r,'episode_offset',0)//16+1,slot=r.slots+1,start_utc=str(e.clock),contract=VERSION,calibration=self.store.lineage['sensitivity'])
        self.ce=[];self.local_updates=0
        self.capacity=e.energy.battery_capacity_kwh
        self.start=self.supply(e);self.last={v.vehicle_id:self.vehicle(e,v) for v in e.fleet.vehicles}
        eligible=[v for v in sorted(e.fleet.vehicles,key=lambda v:v.vehicle_id) if v.trip_status.value=='IDLE' and v.vehicle_id not in e.charging.vehicle_station]
        self.ids=set([v.vehicle_id for v in eligible[:8]]+[v.vehicle_id for v in eligible if getattr(v,'is_ev',True)][:4])
        self.flows=Counter();self.events=Counter();self.samples=[];self.private=[];self.actions=np.zeros(9,int);self.ordinal=0;self.energy_added=0.
        self.pricing_keys=sorted(r.states)[:8];self.pricing={k:dict(context=k,state18=r.states[k].copy(),mask7=r.action_masks[k[2]].copy()) for k in self.pricing_keys}
        self.previous=e.operational.state_for(e.timestamp).copy(deep=True)
        self.global_before=e.driver_hierarchy.global_version
        self.forecast=copy.deepcopy(native(e.utc_inputs.get('checkpoint_metadata',{})))
        self.forecast['protocol']=e.utc_inputs.get('forecast_protocol')
        self.forecast['decision_weather']=copy.deepcopy(native(r.decision_weather[str(e.timestamp)]))
        self.forecast['predicted_demand_by_grid']={str(k):float(v) for k,v in e.current_states.forecast.values.items()}
        self.forecast['target_timestamp']=str(e.current_states.forecast.target_timestamp)
        self.forecast['available_at']=str(e.current_states.forecast.available_at)
        self.forecast['observed_through']=str(e.current_states.forecast.observed_through)
    def local_update(self,loss,updates):
        self.local_updates+=updates
        if loss is not None:self.ce.append(float(loss))
    def supply(self,e):
        rows=supply_snapshot(e)
        for row in rows:row.update(raw_IDLE=0,raw_BUSY=0,raw_CHARGING=0,ev_count=0,non_ev_count=0)
        for v in e.fleet.vehicles:
            row=rows[v.current_grid];row["raw_"+v.trip_status.value]+=1
            row["ev_count" if getattr(v,"is_ev",True) else "non_ev_count"]+=1
        return rows
    def vehicle(self,e,v):
        station=e.charging.vehicle_station.get(v.vehicle_id)
        if station is not None:state=v.current_action
        elif v.vehicle_id in e.missions:state='charging_navigation'
        elif v.vehicle_id in e.passengers:state='passenger_busy'
        elif v.trip_status.value=='IDLE':state='idle_available'
        elif v.current_action=='repositioning':state='repositioning'
        else:raise ValueError('Unclassified diagnostic vehicle')
        wait=None
        if station is not None:
            for q in e.charging.stations[station].queue:
                if q.vehicle_id==v.vehicle_id:wait=q.wait_minutes;break
        return dict(grid=v.current_grid,state=state,destination=v.destination,energy=v.energy_level,station=station,wait=wait,is_ev=getattr(v,'is_ev',True))
    def tick(self,e,phase,ids=None,elapsed=0.):
        if not self.active:return
        vehicles=e.fleet.vehicles if ids is None else [e.fleet.vehicle(i) for i in ids]
        for v in vehicles:
            old=self.last[v.vehicle_id];new=self.vehicle(e,v)
            if old==new:continue
            self.ordinal+=1
            if (old['grid'],old['state'])!=(new['grid'],new['state']):self.flows[(old['grid'],old['state'],new['grid'],new['state'])]+=1
            names=[]
            if old['grid']!=new['grid'] or (old['destination'] is not None and new['destination'] is None):
                names.append(old['state']+'_arrival')
            if old['state']=='passenger_busy' and new['state']!='passenger_busy':names.append('trip_completion')
            if new['state']=='passenger_busy' and old['state']!='passenger_busy':names.append('dispatch_assignment')
            if new['destination'] is not None and (new['destination']!=old['destination'] or old['destination'] is None):names.append(new['state']+'_departure')
            if new['state']=='charging_navigation' and old['state']!='charging_navigation':names.append('charging_navigation_start')
            if old['state']=='charging_queue' and new['state']!='charging_queue':names.append('queue_exit')
            if new['state']=='charging_queue' and old['state']!='charging_queue':names.append('queue_entry')
            if new['state']=='charging' and old['state']!='charging':names.append('charging_start')
            if old['state']=='charging' and new['state']!='charging':names.append('charging_completion')
            if old['state']=='charging_navigation' and new['state'] in {'charging','charging_queue'}:names.append('station_arrival')
            added=max(0.,new['energy']-old['energy']);self.energy_added+=added
            for name in names:self.events[(new['grid'],name)]+=1
            if v.vehicle_id in self.ids and (names or added) and len(self.samples)<256:
                self.samples.append(dict(ordinal=self.ordinal,event_time_utc=str(e.clock),phase=phase,vehicle_id=v.vehicle_id,capacity_kwh=e.energy.battery_capacity_kwh,soc_before=old['energy']/e.energy.battery_capacity_kwh if old['is_ev'] else None,soc_after=new['energy']/e.energy.battery_capacity_kwh if new['is_ev'] else None,reserve_validation='canonical arrival/dispatch guards preserved; candidate reserve in utility trace',events=names,before=old,after=new,energy_added_kwh=added,completed_queue_wait_minutes=old['wait']+elapsed if 'queue_exit' in names and old['wait'] is not None else (0. if 'charging_start' in names and old['state']!='charging_queue' else None)))
            self.last[v.vehicle_id]=new
    def routing(self,e,v,decision):
        self.actions[decision.action_index]+=1
        if v.vehicle_id not in self.ids:return
        from src.routing.operational_interface import u1,u2,u3
        routing=e.routing;profile=e.profiles.loc[v.vehicle_id];state=e.operational.state_for(e.timestamp).set_index('Grid_ID');candidates=routing.candidates(v.current_grid)
        consumption=e.energy.consumption_rate_kwh_per_km;is_ev=getattr(v,'is_ev',True)
        # Pure shortest-path calculation, never populate the production reserve cache.
        def reserve(g):
            paths=routing.paths(g);return min(paths[int(x)][0] for x in routing.stations.grid_id if int(x) in paths)/1000*consumption
        for a in range(9):
            target,distance=candidates.get(a,(None,None));reason='NO_TOPOLOGICAL_NEIGHBOUR' if target is None else None
            row=dict(vehicle_id=v.vehicle_id,grid=v.current_grid,action=a,candidate_grid=target,decision_clock=str(e.clock),aggregate_timestamp=str(e.timestamp),price_preference=profile.price_preference,wait_tolerance_minutes=profile.wait_preference,charging_tolerance_minutes=profile.charging_wait_preference_minutes,is_ev=is_ev,energy_kwh=v.energy_level,chosen=a==decision.action_index,next_grid=decision.next_grid,branch=decision.branch,tie_rule='maximum utility; lowest action then station ID')
            if target is not None:
                x=state.loc[target];res=reserve(target) if is_ev else None
                if is_ev and v.energy_level-distance/1000*consumption<(res or 0):reason='EV_STATION_RESERVE'
                if decision.branch=='CHARGING':reason='CHARGING_STATION_OBJECTIVE_SEPARATELY_RECORDED'
                A=u1(profile.price_preference,x.mu,x.sigma,sigma_floor=routing.config.sigma_floor);B=u2(x.F_hat,profile.wait_preference);cost=routing.config.cost(distance)
                row.update(mu=x.mu,sigma=x.sigma,F_hat=x.F_hat,H_hat=x.H_hat,U1=A,U2=B,cost=cost,total_utility=A+B-cost,reserve_kwh=res)
            row.update(feasible=reason is None,infeasibility_reason=reason);self.private.append(row)
        if decision.branch=='CHARGING':
            paths=routing.paths(v.current_grid)
            for st in list(routing.stations.sort_values('station_id').itertuples())[:16]:
                entry=paths.get(int(st.grid_id));dist,a=entry if entry else (None,None);feasible=entry is not None and dist/1000*consumption<=v.energy_level
                h=state.loc[st.grid_id].H_hat;U=u3(profile.charging_wait_preference_minutes,h,wait_floor_minutes=routing.config.wait_floor_minutes)
                self.private.append(dict(vehicle_id=v.vehicle_id,station_id=int(st.station_id),station_grid=int(st.grid_id),action=a,H_hat=h,U3=U,cost=routing.config.cost(dist) if entry else None,total_utility=U-routing.config.cost(dist) if entry else None,feasible=feasible,chosen=st.station_id==decision.station_id,station_candidates_total=len(routing.stations),trace_cap=16))
    def finish(self,r,rows,actions):
        e=r.engine;self.tick(e,'slot_end');end=self.supply(e)
        transitions=[dict(from_grid=a,from_state=b,to_grid=c,to_state=d,count=n) for (a,b,c,d),n in sorted(self.flows.items())]
        # Verify counts without retaining full fleet event histories.
        expected={(x['grid'],s):x[s] for x in self.start for s in STATES}
        for x in transitions:
            expected[x['from_grid'],x['from_state']]-=x['count'];expected[x['to_grid'],x['to_state']]+=x['count']
        if any(expected[x['grid'],s]!=x[s] for x in end for s in STATES):raise ValueError('Supply reconciliation failed')
        updated=e.operational.state_for(e.timestamp).set_index('Grid_ID');previous=self.previous.set_index('Grid_ID');ew=[]
        for g in range(142):
            fares=[x['P_offer'] for x in rows if x['origin_grid']==g and x['dispatch_outcome']=='ACCEPTED_AND_ASSIGNED']
            obs=updated.loc[g];wait=obs.observed_charging_wait;wait=None if wait is None or np.isnan(wait) else float(wait)
            old=previous.loc[g,['mu','sigma','F_hat','H_hat']].to_numpy(float);actual=obs[['mu','sigma','F_hat','H_hat']].to_numpy(float)
            np.testing.assert_allclose(actual,ewma_reference(old,fares,wait,e.operational.parameters),rtol=1e-12,atol=1e-12)
            observations=[float(np.mean(fares)) if fares else None,float(np.mean(np.abs(np.asarray(fares)-old[0]))) if fares else None,len(fares)/30,wait]
            for i,(name,unit,coefficient) in enumerate(zip(['mu','sigma','F_hat','H_hat'],['USD','USD','assignments/minute','minutes'],['alpha','beta','delta','kappa'])):
                ew.append(dict(grid=g,equation=i+5,field=name,previous=old[i],observation=observations[i],observation_count=len(fares) if i<3 else None,updated=actual[i],coefficient=getattr(e.operational.parameters,coefficient),units=unit,no_observation_path='hold' if observations[i] is None else 'update',observed_zero=observations[i]==0,observation_timestamp=str(e.timestamp)))
        pricing=[]
        for k in self.pricing_keys:
            rr=[x for x in rows if tuple(x['od_context'])==k and not x['is_fallback']];a=actions[k];x=self.pricing[k];state=x['state18'];nxt=r.states[k]
            if state.shape!=(18,) or nxt.shape!=(18,) or not np.isfinite([state,nxt]).all() or not x['mask7'][a]:raise ValueError('Invalid pricing trace')
            pricing.append(dict(**x,action=a,factor=r.provider.contract['actions'][a],routing_probabilities9=state[3:12],destination_popularity=state[12],accepted=sum(x['accepted'] for x in rr),rejected=sum(not x['accepted'] for x in rr),assigned=sum(x['dispatch_outcome']=='ACCEPTED_AND_ASSIGNED' for x in rr),reward=sum(x['reward_contribution'] for x in rr),next_state18=nxt.copy(),terminal=r.slots==16,decision_time_utc=self.meta['start_utc'],next_state_time_utc=str(e.timestamp),global_version_before=self.global_before,global_version_after=e.driver_hierarchy.global_version))
        reward=sum(x['reward_contribution'] for x in rows)
        if not np.isclose(reward,r.system_revenue,rtol=1e-12):raise ValueError('Diagnostic reward mismatch')
        public_samples=[]
        for x in self.samples:
            # Individual vehicle/session traces stay restricted with utility samples.
            self.private.append(dict(record_type='event',**x))
        payload=dict(forecast=self.forecast,meta=dict(**self.meta,end_utc=str(e.timestamp)),supply_start=self.start,supply_end=end,grid_flows=transitions,events=[dict(grid=g,event=n,count=c) for (g,n),c in sorted(self.events.items())],ewma=ew,pricing=pricing,private_candidates=self.private,summary=dict(local_optimizer_updates=self.local_updates,local_last_minibatch_ce_sum=sum(self.ce),local_last_minibatch_ce_count=len(self.ce),aggregation=e.driver_hierarchy.aggregation,privacy='NONPRIVATE',action_counts9=self.actions.tolist(),system_revenue=reward,supported_reward=r.environment_reward,fallback_revenue=reward-r.environment_reward,requests=len(rows),ordered_request_sha256=digest(rows),energy_added_kwh=self.energy_added,unfinished_charging=sum(x['state'].startswith('charging') for x in self.last.values()),sample_event_cap=256,sample_event_rows=len(self.samples),charging_cycle_coverage='NOT_DEMONSTRATED' if not any(n=='charging_completion' for _,n in self.events) else 'OBSERVED_EVENTS_ONLY',demand=copy.deepcopy(r.demand_audit[-1]),global_version_before=self.global_before,global_version_after=e.driver_hierarchy.global_version,round=e.driver_hierarchy.round,pricing_optimizer_updates=r.learner.training_steps))
        self.store.stage(self.key,payload);self.pending=self.key;self.active=False
    def bind(self,manifest,path):
        if not self.pending:raise ValueError('Missing completed diagnostic slot')
        self.store.bind(self.pending,manifest,path)
    def publish(self,path):
        self.store.publish(self.pending,path);self.pending=None
