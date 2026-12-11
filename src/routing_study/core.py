"""Versioned U1-only states and labels. SD means population SD, never EWMA MAD."""
from collections import deque
import hashlib,json
from pathlib import Path
import numpy as np
import pandas as pd
from src.routing.operational_interface import u1

VERSION='RECORDING16_U1_HOP_STUDY_V1'
ACTIONS=('STAY','N','NE','E','SE','S','SW','W','NW')
OFFSETS=((0,0),(-1,0),(-1,1),(0,1),(1,1),(1,0),(1,-1),(0,-1),(-1,-1))
TRAIN_END=pd.Timestamp('2026-02-16T05:00Z')
EVAL_END=pd.Timestamp('2026-03-01T05:00Z')

def instant(t):
 t=pd.Timestamp(t)
 if t.tz is None:raise ValueError('Explicit UTC instant required')
 return t.tz_convert('UTC')

def fingerprint(x):return hashlib.sha256(json.dumps(x,sort_keys=True,allow_nan=False,separators=(',',':')).encode()).hexdigest()

def price_statistics(frame,decision,window_minutes=180,grid_ids=range(142)):
 """Completed-trip fare proxy; no dispatch status is invented. Empty grids unavailable."""
 t=instant(decision)
 if not pd.Timestamp('2026-01-01T05:00Z')<=t<EVAL_END:raise ValueError('Outside frozen Jan-Feb research interval')
 if not isinstance(window_minutes,int) or window_minutes<=0:raise ValueError('Invalid fixed window')
 required={'pickup_utc','dropoff_utc','origin','fare','source_id'}
 if not required.issubset(frame):raise ValueError('Missing source fields')
 f=frame.copy()
 if f.source_id.duplicated().any():raise ValueError('Duplicate source identities')
 for k in ['pickup_utc','dropoff_utc']:f[k]=[instant(x) for x in f[k]]
 finite=np.isfinite(f.fare)&(f.fare>=0)
 valid=finite & f.origin.isin(grid_ids) & (f.dropoff_utc>f.pickup_utc)
 # Event-time completion availability is a stated research assumption, not TLC publication latency.
 use=valid & (f.pickup_utc>=t-pd.Timedelta(minutes=window_minutes)) & (f.pickup_utc<t) & (f.dropoff_utc<=t)
 a=np.full((len(grid_ids),2),np.nan);n=np.zeros(len(grid_ids),int)
 for j,g in enumerate(grid_ids):
  p=f.loc[use & (f.origin==g),'fare'].to_numpy(float);n[j]=len(p)
  if len(p):a[j]=[p.mean(),p.std(ddof=0)]
 ids=f.loc[use,'source_id'].astype(str).tolist()
 return a,n,dict(decision=str(t),window_minutes=window_minutes,statistic='POPULATION_SD_DDOF0',source_rows=len(f),eligible=int(use.sum()),excluded=int((~use).sum()),identity_hash=fingerprint(ids),empty_grids=int((n==0).sum()),availability_assumption='completed_by_decision; not verified publication latency')

class Topology:
 def __init__(self,edges,grid_ids=range(142)):
  self.ids=tuple(int(g) for g in grid_ids);self.edges={g:{} for g in self.ids}
  for r in edges.itertuples():
   g,d,a=int(r.GridID),int(r.NeighbourGridID),int(r.ActionIndex)
   if g not in self.edges or d not in self.edges or not 1<=a<9 or a in self.edges[g]:raise ValueError('Invalid topology')
   self.edges[g][a]=d
  self.coordinates={};q=deque()
  for origin in self.ids:
   if origin in self.coordinates:continue
   self.coordinates[origin]=(0,0);q.append(origin)
   while q:
    g=q.popleft();x,y=self.coordinates[g]
    for a,d in sorted(self.edges[g].items()):
     dx,dy=OFFSETS[a];c=(x+dx,y+dy)
     if d in self.coordinates:
      if self.coordinates[d]!=c:raise ValueError('Inconsistent direction coordinates')
     else:self.coordinates[d]=c;q.append(d)
  self.identity=fingerprint({g:self.edges[g] for g in self.ids})
 def paths(self,origin,hops):
  if origin not in self.edges or hops not in (1,2,3):raise ValueError('Bad origin/hops')
  paths={origin:()};q=deque([origin])
  while q:
   g=q.popleft()
   if len(paths[g])==hops:continue
   for a,d in sorted(self.edges[g].items()):
    if d not in paths:paths[d]=paths[g]+(a,);q.append(d)
  return paths
 def offsets(self,hops):
  # One-hop order is canonical clockwise; additional offsets derived from actual reachable paths.
  extra=set()
  for g in self.ids:
   x,y=self.coordinates[g]
   for d in self.paths(g,hops):
    u,v=self.coordinates[d];extra.add((u-x,v-y))
  return list(OFFSETS)+sorted(extra-set(OFFSETS),key=lambda q:(max(abs(q[0]),abs(q[1])),q))
 def schema(self,hops):
  counts=[len(self.paths(g,hops)) for g in self.ids]
  return dict(hops=hops,offsets=self.offsets(hops),input_dimension=2*len(self.offsets(hops)),actions=ACTIONS,action_mask_dimension=9,candidate_count_min=min(counts),candidate_count_max=max(counts),topology_hash=self.identity,path_rule='minimum number of edges; lexicographic relative action sequence',tie_rule='maximum U1; shortest path then lexicographic path; STAY wins equal utility')

class Normalizer:
 def __init__(self,bounds,fit_end,source_hash):
  self.bounds=np.asarray(bounds,float);self.fit_end=instant(fit_end);self.source_hash=source_hash
  if self.bounds.shape!=(2,) or not np.isfinite(self.bounds).all() or (self.bounds<=0).any() or self.fit_end>TRAIN_END:raise ValueError('Invalid training-only normalization')
 @classmethod
 def fit(cls,arrays,times,source_hash):
  times=[instant(t) for t in times]
  if not times or max(times)>=TRAIN_END:raise ValueError('Evaluation cannot fit normalization')
  a=np.asarray(arrays,float)
  if a.ndim!=3 or a.shape[-1]!=2 or len(a)!=len(times) or np.isinf(a).any() or (a[np.isfinite(a)]<0).any():raise ValueError('Bad statistic arrays')
  b=np.nanmax(a,axis=(0,1))
  # A wholly-zero channel uses scale 1, explicitly preventing division by zero.
  if np.isnan(b).any():raise ValueError('No training support')
  return cls(np.where(b==0,1.,b),max(times),source_hash)
 def apply(self,a):
  a=np.asarray(a,float)
  if a.shape[-1]!=2 or not np.isfinite(a).all() or (a<0).any():raise ValueError('Missing/invalid normalization input')
  z=a/self.bounds
  if (z>1+1e-12).any():raise ValueError('TRAINING_SUPPORT_EXCEEDED: do not clip or refit on evaluation')
  return z.astype(np.float32)

def decision(topology,origin,hops,stats,pmin,normalizer):
 if not np.isfinite(pmin) or pmin<0:raise ValueError('Invalid private price preference')
 stats=np.asarray(stats,float)
 if stats.shape!=(len(topology.ids),2):raise ValueError('Grid statistics shape')
 paths=topology.paths(origin,hops);offsets=topology.offsets(hops);state=np.zeros((len(offsets),2),np.float32);observed=np.zeros(len(offsets),bool);rows=[]
 x,y=topology.coordinates[origin]
 for dest,path in paths.items():
  raw=stats[topology.ids.index(dest)];u,v=topology.coordinates[dest];j=offsets.index((u-x,v-y))
  valid=np.isfinite(raw).all() and (raw>=0).all()
  if valid:state[j]=normalizer.apply(raw);observed[j]=True
  value=u1(pmin,*raw,sigma_floor=1e-6) if valid else None
  rows.append(dict(destination=dest,path=list(path),first_action=path[0] if path else 0,available=bool(valid),utility=value,mean=float(raw[0]) if valid else None,sd=float(raw[1]) if valid else None))
 eligible=[r for r in rows if r['available']]
 if not eligible:raise ValueError('NO_OBSERVED_REACHABLE_PRICE: no fabricated fallback')
 best=min(eligible,key=lambda r:(-r['utility'],len(r['path']),r['path']))
 mask=np.array([a==0 or a in topology.edges[origin] for a in range(9)])
 a=best['first_action'];assert mask[a]
 return dict(state=state.ravel(),candidate_observation_mask=observed,action_mask=mask,candidates=rows,best_destination=best['destination'],label=a,action_manuscript=a+1,next_grid=origin if a==0 else topology.edges[origin][a],maximum_reachable_u1=best['utility'])

def utility_metrics(topology,origin,action,stats,pmin,hops,normalizer):
 d=decision(topology,origin,hops,stats,pmin,normalizer)
 if not 0<=action<9 or not d['action_mask'][action]:raise ValueError('Infeasible action')
 nxt=origin if action==0 else topology.edges[origin][action]
 def val(g):
  a=np.asarray(stats[topology.ids.index(g)],float)
  return u1(pmin,*a,sigma_floor=1e-6) if np.isfinite(a).all() else None
 before,after=val(origin),val(nxt)
 # U1 is already a normal-tail probability in [0,1]; NOT a subjective satisfaction measure.
 return dict(initial_u1=before,achieved_first_hop_u1=after,change_u1=None if before is None or after is None else after-before,maximum_reachable_u1=d['maximum_reachable_u1'],action_agreement=action==d['label'],band=None if after is None else min(3,int(after*4)),band_definition='[0,.25),[.25,.5),[.5,.75),[.75,1]; 100*U1 is model tail probability, not observed satisfaction')
