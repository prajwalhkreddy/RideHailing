"""Explicit MD3 research contract; historical pricing remains separate."""
import hashlib,json
from pathlib import Path
import numpy as np
import pandas as pd
from src.pricing.slot_v3 import load_contract,pmax
VERSION='OBSERVED_OD_DISTANCE_PRICING_V1'
OUT=Path('results_v2/publication/meeting_review_03/implementation_validation_v1')
LABELS=['[0,2)','[2,5)','[5,10)','[10,20)','[20,45)','[45,75]']
FLOORS=np.array([.01,.01,.01,.01,.01,2.9])
SCHEMA=['origin_forecast_requests','origin_dispatch_estimate_requests','incoming_vehicles']+[f'routing_probability_{i}' for i in range(9)]+['local_destination_probability','january_category_median_km','local_hour_fraction','local_weekday_fraction','persisted_temperature_celsius','persisted_wind_kmh']
DIM=len(SCHEMA)
SENSITIVITY_ARTIFACT=Path('data/processed/passenger_sensitivity/md3_weather_clusters_v2/contract.json')
SENSITIVITY_VERSION='JAN_FEB_OBSERVED_TRIP_DISTANCE_EMPIRICAL_CLUSTER_V2'
def sensitivity_identity():
 return dict(version=SENSITIVITY_VERSION,artifact_sha256=sha(SENSITIVITY_ARTIFACT))
def require_sensitivity_identity(manifest):
 if manifest.get('sensitivity_contract')!=sensitivity_identity():
  raise ValueError('Incompatible sensitivity contract: historical MD3 cannot continue with corrected weather clusters')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def category(distance):
 if not np.isfinite(distance) or distance<0:raise ValueError('Invalid quote distance')
 return int(np.searchsorted([2,5,10,20,45,75],distance,side='right')) if distance!=75 else 5

def boundaries():
 f=pd.read_csv(OUT.parent/'tables/fare_boundaries.csv');return f[f.split=='calibration'].set_index('category').loc[LABELS]
def masks():
 c=load_contract();b=boundaries();offers=np.array(c['actions'])*c['P_base'];m=(offers[None,:]>=b.P01.to_numpy()[:,None])&(offers[None,:]<=b.P99.to_numpy()[:,None])
 if m.sum(1).tolist()!=[3,2,3,4,5,6] or not (offers[None,:]>FLOORS[:,None])[m].all():raise ValueError('Fare/mask contract changed')
 return m

def ceiling(distance,epsilon):
 raw=pmax(distance,epsilon,load_contract());cat=category(distance);return raw,max(raw,FLOORS[cat]) if cat<6 else raw

def reference_action(cat):
 # Outside fare support: existing factor 1 reference, no invented band restriction.
 if cat==6:return None
 c=load_contract();ix=np.flatnonzero(masks()[cat]);return int(ix[np.argmin(np.abs(np.array(c['actions'])[ix]-1.))])

def validate_state(x):
 a=np.asarray(x,float)
 if a.shape!=(DIM,) or not np.isfinite(a).all() or (a[:13]<0).any() or not np.isclose(a[3:12].sum(),1,atol=1e-6) or a[12]>1 or not 0<=a[14]<=1 or not 0<=a[15]<=1 or a[13]<0 or a[17]<0:raise ValueError('Invalid revised state')
 if (np.abs(a)>np.finfo(np.float32).max).any():raise ValueError('State exceeds float32 range')
 return a.astype(np.float32)

class DistanceSensitivity:
 VERSION=SENSITIVITY_VERSION
 def __init__(self,seed=43):
  from src.pricing.prospective_binned_sampler import ProspectiveBinnedSensitivity
  self.contract=load_contract();self.rng=np.random.default_rng(seed);self.audit=[]
  self.fallback=ProspectiveBinnedSensitivity('results_v2/simulation/2026-11-17_prospective_acceptance_v1/sampling_contract.json',seed)
  self.mapping=self.fallback.mapping
  self.path=OUT.parent/'data/trip_elasticity.parquet'
  self.data=pd.read_parquet(self.path,columns=['epsilon','category','weather_code','hour','pickup_timestamp'],filters=[('split','==','calibration'),('positive','==',True)])
  d=self.data
  if not ((d.pickup_timestamp>='2026-01-01')&(d.pickup_timestamp<'2026-03-01')).all() or not np.isfinite(d.epsilon).all() or not (d.epsilon>0).all():raise ValueError('Calibration support violation')
  d['T']=np.select([d.hour<4,d.hour<6,d.hour<16],['T1','T2','T3'],default='T4')
  d['cluster']=[self.mapping.get((int(w),t),{}).get('time_specific_weather_group','') for w,t in zip(d['weather_code'],d['T'])]
  self.pools={}
  for cat,g in d.groupby('category'):
   self.pools[(int(cat),'DISTANCE_POOLED')]=g.epsilon.to_numpy()
   for t,h in g.groupby('T'):self.pools[(int(cat),t+'_POOLED')]=h.epsilon.to_numpy()
   for code,h in g[g['T'].eq('T1')].groupby('weather_code'):self.pools[(int(cat),'RAW_'+str(int(code)))]=h.epsilon.to_numpy()
   for cluster,h in g[g.cluster!=''].groupby('cluster'):self.pools[(int(cat),cluster)]=h.epsilon.to_numpy()
  artifact=json.loads(SENSITIVITY_ARTIFACT.read_text())
  if artifact['version']!=self.VERSION or artifact['source_sha256']!=sha(self.path) or artifact['fallback_sha256']!=self.fallback.calibration_hash or artifact['N']!=len(d):raise ValueError('Corrected sensitivity provenance mismatch')
  actual={f'{c}:{sid}':dict(N=len(v),ordered_epsilon_sha256=hashlib.sha256(np.asarray(v,dtype='<f8').tobytes()).hexdigest()) for (c,sid),v in self.pools.items()}
  if actual!=artifact['pools']:raise ValueError('Corrected cluster inventory mismatch')
  self.calibration_hash=sha(SENSITIVITY_ARTIFACT)
 def draw(self,code,t,distance):
  known=code is not None and np.isfinite(code)
  if known and int(code)!=code:raise ValueError('Nonintegral weather code')
  cat=category(distance);T='T1' if t.hour<4 else 'T2' if t.hour<6 else 'T3' if t.hour<16 else 'T4'
  if distance<1.5 or cat==6:
   r=self.fallback.draw(code if known else -1,t);r['fallback_sampler_version']=r['sensitivity_version'];r.update(fallback_level='OUTSIDE_DISTANCE_SUPPORT',sensitivity_version=self.VERSION,calibration_distance_supported=False);return r
  cluster=self.mapping.get((int(code),T),{}).get('time_specific_weather_group','') if known else ''
  opts=([cluster] if cluster else [])+(['RAW_'+str(int(code))] if T=='T1' and known else [])+[T+'_POOLED','DISTANCE_POOLED']
  for sid in opts:
   pool=self.pools.get((cat,sid),[])
   if len(pool)>=5000:
    return dict(epsilon=float(pool[self.rng.integers(len(pool))]),sensitivity_condition=f'{cat}:{sid}',fallback_level=sid,T_group=T,family='OBSERVED_VALUE_EMPIRICAL_RESAMPLE',sensitivity_version=self.VERSION,sensitivity_hash=self.calibration_hash,calibration_distance_supported=True)
  raise ValueError('No supported distance sensitivity pool')
