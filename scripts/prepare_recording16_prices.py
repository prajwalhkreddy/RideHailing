"""Streaming Jan-Feb-only causal statistics; preparation, never training."""
from pathlib import Path
import json,hashlib
import numpy as np
import pandas as pd
import pyarrow.dataset as ds
from src.routing_study.core import Topology
P=Path('results_v2/routing_policy/recording_16_standalone_study/causal_inputs_v1')
SOURCE=Path('data/processed/spatial_3km_jan_mar_2026/trips_jan_mar_2026.parquet')
TOPO=SOURCE.parent/'neighbour_map.parquet'
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def write(name,obj): (P/name).write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
def accumulate(diff,start,end,grid,fare):
 for weight,col in [(np.ones(len(fare)),0),(fare,1),(fare*fare,2)]:
  np.add.at(diff[:,:,col],(start,grid),weight);np.add.at(diff[:,:,col],(end,grid),-weight)
def moments(raw):
 n=np.rint(raw[:,:,0]).astype('int64');mu=np.divide(raw[:,:,1],n,out=np.full(n.shape,np.nan),where=n>0);v=np.divide(raw[:,:,2],n,out=np.full(n.shape,np.nan),where=n>0)-mu*mu
 if np.isfinite(v).any() and np.nanmin(v)<-1e-6:raise ValueError('Numerical variance failure')
 return n,np.stack([mu,np.sqrt(np.maximum(v,0))],axis=-1)
def main():
 P.mkdir(exist_ok=True);times=pd.date_range('2026-01-01T05:00Z','2026-03-01T05:00Z',freq='30min',inclusive='left').as_unit('ns');tt=times.asi8;N=len(tt);G=142
 diff=np.zeros((N+1,G,3));prior=np.zeros_like(diff);identities=[];counts=dict(source_rows=0,invalid=0,valid=0,entered_window=0);maxfare=0.
 dataset=ds.dataset(SOURCE,format='parquet');fil=(ds.field('tpep_pickup_datetime')>=pd.Timestamp('2026-01-01'))&(ds.field('tpep_pickup_datetime')<pd.Timestamp('2026-03-01'))
 cols=['tpep_pickup_datetime','tpep_dropoff_datetime','PUGridID','fare_amount','source_file_month','source_prepared_row']
 for batch in dataset.scanner(columns=cols,filter=fil,batch_size=131072).to_batches():
  f=batch.to_pandas();counts['source_rows']+=len(f)
  a=pd.to_datetime(f[cols[0]]).dt.tz_localize('America/New_York',ambiguous='raise',nonexistent='raise').dt.tz_convert('UTC').astype('datetime64[ns, UTC]').astype('int64').to_numpy();b=pd.to_datetime(f[cols[1]]).dt.tz_localize('America/New_York',ambiguous='raise',nonexistent='raise').dt.tz_convert('UTC').astype('datetime64[ns, UTC]').astype('int64').to_numpy()
  g=f.PUGridID.to_numpy();v=f.fare_amount.to_numpy(float);valid=np.isfinite(v)&(v>=0)&np.isfinite(g)&(g>=0)&(g<G)&(g==np.floor(g))&(b>a)
  counts['invalid']+=int((~valid).sum());counts['valid']+=int(valid.sum())
  ids=f.source_file_month.astype(str)+':'+f.source_prepared_row.astype(str);identities.append(pd.util.hash_pandas_object(ids,index=False).to_numpy())
  a,b,g,v=a[valid],b[valid],g[valid].astype(int),v[valid];maxfare=max(maxfare,float(v.max(initial=0)))
  start=np.maximum(np.searchsorted(tt,a,side='right'),np.searchsorted(tt,b,side='left'));end=np.searchsorted(tt,a+180*60*10**9,side='right');end=np.minimum(end,N)
  ok=start<end;counts['entered_window']+=int(ok.sum());accumulate(diff,start[ok],end[ok],g[ok],v[ok])
  ok=start<N;accumulate(prior,start[ok],np.full(ok.sum(),N),g[ok],v[ok])
 ids=np.concatenate(identities);assert len(np.unique(ids))==len(ids),'Duplicate identity hashes; inspect source identities';del ids,identities
 n,stats=moments(np.cumsum(diff,axis=0)[:-1]);pn,ps=moments(np.cumsum(prior,axis=0)[:-1]);city_n,city=moments(np.cumsum(prior,axis=0)[:-1].sum(axis=1,keepdims=True))
 train=times<pd.Timestamp('2026-02-16T05:00Z');bounds=np.nanmax(stats[train],axis=(0,1));bounds=np.where(bounds==0,1,bounds);exceed=np.isfinite(stats)&(stats>bounds)
 grid=np.tile(np.arange(G),N);frame=pd.DataFrame(dict(decision_utc=np.repeat(times,G),grid=grid,count=n.ravel(),mean_usd=stats[:,:,0].ravel(),sd_usd=stats[:,:,1].ravel(),supported=(n>0).ravel(),grid_prior_count=pn.ravel(),grid_prior_mean_usd=ps[:,:,0].ravel(),grid_prior_sd_usd=ps[:,:,1].ravel(),split=np.repeat(np.where(train,'PROPOSED_TRAIN','PROPOSED_DEVELOPMENT'),G)))
 frame.to_parquet(P/'price_statistics.parquet',index=False)
 np.savez_compressed(P/'statistics.npz',statistics=stats,times=np.array([str(t) for t in times]),observation_cutoffs=np.array([str(t) for t in times]))
 top=Topology(pd.read_parquet(TOPO));coverage=[];details=[]
 for rule,available in [('A_MASK',n>0),('B_CAUSAL_GRID_PRIOR',(n>0)|(pn>0)),('C_CAUSAL_CITY_PRIOR',(n>0)|np.broadcast_to(city_n>0,n.shape))]:
  for h in (1,2,3):
   for g in range(G):
    dest=list(top.paths(g,h));supported=available[:,dest].sum(1);boundary=len(top.edges[g])<8
    coverage.append(dict(rule=rule,hop=h,grid=g,boundary=boundary,contexts=N,reachable_destinations=len(dest),supported_candidate_instances=int(supported.sum()),unsupported_candidate_instances=int((len(dest)-supported).sum()),coverage_pct=float(100*supported.mean()/len(dest)),empty_contexts=int((supported==0).sum()),stay_unobserved_contexts=int((~available[:,g]).sum())))
   # Time-of-day and individual-slot aggregate inventory (actual graph counts).
   reach=np.array([len(top.paths(g,h)) for g in range(G)]);sup=np.stack([available[:,list(top.paths(g,h))].sum(1) for g in range(G)],1)
   for i,t in enumerate(times):details.append(dict(rule=rule,hop=h,decision_utc=str(t),local_half_hour=t.tz_convert('America/New_York').hour*2+t.minute//30,candidate_instances=int(reach.sum()),supported=int(sup[i].sum()),unsupported=int(reach.sum()-sup[i].sum()),empty_contexts=int((sup[i]==0).sum())))
 pd.DataFrame(coverage).to_csv(P/'hop_support_coverage.csv',index=False);pd.DataFrame(details).to_csv(P/'price_support_inventory.csv',index=False)
 earlier=pd.read_csv(P.parent/'bounded_hop_coverage.csv');i=times.get_loc(pd.Timestamp('2026-01-05T08:00Z'));actual=sum(not (n[i,list(top.paths(g,h))]>0).any() for h in (1,2,3) for g in range(G));assert actual==77
 write('normalization_contract.json',dict(status='PROPOSED_SPLIT_NOT_ACTIVATED',zero_minima=[0,0],positive_denominators=bounds.tolist(),fit_window='Jan1-Feb15 2026 inclusive',development_window='Feb16-Feb28 2026 inclusive',refit_on_development=False,quantization=False,missing='NaN in stored statistics; not a zero fare',out_of_range_development_by_channel=exceed[~train].sum(axis=(0,1)).tolist(),policy='REJECT; no silent clipping',fallback_bounds='Not fitted: candidate fallback policies remain non-executing',train_in_range=bool(not exceed[train].any())))
 hashes={str(SOURCE):sha(SOURCE),str(TOPO):sha(TOPO)}
 manifest=dict(version='RECORDING16_CAUSAL_PRICE_INPUTS_V1',status='PREPARED_PENDING_METHODOLOGY_APPROVAL',statistic='POPULATION_SD_DDOF0',window_minutes=180,minimum_support=1,units='USD',grid_assignment='pickup PUGridID; verified existing 142-grid map',protected_labels_used=False,source_hashes=hashes,population=counts,decision_count=N,grid_count=G,grid_time_rows=len(frame),availability='pickup < decision; dropoff <= decision; pickup >= decision-180min',availability_limitation='Completion-time availability research assumption; not verified TLC publication latency',source_window='Jan1-Feb28 2026 pickup times only; no pre-Jan warm-start observations',first_boundary='Jan1 00:00 has no available history and fails support',split_status='PROPOSED_NOT_APPROVED; previously exposed development data, not independent final test',earlier_empty_contexts_reproduced=int(actual),bundle_sha256=sha(P/'statistics.npz'),parquet_sha256=sha(P/'price_statistics.parquet'),source_identity_check='Unique 64-bit pandas hashes of month:prepared_row; collision would fail closed',source_max_fare=maxfare)
 write('causal_price_statistics_manifest.json',manifest);write('source_provenance.json',dict(source_hashes=hashes,builder_sha256=sha(__file__),prior_source_bindings=json.loads((P.parent/'provenance.json').read_text()),protected_data_access=False))
 print(json.dumps(dict(population=counts,bounds=bounds.tolist(),exceed=exceed[~train].sum(axis=(0,1)).tolist(),rows=len(frame))))
if __name__=='__main__':main()
