"""Offline Master Document 3 evidence. No runtime/model imports or protected rows."""
from pathlib import Path
import sys,json,hashlib
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp
from scipy.stats import skew
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results_v2/publication/meeting_review_03'
PBASE=22.354198442390455; LBASE=4.616983790655043
LABELS=['[0,2)','[2,5)','[5,10)','[10,20)','[20,45)','[45,75]']
EDGES=np.array([0,2,5,10,20,45,75.])
SOURCE=ROOT/'data/processed/price_distance_sensitivity_record029/cleaned_price_distance_jan_mar_2026.parquet'
OD_SOURCE=ROOT/'data/processed/spatial_3km_jan_mar_2026/trips_jan_mar_2026.parquet'
EVIDENCE=ROOT/'results_v2/publication/tables/two_episode_passenger_acceptance_details.csv'

def digest(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def save(name,f):f.to_csv(OUT/'tables'/f'{name}.csv',index=False)
def categories(d):
 d=np.asarray(d,float);i=np.searchsorted(EDGES,d,side='right')-1;i[d==75]=5
 return np.where(~np.isfinite(d)|(d<0),-2,np.where(d>75,-1,i)).astype('int8')
def elasticity(d,p):
 d,p=np.asarray(d,float),np.asarray(p,float);r=(p-PBASE)/PBASE
 return np.divide((d-LBASE)/LBASE,r,out=np.full(np.broadcast(d,p).shape,np.nan),where=np.isfinite(d)&np.isfinite(p)&(r!=0))
def time_guard(d):
 t=pd.to_datetime(d)
 if t.isna().any() or not ((t>='2026-01-01')&(t<'2026-03-16')).all():raise ValueError('Outside Jan1-Mar15 analysis window')
def metrics(a):
 a=np.asarray(a,float);a=a[np.isfinite(a)]
 if not len(a):return dict(N=0)
 q=np.quantile(a,[.005,.01,.025,.05,.25,.5,.75,.95,.975,.99,.995])
 return dict(N=len(a),mean=a.mean(),population_SD=a.std(),minimum=a.min(),maximum=a.max(),skewness=skew(a,bias=True),**dict(zip(['P005','P01','P025','P05','P25','median','P75','P95','P975','P99','P995'],q)),fraction_above_8=np.mean(a>8),fraction_below_02=np.mean(a<.2))
def exp_probs(edges,rate):
 e=np.asarray(edges,float);z=e-e[0];w=np.diff(e)
 if rate<1e-10:return w/(e[-1]-e[0])
 logs=-rate*z[:-1]+np.log(-np.expm1(-rate*w))-np.log(-np.expm1(-rate*z[-1]))
 return np.exp(logs-logsumexp(logs))
def zipf_probs(k,alpha,order=None):
 lp=-alpha*np.log(np.arange(1,k+1));p=np.exp(lp-logsumexp(lp))
 if order is None:return p
 out=np.empty(k);out[order]=p;return out
def loss(counts,p):
 counts=np.asarray(counts);use=counts>0
 if not counts.sum():return np.nan
 if (p[use]<=0).any():return np.inf
 return float(-np.dot(counts[use],np.log(p[use]))/counts.sum())
def action_mask(actions,lo,hi):return (np.asarray(actions)*PBASE>=lo)&(np.asarray(actions)*PBASE<=hi)
def plot6(name,title,draw,ylabel):
 fig,axs=plt.subplots(2,3,figsize=(15,8))
 for i,ax in enumerate(axs.flat):draw(i,ax);ax.set_title(LABELS[i]+' km');ax.set_ylabel(ylabel);ax.grid(alpha=.15)
 fig.suptitle(title,fontsize=13);fig.tight_layout(rect=(0,.04,1,.94));fig.savefig(OUT/'figures'/f'{name}.png',dpi=160);plt.close(fig)

def main():
 for x in ['tables','figures','data']:(OUT/x).mkdir(parents=True,exist_ok=True)
 contractpath=ROOT/'results/analysis/2026-11-15_source_aligned_slot_pricing_v3/methodology_contract.json';contract=json.loads(contractpath.read_text());assert contract['P_base']==PBASE and contract['L_base']==LBASE;actions=np.asarray(contract['actions'])
 frozen=[EVIDENCE,contractpath,ROOT/'results_v2/pricing_dqn/2026-11-20_multi_episode_orchestration/slot_metrics.json',ROOT/'src/simulation/od_pricing_runtime.py',ROOT/'src/pricing/od_contract.py',ROOT/'src/dispatch/dispatch.py']
 before={str(p.relative_to(ROOT)):digest(p) for p in frozen}
 print('Reading bounded Jan1-Mar15 historical sensitivity source',flush=True)
 f=pd.read_parquet(SOURCE,filters=[('pickup_timestamp','>=',pd.Timestamp('2026-01-01')),('pickup_timestamp','<',pd.Timestamp('2026-03-16'))]);time_guard(f.pickup_timestamp)
 f['distance_km']=f.trip_distance*1.609344;f['category']=categories(f.distance_km);f['split']=np.where(f.pickup_timestamp<'2026-03-01','calibration','development')
 f['r_P']=(f.fare-PBASE)/PBASE;f['epsilon']=elasticity(f.distance_km,f.fare)
 f['source_valid']=np.isfinite(f[['fare','distance_km']]).all(axis=1)&(f.fare>0)&(f.distance_km>0)&(f.trip_distance<=100)
 f['scope']=f.source_valid&(f.distance_km>=1.5)&(f.distance_km<75)
 f['resolved']=f.r_P.abs()>=.05;f['valid']=f.scope&f.resolved&np.isfinite(f.epsilon)
 f['positive']=f.valid&(f.epsilon>0)
 f['T_group']=np.select([f.hour<4,f.hour<6,f.hour<16],['T1','T2','T3'],default='T4')
 population=[];summary=[];den=[];hist=[];fare=[]
 for (split,c),g in f.groupby(['split','category'],sort=True):
  name=LABELS[c] if c>=0 else ('ABOVE_75_KM' if c==-1 else 'INVALID_DISTANCE')
  sequential=np.select([~g.source_valid,g.distance_km<1.5,g.distance_km>=75,g.r_P==0,~g.resolved,~np.isfinite(g.epsilon)],['INVALID_SOURCE','BELOW_1_5_KM','AT_OR_ABOVE_75_KM','ZERO_DENOMINATOR','BELOW_5PCT_DENOMINATOR','NONFINITE_RATIO'],default='VALID_SIGNED')
  row=dict(split=split,category=name,source_N=len(g),eligible_trip_N=int(g.scope.sum()),valid_signed_N=int(g.valid.sum()),positive_N=int(g.positive.sum()),negative_N=int((g.valid&(g.epsilon<0)).sum()),zero_N=int((g.valid&(g.epsilon==0)).sum()),source_below_1_5=int((g.distance_km<1.5).sum()),source_at_or_above_75=int((g.distance_km>=75).sum()))
  row.update({'excluded_'+k:int((sequential==k).sum()) for k in ['INVALID_SOURCE','BELOW_1_5_KM','AT_OR_ABOVE_75_KM','ZERO_DENOMINATOR','BELOW_5PCT_DENOMINATOR','NONFINITE_RATIO']});assert row['source_N']==row['valid_signed_N']+sum(v for k,v in row.items() if k.startswith('excluded_'));population.append(row)
  for sign,m in [('signed',g.valid),('positive',g.positive)]:summary.append(dict(split=split,category=name,population=sign,**metrics(g.loc[m,'epsilon'])))
  for threshold in [0,.05]:
   v=g.scope&(g.r_P!=0)&(g.r_P.abs()>=threshold)&np.isfinite(g.epsilon)
   den.append(dict(split=split,category=name,denominator_threshold=threshold,scope_N=int(g.scope.sum()),excluded=int(g.scope.sum()-v.sum()),negative_N=int((v&(g.epsilon<0)).sum()),**metrics(g.loc[v,'epsilon'])))
  # Exact signed coverage: negative underflow, 16 intervals [0,8), and [8,+inf).
  edges=np.r_[-np.inf,np.arange(0,8.5,.5),np.inf];counts=np.histogram(g.loc[g.valid,'epsilon'],edges)[0];assert counts.sum()==g.valid.sum()
  for j,n in enumerate(counts):hist.append(dict(split=split,category=name,bin_index=j-1,lower=edges[j],upper=edges[j+1],count=n,percentage=100*n/max(counts.sum(),1),probability=n/max(counts.sum(),1),cumulative_probability=counts[:j+1].sum()/max(counts.sum(),1)))
  # Fare boundaries use all positive valid source fares in category, NOT epsilon eligibility.
  v=g.loc[g.source_valid,'fare'];s=metrics(v)
  if len(v):fare.append(dict(split=split,category=name,valid_fare_N=len(v),Pbase=PBASE,**{k:val for k,val in s.items() if k not in ['fraction_above_8','fraction_below_02']},raw_min_factor=v.min()/PBASE,raw_max_factor=v.max()/PBASE,robust_min_factor=s['P01']/PBASE,robust_max_factor=s['P99']/PBASE,raw_max_over_P99=v.max()/s['P99']))
 save('population_reconciliation',pd.DataFrame(population));save('elasticity_statistics',pd.DataFrame(summary));save('denominator_diagnostic',pd.DataFrame(den));save('signed_histogram',pd.DataFrame(hist));save('fare_boundaries',pd.DataFrame(fare))
 compact=['source_row_index','pickup_timestamp','weather_code','hour','distance_km','category','split','r_P','epsilon','source_valid','scope','resolved','valid','positive']
 f[compact].to_parquet(OUT/'data/trip_elasticity.parquet',index=False,compression='zstd')
 selected_hash=hashlib.sha256(pd.util.hash_pandas_object(f[['source_row_index','pickup_timestamp','fare','trip_distance','weather_code']],index=False).values.tobytes()).hexdigest()
 print('Population and exclusions reconciled; fitting common-bin candidates',flush=True)
 fits=[];curves=[];supports=[]
 for c in range(6):
  train=f.loc[(f.split=='calibration')&(f.category==c)&f.positive,'epsilon'].to_numpy();dev=f.loc[(f.split=='development')&(f.category==c)&f.positive,'epsilon'].to_numpy()
  if len(train)<2:continue
  lo,hi=train.min(),train.max();edges=np.unique(np.r_[lo,np.arange(.5,8.01,.5)[(np.arange(.5,8.01,.5)>lo)&(np.arange(.5,8.01,.5)<hi)],hi]);counts=np.histogram(train,edges)[0];inside=(dev>=lo)&(dev<=hi);vc=np.histogram(dev[inside],edges)[0];ep=counts/counts.sum()
  opt=minimize_scalar(lambda z:loss(counts,exp_probs(edges,z)),bounds=(0,100),method='bounded');rate=float(opt.x)
  if loss(counts,exp_probs(edges,0))<opt.fun:rate=0.
  models=[('empirical',None,ep),('truncated_exponential',rate,exp_probs(edges,rate))]
  for mode,order in [('zipf_elasticity_order',None),('zipf_training_frequency_rank',np.argsort(-counts,kind='stable'))]:
   opt=minimize_scalar(lambda z:loss(counts,zipf_probs(len(counts),z,order)),bounds=(0,20),method='bounded');alpha=float(opt.x)
   if loss(counts,zipf_probs(len(counts),0,order))<opt.fun:alpha=0.
   models.append((mode,alpha,zipf_probs(len(counts),alpha,order)))
  supports.append(dict(category=LABELS[c],calibration_positive_N=len(train),development_positive_N=len(dev),lower=lo,upper=hi,development_below=int((dev<lo).sum()),development_above=int((dev>hi).sum()),development_outside_fraction=float((~inside).mean()),fit_bins=len(counts)))
  for name,param,prob in models:
   assert np.isclose(prob.sum(),1,atol=1e-12)
   fits.append(dict(category=LABELS[c],model=name,parameter=param,parameter_name='lambda' if name=='truncated_exponential' else ('alpha' if name.startswith('zipf') else 'none'),train_N=len(train),development_N=len(dev),development_in_support_N=int(inside.sum()),development_outside_N=int((~inside).sum()),train_log_loss=loss(counts,prob),development_in_support_log_loss=loss(vc,prob),development_full_log_loss=np.inf if (~inside).any() else loss(vc,prob),train_total_variation=.5*np.abs(ep-prob).sum(),train_max_bin_cdf_difference=np.max(np.abs(np.cumsum(ep)-np.cumsum(prob))),development_total_variation=.5*np.abs(vc/max(vc.sum(),1)-prob).sum()))
   rank=np.empty(len(counts),int);rank[np.argsort(-counts,kind='stable')]=np.arange(1,len(counts)+1)
   for j,p in enumerate(prob):curves.append(dict(category=LABELS[c],model=name,bin_index=j,lower=edges[j],upper=edges[j+1],observed_count=counts[j],observed_probability=ep[j],fitted_probability=p,development_count=vc[j],training_frequency_rank=rank[j]))
 save('fit_comparison',pd.DataFrame(fits));save('fit_bin_probabilities',pd.DataFrame(curves));save('positive_support',pd.DataFrame(supports))
 # Weather/time support preserved. Fallback counts recomputed within each distance, never borrowed across distances.
 mappingpath=ROOT/'results/analysis/2026-11-14_pricing_v2_time_specific_weather/weather_time_grouping_contract.json';mapping={(int(r['raw_weather_code']),r['T_group']):r.get('time_specific_weather_group','') for r in json.loads(mappingpath.read_text())['mapping']}
 support=f.groupby(['split','category','weather_code','T_group'],observed=True).agg(source_N=('epsilon','size'),valid_signed_N=('valid','sum'),positive_N=('positive','sum')).reset_index();rows=[]
 for c in range(6):
  train=support[(support.split=='calibration')&(support.category==c)];tot=int(train.positive_N.sum())
  for r in support[support.category==c].itertuples():
   sid=mapping.get((int(r.weather_code),r.T_group),'');cluster=sum(int(x.positive_N) for x in train.itertuples() if sid and mapping.get((int(x.weather_code),x.T_group),'')==sid)
   raw=int(train.loc[train.weather_code==r.weather_code,'positive_N'].sum());time=int(train.loc[train.T_group==r.T_group,'positive_N'].sum())
   opts=[(sid,cluster)]+([(f'RAW_{int(r.weather_code)}',raw)] if r.T_group=='T1' else [])+[(r.T_group+'_POOLED',time),('DISTANCE_POOLED',tot)]
   chosen=next(((s,n) for s,n in opts if s and n>=5000),('UNSUPPORTED',0))
   rows.append(dict(split=r.split,category=LABELS[c],weather_code=r.weather_code,T_group=r.T_group,source_N=r.source_N,positive_N=r.positive_N,candidate_condition=chosen[0],calibration_pool_N=chosen[1],status='DIAGNOSTIC_ONLY_NOT_APPROVED'))
 save('weather_time_distance_support',pd.DataFrame(rows))
 fare=pd.DataFrame(fare);cal=fare[fare.split=='calibration'].set_index('category');am=[]
 for label in LABELS:
  r=cal.loc[label]
  for mode,lo,hi in [('raw',r.minimum,r.maximum),('P01_P99',r.P01,r.P99)]:
   mask=action_mask(actions,lo,hi)
   for j,a in enumerate(actions):am.append(dict(category=label,range=mode,Pmin=lo,Pmax=hi,action=j,factor=a,offered_price=a*PBASE,feasible=bool(mask[j]),feasible_action_count=int(mask.sum()),empty_mask=not mask.any()))
 save('action_feasibility',pd.DataFrame(am))
 # Original passenger evidence only; fixed prices and original draws.
 a=pd.read_csv(EVIDENCE);assert len(a)==68845 and a.request_id.is_unique
 assert [int(a[k].sum()) for k in ['accepted','rejected','assigned','accepted_unmatched']]==[18218,50627,14834,3384]
 assert abs(a.successful_dispatch_reward_usd.sum()-326987.19694548374)<1e-7
 raw=a.p_base_usd+(a.p_base_usd/a.sampled_elasticity)*((a.trip_distance_km-a.l_base_km)/a.l_base_km)
 assert np.max(abs(raw-a.maximum_acceptable_price_usd))<1e-9;assert (a.accepted==(a.offered_price_usd<=raw)).all();a['category']=categories(a.trip_distance_km)
 cf=[];orig=[]
 for c,g in a.groupby('category'):
  label=LABELS[c] if c>=0 else 'OUTSIDE';orig.append(dict(category=label,N=len(g),accepted=int(g.accepted.sum()),rejected=int(g.rejected.sum()),assigned=int(g.assigned.sum()),accepted_unmatched=int(g.accepted_unmatched.sum()),acceptance_rate=g.accepted.mean()))
  if c<0:continue
  r=cal.loc[label];v=raw.loc[g.index];offer=g.offered_price_usd
  for mode,lo,hi in [('raw',r.minimum,r.maximum),('P01_P99',r.P01,r.P99)]:
   for rule,ceiling in [('unbounded',v),('lower_only',np.maximum(v,lo)),('two_sided_diagnostic',np.minimum(hi,np.maximum(v,lo)))]:
    accept=offer<=ceiling
    cf.append(dict(category=label,range=mode,rule=rule,N=len(g),negative_raw=int((v<0).sum()),below_min=int((v<lo).sum()),above_max=int((v>hi).sum()),accepted=int(accept.sum()),changed=int((accept!=g.accepted).sum()),rejected_to_accepted=int((accept&~g.accepted).sum()),accepted_to_rejected=int((~accept&g.accepted).sum()),acceptance_rate=accept.mean(),rate_change_pp=100*(accept.mean()-g.accepted.mean())))
 save('original_acceptance',pd.DataFrame(orig));save('passenger_ceiling_counterfactual',pd.DataFrame(cf))
 unmatched=a[a.accepted_unmatched];driver=a.groupby('offered_price_usd').agg(N=('request_id','size'),accepted=('accepted','sum'),assigned=('assigned','sum'),accepted_unmatched=('accepted_unmatched','sum')).reset_index();save('unmatched_by_offer',driver)
 # January OD: existing support counts; one January-only trip read for causal distance variation.
 odpath=ROOT/'results_v2/pricing_dqn/2026-11-17_feasible_od_validation/od_feasibility.json';odmeta=json.loads(odpath.read_text());od=pd.DataFrame(odmeta['pair_counts'],columns=['origin','destination','count'])
 assert odmeta['start']=='2026-01-01' and odmeta['end_exclusive']=='2026-02-01'
 od['local_probability']=od['count']/od.groupby('origin')['count'].transform('sum');assert np.allclose(od.groupby('origin').local_probability.sum(),1)
 glob=od.groupby('destination')['count'].sum().rename('count').reset_index();glob['global_probability']=glob['count']/glob['count'].sum();glob['global_rank']=glob['count'].rank(method='min',ascending=False).astype(int)
 od=od.merge(glob[['destination','global_probability','global_rank']],on='destination');od['local_rank']=od.groupby('origin')['count'].rank(method='min',ascending=False).astype(int);od['rank_difference']=od.local_rank-od.global_rank
 save('global_destination_popularity',glob.sort_values(['global_rank','destination']));save('local_destination_popularity',od.sort_values(['origin','local_rank','destination']))
 top=[]
 for origin,g in od.groupby('origin'):
  g=g.sort_values(['count','destination'],ascending=[False,True])
  for k in [1,3,5,10,20]:top.append(dict(origin=origin,k=k,destinations=len(g),coverage=g.head(k).local_probability.sum(),source_requests=g['count'].sum()))
 save('destination_topk_coverage',pd.DataFrame(top))
 thresholds=[];pair=od.set_index(['origin','destination'])
 for threshold in [.001,.005]:
  keep=od.local_probability>=threshold;lookup=set(zip(od.loc[keep,'origin'],od.loc[keep,'destination']));retained=np.array([(o,d) in lookup for o,d in zip(a.origin_grid,a.destination_grid)])
  thresholds.append(dict(threshold=threshold,retained_pairs=int(keep.sum()),removed_pairs=int((~keep).sum()),retained_request_mass=od.loc[keep,'count'].sum()/od['count'].sum(),origins_empty=len(set(od.origin)-set(od.loc[keep,'origin'])),development_population='68,845 recorded two-episode requests only',development_requests=len(a),potential_fallback_requests=int((~retained).sum()),potential_fallback_fraction=float((~retained).mean())))
 save('popularity_threshold_coverage',pd.DataFrame(thresholds))
 print('Reading January-only OD distances; no March17-31 access',flush=True)
 jan=pd.read_parquet(OD_SOURCE,columns=['tpep_pickup_datetime','tpep_dropoff_datetime','trip_distance','fare_amount','PUGridID','DOGridID'],filters=[('tpep_pickup_datetime','>=',pd.Timestamp('2026-01-01')),('tpep_pickup_datetime','<',pd.Timestamp('2026-02-01'))])
 dur=(jan.tpep_dropoff_datetime-jan.tpep_pickup_datetime).dt.total_seconds();valid=np.isfinite(jan[['trip_distance','fare_amount']]).all(axis=1)&np.isfinite(dur)&(dur>0)&(jan.trip_distance>=0)&(jan.fare_amount>=0)
 jan=jan.loc[valid].copy();jan['distance_km']=jan.trip_distance*1.609344
 js=jan.groupby(['PUGridID','DOGridID']).distance_km.agg(['size','mean','median','std','min','max']).reset_index();assert js['size'].sum()==od['count'].sum()
 assert js.set_index(['PUGridID','DOGridID'])['size'].to_dict()==pair['count'].to_dict()
 js['representative_category']=categories(js['median']);distlookup=js.set_index(['PUGridID','DOGridID'])['representative_category'].to_dict();jan['actual_category']=categories(jan.distance_km);jan['representative_category']=[distlookup[x] for x in zip(jan.PUGridID,jan.DOGridID)];jan['category_mismatch']=jan.actual_category!=jan.representative_category
 mix=jan.groupby(['PUGridID','DOGridID']).agg(category_count=('actual_category','nunique'),category_mismatch_fraction=('category_mismatch','mean')).reset_index();js=js.merge(mix,on=['PUGridID','DOGridID']);save('january_od_distance_variation',js)
 devrep=np.array([distlookup.get((o,d),-3) for o,d in zip(a.origin_grid,a.destination_grid)]);known=devrep!=-3
 boundary=dict(january_eligible_N=len(jan),pairs=len(js),pairs_spanning_multiple_categories=int((js.category_count>1).sum()),january_request_category_mismatch=float(jan.category_mismatch.mean()),development_known_requests=int(known.sum()),development_unseen_requests=int((~known).sum()),development_category_mismatch=float((devrep[known]!=a.category.to_numpy()[known]).mean()),median_distance_is_candidate_not_existing_runtime_field=True)
 (OUT/'data/od_boundary_diagnostic.json').write_text(json.dumps(boundary,indent=2)+'\n')
 # Presentation: only existing empirical tables, all units and populations explicit.
 H=pd.DataFrame(hist);F=pd.DataFrame(curves);C=pd.DataFrame(cf);O=pd.DataFrame(orig);fitdf=pd.DataFrame(fits)
 def histogram(c,ax,percent=False):
  h=H[(H.split=='calibration')&(H.category==LABELS[c])];ax.bar(np.arange(len(h)),h.percentage if percent else h['count']);ax.set_xticks([0,1,5,9,13,17],['<0','0–.5','2–2.5','4–4.5','6–6.5','≥8']);ax.set_xlabel(f'Elasticity bins; N={int(h["count"].sum()):,}')
 plot6('01_elasticity_counts','Signed trip elasticity • Jan–Feb 2026 • 5% denominator rule\nSource: tables/signed_histogram.csv',histogram,'Requests')
 plot6('01b_elasticity_percent','Signed trip elasticity percentages • Jan–Feb 2026\nSource: tables/signed_histogram.csv',lambda c,ax:histogram(c,ax,True),'Percent of valid signed observations')
 def ecdf(c,ax):
  h=H[(H.split=='calibration')&(H.category==LABELS[c])];ax.step(np.arange(len(h)),h.cumulative_probability,where='post');ax.set_xlabel(f'Ordered bin index (underflow through overflow); N={int(h["count"].sum()):,}');ax.set_ylim(0,1)
 plot6('01c_empirical_cdf','Binned empirical CDF • Jan–Feb 2026 • signed valid population\nSource: tables/signed_histogram.csv',ecdf,'Cumulative probability')
 def fitted(c,ax,zipf=False):
  names=['empirical','zipf_elasticity_order','zipf_training_frequency_rank'] if zipf else ['empirical','truncated_exponential']
  for name in names:
   g=F[(F.category==LABELS[c])&(F.model==name)];par=fitdf[(fitdf.category==LABELS[c])&(fitdf.model==name)].parameter.iloc[0];label=name.replace('zipf_','')+(f' ({par:.3g})' if name!='empirical' else '')
   ax.plot(g.bin_index,g.fitted_probability,marker='.',label=label)
  ax.set_xlabel(f'Elasticity-ordered finite bin index; N={int(g.observed_count.sum()):,}');ax.legend(fontsize=6)
 plot6('02_exponential_fit','Positive elasticity • Jan–Feb common-bin maximum likelihood\nSource: tables/fit_bin_probabilities.csv; lambda shown',lambda c,ax:fitted(c,ax),'Bin probability')
 plot6('03_zipf_fit','Positive elasticity • Jan–Feb finite Zipf; alpha shown\nSource: tables/fit_bin_probabilities.csv',lambda c,ax:fitted(c,ax,True),'Bin probability')
 def rankplot(c,ax):
  g=F[(F.category==LABELS[c])&(F.model=='zipf_training_frequency_rank')].sort_values('training_frequency_rank');ax.loglog(g.training_frequency_rank,g.observed_probability,'o-',label='Empirical');ax.loglog(g.training_frequency_rank,g.fitted_probability,label='Zipf');ax.set_xlabel(f'Training frequency rank; N={int(g.observed_count.sum()):,}');ax.legend(fontsize=7)
 plot6('03b_zipf_rank_frequency','Training-ranked bins • Jan–Feb • ranks are NOT elasticity\nSource: tables/fit_bin_probabilities.csv',rankplot,'Probability (log scale)')
 fig,ax=plt.subplots(figsize=(10,5));x=np.arange(6);o=O.set_index('category').reindex(LABELS);ax.bar(x,100*o.acceptance_rate,label='Accepted');ax.bar(x,100*(1-o.acceptance_rate),bottom=100*o.acceptance_rate,label='Rejected');ax.set_xticks(x,LABELS);ax.set(xlabel='Actual trip distance (km)',ylabel='Percent',title='Original two episodes • N=68,845 • no changed decisions\nSource: tables/original_acceptance.csv');ax.legend();fig.tight_layout();fig.savefig(OUT/'figures/04_original_acceptance.png',dpi=160);plt.close(fig)
 fig,ax=plt.subplots(figsize=(10,5));g=cal.reindex(LABELS);ax.plot(x,g.minimum,'o-',label='Raw min');ax.plot(x,g.maximum,'o-',label='Raw max');ax.plot(x,g.P01,'--',label='P01');ax.plot(x,g.P99,'--',label='P99');ax.axhline(PBASE,color='k',label='Pbase');ax.set_yscale('log');ax.set_xticks(x,LABELS);ax.set(xlabel='Distance (km)',ylabel='USD (log scale)',title=f'Jan–Feb source fare boundaries • N={int(g.valid_fare_N.sum()):,}\nSource: tables/fare_boundaries.csv');ax.legend();fig.tight_layout();fig.savefig(OUT/'figures/05_fare_boundaries.png',dpi=160);plt.close(fig)
 def fareplot(c,ax):
  g=f[(f.split=='calibration')&(f.category==c)&f.source_valid];vals=g.fare.to_numpy();counts,edges=np.histogram(vals,bins=np.geomspace(vals.min(),vals.max(),51));ax.stairs(counts,edges);ax.set_xscale('log');ax.set_yscale('symlog',linthresh=1);ax.set_xlabel(f'TLC fare_amount USD (log); N={len(g):,}')
 plot6('05b_fare_distribution','Jan–Feb positive source fares • full tails retained\nSource: source-referenced trip data and tables/fare_boundaries.csv',fareplot,'Requests (symlog)')
 fig,ax=plt.subplots(figsize=(10,5));ax.plot(np.arange(1,len(glob)+1),glob.sort_values('count',ascending=False).global_probability,label='Global');origins=od.groupby('origin')['count'].sum().nlargest(3).index
 for origin in origins:ax.plot(np.arange(1,len(od[od.origin==origin])+1),od[od.origin==origin].sort_values('local_probability',ascending=False).local_probability,label=f'Origin {origin}')
 ax.set(xlabel='Destination frequency rank',ylabel='Probability',title=f'January local vs global popularity • N={int(od["count"].sum()):,}\nSource: tables/local_destination_popularity.csv');ax.legend();fig.tight_layout();fig.savefig(OUT/'figures/07_destination_popularity.png',dpi=160);plt.close(fig)
 fig,ax=plt.subplots(figsize=(10,5))
 for rule in C.rule.unique():
  g=C[(C.range=='P01_P99')&(C.rule==rule)].set_index('category').reindex(LABELS);ax.plot(x,100*g.acceptance_rate,'o-',label=rule)
 ax.set_xticks(x,LABELS);ax.set(xlabel='Recorded distance (km)',ylabel='Acceptance %',title='Offline ceiling diagnostic • N=68,845 • fixed recorded offers/draws\nJan–Feb P01/P99 candidates; tables/passenger_ceiling_counterfactual.csv');ax.legend();fig.tight_layout();fig.savefig(OUT/'figures/08a_ceiling_diagnostic.png',dpi=160);plt.close(fig)
 fig,ax=plt.subplots(figsize=(10,5));g=driver[driver.accepted_unmatched>0];ax.bar(g.offered_price_usd.astype(str),g.accepted_unmatched);ax.set(xlabel='Recorded offered fare USD',ylabel='Accepted-unmatched requests',title='Original two episodes • 3,384 accepted-unmatched\nSource: tables/unmatched_by_offer.csv; causes not attributable');fig.tight_layout();fig.savefig(OUT/'figures/08b_unmatched.png',dpi=160);plt.close(fig)
 assert before=={str(p.relative_to(ROOT)):digest(p) for p in frozen}
 info=dict(status='EMPIRICAL_ANALYSIS_COMPLETE_NOT_RUNTIME_APPROVED',calibration='2026-01-01 <= pickup < 2026-03-01',development='2026-03-01 <= pickup < 2026-03-16',protected_period_accessed=False,Pbase=PBASE,Lbase_km=LBASE,reference_reestimated=False,source=str(SOURCE.relative_to(ROOT)),source_selected_rows_sha256=selected_hash,source_rows=len(f),calibration_source_N=int((f.split=='calibration').sum()),development_source_N=int((f.split=='development').sum()),sampling_proposal='POSITIVE_DISTANCE_CONDITIONED_EMPIRICAL; not activated',primary_filter='source valid; 1.5 <= km <75; abs(relative fare deviation)>=0.05; finite signed epsilon',primary_positive_subset='epsilon>0; negative/zero retained in signed evidence',parameter_optimization='lambda in [0,100], alpha in [0,20]; scalar common-bin MLE incl uniform zero boundary',likelihood='multinomial cross entropy on same finite training-derived positive-support bins; outside-support development has infinite full log loss; no pseudocounts',counterfactual='fixed original offers and draws; no assignment/revenue inference',original_requests=len(a),original_revenue=float(a.successful_dispatch_reward_usd.sum()),raw_ceiling_max_error=float(np.max(abs(raw-a.maximum_acceptable_price_usd))),unmatched_at_lowest_fare=int((unmatched.offered_price_usd==a.offered_price_usd.min()).sum()),od_boundary=boundary,preserved_sha256=before,source_sha256={str(p.relative_to(ROOT)):digest(p) for p in [contractpath,mappingpath,odpath,ROOT/'notebooks/plan/masterdocument/MASTER DOCUMENT1.docx',ROOT/'notebooks/plan/masterdocument/MASTER DOCUMENT3.docx',Path(__file__).resolve()]})
 (OUT/'manifest.json').write_text(json.dumps(info,indent=2)+'\n');print(json.dumps({k:info[k] for k in ['calibration_source_N','development_source_N','original_requests','unmatched_at_lowest_fare','od_boundary']},indent=2))
if __name__=='__main__':main()
