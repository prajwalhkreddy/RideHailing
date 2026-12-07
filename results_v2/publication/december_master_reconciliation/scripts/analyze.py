"""Bounded saved-evidence analysis only; no runtime/model imports or new draws."""
from pathlib import Path
import hashlib,json,sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parents[4]; O=Path(__file__).resolve().parents[1]
P=R/'results_v2/simulation/2026-11-17_prospective_acceptance_v1'
M=R/'results_v2/publication/meeting_review_03'
sources=[]
def read(p):
 p=Path(p);sources.append(p);return pd.read_csv(p)
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
b=read(P/'conditional_distance_bins.csv'); contract=json.loads((P/'sampling_contract.json').read_text());sources.append(P/'sampling_contract.json')
a=read(R/'results_v2/publication/tables/two_episode_passenger_acceptance_details.csv')
z=read(M/'two_episode_comparison_v3/data/two_episode_passenger_acceptance_details.csv')
labels=['[0,2)','[2,5)','[5,10)','[10,20)','[20,45)','[45,75]']
def cat(x):return np.minimum(np.searchsorted([2,5,10,20,45,75],np.asarray(x),side='right'),6)
a['cat']=cat(a.trip_distance_km);z['cat']=cat(z.L);b['cat']=cat(b.bin_lower_km)
# Exact empirical inverse-CDF quantiles; SD is population SD, not sample SD.
def stats(v,w=None):
 v=np.asarray(v,float);w=np.ones(len(v)) if w is None else np.asarray(w,float)
 if not len(v):return {}
 order=np.argsort(v);v=v[order];w=w[order];w=w/w.sum();mu=float(v@w)
 q=v[np.minimum(np.searchsorted(np.cumsum(w),[.1,.5,.9]),len(v)-1)]
 return dict(mean=mu,SD=float(np.sqrt((v-mu)**2@w)),P10=float(q[0]),P50=float(q[1]),P90=float(q[2]),minimum=float(v[0]),maximum=float(v[-1]))
rows=[];pmfs=[]
def compare(version,axis,group,e,g,weather='',time=''):
 ev=e.epsilon.to_numpy();ew=e.n_requests.to_numpy();gv=np.asarray(g,float)
 es=stats(ev,ew);gs=stats(gv)
 row=dict(version=version,axis=axis,group=group,weather=weather,time=time,empirical_unit='positive 0.5-km bin estimate weighted by historical requests',empirical_represented_N=int(ew.sum()),empirical_atoms=len(ev),generated_N=len(gv),**{'empirical_'+k:v for k,v in es.items()},**{'generated_'+k:v for k,v in gs.items()})
 if len(ev) and len(gv):
  row['generated_outside_empirical_support_pct']=100*float(((gv<ev.min())|(gv>ev.max())).mean())
  lo=min(ev.min(),gv.min());hi=max(ev.max(),gv.max());edges=np.geomspace(lo,hi*(1+1e-12),41) if hi>lo else np.array([lo-.000001,hi+.000001])
  ep=np.histogram(ev,edges,weights=ew)[0]/ew.sum();gp=np.histogram(gv,edges)[0]/len(gv)
  row['binned_total_variation']=float(np.abs(ep-gp).sum()/2)
  for i,(x,y) in enumerate(zip(ep,gp)):pmfs.append(dict(version=version,axis=axis,group=group,bin_lower=edges[i],bin_upper=edges[i+1],empirical_PMF=x,generated_PMF=y,bin_rule='left-inclusive; last right-inclusive; log edges shared within comparison'))
 rows.append(row)
pos=b[np.isfinite(b.epsilon)&b.epsilon.gt(0)]
for c in sorted(a.sensitivity_group.unique()):
 e=pos[pos.condition.eq(c)];g=a[a.sensitivity_group.eq(c)]
 compare('historical_13D','conditioning_pool',c,e,g.sampled_elasticity)
 for k,l in enumerate(labels):
  gg=g[g.cat.eq(k)&g.trip_distance_km.ge(1.5)&g.trip_distance_km.lt(75)]
  if len(gg):compare('historical_13D','pool_and_distance',c+' / '+l,e[e.cat.eq(k)],gg.sampled_elasticity)
for k,l in enumerate(labels):
 compare('historical_13D','distance',l,pos[pos.condition.eq('GLOBAL')&pos.cat.eq(k)],a[a.cat.eq(k)&a.trip_distance_km.ge(1.5)&a.trip_distance_km.lt(75)].sampled_elasticity)
# Raw weather/time generated summaries do not pretend pooled calibration is raw-weather evidence.
for (w,t,c),g in a.groupby(['weather_code','time_group','sensitivity_group']):
 compare('historical_13D','weather_time_selected_pool',str(w)+' / '+t+' / '+c,pos[pos.condition.eq(c)],g.sampled_elasticity,w,t)
# Current MD3 broad-distance empirical statistics are reused, not recomputed from protected data.
es=read(M/'tables/elasticity_statistics.csv');fits=read(M/'tables/fit_bin_probabilities.csv')
for k,l in enumerate(labels):
 e=es[(es.split=='calibration')&(es.population=='positive')&(es.category==l)]
 g=z[(z.cat==k)&z.calibration_distance_supported]
 if len(e):
  r=e.iloc[0];ss=stats(g.epsilon)
  rows.append(dict(version='revised_18D',axis='distance',group=l,empirical_unit='positive trip-level proxy (not binned estimator)',empirical_represented_N=int(r.N),generated_N=len(g),empirical_mean=r['mean'],empirical_SD=r.population_SD,empirical_P50=r['median'],empirical_minimum=r.minimum,empirical_maximum=r.maximum,**{'generated_'+key:v for key,v in ss.items()},limitation='Empirical P10/P90 absent from reused summary; distance-only comparison mixes weather/time; not a conditional goodness-of-fit test'))
  f=fits[(fits.model=='empirical')&(fits.category==l)].sort_values('bin_index')
  for j,r in enumerate(f.itertuples()):
   cnt=((g.epsilon>=r.lower)&((g.epsilon<r.upper) if j<len(f)-1 else (g.epsilon<=r.upper))).sum()
   pmfs.append(dict(version='revised_18D',axis='distance',group=l,bin_lower=r.lower,bin_upper=r.upper,empirical_PMF=r.observed_probability,generated_PMF=cnt/len(g) if len(g) else np.nan,bin_rule='saved calibration edges; final right inclusive'))
for (w,t,c),g in z.groupby(['weather_code','T_group','sensitivity_condition']):
 rows.append(dict(version='revised_18D',axis='weather_time_selected_pool',group=f'{w} / {t} / {c}',weather=w,time=t,generated_N=len(g),**{'generated_'+k:v for k,v in stats(g.epsilon).items()},limitation='No exact matching conditional calibration moments in reused summary; do not substitute distance marginal'))
# All 50 episodes: reuse aggregate counts/moments only; SD/quantiles not recoverable.
cur=read(R/'results_v2/publication/md3_fifty_episode_analysis/tables/conditional_sensitivity_draws.csv')
for (c,pool,level),g in cur.groupby(['category','condition','fallback_level']):
 rows.append(dict(version='MD3_50_episode_18D',axis='condition_distance',group=f'{c} / {pool} / {level}',generated_N=int(g.n.sum()),generated_mean=float(g.epsilon_sum.sum()/g.n.sum()),generated_minimum=g.epsilon_min.min(),generated_maximum=g.epsilon_max.max(),limitation='Saved aggregate only: PMF, SD and quantiles unavailable; exposures are not independent passengers'))
pd.DataFrame(rows).to_csv(O/'sensitivity_evidence_summary.csv',index=False);pd.DataFrame(pmfs).to_csv(O/'sensitivity_pmfs.csv',index=False)
fare=read(M/'tables/fare_boundaries.csv');act=read(M/'tables/action_feasibility.csv');price=[]
for k,l in enumerate(labels):
 f=fare[(fare.split=='calibration')&(fare.category==l)].iloc[0]
 aa=act[(act.category==l)&(act['range']=='P01_P99')].sort_values('action')
 # Some source versions spell the saved robust range differently.
 if not len(aa):aa=act[(act.category==l)&(act['range']!='raw')].sort_values('action')
 valid=(aa.offered_price>=f.P01)&(aa.offered_price<=f.P99);g=z[z.cat==k];old=a[a.cat==k]
 raw=g.P_base+(g.P_base/g.epsilon)*(g.L-g.L_base)/g.L_base
 floor=np.array([.01]*5+[2.9])[k];bounded=np.maximum(raw,floor)
 price.append(dict(category=l,empirical_valid_fare_N=int(f.N),raw_min_USD=f.minimum,raw_max_USD=f.maximum,candidate_lower_USD=f.P01,candidate_upper_USD=f.P99,lower_factor=f.P01/f.Pbase,upper_factor=f.P99/f.Pbase,permitted_action_indices=';'.join(map(str,aa.loc[valid,'action'].astype(int))),permitted_offers_USD=';'.join(f'{v:.10g}' for v in aa.loc[valid,'offered_price']),permitted_actions=int(valid.sum()),empty_mask=not valid.any(),action_set_coverage_pct=100*valid.mean(),epsilon_uniform_exploration_probability_per_valid_action=1/valid.sum(),nominal_fare_population_coverage_pct=98,coverage_note='P1/P99 nominal central interval; exact inclusive mass unavailable in summary (ties may increase coverage)',old_generated_N=len(old),old_offers_in_range_pct=100*old.offered_price_usd.between(f.P01,f.P99).mean(),revised_generated_N=len(g),revised_offers_in_range_pct=100*g.P_offer.between(f.P01,f.P99).mean(),revised_acceptance_pct=100*g.accepted.mean(),revised_assigned=int(g.assigned.sum()),floor_USD=floor,floor_class='OBSERVED_EMPIRICAL_MINIMUM',floor_increased_N=int((bounded>raw).sum()),floor_acceptance_changes=int(((g.P_offer<=raw)!=(g.P_offer<=bounded)).sum()),fallback_N=int(g.is_fallback.sum())))
pd.DataFrame(price).to_csv(O/'pricing_action_feasibility_analysis.csv',index=False)
# Small figures only, all derived from the output CSVs.
s=pd.DataFrame(rows);d=s[(s.version=='historical_13D')&(s.axis=='distance')]
fig,ax=plt.subplots(figsize=(8,4));x=np.arange(len(d));ax.bar(x-.18,d.empirical_mean,.36,label='Historical binned proxy, request-weighted');ax.bar(x+.18,d.generated_mean,.36,label='Saved generated draws, old 13D');ax.set_xticks(x,d.group);ax.set_ylabel('Mean proxy elasticity (dimensionless)');ax.set_xlabel('Trip distance (km); source scope starts at 1.5 km');ax.legend(fontsize=8);fig.tight_layout();fig.savefig(O/'figures/sensitivity_distance.png',dpi=160);plt.close(fig)
fig,ax=plt.subplots(figsize=(8,4));p=pd.DataFrame(price);ax.bar(p.category,p.permitted_actions);ax.set_ylim(0,7);ax.set_ylabel('Feasible actions out of seven');ax.set_xlabel('Distance category (km)');fig.tight_layout();fig.savefig(O/'figures/action_feasibility.png',dpi=160);plt.close(fig)
# Bounded analytical assertions, no runtime / model loading.
checks={}
def check(name,test):
 checks[name]=bool(test)
 if not test:raise AssertionError(name)
check('current50_generated_count',int(cur.n.sum())==2067097)
check('matched_two_episode_rows',len(a)==len(z)==68845)
check('stable_identity_pairing',set(zip(a.episode_id,a.request_id))==set(zip(z.episode,z.request_id)))
check('jan_feb_global_population',int(b[b.condition=='GLOBAL'].n_requests.sum())==5457435)
check('weighted_population_reconciliation',all(v['source_requests']==v['represented_requests']+v['excluded_bin_requests'] and np.isclose(sum(v['probabilities']),1) for v in contract['conditions'].values()))
check('global_weighted_mean',np.isclose(stats(pos[pos.condition=='GLOBAL'].epsilon,pos[pos.condition=='GLOBAL'].n_requests)['mean'],1.7259156936729738,atol=1e-12))
check('mask_counts',p.permitted_actions.tolist()==[3,2,3,4,5,6])
check('saved_mask_agreement',all(((g.offered_price>=g.Pmin)&(g.offered_price<=g.Pmax)).equals(g.feasible) for _,g in act.groupby(['category','range'])))
check('distance_conversion_km',np.allclose(z.original_distance_miles*1.609344,z.L))
check('offer_factor_usd',np.allclose(z.factor*z.P_base,z.P_offer))
raw=z.P_base+(z.P_base/z.epsilon)*(z.L-z.L_base)/z.L_base
check('raw_ceiling_formula',np.allclose(raw,z.P_raw))
check('bounded_ceiling_formula',np.allclose(np.where(z.cat<6,np.maximum(raw,np.array([.01]*5+[2.9])[np.minimum(z.cat,5)]),raw),z.P_bounded))
check('acceptance_equivalence',np.array_equal(z.P_offer<=z.P_bounded,z.accepted))
check('dispatch_reward',np.allclose(np.where(z.assigned,z.P_offer,0),z.reward_contribution))
check('protected_period_not_in_passenger_evidence',pd.to_datetime(z.slot,utc=True).max()<pd.Timestamp('2026-03-17',tz='UTC'))
check('new_sampler_calibration_period',contract['calibration_period']=='2026-01-01 <= pickup_timestamp < 2026-03-01')
check('raw_floor_all_requests_invariance',np.array_equal(z.P_offer<=raw,z.accepted))
summary=dict(checks=checks,passed=len(checks),failed=0,old_rows=len(a),revised_rows=len(z),old_conditions=sorted(a.sensitivity_group.unique()),saved_fare_range_labels=act['range'].unique().tolist(),generated_min_date=str(pd.to_datetime(z.slot,utc=True).min()),generated_max_date=str(pd.to_datetime(z.slot,utc=True).max()),floor_increased_N=int((z.P_bounded>z.P_raw).sum()),floor_increased_pct=100*float((z.P_bounded>z.P_raw).mean()),fallback_N=int(z.is_fallback.sum()),fallback_floor_increased_N=int(((z.P_bounded>z.P_raw)&z.is_fallback).sum()),supported_floor_increased_N=int(((z.P_bounded>z.P_raw)&~z.is_fallback).sum()),no_training=True,no_simulation=True)
(O/'analytical_validation.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
# Record only files actually used, plus static source evidence and governing documents.
sources += [R/'README.md',R/'notebooks/plan/masterdocument/FINAL_COMBINED_MASTER_DOCUMENT_NO_CONTENT_OMITTED.docx',R/'notebooks/plan/masterdocument/MASTER DOCUMENT1.docx',R/'src/pricing/distance_pricing.py',R/'src/simulation/distance_pricing_runtime.py',R/'src/pricing/prospective_binned_sampler.py',R/'src/pricing/od_contract.py',R/'src/simulation/master_operational_state.py']
pd.DataFrame([dict(path=str(q.relative_to(R)),bytes=q.stat().st_size,sha256=digest(q)) for q in sorted(set(sources))]).to_csv(O/'source_provenance.csv',index=False)
print(json.dumps(summary,indent=2))
