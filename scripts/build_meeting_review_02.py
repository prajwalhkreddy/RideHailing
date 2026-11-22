"""Meeting 2 evidence only: saved tables and bounded checkpoint audit extraction."""
from pathlib import Path
import json,mmap,hashlib,shutil
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parents[1];O=R/'results_v2/publication/meeting_review_02';T=O/'tables';F=O/'figures';A=O/'analysis'
for p in (T,F,A):p.mkdir(parents=True,exist_ok=True)
P=R/'results_v2/pricing_dqn/2026-11-20_multi_episode_orchestration';S=R/'results_v2/simulation/2026-11-17_prospective_acceptance_v1';M=R/'models/pricing_dqn/2026-11-20_multi_episode_orchestration_seed42/milestone_episode01_slot16'
sources={};graphs=[]
def record(p):
 p=Path(p);h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
 sources[str(p.relative_to(R))]=h.hexdigest()
def read(p):
 record(p);return pd.read_csv(p,float_precision='round_trip') if p.suffix=='.csv' else json.loads(p.read_text())
def dec(v):
 if not isinstance(v,dict):return v
 if v['type']=='float':return float.fromhex(v['hex'])
 if v['type']=='dict':return {k:dec(x) for k,x in v['items']}
 if v['type'] in ('list','tuple'):return [dec(x) for x in v['items']]
 raise ValueError(v['type'])
def audit(key,first_field):
 with (M/'runtime.json').open('rb') as f:
  with mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as m:
   token=('["'+key+'", ').encode();pos=0
   while True:
    pos=m.find(token,pos);assert pos>=0
    if ('"'+first_field+'"').encode() in m[pos:pos+200]:break
    pos+=1
   pos=m.find(b'"items": [',pos)+len(b'"items": [');out=[]
   while m[pos:pos+1]!=b']':
    v,n=json.JSONDecoder().raw_decode(m[pos:pos+16384].decode());row=dec(v)
    if row.get('slot')!='2026-03-01 05:00:00+00:00':break
    out.append(row);pos+=n
    if m[pos:pos+2]==b', ':pos+=2
   return pd.DataFrame(out)
x=read(R/'results_v2/publication/tables/two_episode_passenger_acceptance_details.csv');x=x[(x.episode_id==1)&(x.slot_index==1)].copy();assert len(x)==4434
raw=audit('audit','request_id');assert raw.request_id.tolist()==x.request_id.tolist();actions=audit('slot_audit','slot');assert len(actions)==9572
record(M/'runtime.json');manifest=read(M/'manifest.json');assert sources[str((M/'runtime.json').relative_to(R))]==manifest['component_hashes']['runtime.json']
for file in ['slot_metrics.json','episode1_request_reconciliation.json','frozen_configuration.json','information_contract.json','routing_initialization.json','validation.json']:read(P/file)
for file in ['src/simulation/od_pricing_runtime.py','src/dispatch/dispatch.py','src/simulation/historical_request_replay.py','src/rl/od_pricing_dqn.py','scripts/run_multi_episode_od_pilot.py']:record(R/file)
a=x.rename(columns={'request_arrival_utc':'request_time_utc','maximum_acceptable_price_usd':'acceptable_price_rhs_usd'}).copy();a['request_time_ny']=pd.to_datetime(a.request_time_utc,utc=True).dt.tz_convert('America/New_York');a['relative_distance_difference']=(a.trip_distance_km-a.l_base_km)/a.l_base_km
amap=actions.set_index(['origin_grid','destination_grid']).action.to_dict();a['pricing_action']=[amap.get((o,d),pd.NA) for o,d in zip(a.origin_grid,a.destination_grid)];a['dataset_nyc_fare_usd']=raw.observed_fare.to_numpy();a['rejection_margin_usd']=a.offered_price_usd-a.acceptable_price_rhs_usd;a['source_provenance']='episode1 terminal checkpoint request audit; existing exact two-episode CSV';a['pricing_action_source']=np.where(a.fallback_od,'NOT_APPLICABLE_REFERENCE_PRICE_FALLBACK','recorded supported OD-slot action')
assert np.isfinite(a.dataset_nyc_fare_usd).all();assert np.allclose(a.p_base_usd+a.p_base_usd/a.sampled_elasticity*a.relative_distance_difference,a.acceptable_price_rhs_usd,rtol=0,atol=1e-10)
a.to_csv(T/'table_a_first_slot_passengers.csv',index=False,na_rep='NA')
edges=[0,2,5,10,20,40,75];labels=['[0,2)','[2,5)','[5,10)','[10,20)','[20,40)','[40,75]']
def bands(v):
 z=pd.cut(v,[0,2,5,10,20,40,np.nextafter(75.,np.inf)],right=False,labels=labels).astype(object);return z.where(pd.notna(z),'OUT_OF_RANGE')
a['distance_band']=bands(a.trip_distance_km)
def weighted_q(v,w,q):
 order=np.argsort(v);v=np.asarray(v)[order];w=np.asarray(w)[order];return float(v[np.searchsorted(np.cumsum(w),q*w.sum(),side='left')])
b=[]
for band,g in a.groupby('distance_band',sort=False):
 v=g.sampled_elasticity;b.append(dict(analysis='A_RUNTIME_SAMPLED',condition='FIRST_SLOT_T1_G1',distance_band=band,N=len(g),observation_unit='passenger',mean_epsilon=v.mean(),population_SD=v.std(ddof=0),P10=v.quantile(.1),P50=v.quantile(.5),P90=v.quantile(.9),minimum=v.min(),maximum=v.max(),acceptance_rate=g.accepted.mean(),rejection_rate=g.rejected.mean(),bin_estimates=pd.NA,effective_bin_support=pd.NA))
bins=read(S/'conditional_distance_bins.csv');cal=read(S/'sampling_contract.json');included=[]
for cond,g in bins.groupby('condition'):
 if cond not in cal['conditions']:continue
 pool=cal['conditions'][cond];vals=np.asarray(pool['values']);keep=g.epsilon.apply(lambda v:np.isfinite(v) and v>0 and np.isclose(v,vals,rtol=0,atol=1e-12).any());g=g[keep].copy();assert int(g.n_requests.sum())==sum(pool['request_counts']);g['distance_band']=bands(g.bin_lower_km);included.append(g)
 for band,h in g.groupby('distance_band',sort=False):
  v=h.epsilon.to_numpy();w=h.n_requests.to_numpy();mu=np.average(v,weights=w)
  b.append(dict(analysis='B_HISTORICAL_BIN_ESTIMATES',condition=cond,distance_band=band,N=int(w.sum()),observation_unit='distance_bin; N is request weight',mean_epsilon=mu,population_SD=np.sqrt(np.average((v-mu)**2,weights=w)),P10=weighted_q(v,w,.1),P50=weighted_q(v,w,.5),P90=weighted_q(v,w,.9),minimum=v.min(),maximum=v.max(),acceptance_rate=pd.NA,rejection_rate=pd.NA,bin_estimates=len(h),effective_bin_support=w.sum()**2/(w*w).sum()))
b=pd.DataFrame(b);b.to_csv(T/'table_b_distance_elasticity.csv',index=False,na_rep='NA');pd.concat(included).to_csv(T/'table_b_historical_support_bins.csv',index=False)
# Static first-slot forecast and realized counts; supply deliberately unavailable.
base=read(R/'results_v2/simulation/2026-11-17_prospective_utility_acceptance/january_historical_average.csv');gridpath=R/'data/processed/spatial_3km_jan_mar_2026/grid_raster_mapping.parquet';record(gridpath);grid=pd.read_parquet(gridpath);grid=grid[grid.ValidMask.astype(bool)].copy();assert len(grid)==142
npth=R/'data/processed/spatial_3km_jan_mar_2026/neighbour_map.parquet';record(npth);neigh=pd.read_parquet(npth)
c=pd.DataFrame({'grid_id':range(142)});c['available_idle_vehicles']=np.nan;c['realized_eligible_requests']=a.groupby('origin_grid').size().reindex(range(142),fill_value=0).to_numpy();c['baseline_predicted_demand']=base[base.period==0].set_index('Grid_ID').reindex(range(142)).predicted_demand.to_numpy();c['supply_minus_demand']=np.nan;c['balance_status']='NOT_OBSERVED';c['supply_snapshot']='NOT_RETAINED_FIRST_SLOT';c['target_start_utc']='2026-03-01T05:00:00Z';c['target_end_utc']='2026-03-01T05:30:00Z';c['valid_neighbours']=[json.dumps(neigh.loc[neigh.GridID==i,'NeighbourGridID'].astype(int).tolist()) for i in range(142)];c=c.merge(grid[['GridID','Row','Column']],left_on='grid_id',right_on='GridID',validate='one_to_one');c.to_csv(T/'table_c_grid_supply_demand.csv',index=False,na_rep='NA')
funnel=[('eligible',len(a),'all eligible requests','RECORDED'),('passenger_accepted',int(a.accepted.sum()),'eligible','RECORDED'),('passenger_rejected',int(a.rejected.sum()),'eligible','RECORDED'),('driver_price_eligible',None,'passenger accepted','NOT_OBSERVED: no candidate-count audit'),('actual_driver_contention',None,'passenger accepted','NOT_APPLICABLE: legacy deterministic selection'),('explicitly_accepted_by_both',None,'eligible','NOT_OBSERVED: no explicit driver acceptance'),('successful_assignments',int(a.assigned.sum()),'eligible or accepted; label explicitly','RECORDED'),('accepted_unmatched',int(a.accepted_unmatched.sum()),'accepted','DERIVED'),('unserved',int((~a.assigned).sum()),'eligible','DERIVED'),('successful_dispatch_revenue_usd',float(a.successful_dispatch_reward_usd.sum()),'USD; successful assignments only','RECORDED')]
pd.DataFrame(funnel,columns=['stage','value','denominator_or_unit','evidence_status']).to_csv(T/'table_d_dispatch_funnel.csv',index=False,na_rep='NA')
od=read(R/'results_v2/pricing_dqn/2026-11-17_feasible_od_validation/od_feasibility.json');e=pd.DataFrame(od['pair_counts'],columns=['origin_grid','destination_grid','historical_count']);assert e.historical_count.sum()==od['eligible_rows'];e['conditional_probability']=e.historical_count/e.groupby('origin_grid').historical_count.transform('sum');e['local_destination_rank']=e.groupby('origin_grid').historical_count.rank(method='min',ascending=False).astype(int);glob=e.groupby('destination_grid').historical_count.sum();e['global_destination_count']=e.destination_grid.map(glob);e['global_destination_rank']=e.destination_grid.map(glob.rank(method='min',ascending=False)).astype(int);e.to_csv(T/'table_e_destination_popularity.csv',index=False);e[e.local_destination_rank<=5].to_csv(T/'table_e_top_destinations.csv',index=False)
f=actions[['origin_grid','destination_grid','action','factor','generated','accepted','rejected','assigned','learning_reward']].rename(columns={'action':'selected_action','generated':'request_count','learning_reward':'od_successful_dispatch_reward_usd'}).copy();f['offered_price_usd']=f.factor*a.p_base_usd.iloc[0];f['driver_eligibility']=np.nan;f['driver_eligibility_status']='NOT_OBSERVED';f['fallback_od']=False
fallback=a[a.fallback_od]
for (o,d),g in fallback.groupby(['origin_grid','destination_grid']):f=pd.concat([f,pd.DataFrame([dict(origin_grid=o,destination_grid=d,selected_action=pd.NA,factor=1.,request_count=len(g),accepted=int(g.accepted.sum()),rejected=int(g.rejected.sum()),assigned=int(g.assigned.sum()),od_successful_dispatch_reward_usd=float(g.successful_dispatch_reward_usd.sum()),offered_price_usd=g.offered_price_usd.iloc[0],driver_eligibility=np.nan,driver_eligibility_status='NOT_OBSERVED',fallback_od=True)])],ignore_index=True)
f.to_csv(T/'table_f_od_actions.csv',index=False,na_rep='NA');assert f.request_count.sum()==4434 and f.assigned.sum()==692
factor=a.groupby('selected_pricing_factor').agg(N=('request_id','size'),accepted=('accepted','sum'),rejected=('rejected','sum'),assigned=('assigned','sum'),unmatched=('accepted_unmatched','sum'));factor['acceptance_rate']=factor.accepted/factor.N;factor.to_csv(T/'pricing_factor_summary.csv');f[~f.fallback_od].groupby('selected_action').size().rename('OD_contexts').to_csv(T/'action_selection_frequency.csv')
summary=dict(eligible=len(a),source_rows=4493,excluded=59,accepted=int(a.accepted.sum()),rejected=int(a.rejected.sum()),assigned=int(a.assigned.sum()),accepted_unmatched=int(a.accepted_unmatched.sum()),revenue=float(a.successful_dispatch_reward_usd.sum()),out_of_range_requests=int((a.distance_band=='OUT_OF_RANGE').sum()),epsilon_exploration=1.,supported_OD_contexts=len(actions),nonempty_supported_contexts=int((actions.generated>0).sum()),historical_OD_count=int(e.historical_count.sum()),historical_supported_pairs=len(e),minimum_origin_probability_sum=float(e.groupby('origin_grid').conditional_probability.sum().min()),maximum_origin_probability_sum=float(e.groupby('origin_grid').conditional_probability.sum().max()))
(A/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');a[['rejection_margin_usd','trip_distance_km','sampled_elasticity','offered_price_usd','acceptable_price_rhs_usd']].describe(percentiles=[.01,.1,.5,.9,.99]).to_csv(T/'first_slot_distribution_summary.csv');a[a.rejected].rejection_margin_usd.describe(percentiles=[.1,.5,.9,.99]).to_csv(T/'rejected_margin_summary.csv')
def save(n,fig,caption,source):
 fig.suptitle(caption,fontsize=11);fig.tight_layout(rect=(0,.05,1,.93));fig.text(.01,.01,'Source: '+source,fontsize=6);fig.savefig(F/n,dpi=170);plt.close(fig);graphs.append(dict(graph=n,status='AVAILABLE',source=source,caption=caption))
fig,ax=plt.subplots(figsize=(7,5))
for flag,col,label in [(True,'tab:blue','Accepted'),(False,'tab:red','Rejected')]:
 g=a[a.accepted==flag];ax.scatter(g.acceptable_price_rhs_usd,g.offered_price_usd,s=7,alpha=.35,c=col,label=label)
lo=min(a.acceptable_price_rhs_usd.min(),a.offered_price_usd.min());hi=max(a.acceptable_price_rhs_usd.max(),a.offered_price_usd.max());ax.plot([lo,hi],[lo,hi],'k--',label='Offer = RHS');ax.set(xlabel='Passenger raw acceptable price (USD)',ylabel='Offered price (USD)');ax.legend();save('01_price_offer_vs_rhs.png',fig,'Episode 1 / slot 1 — 4,434 recorded requests','Table A')
fig,ax=plt.subplots(figsize=(9,4));groups=[a[a.distance_band==l].sampled_elasticity for l in labels];ax.boxplot(groups,tick_labels=[f'{l}\nN={len(g)}' for l,g in zip(labels,groups)],showfliers=True);ax.set(xlabel='Actual request distance (km)',ylabel='Sampled elasticity (dimensionless)');save('02_elasticity_by_distance.png',fig,'Runtime draws by trip distance; sampler is not distance-conditioned','Table A / Table B analysis A')
fig,ax=plt.subplots(figsize=(9,4))
for tag,cond,label,offset in [('A_RUNTIME_SAMPLED','FIRST_SLOT_T1_G1','Runtime passengers',-.12),('B_HISTORICAL_BIN_ESTIMATES','GLOBAL','Historical GLOBAL weighted bins',.12)]:
 g=b[(b.analysis==tag)&(b.condition==cond)].set_index('distance_band').reindex(labels);ax.errorbar(np.arange(6)+offset,g.mean_epsilon,yerr=g.population_SD,fmt='o',label=label)
ax.set(xticks=range(6),xticklabels=labels,xlabel='Distance (km)',ylabel='Mean ± population SD');ax.legend();save('03_mean_elasticity_by_distance.png',fig,'Distinct observation units: runtime draws versus Jan–Feb empirical bins','Table B; variation bars are not confidence intervals')
fig,ax=plt.subplots(figsize=(10,5))
for cond,g in b[b.analysis=='B_HISTORICAL_BIN_ESTIMATES'].groupby('condition'):
 if cond=='GLOBAL':continue
 g=g.set_index('distance_band').reindex(labels);ax.plot(range(6),g.mean_epsilon,'o-',label=cond)
ax.set(xticks=range(6),xticklabels=labels,xlabel='Empirical bin distance (km)',ylabel='Request-weighted bin elasticity mean');ax.legend(fontsize=7,ncol=3);save('04_elasticity_weather_time.png',fig,'January–February supported conditioning pools (overlapping fallback pools)','Table B analysis B; weights and effective support in CSV')
fig,ax=plt.subplots(figsize=(8,4));ax.scatter(a.relative_distance_difference,a.selected_pricing_factor,c=np.where(a.accepted,'tab:blue','tab:red'),s=6,alpha=.3);ax.set(xlabel='(L − Lbase) / Lbase (dimensionless)',ylabel='Selected factor (blue accepted; red rejected)');save('05_distance_adjustment_vs_factor.png',fig,'Separate quantities: distance adjusts RHS; action factor sets offered fare','Table A; no direct factor multiplication by distance term')
fig,ax=plt.subplots(figsize=(8,4));g=b[b.analysis=='A_RUNTIME_SAMPLED'].set_index('distance_band').reindex(labels);ax.bar(labels,g.acceptance_rate*100,label='Accepted');ax.bar(labels,g.rejection_rate*100,bottom=g.acceptance_rate*100,label='Rejected');ax.set(xlabel='Distance (km)',ylabel='Eligible requests in band (%)');ax.legend();save('06_acceptance_by_distance.png',fig,'Episode 1 / slot 1 — denominators in Table B analysis A','Tables A and B')
graphs.append(dict(graph='07_grid_supply_demand_balance.png',status='UNAVAILABLE',source='Table C',caption='Original first-slot idle-supply snapshot not retained; final fleet cannot substitute'))
fig,axes=plt.subplots(1,2,figsize=(10,4));sortedcounts=np.sort(glob.values)[::-1];axes[0].loglog(range(1,len(sortedcounts)+1),sortedcounts,'o');axes[0].set(xlabel='Global destination rank',ylabel='January eligible trips',title='Global empirical rank frequency')
for origin in e.groupby('origin_grid').historical_count.sum().nlargest(3).index:
 g=e[e.origin_grid==origin].sort_values('historical_count',ascending=False);axes[1].loglog(range(1,len(g)+1),g.conditional_probability,label=f'Origin {origin}')
axes[1].set(xlabel='Within-origin ordinal destination rank',ylabel='P(destination | origin)',title='Three highest-volume origins');axes[1].legend();save('08_destination_rank_frequency.png',fig,'January empirical OD counts; no Zipf model selected or fitted','Table E; global ranks and within-origin probabilities are distinct')
fig,axes=plt.subplots(1,2,figsize=(10,4));counts=f[~f.fallback_od].groupby('selected_action').size();axes[0].bar(counts.index.astype(int),counts);axes[0].set(xlabel='Recorded DQN action index (0–6)',ylabel='OD-slot contexts (all 9,572)');axes[1].bar([f'{v:.3f}' for v in factor.index],factor.acceptance_rate*100);axes[1].set(xlabel='Factor (1.000 is separate fallback)',ylabel='Accepted requests (%)');axes[1].tick_params(axis='x',rotation=35);save('09_dqn_actions_acceptance.png',fig,'First-slot epsilon = 1.0: exploration, not learned pricing effectiveness','Table F and pricing_factor_summary.csv; different denominators')
graphs.append(dict(graph='10_price_waiting_diagnostics.png',status='UNAVAILABLE',source='Table D',caption='No compatible observed per-request passenger waiting-time ledger; dispatch sets wait_time=0 mechanically'))
pd.DataFrame(graphs).to_csv(A/'graph_inventory.csv',index=False)
(A/'unavailable_graphs.md').write_text('# Unavailable graphs\n\nGraph 07: No pre-repositioning or post-repositioning/pre-dispatch first-slot idle-supply snapshot was found in retained run reports or request/OD audit ledgers. Retained checkpoints are episode-terminal. Table C reports realized demand and the January baseline separately; supply and balance are NA. Surplus-to-deficit hop analysis is therefore blocked. Grid neighbours are spatial lattice connectivity, not road routing or EV travel feasibility.\n\nGraph 10: No compatible observed per-request waiting-time evidence. The active dispatch code sets request.wait_time = 0; plotting that as empirical waiting would be misleading. Driver waiting episodes are a distinct quantity. No synthetic placeholder plots are created.\n')
attachment=Path('/Users/prajwalhk/.codex/attachments/cc3251fc-1759-4b89-ae4a-df43a111e9b5/pasted-text.txt');shutil.copyfile(attachment,A/'meeting_requirements.txt')
prov=dict(experiment_id=P.name,episode=1,slot_index=1,slot_numbering='one-based within episode',slot_start_utc='2026-03-01T05:00:00Z',slot_end_utc='2026-03-01T05:30:00Z',slot_start_ny='2026-03-01T00:00:00-05:00',fleet=5000,EV=500,non_EV=4500,seed=42,meeting_specification='Exact user-supplied requirements copied to analysis/meeting_requirements.txt; MASTER DOCUMENT2 local copy not found in checked specification locations',specification_sha256=hashlib.sha256(attachment.read_bytes()).hexdigest(),source_sha256=sources,no_training=True,no_simulation=True,no_protected_period_access=True,source_fare_link='Recorded observed_fare linked one-to-one by identical ordered request_id to episode1 audit',supply_snapshot='UNAVAILABLE',driver_explicit_acceptance='NOT_OBSERVED',zipf='Not fitted; empirical counts retained; conditional and global rank distributions cannot be treated as one universal law')
(O/'provenance.json').write_text(json.dumps(prov,indent=2)+'\n');print(json.dumps(summary,indent=2))

# Complete the supporting report using the same extracted evidence.
import runpy
runpy.run_path(str(R/"scripts/write_meeting_review_02_report.py"),run_name="__main__")
