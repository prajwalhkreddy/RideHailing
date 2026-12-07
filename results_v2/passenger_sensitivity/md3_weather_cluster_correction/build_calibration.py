from pathlib import Path
import json,hashlib
import numpy as np,pandas as pd
R=Path(__file__).resolve().parents[3];O=Path(__file__).resolve().parent
A=R/'data/processed/passenger_sensitivity/md3_weather_clusters_v2/contract.json'
P=R/'results_v2/publication/meeting_review_03/data/trip_elasticity.parquet'
F=R/'results_v2/simulation/2026-11-17_prospective_acceptance_v1/sampling_contract.json'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
d=pd.read_parquet(P,columns=['epsilon','category','weather_code','hour','pickup_timestamp'],filters=[('split','==','calibration'),('positive','==',True)])
assert len(d)==4519480 and ((d.pickup_timestamp>='2026-01-01')&(d.pickup_timestamp<'2026-03-01')).all()
f=json.loads(F.read_text());mapping={(r['raw_weather_code'],r['T_group']):r['time_specific_weather_group'] for r in f['grouping']['mapping']}
d['T']=np.select([d.hour<4,d.hour<6,d.hour<16],['T1','T2','T3'],default='T4');old={};new={}
for c,g in d.groupby('category'):
 old[(int(c),'DISTANCE_POOLED')]=g.epsilon.to_numpy()
 for t,h in g.groupby('T'):old[(int(c),t+'_POOLED')]=h.epsilon.to_numpy()
 for w,h in g[g['T']=='T1'].groupby('weather_code'):old[(int(c),'RAW_'+str(int(w)))]=h.epsilon.to_numpy()
new.update(old)
# Independent mask construction: never uses the runtime's zip expression.
for c in sorted(d.category.unique()):
 for cluster in sorted(set(mapping.values())- {''}):
  mask=np.zeros(len(d),bool)
  for (w,t),label in mapping.items():
   if label==cluster:mask|=(d.weather_code.eq(w)&d['T'].eq(t)).to_numpy()
  x=d.loc[mask&d.category.eq(c).to_numpy(),'epsilon'].to_numpy()
  if len(x):new[(int(c),cluster)]=x
rows=[];pools={}
for (c,s),v in sorted(new.items()):
 assert np.isfinite(v).all() and (v>0).all()
 h=hashlib.sha256(np.asarray(v,dtype='<f8').tobytes()).hexdigest();pools[f'{c}:{s}']={'N':len(v),'ordered_epsilon_sha256':h}
 q=np.quantile(v,[.1,.25,.5,.75,.9]);rows.append(dict(distance_category=c,pool=s,N=len(v),mean=v.mean(),SD=v.std(),P10=q[0],P25=q[1],P50=q[2],P75=q[3],P90=q[4],minimum=v.min(),maximum=v.max(),probability_per_observation=1/len(v),supported=len(v)>=5000,new_cluster=(c,s) not in old))
pd.DataFrame(rows).to_csv(O/'corrected_cluster_inventory.csv',index=False)
inv=pd.read_csv(R/'results_v2/passenger_sensitivity/md3_conditional_validation/empirical_generated_comparison.csv');comp=[]
for r in inv.itertuples():
 if not r.supported_distance:continue
 c=int(r.distance_category);before=old[(c,r.selected_pool.split(':',1)[1])];after=new[(c,r.intended_selected_pool.split(':',1)[1])]
 comp.append(dict(group_id=r.group_id,old_pool=r.selected_pool,new_pool=r.intended_selected_pool,historical_draw_N=r.generated_N,changed=r.selected_pool!=r.intended_selected_pool,old_N=len(before),new_N=len(after),old_mean=before.mean(),new_mean=after.mean(),old_SD=before.std(),new_SD=after.std(),old_P10=np.quantile(before,.1),new_P10=np.quantile(after,.1),old_P50=np.quantile(before,.5),new_P50=np.quantile(after,.5),old_P90=np.quantile(before,.9),new_P90=np.quantile(after,.9),old_min=before.min(),new_min=after.min(),old_max=before.max(),new_max=after.max()))
pd.DataFrame(comp).to_csv(O/'old_new_pool_comparison.csv',index=False)
impact=inv.groupby(['supported_distance','selected_pool','intended_selected_pool'],dropna=False).generated_N.sum().reset_index();impact['changed']=impact.selected_pool!=impact.intended_selected_pool;impact['share_all_draws']=impact.generated_N/2067097;impact.to_csv(O/'fallback_impact_summary.csv',index=False)
contract=dict(version='JAN_FEB_OBSERVED_TRIP_DISTANCE_EMPIRICAL_CLUSTER_V2',source_path=str(P.relative_to(R)),source_sha256=sha(P),fallback_path=str(F.relative_to(R)),fallback_sha256=sha(F),calibration_start='2026-01-01',calibration_end_exclusive='2026-03-01',N=len(d),method='same positive trip proxies; explicit time-column cluster membership; uniform observation resampling',pools=pools)
assert not A.exists(),'Do not overwrite versioned calibration'
A.write_text(json.dumps(contract,indent=2)+'\n')
(O/'calibration_provenance.json').write_text(json.dumps(dict(artifact=str(A.relative_to(R)),sha256=sha(A),**contract,changed_historical_draws=109825,legitimate_distance_fallback_draws=479562,no_counterfactual_acceptance_claim=True),indent=2)+'\n')
print('pools',len(pools),'new clusters',sum(x['new_cluster'] for x in rows))
