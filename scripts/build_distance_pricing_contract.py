"""Reuse MD3 evidence; one January-only aggregation, no refitting."""
import sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pandas as pd,numpy as np
from src.pricing.distance_pricing import *
from src.dispatch.generation import build_empirical_od_distribution
from src.pricing.slot_v3 import load_contract

def main():
 OUT.mkdir(exist_ok=True)
 src=Path('data/processed/spatial_3km_jan_mar_2026/trips_jan_mar_2026.parquet')
 cols=['PUGridID','DOGridID','tpep_pickup_datetime','tpep_dropoff_datetime','trip_distance','fare_amount']
 f=pd.read_parquet(src,columns=cols,filters=[('tpep_pickup_datetime','>=',pd.Timestamp('2026-01-01')),('tpep_pickup_datetime','<',pd.Timestamp('2026-02-01'))])
 d=build_empirical_od_distribution(f,range(142)).empirical_trips
 assert len(d)==3616239
 d['distance_category']=[category(x) for x in d.trip_distance_km]
 counts=d.groupby(['PUGridID','DOGridID']).size();assert len(counts)==9572
 saved=pd.read_csv(OUT.parent/'tables/local_destination_popularity.csv')
 assert np.array_equal(counts.to_numpy(),saved.sort_values(['origin','destination'])['count'].to_numpy())
 g=d[d.distance_category<6].groupby(['PUGridID','DOGridID','distance_category']).agg(N=('trip_distance_km','size')).reset_index()
 reps=d[d.distance_category<6].groupby('distance_category').trip_distance_km.median().to_dict()
 g['representative_km']=g.distance_category.map(reps);g.to_csv(OUT/'january_contexts.csv',index=False)
 c=load_contract();b=boundaries();m=masks()
 pd.DataFrame([dict(category=LABELS[i],observed_minimum=FLOORS[i],P01=b.iloc[i].P01,P99=b.iloc[i].P99,action=j,factor=c['actions'][j],offered_fare=c['actions'][j]*c['P_base'],valid=bool(m[i,j])) for i in range(6) for j in range(7)]).to_csv(OUT/'action_masks.csv',index=False)
 decision=dict(version=VERSION,status='IMPLEMENTATION_IN_PROGRESS',floor_classification='OBSERVED_EMPIRICAL_MINIMUM',economic_validity_established=False,floors_usd=FLOORS.tolist(),passenger_ceiling='max(Praw, observed_minimum); above75 unchanged raw',offer_bounds='Jan-Feb P01-P99',outside_fare_support='existing factor1 reference; no category bounds claimed',unseen_context='nearest feasible factor to1; exclude replay',P_base=c['P_base'],L_base=c['L_base'],actions=c['actions'],state_schema=SCHEMA,state_dimension=DIM,architecture=[DIM,64,64,7],context_count=len(g),january_requests=len(d),january_pairs=len(counts),jan_above75=int((d.distance_category==6).sum()),representative_distance='January category median; not per-request or sole OD median',calibration='Jan-Feb positive finite trip-level elasticity, abs(relative_price_deviation)>=.05,1.5<=km<75',fallback='existing Jan-Feb positive weighted bin sampler outside calibrated distance; joint5000 cluster -> T1raw -> time pooled -> distance pooled',weather='120minute assumed observation persistence; temperature C/wind km/h, local hour/24 and weekday/6; passenger weather environmental retrospective',reward='SUCCESSFUL_DISPATCH_REWARD_V1',source_hashes={str(p):sha(p) for p in [OUT/'january_contexts.csv',OUT/'action_masks.csv',OUT.parent/'tables/local_destination_popularity.csv',OUT.parent/'data/trip_elasticity.parquet']},research_limitations=['Grouping/common references/action design development-informed; not independent March12 evaluation','TLC actual distance is a simulated quote proxy','Economic validity of observed minima not established','Temperature/wind sensitivity conditioning unresolved; existing weather groups preserved'])
 (OUT/'methodology_contract.json').write_text(json.dumps(decision,indent=2)+'\n');(OUT/'methodology_decision_register.json').write_text(json.dumps({k:decision[k] for k in ['version','floor_classification','economic_validity_established','floors_usd','research_limitations']},indent=2)+'\n')
 print(json.dumps(dict(contexts=len(g),requests=len(d),pairs=len(counts),above75=decision['jan_above75'])))
if __name__=='__main__':main()
