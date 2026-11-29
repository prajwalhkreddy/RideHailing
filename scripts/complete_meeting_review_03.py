"""Supplement numeric plot backing and interpretation; no simulation or fitting."""
import sys,json
from pathlib import Path
import numpy as np,pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.analyze_meeting_review_03 import ROOT,OUT,SOURCE,EVIDENCE,LABELS,PBASE,LBASE,categories,save,digest

def main():
 # Source fare histogram backing: bounded Jan-Feb columns only, no protected data.
 f=pd.read_parquet(SOURCE,columns=['pickup_timestamp','fare','trip_distance'],filters=[('pickup_timestamp','>=',pd.Timestamp('2026-01-01')),('pickup_timestamp','<',pd.Timestamp('2026-03-01'))]);f['category']=categories(f.trip_distance*1.609344)
 rows=[]
 for c in range(6):
  v=f.loc[f.category==c,'fare'].to_numpy();h,e=np.histogram(v,np.geomspace(v.min(),v.max(),51))
  for j,n in enumerate(h):rows.append(dict(category=LABELS[c],bin_index=j,lower_USD=e[j],upper_USD=e[j+1],N=int(n),right_closed_last=j==49))
 save('fare_histogram',pd.DataFrame(rows));del f
 # Explicit no-candidate outcome for distances outside proposed categories.
 a=pd.read_csv(EVIDENCE);a['category']=categories(a.trip_distance_km);outside=a[a.category<0]
 save('passenger_outside_distance_support',outside[['request_id','trip_distance_km','offered_price_usd','maximum_acceptable_price_usd','accepted','assigned']])
 cf=pd.read_csv(OUT/'tables/passenger_ceiling_counterfactual.csv');cf['status']='EVALUATED_IN_PROPOSED_DISTANCE_CATEGORIES'
 cf=cf[cf.category!='OUTSIDE']
 for mode in ['raw','P01_P99']:
  for rule in ['unbounded','lower_only','two_sided_diagnostic']:
   cf=pd.concat([cf,pd.DataFrame([dict(category='OUTSIDE',range=mode,rule=rule,N=len(outside),negative_raw=int((outside.maximum_acceptable_price_usd<0).sum()),accepted=int(outside.accepted.sum()) if rule=='unbounded' else np.nan,changed=0 if rule=='unbounded' else np.nan,status='NO_CANDIDATE_BOUND_UNRESOLVED' if rule!='unbounded' else 'ORIGINAL_ONLY')])],ignore_index=True)
 save('passenger_ceiling_counterfactual',cf)
 # Original empirical probabilities versus chronological validation on same bins.
 support=pd.read_csv(OUT/'tables/positive_support.csv');fit=pd.read_csv(OUT/'tables/fit_comparison.csv');winners=fit.sort_values(['category','development_in_support_log_loss']).groupby('category').first().reset_index();save('distribution_recommendations',winners[['category','model','development_in_support_log_loss','development_outside_N']])
 weather=pd.read_csv(OUT/'tables/weather_time_distance_support.csv');save('weather_fallback_summary',weather.groupby(['split','category','candidate_condition']).agg(assigned_positive_N=('positive_N','sum')).reset_index())
 original=pd.read_csv(OUT/'tables/original_acceptance.csv');original['acceptance_rate']=original.accepted/original.N
 ds=[]
 for kind,pop in [('all_requests',original),('within_proposed_categories',original[original.category!='OUTSIDE'])]:
  ds.append(dict(population=kind,**{k:int(pop[k].sum()) for k in ['N','accepted','rejected','assigned','accepted_unmatched']}))
 save('original_population_totals',pd.DataFrame(ds))
 # Candidate mask mismatch on recorded requests vs January-only representative category.
 od=pd.read_csv(OUT/'tables/january_od_distance_variation.csv');lookup=od.set_index(['PUGridID','DOGridID']).representative_category.to_dict();m=pd.read_csv(OUT/'tables/action_feasibility.csv');rows=[]
 for kind in ['raw','P01_P99']:
  masks={i:m[(m.category==label)&(m.range==kind)].sort_values('action').feasible.to_numpy(bool) for i,label in enumerate(LABELS)};pairs=[];unknown=0
  for o,d,cat in a[['origin_grid','destination_grid','category']].itertuples(index=False,name=None):
   rep=lookup.get((o,d),-3)
   if rep not in masks or cat not in masks:unknown+=1;continue
   pairs.append((masks[rep],masks[cat]))
  rows.append(dict(range=kind,evaluable_requests=len(pairs),unsupported_or_unseen=unknown,requests_with_different_mask=sum(not np.array_equal(x,y) for x,y in pairs),mean_mask_symmetric_difference=np.mean([np.sum(x!=y) for x,y in pairs]),representative_allows_actual_disallowed=sum(np.any(x&~y) for x,y in pairs),representative_excludes_actual_allowed=sum(np.any(~x&y) for x,y in pairs)))
 save('causal_od_action_mask_mismatch',pd.DataFrame(rows))
 manifest=json.loads((OUT/'manifest.json').read_text());manifest['original_within_distance_categories']=int((a.category>=0).sum());manifest['original_outside_distance_categories']=len(outside);manifest['source_sha256'][str(Path(__file__).resolve().relative_to(ROOT))]=digest(__file__);(OUT/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
 print(json.dumps(dict(outside_requests=len(outside),distribution_winners=winners.model.tolist(),mask_mismatch=rows),indent=2,default=lambda x:x.item()))
if __name__=='__main__':main()
