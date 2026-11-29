"""Bounded verification of existing observed-value empirical pools."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.pricing.distance_pricing import *
s=DistanceSensitivity(42);rows=[]
for (cat,sid),a in sorted(s.pools.items()):
 rows.append(dict(category=cat,pool=sid,N=len(a),supported=len(a)>=5000,mean=float(a.mean()),population_SD=float(a.std()),minimum=float(a.min()),maximum=float(a.max()),probability_per_observation=1/len(a)))
pd.DataFrame(rows).to_csv(OUT/'empirical_pool_statistics.csv',index=False)
checks=[]
for cat in range(6):
 a=s.pools[(cat,'DISTANCE_POOLED')];draw=s.rng.choice(a,100000,replace=True);mean_error=abs(draw.mean()-a.mean());se=a.std()/np.sqrt(len(draw));assert mean_error<=6*se
 checks.append(dict(category=cat,N=len(a),draw_N=len(draw),empirical_mean=a.mean(),sample_mean=draw.mean(),empirical_variance=a.var(),sample_variance=draw.var(),mean_standard_errors=mean_error/se,all_draws_observed=bool(np.isin(draw,a).all())))
 assert checks[-1]['all_draws_observed']
pd.DataFrame(checks).to_csv(OUT/'sampling_moment_checks.csv',index=False)
print('6 observed-value sampling moment checks passed')
