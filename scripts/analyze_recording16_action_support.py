"""Exhaustive static support/label analysis; no model, optimizer or movement rollout."""
from pathlib import Path
import json,hashlib
import numpy as np,pandas as pd
from scipy.special import ndtr
from src.routing_study.core import Topology
P=Path('results_v2/routing_policy/recording_16_standalone_study/action_support_v1');S=P.parent/'nonprivate_protocol_v1'
def main():
 P.mkdir(exist_ok=True)
 with np.load(S/'fixed_inputs.npz') as f:stats=f['statistics'];times=f['times']
 T=len(times);valid=np.isfinite(stats).all(2);top=Topology(pd.read_parquet('data/processed/spatial_3km_jan_mar_2026/neighbour_map.parquet'));groups=[.25,.5,.75,1.,1.25,1.5];pbase=22.354198442390455
 missing=[]
 for i,g in np.argwhere(~valid):missing.append(dict(context_identity=f'{times[i]}|{g}',timestamp=times[i],grid=int(g),split='TRAIN' if i<192 else 'DEVELOPMENT',geographic_stay=True,price_supported_stay=False,stay_u1=None,proposed_stay_allowed=False))
 pd.DataFrame(missing).to_csv(P/'unsupported_stay_analysis.csv',index=False)
 assert sum(x['split']=='TRAIN' for x in missing)==1911 and sum(x['split']=='DEVELOPMENT' for x in missing)==2249
 cov=[];comparisons=[];examples=[]
 for h in (1,2,3):
  for g in top.ids:
   paths=top.paths(g,h);dest=sorted(paths,key=lambda d:(len(paths[d]),paths[d]));acts=np.array([paths[d][0] if paths[d] else 0 for d in dest]);first=np.array([g if a==0 else top.edges[g][a] for a in acts]);supported=valid[:,dest];eligible=supported & valid[:,first]
   geo=[g]+list(top.edges[g].values());n_actions=valid[:,geo].sum(1);target_count=supported.sum(1);eligible_count=eligible.sum(1)
   for i in range(T):cov.append(dict(timestamp=times[i],split='TRAIN' if i<192 else 'DEVELOPMENT',hop=h,grid=g,boundary=len(top.edges[g])<8,geographic_candidates=len(dest),supported_targets=int(target_count[i]),eligible_targets=int(eligible_count[i]),geographic_actions=len(geo),supported_first_hops=int(n_actions[i]),unsupported_stay=int(not valid[i,g]),empty_evaluable_mask=int(n_actions[i]==0),omitted_context=int(eligible_count[i]==0)))
   for factor in groups:
    u=ndtr((stats[:,dest,0]-factor*pbase)/np.maximum(stats[:,dest,1],1e-6));old=np.where(supported,u,-np.inf);new=np.where(eligible,u,-np.inf);oi=old.argmax(1);ni=new.argmax(1);old_action=acts[oi];new_action=acts[ni]
    for split,sel in [('TRAIN',slice(0,192)),('DEVELOPMENT',slice(192,None))]:
     ok=eligible_count[sel]>0;changes=(old_action[sel]!=new_action[sel])&ok;targetchanges=(oi[sel]!=ni[sel])&ok;bad=~valid[np.arange(T),first[oi]]
     comparisons.append(dict(split=split,hop=h,grid=g,preference_multiplier=factor,private_threshold_usd=factor*pbase,contexts=len(ok),represented=int(ok.sum()),omitted=int((~ok).sum()),old_label_unsupported_first_hop=int(bad[sel].sum()),action_label_changes=int(changes.sum()),target_changes=int(targetchanges.sum())))
    for i in np.flatnonzero((oi!=ni)&(eligible_count>0))[:2]:
     if len(examples)<100:examples.append(dict(timestamp=times[i],grid=g,hop=h,preference_multiplier=factor,old_target=dest[oi[i]],new_target=dest[ni[i]],old_action=int(old_action[i]),new_action=int(new_action[i]),old_target_u1=float(old[i,oi[i]]),new_target_u1=float(new[i,ni[i]]),new_first_hop=int(first[ni[i]]),achieved_immediate_u1=float(ndtr((stats[i,first[ni[i]],0]-factor*pbase)/max(stats[i,first[ni[i]],1],1e-6)))))
 coverage=pd.DataFrame(cov);coverage.to_csv(P/'support_coverage.csv',index=False);comparison=pd.DataFrame(comparisons);comparison.to_csv(P/'first_hop_target_comparison.csv',index=False);pd.DataFrame(examples).to_csv(P/'changed_target_examples.csv',index=False)
 coverage.groupby(['split','hop'])[['geographic_candidates','supported_targets','eligible_targets','geographic_actions','supported_first_hops','unsupported_stay','empty_evaluable_mask','omitted_context']].sum().reset_index().to_csv(P/'coverage_summary.csv',index=False)
 comparison.groupby(['split','hop','preference_multiplier'])[['contexts','represented','omitted','old_label_unsupported_first_hop','action_label_changes','target_changes']].sum().reset_index().to_csv(P/'preference_summary.csv',index=False)
 coverage.assign(local_half_hour=pd.to_datetime(coverage.timestamp,utc=True).dt.tz_convert('America/New_York').dt.hour*2+pd.to_datetime(coverage.timestamp,utc=True).dt.minute//30).groupby(['split','hop','local_half_hour'])[['unsupported_stay','empty_evaluable_mask','supported_first_hops']].sum().reset_index().to_csv(P/'time_support.csv',index=False)
 print(comparison.groupby(['split','hop'])[['contexts','action_label_changes','target_changes']].sum().to_string())
if __name__=='__main__':main()
