"""Explicit fixed-input contract and frozen finalization for Recording 16 only."""
import json,sys,resource,hashlib,shutil
from pathlib import Path
import numpy as np
import pandas as pd
from .core import Normalizer,decision,utility_metrics,fingerprint
from .checkpoint import encode,atomic,Ownership
CONTRACT='RECORDING16_NONPRIVATE_FIXED_INPUTS_V1'
BOUNDS=[500.,362.945157]
def fixed_normalizer(c,stats,times):
 if c['input_policy']!=CONTRACT or c['normalization_bounds']!=BOUNDS:raise ValueError('Fixed input policy mismatch')
 n=Normalizer(BOUNDS,c['normalization_fit_end'],c['bundle_sha256'])
 for a in stats:n.apply(a[np.isfinite(a).all(1)])
 return n

def resources(c,out):
 if shutil.disk_usage(out).free<c.get('minimum_free_bytes',0):raise RuntimeError('Physical disk safety guard')
 rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
 if sys.platform!='darwin':rss*=1024
 if rss>c['maximum_rss_bytes']:raise RuntimeError('RSS high-water safety guard')
 size=sum(p.stat().st_size for p in Path(out).rglob('*') if p.is_file())
 if size>c['maximum_run_bytes']:raise RuntimeError('Evidence budget guard')
 return int(rss)

def frozen_rows(learner,top,a,t,n,positions,preferences,hop):
 from .action_support import supported_decision,CONTRACT as SUPPORT_CONTRACT,FINGERPRINT
 before=fingerprint(encode(learner.state()));ds=[supported_decision(top,int(g),hop,a,float(p),n) for g,p in zip(positions,preferences)]
 probabilities=learner.predict([d['state'] for d in ds],[d['action_mask'] for d in ds]);rows=[];new=positions.copy()
 for i,(g,p,d,prob) in enumerate(zip(positions,preferences,ds,probabilities)):
  act=int(np.argmax(prob));metrics=utility_metrics(top,int(g),act,a,float(p),hop,n)
  metrics['maximum_reachable_u1']=d['maximum_reachable_u1']
  metrics['action_agreement']=act==d['label']
  if metrics['achieved_first_hop_u1'] is None:raise ValueError('Frozen policy selected geographically valid but price-unsupported first hop; no invented utility')
  reachable=[v['utility'] for v in d['candidates'] if v['available'] and len(v['path'])<=1]
  row=dict(vehicle_id=i,timestamp=str(t),origin=int(g),preference=float(p),action=act,label=d['label'],masked_ce=float(-np.log(max(float(prob[d['label']]),np.finfo(float).tiny))),accuracy=int(act==d['label']),stay=int(act==0),supported_candidates=sum(v['available'] for v in d['candidates']),reachable_candidates=len(d['candidates']),one_hop_regret=None if not reachable else max(reachable)-metrics['achieved_first_hop_u1'],target_opportunity_regret=d['target_u1']-max(r['utility'] for r in d['eligible_targets'] if r['first_action']==act),action_support_contract=SUPPORT_CONTRACT,action_support_fingerprint=FINGERPRINT,reachable_utility_gap=d['maximum_reachable_u1']-metrics['achieved_first_hop_u1'],**metrics)
  rows.append(row);new[i]=g if act==0 else top.edges[int(g)][act]
 if fingerprint(encode(learner.state()))!=before:raise ValueError('Evaluation modified learner')
 return rows,new

def finalize(c,out,learner,top,stats,times,n):
 """Independent evaluation starts; no update calls; terminal checkpoint retained on failure."""
 from .action_support import validate_binding,CONTRACT as SUPPORT_CONTRACT,FINGERPRINT
 validate_binding(c)
 out=Path(out);root=out/'evaluation';root.mkdir(exist_ok=True)
 rng=np.random.default_rng(c['seed']);locations=rng.choice(top.ids,c['fleet_count']);profiles=np.array([.5]*(c['fleet_count']//2)+[1.]*(c['fleet_count']//4)+[1.5]*(c['fleet_count']//4));rng.shuffle(profiles);prefs=profiles*c['Pbase']
 before=fingerprint(encode(learner.state()));all_summary=[]
 for j,t in enumerate(c['evaluation_times']):
  resources(c,out);index=times.index(pd.Timestamp(t));rows,locations=frozen_rows(learner,top,stats[index],times[index],n,locations,prefs,c['hop']);frame=pd.DataFrame(rows)
  target=root/f'slot_{j:04d}.csv';atomic(target,frame.to_csv(index=False).encode())
  for pref,group in frame.groupby('preference'):
   all_summary.append(dict(timestamp=t,preference=pref,count=len(group),**{k:float(group[k].mean()) for k in ['masked_ce','accuracy','achieved_first_hop_u1','maximum_reachable_u1','one_hop_regret','target_opportunity_regret','reachable_utility_gap','stay','supported_candidates','reachable_candidates']}))
 if fingerprint(encode(learner.state()))!=before:raise ValueError('Evaluation state changed')
 atomic(out/'evaluation_summary.csv',pd.DataFrame(all_summary).to_csv(index=False).encode())
 atomic(out/'evaluation_complete.json',json.dumps(dict(learner_state_hash=before,slots=len(c['evaluation_times']),optimizer_updates=0,privacy='NONPRIVATE',action_support_contract=SUPPORT_CONTRACT,action_support_fingerprint=FINGERPRINT,comparison_identity=c['comparison_identity'],hop=c['hop'])).encode())
 # A shared comparison is made only when all three verified peer runs are COMPLETE.
 parent=out.parent
 with Ownership(parent/'comparison.lock'):
  peers=[parent/f'hop{h}' for h in (1,2,3)]
  if all((p/'evaluation_complete.json').exists() and (p/'training_metrics.csv').exists() for p in peers):
   for h,p in enumerate(peers,1):
    meta=json.loads((p/'evaluation_complete.json').read_text())
    if meta['comparison_identity']!=c['comparison_identity'] or meta['hop']!=h or meta.get('action_support_contract')!=SUPPORT_CONTRACT or meta.get('action_support_fingerprint')!=FINGERPRINT:raise ValueError('Incompatible comparison peer')
   import matplotlib;matplotlib.use('Agg')
   import matplotlib.pyplot as plt
   fig,ax=plt.subplots()
   for h,p in enumerate(peers,1):
    f=pd.read_csv(p/'training_metrics.csv');ax.plot(f.slot_round,f.mean_local_ce,label=f'{h}-hop')
   ax.set(xlabel='Collection slot',ylabel='Mean local masked cross-entropy');ax.legend();fig.tight_layout();fig.savefig(parent/'three_hop_local_ce.png');plt.close(fig)
