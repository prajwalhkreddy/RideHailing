"""Bounded fixed-state inference only; never advances a simulator or optimizer."""
import os
os.environ['TF_CPP_MIN_LOG_LEVEL']='2'
from pathlib import Path
import json,hashlib
import numpy as np,pandas as pd,tensorflow as tf
ROOT=Path(__file__).resolve().parents[4];O=Path(__file__).resolve().parents[1]
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
 return h.hexdigest()
base=ROOT/'models/pricing_dqn/md3_episode03_ep50_seed42'
z=np.load(base/'exposure_0800/learner/replay.npz');m=z['m'];patterns=np.unique(m,axis=0);indices=np.concatenate([np.flatnonzero((m==p).all(1))[:64] for p in patterns]);x=z['s'][indices];m=m[indices]
np.savez_compressed(O/'validation/fixed_state_corpus.npz',states=x,masks=m,replay_indices=indices)
models={2:ROOT/'models/pricing_dqn/md3_distance_two_episode_seed42_v2/latest_episode02_slot16/learner/online.keras',**{n:base/f'milestone_episode{n}/pricing.keras' for n in [10,20,30,40,50]}}
q={};hashes={}
for ep,p in models.items():
 assert p.is_file(),p
 hashes[str(p.relative_to(ROOT))]=sha(p)
 net=tf.keras.models.load_model(p,compile=False);q[ep]=net(x,training=False).numpy();assert np.isfinite(q[ep]).all()
 assert sha(p)==hashes[str(p.relative_to(ROOT))]
rows=[]
for e,f in zip(list(models)[:-1],list(models)[1:]):
 a=np.where(m,q[e],-np.inf).argmax(1);b=np.where(m,q[f],-np.inf).argmax(1)
 for count in ['all',2,3,4,5,6]:
  ix=np.ones(len(x),bool) if count=='all' else m.sum(1)==count
  if not ix.any():continue
  rows.append(dict(first=e,last=f,mask_action_count=count,N=int(ix.sum()),greedy_agreement=float((a[ix]==b[ix]).mean()),mean_absolute_q_change=float(np.abs(q[f][ix]-q[e][ix])[m[ix]].mean()),mean_absolute_action_index_change=float(np.abs(a[ix]-b[ix]).mean())))
pd.DataFrame(rows).to_csv(O/'tables/fixed_state_policy_stability.csv',index=False)
np.savez_compressed(O/'validation/fixed_state_q_values.npz',**{f'episode_{e}':v for e,v in q.items()})
(O/'validation/policy_inference.json').write_text(json.dumps(dict(status='PASS',N=len(x),source='Final training replay; first64 records of each unique mask pattern',bias='Late-training states, not independent or representative of all training states; masks with3 actions combine two distance categories.',model_hashes_before_after=hashes,replay_sha256=sha(base/'exposure_0800/learner/replay.npz'),optimizer_updates=0,simulation_steps=0),indent=2))
print(pd.DataFrame(rows).query('mask_action_count == "all"').to_string(index=False))
