"""Evaluation-only recovery: immutable training state, bounded state hashing.
No routing learner round or optimizer application is called by this module.
"""
import argparse,gc,gzip,hashlib,json,os,subprocess,sys,traceback
from pathlib import Path
import numpy as np
import pandas as pd
from src.routing_study.checkpoint import load,encode,Ownership,atomic
from src.routing_study.core import fingerprint,Topology
from src.routing_study.runner import preflight,read_bundle,digest
from src.routing_study.frozen_protocol import frozen_rows,resources
from scripts.recording16_comparison import BASE,write,validate_arm,comparison
ROOT=BASE/'comparison_campaign_v1'

def state_hash(value):
 """Byte-identical to fingerprint(encode(value)), without a whole-state copy/string."""
 h=hashlib.sha256()
 def emit(s):h.update(s.encode())
 def visit(x):
  if isinstance(x,np.ndarray):
   emit('{"__array__":');emit(json.dumps(x.tolist(),allow_nan=False,separators=(',',':')));emit(',"dtype":');visit(x.dtype.str);emit('}')
  elif isinstance(x,dict):
   emit('{"__dict__":[')
   for i,(k,v) in enumerate(x.items()):
    if i:emit(',')
    emit('[');visit(k);emit(',');visit(v);emit(']')
   emit(']}')
  elif isinstance(x,(list,tuple)):
   emit('[')
   for i,v in enumerate(x):
    if i:emit(',')
    visit(v)
   emit(']')
  else:emit(json.dumps(x.item() if isinstance(x,np.generic) else x,allow_nan=False,separators=(',',':'),sort_keys=True))
 visit(value);return h.hexdigest()

def inspect_checkpoint(out,c):
 identity=preflight(c);payload=load(out/'checkpoints',identity);s=payload['state'];l=s['learner']
 assert l['dimension']=={1:18,2:50,3:98}[c['hop']]
 assert l['slot_rounds']==192 and l['experiences']==192000 and l['optimizer_updates']==129000 and l['federation_rounds']==129
 assert s['action_support_fingerprint']==c['action_support_fingerprint'] and s['action_support_contract']==c['action_support_contract']
 assert len(s['positions'])==1000 and set(l['memories'])==set(range(1000)) and set(l['optimizers'])==set(range(1000))
 rng=np.random.default_rng();rng.bit_generator.state=s['rng']
 for mem in l['memories'].values():
  assert len(mem)==192
  for x,y,m in mem:assert x.shape==(l['dimension'],) and m.shape==(9,) and m[y] and np.isfinite(x).all()
 for v in l['optimizers'].values():
  assert all(np.isfinite(x).all() for x in v)
 assert all(np.isfinite(x).all() for x in l['global_weights'])
 receipt=payload['evidence'];assert digest(receipt['partition'])==receipt['sha256']
 full_hash=state_hash(l)
 compact={k:v for k,v in l.items() if k not in ('memories','optimizers')}
 s['learner']=compact
 report=dict(identity=identity,learner_state_hash=full_hash,checkpoint_pointer_sha256=digest(out/'checkpoints/current.json'),checkpoint=json.loads((out/'checkpoints/current.json').read_text()),replay_clients=1000,replay_per_client=192,optimizer_clients=1000,rng_restorable=True,final_partition_receipt=receipt)
 # Inventory every immutable partition; final checkpoint only receipts its final partition.
 report['partition_hashes']={p.name:digest(p) for p in sorted((out/'partitions').glob('round_*.json.gz'))}
 assert len(report['partition_hashes'])==192
 del payload,l;gc.collect()
 resources(c,out)
 return s,report

class FrozenPolicy:
 def __init__(self,compact,seed,checkpoint_hash):
  from src.routing_study.learning import Learner
  self.policy=Learner(compact['dimension'],seed)
  self.policy.global_weights=[x.copy() for x in compact['global_weights']]
  self.checkpoint_hash=checkpoint_hash
 def predict(self,x,m):return self.policy.predict(x,m)
 def state(self):return dict(global_weights=self.policy.global_weights,checkpoint_hash=self.checkpoint_hash)

def evaluation(out,c,compact,report):
 stats,times,norm=read_bundle(c);top=Topology(pd.read_parquet(c['topology']));policy=FrozenPolicy(compact,c['seed'],report['checkpoint']['sha256'])
 rng=np.random.default_rng(c['seed']);locations=rng.choice(top.ids,c['fleet_count']);profiles=np.array([.5]*500+[1.]*250+[1.5]*250);rng.shuffle(profiles);prefs=profiles*c['Pbase'];summaries=[]
 initial=state_hash(policy.state());directory=out/'evaluation';directory.mkdir(exist_ok=True)
 for j,t in enumerate(c['evaluation_times']):
  resources(c,out);idx=times.index(pd.Timestamp(t));rows,locations=frozen_rows(policy,top,stats[idx],times[idx],norm,locations,prefs,c['hop']);frame=pd.DataFrame(rows);data=frame.to_csv(index=False).encode();p=directory/f'slot_{j:04d}.csv'
  if p.exists():
   if p.read_bytes()!=data:raise ValueError(f'Existing evaluation partition differs at {j}; no overwrite')
  else:atomic(p,data)
  for pref,g in frame.groupby('preference'):
   summaries.append(dict(timestamp=t,preference=pref,count=len(g),**{k:float(g[k].mean()) for k in ['masked_ce','accuracy','achieved_first_hop_u1','maximum_reachable_u1','one_hop_regret','target_opportunity_regret','reachable_utility_gap','stay','supported_candidates','reachable_candidates']}))
  write(ROOT/'recovery_001/recovery_status.json',dict(state='EVALUATING',pid=os.getpid(),completed_evaluation_slots=j+1,training_slots=192,optimizer_updates_during_recovery=0))
 assert state_hash(policy.state())==initial
 assert digest(out/'checkpoints/current.json')==report['checkpoint_pointer_sha256']
 assert digest(out/'checkpoints'/report['checkpoint']['file'])==report['checkpoint']['sha256']
 atomic(out/'evaluation_summary.csv',pd.DataFrame(summaries).to_csv(index=False).encode())
 write(out/'evaluation_complete.json',dict(learner_state_hash=report['learner_state_hash'],slots=len(c['evaluation_times']),optimizer_updates=0,privacy='NONPRIVATE',action_support_contract=c['action_support_contract'],action_support_fingerprint=c['action_support_fingerprint'],comparison_identity=c['comparison_identity'],hop=c['hop']))
 write(out/'complete.json',dict(state='COMPLETE',rounds=192,experiences=compact['experiences'],optimizer_updates=compact['optimizer_updates'],federation_rounds=compact['federation_rounds'],privacy='NONPRIVATE',evaluation='COMPLETE',identity=report['identity']))
 # Original failed status/logs remain intact; recovery status is authoritative for this lifecycle.

def prepare(root=ROOT):
 d=root/'recovery_001';reports={}
 for h in (1,2,3):
  c=json.loads((root/f'hop{h}/frozen_configuration.json').read_text());s,r=inspect_checkpoint(root/f'hop{h}',c)
  if h<3:validate_arm(root/f'hop{h}',c,r['identity'],s,r['learner_state_hash'])
  else:
   frame=pd.read_csv(root/'hop3/training_metrics.csv');assert frame.slot_round.tolist()==list(range(1,193));assert int(frame.local_optimizer_updates.sum())==129000
   for j in range(192):
    v=json.loads(gzip.decompress((root/'hop3/partitions'/f'round_{j+1:04d}.json.gz').read_bytes()));m=v['metrics'];rs=v['restricted_decisions']
    assert m['slot_round']==j+1 and m['timestamp']==c['training_times'][j] and len(rs)==1000
    assert len(m['participants'])==m['local_optimizer_updates']
    assert all(x['valid_action_mask']==x['utility_evaluable_action_mask'] and x['valid_action_mask'][x['learning_label']] for x in rs)
  reports[str(h)]=r;del s;gc.collect()
 write(d/'checkpoint_integrity_validation.json',reports)
 write(d/'scientific_compatibility_validation.json',dict(status='PASS',original_configuration_and_source_preflight=True,unchanged_scientific_identity=True,training_repeated=False,resource_guards_unchanged=True))
 return reports

def worker():
 d=ROOT/'recovery_001'
 with Ownership(ROOT/'supervisor.lock'),Ownership(ROOT/'hop3/worker.lock'):
  try:
   write(d/'recovery_status.json',dict(state='PREFLIGHT',pid=os.getpid()))
   manifest=json.loads((d/'correction_manifest.json').read_text())
   for path,sha in manifest['changed_files'].items():
    if digest(path)!=sha:raise ValueError('Recovery source changed')
   reports=json.loads((d/'checkpoint_integrity_validation.json').read_text());configs=[];states={}
   for h in (1,2,3):
    c=json.loads((ROOT/f'hop{h}/frozen_configuration.json').read_text());assert preflight(c)==reports[str(h)]['identity'];configs.append(c)
    s,r=inspect_checkpoint(ROOT/f'hop{h}',c);assert r==reports[str(h)];states[h]=s['learner']
    if h==3:evaluation(ROOT/'hop3',c,s['learner'],r)
    validate_arm(ROOT/f'hop{h}',c,r['identity'],s,r['learner_state_hash'])
   write(d/'recovery_status.json',dict(state='GENERATING_COMPARISON',pid=os.getpid()))
   comparison(ROOT,configs,validated_states=states)
   write(d/'final_validation.json',json.loads((ROOT/'comparison/final_validation.json').read_text()))
   write(d/'recovery_status.json',dict(state='COMPARISON_READY',pid=os.getpid(),report=str(ROOT/'comparison/README.md')))
  except BaseException:
   write(d/'recovery_status.json',dict(state='FAILED',pid=os.getpid(),traceback=traceback.format_exc()));raise

def main():
 p=argparse.ArgumentParser();p.add_argument('command',choices=['prepare','worker','launch']);a=p.parse_args();d=ROOT/'recovery_001'
 if a.command=='prepare':prepare();return
 if a.command=='worker':worker();return
 assert json.loads((d/'scientific_compatibility_validation.json').read_text())['status']=='PASS'
 with Ownership(ROOT/'supervisor.lock'),Ownership(ROOT/'hop3/worker.lock'):
  if (d/'launch.json').exists():raise ValueError('Recovery already launched; no duplicate')
 with (d/'execution.log').open('xb') as log:
  child=subprocess.Popen([sys.executable,'-m','scripts.recording16_recovery','worker'],stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True,close_fds=True)
 caffeinate=subprocess.Popen(['/usr/bin/caffeinate','-i','-w',str(child.pid)],stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,start_new_session=True)
 info=dict(pid=child.pid,caffeinate_pid=caffeinate.pid,status=str(d/'recovery_status.json'),log=str(d/'execution.log'));write(d/'launch.json',info);print(json.dumps(info))
if __name__=='__main__':main()
