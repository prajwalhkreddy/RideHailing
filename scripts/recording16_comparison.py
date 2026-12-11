"""Durable sequential controller; never changes scientific configurations."""
import argparse,json,os,sys,subprocess,time,traceback,gzip,hashlib,shutil
from pathlib import Path
import numpy as np
import pandas as pd
from src.routing_study.runner import preflight,read_bundle,digest
from src.routing_study.checkpoint import Ownership,atomic,load,encode
from src.routing_study.core import fingerprint
from src.routing_study.action_support import CONTRACT,FINGERPRINT
BASE=Path('results_v2/routing_policy/recording_16_standalone_study/action_support_v1/activation_v1')
def write(p,x):atomic(Path(p),json.dumps(x,indent=2,allow_nan=False).encode())
def validate_arm(out,c,identity,state_override=None,verified_state_hash=None):
 out=Path(out);done=json.loads((out/'complete.json').read_text());ev=json.loads((out/'evaluation_complete.json').read_text())
 if done.get('state')!='COMPLETE' or done.get('identity')!=identity or done.get('evaluation')!='COMPLETE' or done.get('privacy')!='NONPRIVATE':raise ValueError('Arm terminal identity/status mismatch')
 if ev.get('action_support_contract')!=CONTRACT or ev.get('action_support_fingerprint')!=FINGERPRINT or ev.get('comparison_identity')!=c['comparison_identity'] or ev.get('hop')!=c['hop'] or ev.get('optimizer_updates')!=0:raise ValueError('Frozen evaluation identity mismatch')
 n=c['round_limit'];fleet=c['fleet_count'];assert n==192
 state=load(out/'checkpoints',identity)['state'] if state_override is None else state_override;l=state['learner']
 if ev.get('learner_state_hash')!=(fingerprint(encode(l)) if verified_state_hash is None else verified_state_hash):raise ValueError('Evaluation/checkpoint learner mismatch')
 if state.get('action_support_fingerprint')!=FINGERPRINT or state.get('action_support_contract')!=CONTRACT:raise ValueError('Checkpoint support mismatch')
 if done['rounds']!=n or l['slot_rounds']!=n or l['experiences']!=n*fleet or done['experiences']!=l['experiences']:raise ValueError('Hard stop/experience count mismatch')
 frame=pd.read_csv(out/'training_metrics.csv')
 if len(frame)!=n or frame.slot_round.tolist()!=list(range(1,n+1)):raise ValueError('Missing/duplicate training slots')
 if int(frame.local_optimizer_updates.sum())!=l['optimizer_updates'] or done['optimizer_updates']!=l['optimizer_updates'] or int((frame.local_optimizer_updates>0).sum())!=l['federation_rounds'] or done['federation_rounds']!=l['federation_rounds'] or l['federation_rounds']>129:raise ValueError('Learning/aggregation accounting mismatch')
 for j in range(1,n+1):
  p=out/'partitions'/f'round_{j:04d}.json.gz';v=json.loads(gzip.decompress(p.read_bytes()));m=v['metrics'];r=v['restricted_decisions']
  if len(r)!=fleet or len({d['vehicle_id'] for d in r})!=fleet or m['slot_round']!=j or m['timestamp']!=c['training_times'][j-1] or m['action_support_fingerprint']!=FINGERPRINT or len(m['participants'])!=m['local_optimizer_updates']:raise ValueError('Partition evidence mismatch')
  if any(not d['utility_evaluable_action_mask'][d['learning_label']] or d['valid_action_mask']!=d['utility_evaluable_action_mask'] for d in r):raise ValueError('Training mask mismatch')
 if len(list((out/'partitions').glob('round_*.json.gz')))!=n:raise ValueError('Unexpected training partitions')
 eval_count=0
 for j,t in enumerate(c['evaluation_times']):
  f=pd.read_csv(out/'evaluation'/f'slot_{j:04d}.csv');eval_count+=len(f)
  if len(f)!=fleet or f.vehicle_id.nunique()!=fleet or not (f.timestamp==t).all() or not (f.action_support_fingerprint==FINGERPRINT).all():raise ValueError('Evaluation population mismatch')
  required=['masked_ce','accuracy','achieved_first_hop_u1','maximum_reachable_u1','one_hop_regret','target_opportunity_regret']
  if not np.isfinite(f[required].to_numpy()).all():raise ValueError('Missing/nonfinite evaluation metrics')
 if ev['slots']!=len(c['evaluation_times']) or len(list((out/'evaluation').glob('slot_*.csv')))!=ev['slots']:raise ValueError('Evaluation slot mismatch')
 report=dict(status='VALID',identity=identity,hop=c['hop'],training_rows=n*fleet,evaluation_rows=eval_count,rounds=n,aggregations=l['federation_rounds'],local_updates=l['optimizer_updates'],support_fingerprint=FINGERPRINT,checkpoint=digest(out/'checkpoints/current.json'),protected_labels_accessed=False)
 write(out/'arm_validation.json',report);return report

def comparison(root,configs,validated_states=None):
 """Evidence-only final-checkpoint diagnostics; no fitting/optimizer update."""
 from src.routing_study.learning import Learner
 from src.routing_study.frozen_protocol import resources
 import matplotlib;matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 root=Path(root);dest=root/'comparison';dest.mkdir(exist_ok=True);summaries=[];curves=[];movement=[];groups=[]
 for c in configs:
  out=root/f"hop{c['hop']}";resources(c,out);identity=preflight(c)
  if validated_states is None:
   validate_arm(out,c,identity);state=load(out/'checkpoints',identity)['state']['learner']
  else:
   state=validated_states[c['hop']]
  model=Learner(state['dimension'],c['seed']);model.restore(state)
  correct=0;total=0;ce=0.;supported=0;candidate_count=0
  for j in range(1,193):
   v=json.loads(gzip.decompress((out/'partitions'/f'round_{j:04d}.json.gz').read_bytes()));rs=v['restricted_decisions'];p=model.predict([r['normalized_state'] for r in rs],[r['utility_evaluable_action_mask'] for r in rs]);labels=np.array([r['learning_label'] for r in rs]);correct+=int((p.argmax(1)==labels).sum());total+=len(rs);ce+=float(-np.log(np.maximum(p[np.arange(len(rs)),labels],np.finfo(float).tiny)).sum());supported+=sum(sum(q['available'] for q in r['candidates']) for r in rs);candidate_count+=sum(len(r['candidates']) for r in rs)
  f=pd.read_csv(out/'training_metrics.csv');f['hop']=c['hop'];curves.append(f[['hop','slot_round','federation_round','local_optimizer_updates','optimizer_updates','mean_local_ce']]);e=pd.read_csv(out/'evaluation_summary.csv');e['hop']=c['hop'];groups.append(e)
  row=dict(hop=c['hop'],training_accuracy_final_checkpoint=correct/total,training_masked_ce_final_checkpoint=ce/total,training_examples=total,local_updates=state['optimizer_updates'],fedavg_rounds=state['federation_rounds'],supported_candidate_fraction=supported/candidate_count)
  for k in ['masked_ce','accuracy','achieved_first_hop_u1','maximum_reachable_u1','one_hop_regret','target_opportunity_regret','reachable_utility_gap','stay']:row['evaluation_'+k]=float(np.average(e[k],weights=e['count']))
  summaries.append(row);counts=np.zeros(9,dtype=np.int64)
  for fpath in sorted((out/'evaluation').glob('slot_*.csv')):counts+=np.bincount(pd.read_csv(fpath,usecols=['action']).action,minlength=9)
  movement.extend(dict(hop=c['hop'],action=a,count=int(counts[a])) for a in range(9))
 pd.DataFrame(summaries).to_csv(dest/'comparison_summary.csv',index=False);pd.concat(curves).to_csv(dest/'aggregation_history.csv',index=False);pd.concat(groups).to_csv(dest/'preference_group_metrics.csv',index=False);pd.DataFrame(movement).to_csv(dest/'movement_distribution.csv',index=False)
 fig,ax=plt.subplots()
 for f in curves:
  active=f[f.local_optimizer_updates>0];ax.plot(active.federation_round,active.mean_local_ce,label=f"{int(f.hop.iloc[0])}-hop")
 ax.set(xlabel='Actual FedAvg aggregation round',ylabel='Mean local masked cross-entropy');ax.legend();fig.tight_layout();fig.savefig(dest/'fedavg_loss_by_aggregation.png');plt.close(fig)
 # Source-backed support/fallback context diagnostics, not invented per-driver fallback counts.
 src=BASE.parent.parent/'causal_inputs_v1';expected=json.loads((BASE/'bundle_manifest.json').read_text())['prior_source_sha256']
 if digest(src/'price_statistics.parquet')!=expected:raise ValueError('Support diagnostic source mismatch')
 f=pd.read_parquet(src/'price_statistics.parquet',columns=['decision_utc','count','grid_prior_count']);times=pd.to_datetime(configs[0]['training_times']+configs[0]['evaluation_times'],utc=True);f=f[f.decision_utc.isin(times)];write(dest/'source_support_diagnostics.json',dict(population='All grid/time contexts, not realized vehicle requests',rolling_supported=int((f['count']>0).sum()),same_grid_fallback=int(((f['count']==0)&(f.grid_prior_count>0)).sum()),unsupported=int(((f['count']==0)&(f.grid_prior_count==0)).sum()),source= str(src/'price_statistics.parquet'),sha256=digest(src/'price_statistics.parquet')))
 text='# Matched Recording 16 NONPRIVATE comparison\n\nAll three arms completed192 training slots and frozen evaluation. Training accuracy is post-hoc final-checkpoint accuracy on collected teacher-labeled states, not online action accuracy. No convergence claim follows from decreasing loss. No DP or integrated training performed.\n\n'
 for h in (1,2,3):text+=f'- [Hop {h} validated provenance](../hop{h}/arm_validation.json) and [configuration](../hop{h}/frozen_configuration.json)\n'
 for name in ['comparison_summary.csv','aggregation_history.csv','preference_group_metrics.csv','movement_distribution.csv','fedavg_loss_by_aggregation.png','source_support_diagnostics.json']:text+=f'- [{name}]({name})\n'
 (dest/'README.md').write_text(text)
 import re
 for link in re.findall(r'\]\(([^)]+)\)',text):
  if not (dest/link).is_file():raise ValueError('Broken comparison link')
 for name in ['comparison_summary.csv','aggregation_history.csv','preference_group_metrics.csv','movement_distribution.csv','fedavg_loss_by_aggregation.png','source_support_diagnostics.json']:
  if not (dest/name).is_file() or not (dest/name).stat().st_size:raise ValueError('Incomplete comparison output')
 write(dest/'final_validation.json',dict(status='COMPARISON_READY',arms=3,nonprivate=True,protected_labels_accessed=False,artifacts={p.name:digest(p) for p in dest.iterdir() if p.is_file() and p.name!='final_validation.json'}))

def sequential(configs,run_one,validate_one):
 for c in configs:run_one(c);validate_one(c)

def supervise(root,config_dir):
 root=Path(root);root.mkdir(parents=True,exist_ok=True,mode=0o700)
 with Ownership(root/'supervisor.lock'):
  try:
   write(root/'supervisor_status.json',dict(state='PREFLIGHT',pid=os.getpid(),arms=[1,2,3]))
   controller_hash=digest(__file__);write(root/'controller_provenance.json',dict(source=__file__,sha256=controller_hash))
   configs=[json.loads((Path(config_dir)/f'hop{h}.json').read_text()) for h in (1,2,3)];identities=[preflight(c) for c in configs]
   if len({c['comparison_identity'] for c in configs})!=1:raise ValueError('Unmatched arms')
   for c in configs:read_bundle(c)
   write(root/'startup_ready.json',dict(pid=os.getpid(),state='CHAIN_READY',identities=identities,arms=[1,2,3],hard_stop=192))
   def run_one(c):
    if digest(__file__)!=controller_hash:raise ValueError('Controller changed during execution')
    out=root/f"hop{c['hop']}"
    if out.exists():raise ValueError('Existing arm directory; no silent restart or overwrite')
    out.mkdir(mode=0o700);write(out/'frozen_configuration.json',c)
    with (out/'execution.log').open('ab') as log,(out/'error.log').open('ab') as err:
     child=subprocess.Popen([sys.executable,'-m','scripts.recording16_routing_study','worker','--config',str(Path(config_dir)/f"hop{c['hop']}.json"),'--output',str(out)],stdin=subprocess.DEVNULL,stdout=log,stderr=err,start_new_session=True,close_fds=True)
    write(out/'launch.json',dict(pid=child.pid,supervisor_pid=os.getpid(),hop=c['hop'],identity=identities[c['hop']-1]));write(root/'supervisor_status.json',dict(state='RUNNING',pid=os.getpid(),hop=c['hop'],arm_pid=child.pid,arm_status=str(out/'status.json'),checkpoint=str(out/'checkpoints/current.json')))
    if child.wait()!=0:raise RuntimeError(f"hop{c['hop']} failed; subsequent arms prohibited")
   sequential(configs,run_one,lambda c:validate_arm(root/f"hop{c['hop']}",c,identities[c['hop']-1]))
   write(root/'supervisor_status.json',dict(state='VALIDATING_COMPARISON',pid=os.getpid()));comparison(root,configs);write(root/'supervisor_status.json',dict(state='COMPARISON_READY',pid=os.getpid(),arms=3,report=str(root/'comparison/README.md')))
  except BaseException as e:
   failure=dict(state='FAILED',pid=os.getpid(),error=str(e),traceback=traceback.format_exc());write(root/'supervisor_failure.json',failure);write(root/'supervisor_status.json',failure);raise

def main():
 p=argparse.ArgumentParser();p.add_argument('command',choices=['launch','supervise']);p.add_argument('--output',required=True);p.add_argument('--config-dir',default=str(BASE/'unattended_launch_configs'));a=p.parse_args();root=Path(a.output).resolve();config=Path(a.config_dir).resolve()
 if a.command=='supervise':supervise(root,config);return
 # No existing output can be overwritten. All scientific preflights happen before any worker.
 for h in (1,2,3):c=json.loads((config/f'hop{h}.json').read_text());preflight(c);read_bundle(c)
 root.mkdir(parents=True,exist_ok=False,mode=0o700)
 with (root/'supervisor.log').open('ab') as log:
  child=subprocess.Popen([sys.executable,'-m','scripts.recording16_comparison','supervise','--output',str(root),'--config-dir',str(config)],stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True,close_fds=True)
 sleep_pid=None
 if sys.platform=='darwin':sleep_pid=subprocess.Popen(['/usr/bin/caffeinate','-i','-w',str(child.pid)],stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,start_new_session=True).pid
 write(root/'supervisor_launch.json',dict(pid=child.pid,caffeinate_pid=sleep_pid,output=str(root),log=str(root/'supervisor.log'),status=str(root/'supervisor_status.json')));print(json.dumps(dict(pid=child.pid,caffeinate_pid=sleep_pid,output=str(root))))
if __name__=='__main__':main()
