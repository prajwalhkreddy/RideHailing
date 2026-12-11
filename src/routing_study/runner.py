"""Guarded standalone scheduler. No prepared full-data bundle is created implicitly."""
import os,json,hashlib,shutil,gzip,traceback
from pathlib import Path
import numpy as np
import pandas as pd
from .core import VERSION,TRAIN_END,EVAL_END,instant,fingerprint,Topology,Normalizer,decision,utility_metrics
from .checkpoint import atomic,save,load,Ownership

def digest(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
def preflight(config,root=Path('.')):
 c=config
 if c.get("input_policy"):
  from .action_support import validate_binding
  validate_binding(c)
 if c.get('version')!=VERSION or c.get('mode')!='NONPRIVATE' or c.get('ev_share')!=0 or c.get('utilities')!=['U1']:raise ValueError('Standalone/nonprivate contract mismatch')
 if c.get('approval_status')!='FROZEN_READY' or c.get('open_launch_decisions'):raise ValueError('NO_GO: unresolved launch decisions or unprepared data')
 if c['round_limit']!=192 or c['slots_per_episode']!=16 or c['batch_size']!=64 or c['fleet_count']!=1000:raise ValueError('Frozen schedule changed')
 if c['hop'] not in (1,2,3):raise ValueError('Invalid hop variant')
 for path,value in c['source_hashes'].items():
  if digest(root/path)!=value:raise ValueError('Source fingerprint mismatch: '+path)
 for path,key in [(c['bundle'],'bundle_sha256'),(c['bundle_manifest'],'bundle_manifest_sha256')]:
  if digest(root/path)!=c[key]:raise ValueError('Prepared bundle fingerprint mismatch')
 m=json.loads((root/c['bundle_manifest']).read_text())
 if c.get('input_policy') and (m.get('action_support_contract')!=c['action_support_contract'] or m.get('action_support_fingerprint')!=c['action_support_fingerprint']):raise ValueError('Input manifest support mismatch')
 if m.get('statistic')!='POPULATION_SD_DDOF0' or m.get('window_minutes')!=180 or m.get('protected_labels_used') is not False:raise ValueError('Prepared statistical contract mismatch')
 if m.get('source_hashes')!=c['historical_source_hashes']:raise ValueError('Source population mismatch')
 for path,value in m['source_hashes'].items():
  if digest(root/path)!=value:raise ValueError('Historical source fingerprint mismatch')
 return fingerprint(c)

def read_bundle(c):
 with np.load(c['bundle'],allow_pickle=False) as f:
  stats=f['statistics'];times=[instant(t) for t in f['times'].tolist()];cutoffs=[instant(t) for t in f['observation_cutoffs'].tolist()]
 if stats.shape!=(len(times),142,2) or len(cutoffs)!=len(times) or any(a>b for a,b in zip(cutoffs,times)):raise ValueError('Invalid statistics/time bundle')
 if any(t>=EVAL_END or t<pd.Timestamp('2026-01-01T05:00Z') for t in times) or times!=sorted(set(times)):raise ValueError('Protected/out-of-order statistics')
 train=[i for i,t in enumerate(times) if t<TRAIN_END]
 if c.get('input_policy'):
  from .frozen_protocol import fixed_normalizer
  norm=fixed_normalizer(c,stats,times)
 else:norm=Normalizer.fit(stats[train],[times[i] for i in train],c['bundle_sha256'])
 # Every finite evaluation value is checked without modifying training bounds.
 for a in stats:
  finite=np.isfinite(a).all(1)
  norm.apply(a[finite])
 return stats,times,norm

def evaluate(learner,topology,stats,times,norm,positions,preferences,hop):
 """Frozen one-hop rollout. Learner memories, optimizer and global version cannot change."""
 from .checkpoint import encode
 before=fingerprint(encode(learner.state()));rows=[];positions=positions.copy()
 for a,t in zip(stats,times):
  if not TRAIN_END<=t<EVAL_END:raise ValueError('Outside frozen evaluation window')
  ds=[decision(topology,int(g),hop,a,float(p),norm) for g,p in zip(positions,preferences)]
  probs=learner.predict([d['state'] for d in ds],[d['action_mask'] for d in ds]);actions=np.argmax(probs,axis=1)
  for i,(g,p,act) in enumerate(zip(positions,preferences,actions)):
   row=utility_metrics(topology,int(g),int(act),a,float(p),hop,norm);rows.append(dict(vehicle_id=i,time=str(t),origin=int(g),preference=float(p),action=int(act),**row));positions[i]=g if act==0 else topology.edges[int(g)][int(act)]
 if fingerprint(encode(learner.state()))!=before:raise ValueError('Evaluation mutated learning state')
 return rows

def run(config_path,out,resume=False):
 from .learning import Learner
 c=json.loads(Path(config_path).read_text());identity=preflight(c);out=Path(out);out.mkdir(parents=True,exist_ok=True,mode=0o700)
 with Ownership(out/'worker.lock'):
  status=lambda **x:atomic(out/'status.json',json.dumps(x,allow_nan=False).encode())
  if (out/'complete.json').exists():raise ValueError('Already completed; no automatic rerun')
  try:
   if not resume and (out/'checkpoints/current.json').exists():raise ValueError('Use explicit resume; never duplicate committed rounds')
   if resume and not (out/'checkpoints/current.json').exists():raise ValueError('No authoritative checkpoint')
   stats,times,norm=read_bundle(c);top=Topology(pd.read_parquet(c['topology']))
   selected=[times.index(instant(t)) for t in c['training_times']]
   if len(selected)!=c['round_limit'] or len(set(selected))!=len(selected) or selected!=sorted(selected) or any(times[i]>=TRAIN_END for i in selected):raise ValueError('Frozen chronological schedule mismatch')
   choose=decision
   if c.get('action_support_contract'):
    from .action_support import supported_decision
    choose=supported_decision
   learner=Learner(top.schema(c['hop'])['input_dimension'],c['seed']);rng=np.random.default_rng(c['seed']);positions=rng.choice(top.ids,c['fleet_count']);preferences=np.full(c['fleet_count'],c['Pbase'])
   if resume:
    restored=load(out/'checkpoints',identity)['state'];
    if restored.get('action_support_contract')!=c.get('action_support_contract') or restored.get('action_support_fingerprint')!=c.get('action_support_fingerprint'):raise ValueError('Checkpoint action support mismatch')
    learner.restore(restored['learner']);positions=restored['positions'];rng.bit_generator.state=restored['rng']
   if learner.slot_rounds>c['round_limit']:raise ValueError('Past hard stop')
   parts=out/'partitions';parts.mkdir(exist_ok=True,mode=0o700)
   # Retain uncommitted diagnostics separately; never duplicate a committed round.
   for f in parts.glob('round_*.json.gz'):
    n=int(f.stem.split('_')[1].split('.')[0])
    if n>learner.slot_rounds:
     q=out/'interrupted';q.mkdir(exist_ok=True);dest=q/(f.name+'.'+digest(f)[:12]);os.replace(f,dest)
   for j in range(learner.slot_rounds,c['round_limit']):
    if c.get('input_policy'):
     from .frozen_protocol import resources
     resources(c,out)
    if shutil.disk_usage(out).free<c['minimum_free_bytes']:raise RuntimeError('Physical disk safety guard')
    used=sum(f.stat().st_size for f in out.rglob('*') if f.is_file())
    if used>c['maximum_run_bytes']:raise RuntimeError('Frozen evidence budget exceeded')
    status(state='RUNNING',pid=os.getpid(),committed_round=j,limit=c['round_limit'],identity=identity)
    index=selected[j];a=stats[index];t=times[index];observations=[];details=[]
    for i,(g,p) in enumerate(zip(positions,preferences)):
     d=choose(top,int(g),c['hop'],a,float(p),norm);observations.append(dict(vehicle_id=i,**d));details.append(dict(vehicle_id=i,profile_id=i,geographic_action_mask=d.get('geographic_action_mask',d['action_mask']).tolist(),causal_price_support_mask=d.get('causal_price_support_mask',d['action_mask']).tolist(),utility_evaluable_action_mask=d['action_mask'].tolist(),target_u1=d['maximum_reachable_u1'],achieved_label_u1=d.get('achieved_label_u1'),preference=float(p),grid=int(g),timestamp=str(t),normalized_state=d['state'].tolist(),candidate_observation_mask=d['candidate_observation_mask'].tolist(),valid_action_mask=d['action_mask'].tolist(),candidates=d['candidates'],best_destination=d['best_destination'],first_hop_action=d['label'],learning_label=d['label'],next_grid=d['next_grid'],next_state_same_price_snapshot=choose(top,d['next_grid'],c['hop'],a,float(p),norm)['state'].tolist()));positions[i]=d['next_grid']
    row=learner.round(observations);row.update(action_support_contract=c.get('action_support_contract'),action_support_fingerprint=c.get('action_support_fingerprint'));row.update(replay_occupancy={str(k):len(v) for k,v in learner.memories.items()},episode=j//16+1,slot=j%16+1,timestamp=str(t),fleet=c['fleet_count'],hop=c['hop'])
    if row['experiences']!=c['fleet_count']:raise ValueError('Fleet experience conservation')
    data=gzip.compress(json.dumps(dict(metrics=row,restricted_decisions=details),allow_nan=False).encode(),mtime=0);file=parts/f'round_{j+1:04d}.json.gz';atomic(file,data)
    state=dict(learner=learner.state(),positions=positions,rng=rng.bit_generator.state,action_support_contract=c.get('action_support_contract'),action_support_fingerprint=c.get('action_support_fingerprint'))
    receipt=save(out/'checkpoints',identity,state,dict(partition=str(file),sha256=digest(file)))
    status(state='RUNNING',pid=os.getpid(),committed_round=j+1,checkpoint=receipt,limit=c['round_limit'])
   rows=[]
   for j in range(1,c['round_limit']+1):
    v=json.loads(gzip.decompress((parts/f'round_{j:04d}.json.gz').read_bytes()));assert v['metrics']['slot_round']==j;assert len(v['restricted_decisions'])==c['fleet_count'];rows.append(v['metrics'])
   pd.DataFrame(rows).to_csv(out/'training_metrics.csv',index=False)
   if c.get('input_policy'):
    from .frozen_protocol import finalize
    finalize(c,out,learner,top,stats,times,norm)
   final=dict(state='COMPLETE',rounds=learner.slot_rounds,experiences=learner.experiences,optimizer_updates=learner.optimizer_updates,federation_rounds=learner.federation_rounds,privacy='NONPRIVATE',evaluation='COMPLETE' if c.get('input_policy') else 'PENDING_SEPARATE_FROZEN_EXECUTION',identity=identity)
   atomic(out/'complete.json',json.dumps(final).encode());status(**final)
  except BaseException as exc:
   failure=dict(state='FAILED',error=type(exc).__name__,message=str(exc),traceback=traceback.format_exc(),checkpoint_pointer=str(out/'checkpoints/current.json'))
   atomic(out/'failure.json',json.dumps(failure).encode());status(**failure);raise
