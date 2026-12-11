"""Isolated saved-data fitting controls. No routing rollout, DP, or MD3 imports."""
from pathlib import Path
import os,sys,json,gzip,pickle,hashlib,time,traceback,subprocess,random,resource,shutil,gc,fcntl
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[4];sys.path.insert(0,str(ROOT));OUT=Path(__file__).resolve().parent;BASE=OUT.parent;RUN=BASE/'action_support_v1/activation_v1/comparison_campaign_v1';DIAG=BASE/'frozen_generalization_diagnosis_v1'
from src.routing_study.checkpoint import atomic,Ownership
from src.routing_study.core import fingerprint,Topology,Normalizer
from src.routing_study.action_support import supported_decision,validate_binding
SEED=42;BATCH=64;SLOTS=192;CLIENTS=1000

def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def js(p,x):atomic(Path(p),json.dumps(x,indent=2,allow_nan=False).encode())
def cfg(h):return json.loads((RUN/f'hop{h}/frozen_configuration.json').read_text())
def normdiff(a,b):return float(np.sqrt(sum(np.square(x.astype(float)-y).sum() for x,y in zip(a,b))))
def rng(tf):return (random.getstate(),np.random.get_state(),tf.random.get_global_generator().state.numpy())
def setrng(tf,s):random.setstate(s[0]);np.random.set_state(s[1]);tf.random.get_global_generator().state.assign(s[2])
def arrays(h):
 d=OUT/'inputs';return [np.load(d/f'hop{h}_{k}.npy',mmap_mode='r') for k in ['x','y','m','devx','devy','devm']]
def guards(start=None):
 contract=json.loads((OUT/'frozen_experiment_contract.json').read_text())
 if shutil.disk_usage(OUT).free<contract['minimum_free_bytes']:raise RuntimeError('PHYSICAL_DISK_GUARD')
 rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=='darwin' else 1024)
 if rss>contract['maximum_rss_bytes']:raise RuntimeError('RSS_GUARD')
 size=sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file())
 if size>contract['maximum_output_bytes']:raise RuntimeError('OUTPUT_STORAGE_GUARD')
 if start and time.monotonic()-start>contract['maximum_worker_seconds']:raise RuntimeError('WALL_CLOCK_GUARD')
 return int(rss)
def verify():
 c=json.loads((OUT/'frozen_experiment_contract.json').read_text());assert sha(__file__)==c['worker_sha256'];identity=fingerprint(c)
 src=json.loads((OUT/'source_identity.json').read_text());assert sha(OUT/'source_identity.json')==c['source_identity_sha256']
 for path,h in src['hashes'].items():
  if sha(path)!=h:raise ValueError('SOURCE_IDENTITY_MISMATCH '+path)
 for path,h in c['input_hashes'].items():
  if sha(OUT/path)!=h:raise ValueError('INPUT_MISMATCH '+path)
 return c,identity

def prepare():
 if (OUT/'frozen_experiment_contract.json').exists():raise RuntimeError('Existing frozen preflight; refuse overwrite')
 (OUT/'inputs').mkdir(exist_ok=True);hashes={};summaries=[];old=json.loads((RUN/'recovery_001/checkpoint_integrity_validation.json').read_text());c0=cfg(1)
 def bind(p,h=None):
  p=Path(p);v=sha(p);assert h is None or h==v;hashes[str(p)]=v
 for h in (1,2,3):
  c=cfg(h);validate_binding(c)
  for k in ['training_times','evaluation_times','bundle_sha256','normalization_bounds','normalization_fit_end','source_hashes']:assert c[k]==c0[k]
  bind(RUN/f'hop{h}/frozen_configuration.json')
  for path,v in c['source_hashes'].items():bind(path,v)
  receipt=json.loads((RUN/f'hop{h}/checkpoints/current.json').read_text());assert receipt['identity']==fingerprint(c) and receipt['round']==192;bind(RUN/f'hop{h}/checkpoints'/receipt['file'],receipt['sha256']);bind(RUN/f'hop{h}/checkpoints/current.json')
  dim={1:18,2:50,3:98}[h];x=np.lib.format.open_memmap(OUT/f'inputs/hop{h}_x.npy',mode='w+',dtype='float32',shape=(192,1000,dim));y=np.lib.format.open_memmap(OUT/f'inputs/hop{h}_y.npy',mode='w+',dtype='int64',shape=(192,1000));m=np.lib.format.open_memmap(OUT/f'inputs/hop{h}_m.npy',mode='w+',dtype='bool',shape=(192,1000,9))
  for j,t in enumerate(c['training_times']):
   path=RUN/f'hop{h}/partitions/round_{j+1:04d}.json.gz';bind(path,old[str(h)]['partition_hashes'][path.name]);d=json.loads(gzip.decompress(path.read_bytes()))['restricted_decisions'];assert len(d)==1000 and [r['vehicle_id'] for r in d]==list(range(1000))
   x[j]=[r['normalized_state'] for r in d];y[j]=[r['learning_label'] for r in d];m[j]=[r['valid_action_mask'] for r in d]
   assert all(r['valid_action_mask']==r['utility_evaluable_action_mask'] and r['timestamp']==t and r['preference']==c['Pbase'] for r in d)
   assert np.isfinite(x[j]).all() and (x[j]>=0).all() and (x[j]<=1).all() and m[j,np.arange(1000),y[j]].all()
  x.flush();y.flush();m.flush();counts=np.bincount(y.ravel(),minlength=9);summaries.append(dict(hop=h,N=int(y.size),teacher_counts=counts.tolist(),teacher_stay=float(counts[0]/y.size),dimension=dim,checkpoint=receipt))
  del x,y,m;print('Verified original training inputs: hop',h,flush=True)
 bind(c0['bundle'],c0['bundle_sha256']);bind(c0['bundle_manifest'],c0['bundle_manifest_sha256']);bind(c0['topology'],c0['historical_source_hashes'][c0['topology']])
 with np.load(c0['bundle'],allow_pickle=False) as f:stats=f['statistics'];times=pd.to_datetime(f['times'].astype(str),utc=True);cut=pd.to_datetime(f['observation_cutoffs'].astype(str),utc=True)
 assert (cut<=times).all() and times.max()<pd.Timestamp('2026-03-01T05:00Z');ix={str(t):i for i,t in enumerate(times)};top=Topology(pd.read_parquet(c0['topology']));from functools import lru_cache
 top.offsets=lru_cache(None)(top.offsets);n=Normalizer(c0['normalization_bounds'],c0['normalization_fit_end'],c0['bundle_sha256'])
 for h in (1,2,3):
  path=DIAG/f'development_outputs_hop{h}.csv';bind(path);f=pd.read_csv(path,dtype={'mask':str});xx=[];yy=[];mm=[]
  for r in f.itertuples():
   ds=[supported_decision(top,int(r.origin),h,stats[ix[r.timestamp]],c0['Pbase']*q,n) for q in [.5,1.,1.5]];d=ds[0]
   assert sha_bytes(d['state'].tobytes())==r.state_sha256 and ''.join(map(str,d['action_mask'].astype(int)))==r.mask and [v['label'] for v in ds]==[r.label_p05,r.label_p10,r.label_p15]
   xx.append(d['state']);mm.append(d['action_mask']);yy.append([v['label'] for v in ds])
  for k,v in [('devx',xx),('devy',yy),('devm',mm)]:np.save(OUT/f'inputs/hop{h}_{k}.npy',np.array(v))
  for name in [f'training_unique_outputs_hop{h}.csv']:bind(DIAG/name)
 js(OUT/'source_identity.json',dict(hashes=hashes,arms=summaries,source_rows=192000,original_label_multiplicities=True,protected_raw_data_reopened=False))
 contract=dict(version='RECORDING16_OPTIMIZATION_ISOLATION_V1',seed=42,hops=[1,2,3],arms=['ORIGINAL','CENTRAL','FRESH_FEDAVG','MAJORITY_STAY'],worker_sha256=sha(__file__),source_identity_sha256=sha(OUT/'source_identity.json'),input_hashes={str(p.relative_to(OUT)):sha(p) for p in sorted((OUT/'inputs').glob('*.npy'))},action_support_contract=c0['action_support_contract'],action_support_fingerprint=c0['action_support_fingerprint'],learning_rate=.001,optimizer='Adam',batch_size=64,client_order='ascending original vehicle_id',slots=192,warmup_slots=63,active_slots=129,clients=1000,updates_per_new_arm=129000,presentations_per_new_arm=8256000,distinct_original_examples_per_arm=192000,total_new_updates=774000,total_new_presentations=49536000,central_batch_sequence='For slot r=63..191, client=0..999, original rows r-63..r inclusive; same batches as FedAvg',fedavg='Existing Learner.round; one latest-64 batch/client/round, persistent local Adam slots, fresh global weight broadcast, equal-client arithmetic mean',comparison='Both gradient count and exact example-presentation sequence matched; optimizer state ownership and within-round weight synchronization differ',holdout='No withheld fit holdout: primary comparison preserves all original rows. Fixed 500-row probe is explicitly resubstitution, not independent validation.',probe_indices=list(range(0,192000,384)),development='Existing 7384 fixed diagnostic contexts, 1x preference and 50/25/25 mixture; no rollout',minimum_free_bytes=5*1024**3,maximum_rss_bytes=6*1024**3,maximum_output_bytes=8*1024**3,maximum_worker_seconds=12*3600,checkpoint='Atomic per-slot full learner/RNG + diagnostic history; latest two immutable generations retained',resume='Explicit --resume only; never restart an interrupted arm without valid checkpoint',pilot='Per-hop clients selected by labels at first eligible update, first 65 saved slots; original states/masks/identities; no new observations',no_dp=True,no_md3=True,no_protected_labels=True)
 js(OUT/'frozen_experiment_contract.json',contract);js(OUT/'status.json',dict(state='PREFLIGHT_PREPARED',training_started=False));print('Prepared exact-source controls',flush=True)
def sha_bytes(x):return hashlib.sha256(x).hexdigest()

class Engine:
 def __init__(self,dim,kind):
  from src.routing_study.learning import Learner
  self.l=Learner(dim,SEED);self.kind=kind;self.step=0;self.records=[];self.started=0.;self.elapsed=0.;self.gradient_total=0.;self.local_norms=[];self.gradient_norms=[]
  original=self.l.optimizer.apply_gradients
  def traced(pairs,*args,**kwargs):
   pairs=list(pairs);before=self.l.model.get_weights();self.gradient_norms.append(float(np.sqrt(sum(np.square(g.numpy().astype(float)).sum() for g,v in pairs))))
   result=original(pairs,*args,**kwargs);self.local_norms.append(normdiff(self.l.model.get_weights(),before));return result
  self.l.optimizer.apply_gradients=traced
 def one(self,x,y,m,r,ids):
  self.local_norms=[];self.gradient_norms=[];before=[v.copy() for v in self.l.global_weights];start=time.monotonic()
  if self.kind=='FRESH_FEDAVG':
   from src.routing_study.action_support import CONTRACT
   result=self.l.round([dict(vehicle_id=int(i),state=x[r,i],label=int(y[r,i]),action_mask=m[r,i],support_contract=CONTRACT) for i in ids]);loss=result['mean_local_ce'];updates=result['local_optimizer_updates'];rounds=self.l.federation_rounds
  else:
   losses=[];updates=0
   if r>=63:
    tf=self.l.tf
    for i in ids:
     xx=tf.constant(x[r-63:r+1,i]);yy=tf.constant(y[r-63:r+1,i]);mm=tf.constant(m[r-63:r+1,i])
     with tf.GradientTape() as tape:
      z=self.l.model(xx,training=True);z=tf.where(mm,z,tf.constant(-1e9,z.dtype));v=tf.reduce_mean(tf.nn.sparse_softmax_cross_entropy_with_logits(labels=yy,logits=z))
     grads=tape.gradient(v,self.l.model.trainable_variables)
     if not np.isfinite(float(v)) or any(g is None or not np.isfinite(g.numpy()).all() for g in grads):raise ValueError('Nonfinite central gradient/loss')
     self.l.optimizer.apply_gradients(zip(grads,self.l.model.trainable_variables));losses.append(float(v));updates+=1
    self.l.global_weights=self.l.model.get_weights()
   self.l.optimizer_updates+=updates;self.l.slot_rounds+=1;self.l.experiences+=len(ids);rounds=0;loss=float(np.mean(losses)) if losses else None
  assert all(np.isfinite(w).all() for w in self.l.global_weights);self.step=r+1;seconds=time.monotonic()-start;self.elapsed+=seconds
  return dict(slot=r+1,optimizer_updates=self.l.optimizer_updates,example_presentations=self.l.optimizer_updates*64,observed_distinct_examples=(r+1)*len(ids),participating_clients=len(ids) if updates and self.kind=='FRESH_FEDAVG' else 0,local_updates=updates if self.kind=='FRESH_FEDAVG' else 0,updates_in_slot=updates,aggregation_round=rounds,mean_batch_ce=loss,global_parameter_change_l2=normdiff(self.l.global_weights,before),mean_local_or_batch_change_l2=float(np.mean(self.local_norms)) if self.local_norms else None,mean_gradient_l2=float(np.mean(self.gradient_norms)) if self.gradient_norms else None,slot_optimization_seconds=seconds,cumulative_optimization_seconds=self.elapsed)
 def state(self):
  return dict(kind=self.kind,learner=self.l.state(),central_optimizer=[v.numpy().copy() for v in self.l.optimizer.variables] if self.kind=='CENTRAL' else None,step=self.step,records=self.records,elapsed=self.elapsed,rng=rng(self.l.tf))
 def restore(self,s):
  assert s['kind']==self.kind;self.l.restore(s['learner']);self.l.model.set_weights(self.l.global_weights)
  if self.kind=='CENTRAL':
   assert len(s['central_optimizer'])==len(self.l.optimizer.variables)
   for v,w in zip(self.l.optimizer.variables,s['central_optimizer']):v.assign(w)
  self.step=s['step'];self.records=s['records'];self.elapsed=s['elapsed'];setrng(self.l.tf,s['rng'])

def checkpoint(directory,identity,e):
 directory.mkdir(exist_ok=True);step=e.step;path=directory/f'slot_{step:04d}.pkl.gz';blob=gzip.compress(pickle.dumps(dict(identity=identity,state=e.state()),protocol=5),compresslevel=1,mtime=0)
 if path.exists() and sha_bytes(path.read_bytes())!=sha_bytes(blob):raise RuntimeError('Conflicting immutable checkpoint')
 atomic(path,blob);js(directory/'current.json',dict(file=path.name,sha256=sha_bytes(blob),identity=identity,slot=step))
 for f in directory.glob('slot_*.pkl.gz'):
  if int(f.name.split('_')[1].split('.')[0])<step-1:f.unlink()
def restore(directory,identity,e):
 rec=json.loads((directory/'current.json').read_text());assert rec['identity']==identity and Path(rec['file']).name==rec['file'];p=directory/rec['file'];assert sha(p)==rec['sha256'];v=pickle.loads(gzip.decompress(p.read_bytes()));assert v['identity']==identity;e.restore(v['state']);assert e.step==rec['slot']

def metrics(y,p,w=None):
 y=np.asarray(y,int);w=np.ones(len(y)) if w is None else w;pred=p.argmax(1);cm=np.zeros((9,9));np.add.at(cm,(y,pred),w);n=w.sum();true=cm.sum(1);pr=cm.sum(0);rec=np.divide(cm.diagonal(),true,out=np.zeros(9),where=true>0);pre=np.divide(cm.diagonal(),pr,out=np.zeros(9),where=pr>0)
 av=lambda q:float(np.average(q,weights=w));return dict(N=float(n),accuracy=av(y==pred),balanced_accuracy=float(rec[true>0].mean()),stay_fraction=av(pred==0),masked_ce=av(-np.log(np.maximum(p[np.arange(len(y)),y],np.finfo(float).tiny))),teacher_probability=av(p[np.arange(len(y)),y]),prediction_entropy=av(-np.sum(p*np.log(np.maximum(p,1e-30)),axis=1)),nonstay_recall=float(cm.diagonal()[1:].sum()/true[1:].sum())),cm,pre,rec

def pilot():
 c,identity=verify();start=time.monotonic();results=[];speed=[]
 for h in (1,2,3):
  x,y,m,*_=arrays(h);ids=[]
  for label in np.unique(y[:65]):
   candidates=np.unique(np.where(y[:65]==label)[1]);ids.append(next(int(i) for i in candidates if i not in ids))
  ids=sorted(ids);assert len(ids)>1
  initial=[]
  for kind in ['CENTRAL','FRESH_FEDAVG']:
   e=Engine(x.shape[-1],kind);initial.append([w.copy() for w in e.l.global_weights]);beg=time.monotonic()
   for r in range(64):e.one(x,y,m,r,ids)
   checkpoint(OUT/f'pilot_{h}_{kind}',identity+f'{h}{kind}',e)
   # Uninterrupted one more slot versus a newly constructed, restored engine.
   timed=e.one(x,y,m,64,ids);expected=e.state();q=Engine(x.shape[-1],kind);restore(OUT/f'pilot_{h}_{kind}',identity+f'{h}{kind}',q);q.one(x,y,m,64,ids)
   assert all(np.array_equal(a,b) for a,b in zip(e.l.global_weights,q.l.global_weights));assert e.l.optimizer_updates==q.l.optimizer_updates==2*len(ids);assert pickle.dumps(expected['rng'])==pickle.dumps(rng(q.l.tf))
   if kind=='FRESH_FEDAVG':
    assert all(np.array_equal(a,b) for i in ids for a,b in zip(e.l.optimizers[i],q.l.optimizers[i]));assert e.l.federation_rounds==2
   else:assert all(np.array_equal(a.numpy(),b.numpy()) for a,b in zip(e.l.optimizer.variables,q.l.optimizer.variables))
   try:restore(OUT/f'pilot_{h}_{kind}',identity+'wrong',q)
   except AssertionError:pass
   else:raise AssertionError('Incompatible checkpoint accepted')
   elapsed=time.monotonic()-beg;speed.append(timed['slot_optimization_seconds']/len(ids));results.append(dict(hop=h,arm=kind,clients=ids,teacher_labels_in_pilot=np.unique(y[:65,ids]).tolist(),teacher_labels_at_first_update=np.unique(y[63,ids]).tolist(),updates=2*len(ids),exact_resume=True,optimizer_state_exact=True,incompatible_checkpoint_rejected=True,elapsed_seconds=elapsed))
   del e,q;gc.collect()
  assert all(np.array_equal(a,b) for a,b in zip(*initial));print('Pilot and exact recovery passed hop',h,flush=True)
 # Verify reporting wrapper leaves the approved FedAvg update unchanged on real subset.
 from src.routing_study.learning import Learner
 h=1;x,y,m,*_=arrays(h);ids=[0,1];base=Learner(18,42);traced=Engine(18,'FRESH_FEDAVG')
 for r in range(64):
  base.round([dict(vehicle_id=i,state=x[r,i],label=int(y[r,i]),action_mask=m[r,i]) for i in ids]);traced.one(x,y,m,r,ids)
 assert all(np.array_equal(a,b) for a,b in zip(base.global_weights,traced.l.global_weights))
 # Independent one-client one-step central/FedAvg equivalence.
 a=Engine(18,'CENTRAL');b=Engine(18,'FRESH_FEDAVG')
 for r in range(64):a.one(x,y,m,r,[0]);b.one(x,y,m,r,[0])
 assert all(np.array_equal(v,w) for v,w in zip(a.l.global_weights,b.l.global_weights))
 # Real OS lock exclusion in another process.
 with Ownership(OUT/'test.lock'):
  r=subprocess.run([sys.executable,'-c',"from src.routing_study.checkpoint import Ownership\nimport sys\ntry:\n with Ownership(sys.argv[1]):pass\nexcept RuntimeError:sys.exit(7)",str(OUT/'test.lock')],cwd=ROOT,capture_output=True);assert r.returncode==7
 estimate=float(max(speed)*774000*1.5+1800);assert estimate<12*3600,'Pilot resource estimate exceeds frozen wall budget'
 report=dict(status='PASS',identity=identity,arms=results,deterministic_initialization=True,wrapper_matches_existing_fedavg_exactly=True,single_client_central_fedavg_one_step_exact=True,os_exclusive_ownership=True,estimated_optimization_seconds_conservative=estimate,pilot_wall_seconds=time.monotonic()-start,resource_rss_bytes=guards(),source_hashes_verified=True,scope='Small original-client subsets; no full-data fitting yet',test_groups=['six matched pilot/recovery cases','three cross-arm initialization checks','approved FedAvg wrapper equivalence','one-client central/FedAvg update equivalence','OS ownership exclusion'])
 js(OUT/'tests.json',report);js(OUT/'status.json',dict(state='READY_FOR_DETACHED_CONTROLS',tests=str(OUT/'tests.json')))

def evaluation(e,h,kind,directory):
 x,y,m,dx,dy,dm=arrays(h);x=x.reshape(-1,x.shape[-1]);y=y.ravel();m=m.reshape(-1,9);tables=[];classes=[];conf=[]
 for split,xx,yy,mm in [('TRAIN',x,y,m),('DEV_PMIN_1',dx,dy[:,1],dm)]:
  probs=np.concatenate([e.l.predict(xx[j:j+4096],mm[j:j+4096]) for j in range(0,len(xx),4096)])
  variants=[(split,yy,probs,None)]
  if split=='DEV_PMIN_1':variants.append(('DEV_MIXTURE',dy.ravel(),np.repeat(probs,3,0),np.tile([.5,.25,.25],len(dy))))
  for name,labels,ps,w in variants:
   met,cm,pre,rec=metrics(labels,ps,w);tables.append(dict(hop=h,arm=kind,population=name,**met,invalid_action_fraction=0))
   for a in range(9):
    classes.append(dict(hop=h,arm=kind,population=name,action=a,precision=float(pre[a]),recall=float(rec[a]),teacher_count=float(cm[a].sum()),predicted_count=float(cm[:,a].sum())))
    for b in range(9):conf.append(dict(hop=h,arm=kind,population=name,teacher=a,predicted=b,count=float(cm[a,b])))
 for name,v in [('metrics',tables),('classwise',classes),('confusion',conf)]:pd.DataFrame(v).to_csv(directory/f'{name}.csv',index=False)

def class_gradients(e,x,y,m,h,kind,stage):
 e.l.model.set_weights(e.l.global_weights);xx=x.reshape(-1,x.shape[-1]);yy=y.ravel();mm=m.reshape(-1,9);out=[];tf=e.l.tf
 for label in range(9):
  use=np.flatnonzero(yy==label)[:32]
  if not len(use):continue
  with tf.GradientTape() as tape:
   z=e.l.model(tf.constant(xx[use]),training=False);z=tf.where(tf.constant(mm[use]),z,tf.constant(-1e9,z.dtype));loss=tf.reduce_mean(tf.nn.sparse_softmax_cross_entropy_with_logits(labels=tf.constant(yy[use]),logits=z))
  gs=tape.gradient(loss,e.l.model.trainable_variables);out.append(dict(hop=h,arm=kind,stage=stage,label=label,N=len(use),masked_ce=float(loss),gradient_l2=float(np.sqrt(sum(np.square(g.numpy().astype(float)).sum() for g in gs)))))
 return out

def worker(resume=False):
 with Ownership(OUT/'worker.lock'):
  start=time.monotonic();active=None
  try:
   contract,identity=verify();assert json.loads((OUT/'tests.json').read_text())['identity']==identity;guards(start)
   js(OUT/'startup_ready.json',dict(pid=os.getpid(),identity=identity,state='VALIDATED_WORKER_STARTED',new_updates_limit=774000));js(OUT/'status.json',dict(state='RUNNING',pid=os.getpid(),stage='INITIALIZING',identity=identity))
   for h in (1,2,3):
    x,y,m,*_=arrays(h)
    for kind in ['CENTRAL','FRESH_FEDAVG']:
     arm_started=time.monotonic();directory=OUT/f'hop{h}_{kind.lower()}';directory.mkdir(exist_ok=True);active=str(directory);armid=fingerprint(dict(study=identity,hop=h,arm=kind));completion=directory/'complete.json'
     if completion.exists():
      done=json.loads(completion.read_text());assert resume and done['identity']==armid
      for file,digest in done['artifacts'].items():assert sha(directory/file)==digest
      continue
     e=Engine(x.shape[-1],kind);pointer=directory/'checkpoints/current.json'
     initial_hash=sha_bytes(pickle.dumps(e.l.global_weights,protocol=5));js(directory/'initialization.json',dict(seed=42,weight_hash=initial_hash,fresh=True)) if not (directory/'initialization.json').exists() else None
     if pointer.exists():
      assert resume,'Existing checkpoint requires explicit resume';restore(directory/'checkpoints',armid,e)
     elif any(directory.glob('slot_metrics*.csv')):raise RuntimeError('Interrupted artifacts without valid checkpoint')
     if e.step==0:
      pd.DataFrame(class_gradients(e,x,y,m,h,kind,'INITIAL')).to_csv(directory/'class_gradients_initial.csv',index=False);checkpoint(directory/'checkpoints',armid,e)
     for r in range(e.step,192):
      guards(start);row=e.one(x,y,m,r,list(range(1000)));row.update(hop=h,arm=kind)
      if r>=63:
       q=np.array(contract['probe_indices']);ps=e.l.predict(x.reshape(-1,x.shape[-1])[q],m.reshape(-1,9)[q]);met,*_=metrics(y.ravel()[q],ps);row.update(probe_accuracy=met['accuracy'],probe_stay=met['stay_fraction'],probe_ce=met['masked_ce'])
      e.records.append(row);checkpoint(directory/'checkpoints',armid,e)
      pd.DataFrame(e.records).to_csv(directory/'slot_metrics.csv',index=False)
      js(OUT/'status.json',dict(state='RUNNING',pid=os.getpid(),hop=h,arm=kind,committed_slot=e.step,updates=e.l.optimizer_updates,checkpoint=str(pointer),identity=identity));print(json.dumps(dict(hop=h,arm=kind,slot=e.step,updates=e.l.optimizer_updates)),flush=True)
     assert e.l.optimizer_updates==129000 and e.l.experiences==192000 and (kind!='FRESH_FEDAVG' or e.l.federation_rounds==129)
     pd.DataFrame(class_gradients(e,x,y,m,h,kind,'FINAL')).to_csv(directory/'class_gradients_final.csv',index=False);evaluation(e,h,kind,directory)
     js(directory/'complete.json',dict(state='COMPLETE',identity=armid,updates=129000,presentations=8256000,distinct_examples=192000,aggregation_rounds=e.l.federation_rounds,optimization_seconds=e.elapsed,current_invocation_arm_wall_seconds=time.monotonic()-arm_started,rss_high_water_bytes=guards(start),checkpoint=json.loads(pointer.read_text()),artifacts={p.name:sha(p) for p in directory.glob('*.csv')}));del e;gc.collect()
   finish(identity);js(OUT/'status.json',dict(state='COMPLETE',pid=os.getpid(),identity=identity,report=str(OUT/'README.md')))
  except BaseException as exc:
   failure=dict(state='FAILED',pid=os.getpid(),active_arm=active,error=str(exc),traceback=traceback.format_exc(),resume='Explicit launch --resume after resolving failure; checkpoint is authoritative')
   js(OUT/'failure.json',failure);js(OUT/'status.json',failure);traceback.print_exc();raise

def baselines():
 tables=[];classes=[];conf=[]
 for h in (1,2,3):
  for split,file in [('TRAIN',f'training_unique_outputs_hop{h}.csv'),('DEV',f'development_outputs_hop{h}.csv')]:
   f=pd.read_csv(DIAG/file,dtype={'mask':str});p=f[[f'p_{a}' for a in range(9)]].to_numpy();m=np.array([[v=='1' for v in s] for s in f['mask']]);variants=[('TRAIN',f.teacher.to_numpy(),f['count'].to_numpy(),p,m)] if split=='TRAIN' else [('DEV_PMIN_1',f.label_p10.to_numpy(),np.ones(len(f)),p,m),('DEV_MIXTURE',f[['label_p05','label_p10','label_p15']].to_numpy().ravel(),np.tile([.5,.25,.25],len(f)),np.repeat(p,3,0),np.repeat(m,3,0))]
   for name,y,w,ps,ms in variants:
    for arm in ['ORIGINAL','MAJORITY_STAY']:
     pp=ps if arm=='ORIGINAL' else np.tile([1.,0,0,0,0,0,0,0,0],(len(y),1));met,cm,pre,rec=metrics(y,pp,w)
     if arm=='MAJORITY_STAY':met['masked_ce']=None
     tables.append(dict(hop=h,arm=arm,population=name,**met,invalid_action_fraction=float(np.average(~ms[np.arange(len(y)),pp.argmax(1)],weights=w))))
     for a in range(9):
      classes.append(dict(hop=h,arm=arm,population=name,action=a,precision=pre[a],recall=rec[a],teacher_count=cm[a].sum(),predicted_count=cm[:,a].sum()))
      for b in range(9):conf.append(dict(hop=h,arm=arm,population=name,teacher=a,predicted=b,count=cm[a,b]))
 return tables,classes,conf

def finish(identity):
 verify();t,cl,co=baselines();diag=[];budgets=[];grad=[]
 for h in (1,2,3):
  for kind in ['CENTRAL','FRESH_FEDAVG']:
   d=OUT/f'hop{h}_{kind.lower()}';done=json.loads((d/'complete.json').read_text());assert done['identity']==fingerprint(dict(study=identity,hop=h,arm=kind))
   for name,rows in [('metrics',t),('classwise',cl),('confusion',co)]:rows.extend(pd.read_csv(d/f'{name}.csv').to_dict('records'))
   f=pd.read_csv(d/'slot_metrics.csv');assert len(f)==192 and f.updates_in_slot.sum()==129000;diag.extend(f.to_dict('records'));budgets.append(dict(hop=h,arm=kind,distinct_examples=192000,example_presentations=8256000,gradient_updates=129000,local_updates=129000 if kind=='FRESH_FEDAVG' else 0,aggregation_rounds=129 if kind=='FRESH_FEDAVG' else 0,optimization_seconds=done['optimization_seconds'],current_invocation_arm_wall_seconds=done['current_invocation_arm_wall_seconds'],rss_high_water_bytes=done['rss_high_water_bytes']))
   for phase in ['initial','final']:grad.extend(pd.read_csv(d/f'class_gradients_{phase}.csv').to_dict('records'))
 for name,rows in [('training_comparison',t),('classwise_metrics',cl),('confusion_matrices',co),('budget_accounting',budgets),('optimization_diagnostics',diag),('classwise_gradients',grad)]:pd.DataFrame(rows).to_csv(OUT/f'{name}.csv',index=False)
 import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
 (OUT/'figures').mkdir(exist_ok=True);f=pd.DataFrame(diag)
 for column,label in [('optimizer_updates','Actual optimizer updates'),('example_presentations','Actual example presentations')]:
  fig,axs=plt.subplots(1,3,figsize=(12,3.3))
  for h,ax in zip((1,2,3),axs):
   for kind in ['CENTRAL','FRESH_FEDAVG']:
    q=f[(f.hop==h)&(f.arm==kind)&(f.updates_in_slot>0)];ax.plot(q[column],q.probe_ce,label=kind)
   ax.set(title=f'{h}-hop',xlabel=label,ylabel='Fixed training probe CE');ax.legend(fontsize=7)
  fig.tight_layout();fig.savefig(OUT/f'figures/loss_vs_{column}.png',dpi=160);plt.close(fig)
 summary=pd.DataFrame(t);text='# Recording 16 optimization isolation — completed bounded controls\n\nSix new fitting controls completed; no simulation, protected labels, DP or MD3 changes. Primary comparison matches both exact mini-batch example sequence and gradient-update count. It does not equate optimizer state ownership or synchronization.\n\n|Hop|Arm|Training accuracy|Non-STAY recall|STAY fraction|CE|\n|---|---|---|---|---|---|\n'
 for row in summary[summary.population=='TRAIN'].itertuples():text+=f'|{row.hop}|{row.arm}|{row.accuracy:.6f}|{row.nonstay_recall:.6f}|{row.stay_fraction:.6f}|{row.masked_ce if pd.notna(row.masked_ce) else "undefined"}|\n'
 text+='\n## Interpretation\n\n'
 for h in (1,2,3):
  q=summary[(summary.hop==h)&(summary.population=='TRAIN')].set_index('arm');central=q.loc['CENTRAL'];fed=q.loc['FRESH_FEDAVG'];text+=f"Hop {h}: centralized minus fresh FedAvg training accuracy = {central.accuracy-fed.accuracy:+.6f}; non-STAY recall difference = {central.nonstay_recall-fed.nonstay_recall:+.6f}; CE difference = {central.masked_ce-fed.masked_ce:+.6f}. These observed differences isolate the protocol bundle, not Adam state ownership versus aggregation individually.\n\n"
 text+='Local/global parameter-change norms and class-conditioned gradients are descriptive; loss decline alone is not proof of convergence or aggregation-induced suppression. Major training differences favor a protocol explanation; similar failure in both controls leaves the shared fitting problem unresolved. Single seed and inherited offline normalization limit generalization. No independent training holdout was removed because all original multiplicities were retained. The fixed probe is resubstitution. Development contexts remain diagnostic rather than a new independent temporal test.\n\nOne recommended next action: independently review the paired classwise/gradient evidence and freeze the interpretation before authorizing any additional experiment. No automatic follow-up is scheduled.\n\n'
 text+='Majority-STAY is a zero-training label reference; it is invalid where STAY is unsupported. Its invalid-action fraction is exported, and CE is undefined rather than replaced by an artificial finite score.\n\n'
 for name in ['frozen_experiment_contract.json','source_identity.json','training_comparison.csv','classwise_metrics.csv','confusion_matrices.csv','budget_accounting.csv','optimization_diagnostics.csv','classwise_gradients.csv','tests.json','provenance.json']:text+=f'- [{name}]({name})\n'
 for name in ['loss_vs_optimizer_updates.png','loss_vs_example_presentations.png']:text+=f'- [Figure](figures/{name})\n'
 (OUT/'README.md').write_text(text)
 js(OUT/'final_validation.json',dict(status='COMPLETE',identity=identity,new_arms=6,exact_updates=774000,exact_presentations=49536000,no_protected_labels=True,artifacts={str(p.relative_to(OUT)):sha(p) for p in list(OUT.glob('*.csv'))+list((OUT/'figures').glob('*.png'))}))

def launch(resume):
 c,identity=verify();assert json.loads((OUT/'tests.json').read_text())['status']=='PASS';guards()
 with Ownership(OUT/'launcher.lock'):
  with Ownership(OUT/'worker.lock'):pass
  if (OUT/'launch.json').exists():
   prior=json.loads((OUT/'launch.json').read_text())
   try:os.kill(prior['pid'],0)
   except ProcessLookupError:pass
   else:raise RuntimeError('Existing worker PID alive')
   assert resume,'Explicit resume required; never silently restart'
  env=os.environ.copy();env['MPLCONFIGDIR']='/private/tmp/recording16_mpl';env['TF_CPP_MIN_LOG_LEVEL']='2'
  command=[sys.executable,str(Path(__file__).resolve()),'worker']+(['--resume'] if resume else [])
  with (OUT/'execution.log').open('ab') as log:
   p=subprocess.Popen(command,cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True,close_fds=True,env=env)
  caffeinate=subprocess.Popen(['/usr/bin/caffeinate','-i','-w',str(p.pid)],stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,start_new_session=True).pid if sys.platform=='darwin' else None
  launch=dict(pid=p.pid,caffeinate_pid=caffeinate,identity=identity,run=str(OUT),log=str(OUT/'execution.log'),status=str(OUT/'status.json'));js(OUT/'launch.json',launch);print(json.dumps(launch),flush=True)
if __name__=='__main__':
 os.chdir(ROOT);import argparse
 p=argparse.ArgumentParser();p.add_argument('command',choices=['prepare','pilot','launch','worker']);p.add_argument('--resume',action='store_true');args=p.parse_args()
 {'prepare':prepare,'pilot':pilot,'launch':lambda:launch(args.resume),'worker':lambda:worker(args.resume)}[args.command]()
