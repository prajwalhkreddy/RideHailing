"""Bounded, inference-only audit; no learner/optimizer construction or rollout."""
from pathlib import Path
import os,sys,json,gzip,hashlib,random,re,unittest,io
from collections import Counter
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[4];sys.path.insert(0,str(ROOT))
from src.routing_study.core import Topology,Normalizer,fingerprint,ACTIONS
from src.routing_study.action_support import supported_decision,validate_binding,FINGERPRINT
from src.routing_study.checkpoint import decode
OUT=Path(__file__).resolve().parent;BASE=OUT.parent;RUN=BASE/'action_support_v1/activation_v1/comparison_campaign_v1';OLD=BASE/'stay_dominance_diagnosis_v1'
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def write(p,x):p.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def weights_prefix(p,identity,dim):
 # The immutable encoded checkpoint starts with identity, state, learner, dimension, global_weights.
 # Verify entire compressed payload separately; parse only this bounded prefix, never optimizer/replay.
 prefix='{"__dict__":[["identity",'+json.dumps(identity)+'],["state",{"__dict__":[["learner",{"__dict__":[["dimension",'+str(dim)+'],["global_weights",'
 with gzip.open(p,'rt') as f:
  buf=f.read(262144);assert buf.startswith(prefix)
  while True:
   try:value,end=json.JSONDecoder().raw_decode(buf[len(prefix):]);return decode(value)
   except json.JSONDecodeError:
    more=f.read(262144);assert more and len(buf)<2097152;buf+=more

def metric(y,p,z,m,w):
 pred=p.argmax(1);n=w.sum();cm=np.zeros((9,9),float);np.add.at(cm,(y,pred),w)
 true=cm.sum(1);pc=cm.sum(0);rec=np.divide(cm.diagonal(),true,out=np.zeros(9),where=true>0);prec=np.divide(cm.diagonal(),pc,out=np.zeros(9),where=pc>0)
 av=lambda x:float(np.average(x,weights=w));sort=np.sort(p,axis=1);zm=np.where(m,z,-np.inf);zs=np.sort(zm,axis=1);stay=m[:,0] & m[:,1:].any(1)
 out=dict(N=float(n),input_rows=len(y),accuracy=av(pred==y),balanced_accuracy=float(rec[true>0].mean()),macro_precision=float(prec.mean()),macro_recall=float(rec.mean()),predicted_stay=av(pred==0),teacher_stay=av(y==0),prediction_entropy_nats=av(-np.sum(p*np.log(np.maximum(p,1e-30)),axis=1)),teacher_probability=av(p[np.arange(len(y)),y]),masked_ce=av(-np.log(np.maximum(p[np.arange(len(y)),y],np.finfo(float).tiny))),confidence=av(p.max(1)),probability_margin=av(sort[:,-1]-sort[:,-2]),mean_stay_probability=av(p[:,0]),stay_logit_margin_vs_best_nonstay=float(np.average((z[:,0]-np.max(np.where(m[:,1:],z[:,1:],-np.inf),axis=1))[stay],weights=w[stay])) if stay.any() else None,nonstay_teacher_predicted_stay=float(w[(y!=0)&(pred==0)].sum()))
 return out,cm,prec,rec
class Checks(unittest.TestCase):
 def test_mask(self):
  z=np.array([[100.,1.,2.,0.,0.,0.,0.,0.,0.]]);m=np.ones((1,9),bool);m[:,0]=False;q=np.where(m,z,-np.inf);q-=q.max(1,keepdims=True);p=np.exp(q);p/=p.sum(1,keepdims=True);self.assertEqual(p.argmax(),2);self.assertEqual(p[0,0],0)
 def test_weighted_metrics(self):
  p=np.zeros((2,9));p[:,0]=1;y=np.array([0,1]);v,*_=metric(y,p,np.zeros((2,9)),np.ones((2,9),bool),np.array([3.,1.]));self.assertEqual(v['accuracy'],.75);self.assertEqual(v['balanced_accuracy'],.5)
 def test_conflict_ceiling(self):self.assertEqual(max(Counter({0:.5,1:.25,2:.25}).values()),.5)

def main():
 os.chdir(ROOT);(OUT/'figures').mkdir(exist_ok=True)
 c0=json.loads((RUN/'hop1/frozen_configuration.json').read_text());hashes={}
 def bind(p,expected=None):
  p=Path(p);h=sha(p);assert expected is None or h==expected;hashes[str(p)]=h;return h
 old=json.loads((OLD/'provenance.json').read_text())['source_hashes'];recovery=json.loads((RUN/'recovery_001/checkpoint_integrity_validation.json').read_text())
 for path,h in c0['source_hashes'].items():bind(path,h)
 bind(c0['bundle'],c0['bundle_sha256']);bind(c0['bundle_manifest'],c0['bundle_manifest_sha256']);bind(c0['topology'],c0['historical_source_hashes'][c0['topology']])
 manifest=json.loads(Path(c0['bundle_manifest']).read_text());assert manifest['protected_labels_used'] is False and manifest['source_hashes']==c0['historical_source_hashes']
 with np.load(c0['bundle'],allow_pickle=False) as f:stats=f['statistics'];times=pd.to_datetime(f['times'].astype(str),utc=True);cuts=pd.to_datetime(f['observation_cutoffs'].astype(str),utc=True)
 assert (cuts<=times).all() and times.max()<pd.Timestamp('2026-03-01T05:00Z');index={str(t):i for i,t in enumerate(times)}
 top=Topology(pd.read_parquet(c0['topology']));from functools import lru_cache
 top.offsets=lru_cache(None)(top.offsets) # exact geometry memoization only
 norm=Normalizer(c0['normalization_bounds'],c0['normalization_fit_end'],c0['bundle_sha256'])
 # Fixed before inspecting predictions: all valid origins, every twelfth development half-hour.
 selected=c0['evaluation_times'][::12];assert len(selected)==52
 write(OUT/'diagnostic_configuration.json',dict(training_population='All original saved rows, exact-state/mask/label deduplication with original multiplicities',development_origins=list(top.ids),development_times=selected,preference_multipliers=[.5,1.,1.5],mixture_weights=[.5,.25,.25],inference_only=True,seed_used_for_sampling=None,action_support_fingerprint=FINGERPRINT))
 import tensorflow as tf
 tfgen=tf.random.get_global_generator();rng0=(random.getstate(),np.random.get_state(),tfgen.state.numpy().copy())
 training=[];development=[];confusions=[];probsummary=[];cards=[];conflicts=[];shifts=[];tests=[];examples=[];outputs=[];excluded=[]
 for hop,dim in [(1,18),(2,50),(3,98)]:
  arm=RUN/f'hop{hop}';c=json.loads((arm/'frozen_configuration.json').read_text());validate_binding(c);assert c['action_support_fingerprint']==FINGERPRINT
  for k in ['training_times','evaluation_times','normalization_bounds','normalization_fit_end','bundle_sha256','historical_source_hashes']:assert c[k]==c0[k]
  assert top.schema(hop)['input_dimension']==dim and tuple(top.schema(hop)['actions'])==ACTIONS
  receipt=json.loads((arm/'checkpoints/current.json').read_text());assert receipt['identity']==fingerprint(c) and receipt['round']==192
  cp=arm/'checkpoints'/receipt['file'];bind(cp,receipt['sha256']);bind(arm/'frozen_configuration.json');bind(arm/'checkpoints/current.json')
  weights=weights_prefix(cp,receipt['identity'],dim);assert [x.shape for x in weights]==[(dim,64),(64,),(64,32),(32,),(32,9),(9,)]
  # Identical Dense/ReLU architecture; zero initializers avoid consuming random streams.
  model=tf.keras.Sequential([tf.keras.layers.Input((dim,)),tf.keras.layers.Dense(64,activation='relu',kernel_initializer='zeros'),tf.keras.layers.Dense(32,activation='relu',kernel_initializer='zeros'),tf.keras.layers.Dense(9,kernel_initializer='zeros')]);model.set_weights(weights)
  assert all(np.array_equal(a,b) for a,b in zip(weights,model.get_weights()))
  def infer(x,m):
   z=model(np.asarray(x,np.float32),training=False).numpy();zm=np.where(m,z,-np.inf);zm-=zm.max(1,keepdims=True);p=np.exp(zm);p/=p.sum(1,keepdims=True)
   assert np.isfinite(p).all() and np.allclose(p.sum(1),1,atol=1e-6) and (p[~m]==0).all();return z,p
  unique={};trainorigins=set();featurechecks=0
  for j,t in enumerate(c['training_times']):
   path=arm/'partitions'/f'round_{j+1:04d}.json.gz';bind(path,recovery[str(hop)]['partition_hashes'][path.name]);rows=json.loads(gzip.decompress(path.read_bytes()))['restricted_decisions'];assert len(rows)==1000
   for i,d in enumerate(rows):
    x=np.array(d['normalized_state'],np.float32);m=np.array(d['valid_action_mask'],bool);y=d['learning_label'];assert x.shape==(dim,) and m[y] and (x>=0).all() and (x<=1).all() and np.array_equal(m,d['utility_evaluable_action_mask'])
    key=(x.tobytes(),m.tobytes(),y);trainorigins.add(d['grid'])
    if key not in unique:unique[key]=[x,m,y,0]
    unique[key][3]+=1
    if i==0:
     # Verify feature order directly, without regenerating training labels.
     mat=np.zeros((dim//2,2),np.float32);gx,gy=top.coordinates[d['grid']];offset=top.offsets(hop)
     for dest in top.paths(d['grid'],hop):
      raw=stats[index[t],dest];dx,dy=top.coordinates[dest]
      if np.isfinite(raw).all() and (raw>=0).all():mat[offset.index((dx-gx,dy-gy))]=norm.apply(raw)
     assert np.array_equal(mat.ravel(),x);featurechecks+=1
  vals=list(unique.values());x=np.stack([v[0] for v in vals]);m=np.stack([v[1] for v in vals]);y=np.array([v[2] for v in vals]);w=np.array([v[3] for v in vals],float);assert w.sum()==192000
  z,p=infer(x,m);z2,p2=infer(x,m);assert np.array_equal(z,z2) and np.array_equal(p,p2)
  def record(split,x,m,y,w,z,p,subset='ALL'):
   met,cm,pre,rec=metric(y,p,z,m,w);row=dict(hop=hop,split=split,subset=subset,**met)
   (training if split=='TRAIN' else development).append(row)
   for a in range(9):
    probsummary.append(dict(hop=hop,split=split,subset=subset,action=a,name=ACTIONS[a],mean_probability=float(np.average(p[:,a],weights=w)),precision=pre[a],recall=rec[a],teacher_count=float(cm[a].sum()),predicted_count=float(cm[:,a].sum())))
    for b in range(9):confusions.append(dict(hop=hop,split=split,subset=subset,teacher=a,prediction=b,count=float(cm[a,b])))
   for card in np.unique(m.sum(1)):
    use=m.sum(1)==card;v,*_=metric(y[use],p[use],z[use],m[use],w[use]);cards.append(dict(hop=hop,split=split,subset=subset,mask_cardinality=int(card),**v))
   shifts.append(dict(hop=hop,split=split,subset=subset,N=float(w.sum()),mean_normalized_feature=float(np.average(x.mean(1),weights=w)),maximum_normalized_feature=float(x.max()),zero_feature_fraction=float(np.average((x==0).mean(1),weights=w)),mean_mask_cardinality=float(np.average(m.sum(1),weights=w))))
  record('TRAIN',x,m,y,w,z,p)
  pd.DataFrame([dict(count=int(w[i]),teacher=int(y[i]),prediction=int(p[i].argmax()),state_sha256=hashlib.sha256(x[i].tobytes()).hexdigest(),mask=''.join(map(str,m[i].astype(int))),**{f'logit_{a}':float(z[i,a]) for a in range(9)},**{f'p_{a}':float(p[i,a]) for a in range(9)}) for i in range(len(x))]).to_csv(OUT/f'training_unique_outputs_hop{hop}.csv',index=False)
  dx=[];dm=[];dy=[];ctx=[]
  for t in selected:
   ar=stats[index[t]]
   for g in top.ids:
    decisions=[]
    try:decisions=[supported_decision(top,g,hop,ar,c['Pbase']*q,norm) for q in [.5,1.,1.5]]
    except ValueError as e:
     assert 'NO_' in str(e);excluded.append(dict(hop=hop,timestamp=t,origin=g,reason=str(e)));continue
    d=decisions[0];assert all(np.array_equal(d['state'],v['state']) and np.array_equal(d['action_mask'],v['action_mask']) for v in decisions)
    dx.append(d['state']);dm.append(d['action_mask']);dy.append([v['label'] for v in decisions]);ctx.append((t,g))
  dx=np.stack(dx);dm=np.stack(dm);dy=np.array(dy);dz,dp=infer(dx,dm);zz,pp=infer(dx,dm);assert np.array_equal(zz,dz) and np.array_equal(pp,dp)
  overlap=np.array([g in trainorigins and pd.Timestamp(t).tz_convert('America/New_York').hour<8 for t,g in ctx]);basew=np.ones(len(dx))
  for k,name in enumerate(['PMIN_0.5','PMIN_1.0','PMIN_1.5']):record(name,dx,dm,dy[:,k],basew,dz,dp)
  mx=np.repeat(dx,3,axis=0);mm=np.repeat(dm,3,axis=0);my=dy.ravel();mw=np.tile([.5,.25,.25],len(dx));mz=np.repeat(dz,3,axis=0);mp=np.repeat(dp,3,axis=0)
  record('MIXTURE',mx,mm,my,mw,mz,mp)
  for split,xx,ms,yy,ww,zs,ps in [('PMIN_1.0',dx,dm,dy[:,1],basew,dz,dp),('MIXTURE',mx,mm,my,mw,mz,mp)]:
   use=overlap if split=='PMIN_1.0' else np.repeat(overlap,3);assert use.any();record(split,xx[use],ms[use],yy[use],ww[use],zs[use],ps[use],subset='TRAIN_ORIGIN_AND_LOCAL_CLOCK_OVERLAP')
  # Exact state AND action-mask groups, with the requested 50/25/25 preference mixture.
  groups={}
  for i in range(len(dx)):
   key=(dx[i].tobytes(),dm[i].tobytes());q=groups.setdefault(key,Counter())
   for lab,weight in zip(dy[i],[.5,.25,.25]):q[int(lab)]+=weight
  ceiling=sum(max(q.values()) for q in groups.values())/len(dx);actual=float(np.average(mp.argmax(1)==my,weights=mw));conflicts.append(dict(hop=hop,contexts=len(dx),exact_state_mask_groups=len(groups),conflicting_groups=sum(len(q)>1 for q in groups.values()),conflicting_contexts=int((np.max(dy,axis=1)!=np.min(dy,axis=1)).sum()),public_only_empirical_agreement_ceiling=ceiling,frozen_mixture_accuracy=actual,gap=ceiling-actual,conditional_entropy_nats=sum(-sum(v*np.log(v/sum(q.values())) for v in q.values()) for q in groups.values())/len(dx)))
  details=[]
  for i,(t,g) in enumerate(ctx):
   row=dict(timestamp=t,origin=g,prediction=int(dp[i].argmax()),label_p05=int(dy[i,0]),label_p10=int(dy[i,1]),label_p15=int(dy[i,2]),mask=''.join(map(str,dm[i].astype(int))),state_sha256=hashlib.sha256(dx[i].tobytes()).hexdigest(),train_origin_clock_overlap=bool(overlap[i]),**{f'logit_{a}':float(dz[i,a]) for a in range(9)},**{f'p_{a}':float(dp[i,a]) for a in range(9)});details.append(row)
   if dy[i,1]!=0 and dp[i].argmax()==0 and sum(e['hop']==hop for e in examples)<10:examples.append(dict(hop=hop,**row))
  pd.DataFrame(details).to_csv(OUT/f'development_outputs_hop{hop}.csv',index=False)
  assert all(np.array_equal(a,b) for a,b in zip(weights,model.get_weights()));bind(cp,receipt['sha256'])
  tests.append(dict(hop=hop,exact_weights=True,deterministic_inference=True,training_feature_order_checks=featurechecks,training_original_rows=int(w.sum()),training_unique_inputs=len(x),development_contexts=len(dx),checkpoint_hash_unchanged=True,preference_input_and_prediction_invariance=True,optimizer_constructed=False))
  print(json.dumps({'hop':hop,'train_accuracy':training[-1]['accuracy'],'train_stay':training[-1]['predicted_stay'],'development_p1_accuracy':[r['accuracy'] for r in development if r['hop']==hop and r['split']=='PMIN_1.0' and r['subset']=='ALL'][0],'ceiling':ceiling}),flush=True)
 assert random.getstate()==rng0[0];now=np.random.get_state();assert now[0]==rng0[1][0] and np.array_equal(now[1],rng0[1][1]) and now[2:]==rng0[1][2:];assert np.array_equal(tfgen.state.numpy(),rng0[2])
 for name,rows in [('training_state_metrics',training),('matched_development_metrics',development),('action_confusion_matrices',confusions),('action_probability_summary',probsummary),('mask_cardinality_diagnostics',cards),('preference_conflict_analysis',conflicts),('train_development_shift',shifts),('nonstay_teacher_examples',examples),('excluded_contexts',excluded)]:pd.DataFrame(rows).to_csv(OUT/f'{name}.csv',index=False)
 stream=io.StringIO();r=unittest.TextTestRunner(stream=stream,verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Checks));assert r.wasSuccessful();(OUT/'tests.txt').write_text(stream.getvalue())
 write(OUT/'validation.json',dict(status='PASS',arms=tests,analytical_tests=r.testsRun,python_numpy_tensorflow_rng_unchanged=True,optimizer_updates=0,optimizer_created=False,protected_data_access=False,new_trajectories=False,scientific_files_modified=False,original_training_labels_used=True,development_inputs='NEW_DIAGNOSTIC_INPUTS',excluded_contexts=len(excluded)))
 write(OUT/'provenance.json',dict(source_hashes=hashes,analysis_sha256=sha(__file__),tensorflow=tf.__version__,numpy=np.__version__,normalization_fit_end=c0['normalization_fit_end'],normalization_bounds=c0['normalization_bounds'],availability='Approved completed-trip availability assumption; not verified TLC publication latency',development_sampling='All 142 valid grids at every 12th development slot: 00,06,12,18 local, Feb16–28; fixed before inference',checkpoint_loading='Full compressed payload SHA256 checked before and after; bounded encoded prefix extracts only global weights; no optimizer/replay restoration or mutation',source_training_evidence='All 192 partitions per hop matched original recovery inventory',units='Cross-entropy and prediction entropy in nats; utility not recomputed for rollout',caveat='Empirical public-only ceiling on fixed diagnostic states; not population Bayes bound'))
 import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
 f=pd.DataFrame(training);d=pd.DataFrame(development);fig,axs=plt.subplots(1,2,figsize=(10,3.4));xx=np.arange(3)
 for off,label,values in [(-.25,'Saved training',f.accuracy), (0,'Development 1x',d[(d.split=='PMIN_1.0')&(d.subset=='ALL')].accuracy),(.25,'Development mixture',d[(d.split=='MIXTURE')&(d.subset=='ALL')].accuracy)]:axs[0].bar(xx+off,np.array(values)*100,.25,label=label)
 axs[0].set(xticks=xx,xticklabels=['1-hop','2-hop','3-hop'],ylabel='Action agreement (%)');axs[0].legend(fontsize=8)
 pr=pd.DataFrame(probsummary)
 for h in (1,2,3):axs[1].plot(range(9),pr[(pr.hop==h)&(pr.split=='TRAIN')].mean_probability,marker='o',label=f'{h}-hop')
 axs[1].set(xticks=range(9),xticklabels=ACTIONS,ylabel='Mean training-state probability');axs[1].tick_params(axis='x',rotation=60);axs[1].legend();fig.tight_layout();fig.savefig(OUT/'figures/generalization.png',dpi=180);plt.close(fig)
if __name__=='__main__':main()
