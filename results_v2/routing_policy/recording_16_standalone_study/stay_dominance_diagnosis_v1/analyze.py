"""Saved-evidence analysis only. No scientific modules, models or evaluators imported."""
from pathlib import Path
from collections import Counter,defaultdict
import hashlib,json,gzip,math,unittest
import numpy as np,pandas as pd
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
OUT=Path(__file__).resolve().parent;BASE=OUT.parent;RUN=BASE/'action_support_v1/activation_v1/comparison_campaign_v1'
A=['STAY','N','NE','E','SE','S','SW','W','NW']
def digest(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def js(p,x):Path(p).write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def entropy(counts):
 a=np.asarray(counts,dtype=float);a=a[a>0];return float(-(a/a.sum()*np.log2(a/a.sum())).sum()) if len(a) else 0.
def measures(cm):
 true=cm.sum(1);pred=cm.sum(0);tp=cm.diagonal();rec=np.divide(tp,true,out=np.zeros(9,float),where=true>0);pre=np.divide(tp,pred,out=np.zeros(9,float),where=pred>0);f1=np.divide(2*pre*rec,pre+rec,out=np.zeros(9,float),where=pre+rec>0)
 return dict(accuracy=float(tp.sum()/cm.sum()),balanced_accuracy_observed=float(rec[true>0].mean()),macro_recall_all9=float(rec.mean()),macro_precision_zero_division0=float(pre.mean()),macro_f1_zero_division0=float(f1.mean()),stay_precision=float(pre[0]),stay_recall=float(rec[0]),always_stay_label_agreement=float(true[0]/true.sum()),majority_label=int(true.argmax()),majority_label_accuracy=float(true.max()/true.sum()))
def public_summary(groups):
 n=sum(sum(c.values()) for c in groups.values());conf=[c for c in groups.values() if len(c)>1]
 return dict(groups=len(groups),conflicting_groups=len(conf),conflicting_group_fraction=len(conf)/len(groups),rows=n,rows_in_conflicting_groups=sum(sum(c.values()) for c in conf),conditional_entropy_bits=sum(sum(c.values())*entropy(list(c.values())) for c in groups.values())/n,empirical_majority_error=sum(sum(c.values())-max(c.values()) for c in groups.values())/n)
class AnalyticalTests(unittest.TestCase):
 def test_entropy(self):self.assertEqual(entropy([10,0]),0);self.assertEqual(entropy([2,2]),1)
 def test_confusion(self):
  c=np.zeros((9,9),int);c[0,0]=2;c[1,0]=2;m=measures(c);self.assertEqual(m['accuracy'],.5);self.assertEqual(m['balanced_accuracy_observed'],.5);self.assertEqual(m['stay_recall'],1)
 def test_exact_group(self):
  x=np.array([.1],np.float32);y=np.nextafter(x,np.float32(1));self.assertNotEqual(x.tobytes(),y.tobytes());g={x.tobytes():Counter({0:3,1:1}),y.tobytes():Counter({1:2})};self.assertAlmostEqual(public_summary(g)['empirical_majority_error'],1/6)
def run():
 (OUT/'figures').mkdir(exist_ok=True)
 hashes={};source=lambda p:hashes.setdefault(str(Path(p).resolve().relative_to(Path.cwd())),digest(p))
 manifest=json.loads((RUN/'comparison/final_validation.json').read_text());assert manifest['status']=='COMPARISON_READY' and len(manifest['artifacts'])==7
 for n,h in manifest['artifacts'].items():assert source(RUN/'comparison'/n)==h
 conf=[json.loads((RUN/f'hop{h}/frozen_configuration.json').read_text()) for h in (1,2,3)];c=conf[0]
 for k in ['bundle_sha256','training_times','evaluation_times','normalization_bounds','action_support_fingerprint','historical_source_hashes','source_hashes']:
  assert all(q[k]==c[k] for q in conf)
 for p,h in c['source_hashes'].items():assert source(Path(p))==h
 assert source(Path(c['bundle']))==c['bundle_sha256'];assert source(Path(c['bundle_manifest']))==c['bundle_manifest_sha256']
 with np.load(c['bundle'],allow_pickle=False) as z:stats=z['statistics'];times=pd.to_datetime(z['times'].astype(str),utc=True);cuts=pd.to_datetime(z['observation_cutoffs'].astype(str),utc=True)
 assert (cuts<=times).all() and times.max()<pd.Timestamp('2026-03-01T05:00Z')
 idx={str(t):i for i,t in enumerate(times)};top=pd.read_parquet(c['topology']);assert source(Path(c['topology']))==c['historical_source_hashes'][c['topology']];assert set(top.GridID)|set(top.NeighbourGridID)==set(range(142));edges={(int(r.GridID),int(r.ActionIndex)):int(r.NeighbourGridID) for r in top.itertuples()}
 from functools import lru_cache
 @lru_cache(maxsize=None)
 def masks(t,g):
  ar=stats[idx[str(pd.Timestamp(t))]];geo=np.array([a==0 or (g,a) in edges for a in range(9)]);support=np.zeros(9,bool)
  for a in np.where(geo)[0]:
   raw=ar[g if a==0 else edges[g,int(a)]];support[a]=np.isfinite(raw).all() and (raw>=0).all()
  return geo,support,geo&support
 # This joins immutable inputs only; it never recalculates utility or teacher labels.
 teacher=[];slots=[];bygrid=[];byprice=[];preferences=[];confusions=[];peraction=[];pubrows=[];pubsummary=[];maskrows=[];shift=[];overall=[];spatial=[];temporal=[];candidateprices=[];source_checks=[]
 saved_recovery=json.loads((RUN/'recovery_001/checkpoint_integrity_validation.json').read_text());source(RUN/'recovery_001/checkpoint_integrity_validation.json')
 for hop,c in enumerate(conf,1):
  arm=RUN/f'hop{hop}';done=json.loads((arm/'complete.json').read_text());receipt=json.loads((arm/'checkpoints/current.json').read_text());ev=json.loads((arm/'evaluation_complete.json').read_text())
  for f in ['complete.json','frozen_configuration.json','evaluation_complete.json','checkpoints/current.json','arm_validation.json']:source(arm/f)
  identity=hashlib.sha256(json.dumps(c,sort_keys=True,allow_nan=False,separators=(',',':')).encode()).hexdigest();assert identity==receipt['identity']==done['identity'];assert done['rounds']==192 and done['federation_rounds']==129 and done['optimizer_updates']==129000 and ev['optimizer_updates']==0
  assert source(arm/'checkpoints'/receipt['file'])==receipt['sha256'];assert ev['learner_state_hash']==saved_recovery[str(hop)]['learner_state_hash']
  train=Counter();train_grid=defaultdict(Counter);train_price=defaultdict(Counter);train_pref=defaultdict(Counter);groups=defaultdict(Counter);groups_mask=defaultdict(Counter);state_masks=defaultdict(set);train_mask=Counter();ties=Counter();train_spatial=Counter();origins_train=[];mins=np.full({1:18,2:50,3:98}[hop],np.inf);maxs=-mins.copy();lastpos=None
  for j,t in enumerate(c['training_times']):
   p=arm/'partitions'/f'round_{j+1:04d}.json.gz';h=source(p);assert h==saved_recovery[str(hop)]['partition_hashes'][p.name];v=json.loads(gzip.decompress(p.read_bytes()));ds=v['restricted_decisions'];assert len(ds)==1000 and v['metrics']['slot_round']==j+1 and v['metrics']['timestamp']==t
   assert {d['vehicle_id'] for d in ds}==set(range(1000));ct=Counter();nextpos={};mask_counts=[]
   for d in ds:
    a=d['learning_label'];g=d['grid'];m=np.array(d['utility_evaluable_action_mask'],bool);geo,sup,derived=masks(t,g)
    assert np.array_equal(m,derived) and np.array_equal(geo,d['geographic_action_mask']) and np.array_equal(sup,d['causal_price_support_mask']) and d['valid_action_mask']==m.tolist() and m[a]
    if lastpos is not None:assert lastpos[d['vehicle_id']]==g
    nxt=g if a==0 else edges[g,a];assert nxt==d['next_grid'];nextpos[d['vehicle_id']]=nxt
    assert d['preference']==c['Pbase'];train[a]+=1;ct[a]+=1;train_grid[g][a]+=1;train_pref[d['preference']][a]+=1;train_price[(bool(m[0]),int(m.sum()),int(m[1:].sum()))][a]+=1;train_spatial[g]+=1;origins_train.append((idx[t],g))
    x=np.array(d['normalized_state'],dtype='<f4');assert x.shape==mins.shape and np.isfinite(x).all() and (x>=0).all() and (x<=1).all();mins=np.minimum(mins,x);maxs=np.maximum(maxs,x);key=x.tobytes();groups[key][a]+=1;groups_mask[(key,m.tobytes())][a]+=1;state_masks[key].add(m.tobytes())
    train_mask['rows']+=1;train_mask['stay_available']+=int(m[0]);train_mask['nonstay_available']+=int(m[1:].any());train_mask['sum_actions']+=int(m.sum());train_mask['sum_nonstay']+=int(m[1:].sum());mask_counts.append(int(m.sum()))
    eligible=[q for q in d['candidates'] if q['available'] and m[q['first_action']]];best=max(q['utility'] for q in eligible)
    chosen=[q for q in eligible if q['destination']==d['best_destination']][0];assert chosen['utility']==best and chosen['first_action']==a
    tied={q['first_action'] for q in eligible if q['utility']==best};ties['multiple_optimal_actions']+=int(len(tied)>1);ties['stay_label_with_equal_nonstay']+=int(a==0 and any(k!=0 for k in tied))
   lastpos=nextpos
   slots.append(dict(hop=hop,split='TRAIN',slot=j+1,timestamp=t,N=1000,teacher_stay=ct[0],teacher_nonstay=1000-ct[0],teacher_entropy_bits=entropy([ct[k] for k in range(9)]),predicted_stay=None,predicted_moves=None,accuracy=None,mean_evaluable_actions=float(np.mean(mask_counts)),**{f'teacher_{A[k]}':ct[k] for k in range(9)}))
  for g,ct in train_grid.items():
   for a in range(9):bygrid.append(dict(hop=hop,grid=g,action=a,count=ct[a]))
  for (stay,card,nonstay),ct in train_price.items():
   for a in range(9):byprice.append(dict(hop=hop,stay_available=stay,evaluable_actions=card,evaluable_nonstay=nonstay,action=a,count=ct[a]))
  for pref,ct in train_pref.items():
   for a in range(9):preferences.append(dict(hop=hop,split='TRAIN',Pmin=pref,action=a,teacher_count=ct[a],predicted_count=None,N=sum(ct.values()),accuracy=None,achieved_u1=None))
  for key,ct in groups.items():
   pubrows.append(dict(hop=hop,kind='EXACT_SAVED_FLOAT32_STATE_TRAIN',group_id=hashlib.sha256(key).hexdigest(),rows=sum(ct.values()),distinct_labels=len(ct),conditional_entropy_bits=entropy(list(ct.values())),majority_errors=sum(ct.values())-max(ct.values()),distinct_masks=len(state_masks[key]),preference_levels=1,**{f'label_{a}':ct[a] for a in range(9)}))
  pubsummary.append(dict(hop=hop,kind='EXACT_SAVED_FLOAT32_STATE_TRAIN',**public_summary(groups),groups_with_distinct_masks=sum(len(x)>1 for x in state_masks.values())))
  pubsummary.append(dict(hop=hop,kind='EXACT_SAVED_STATE_AND_MASK_TRAIN',**public_summary(groups_mask)))
  # Evaluation state tensors/masks were not persisted; inspect saved labels and join masks only.
  cm=np.zeros((9,9),np.int64);evalcounts=Counter();epref={};eval_context=defaultdict(Counter);contextprefs=defaultdict(set);evalmask=Counter();eval_spatial=Counter();origins_eval=[];utility=Counter();nextpos=None;firstdist=None;afterdist=None;prices_changed=0;price_pairs=0;lastprices={};maskcm=np.zeros((9,9),np.int64);forced=0
  for j,t in enumerate(c['evaluation_times']):
   p=arm/'evaluation'/f'slot_{j:04d}.csv';source(p);f=pd.read_csv(p).sort_values('vehicle_id');assert len(f)==1000 and f.vehicle_id.tolist()==list(range(1000)) and (f.timestamp==t).all() and (f.action_support_fingerprint==c['action_support_fingerprint']).all()
   ys=f.label.to_numpy(int);pred=f.action.to_numpy(int);assert ((ys>=0)&(ys<9)&(pred>=0)&(pred<9)).all();assert np.array_equal((ys==pred).astype(int),f.accuracy.to_numpy(int));np.add.at(cm,(ys,pred),1);cts=np.bincount(ys,minlength=9);evalcounts.update(dict(enumerate(cts)));gs=f.origin.to_numpy(int)
   if nextpos is not None:assert np.array_equal(nextpos,gs)
   dist=np.bincount(gs,minlength=142);eval_spatial.update(dict(enumerate(dist)))
   if j==0:firstdist=dist.copy()
   if j==1:afterdist=dist.copy()
   if j>1:assert np.array_equal(dist,afterdist)
   for g,n in enumerate(dist):spatial.append(dict(hop=hop,split='EVALUATION',slot=j+1,grid=g,count=int(n)))
   available=np.zeros((1000,9),bool);nextpos=gs.copy()
   for g,part in f.groupby('origin'):
    inds=part.vehicle_id.to_numpy(int);_,_,m=masks(t,int(g));available[inds]=m
    ct=Counter(part.label.astype(int));eval_context[(t,int(g))].update(ct);contextprefs[(t,int(g))].update(part.preference.tolist())
    ar=stats[idx[t],int(g)]
    if g in lastprices and np.isfinite(ar).all() and np.isfinite(lastprices[g]).all():price_pairs+=1;prices_changed+=int(not np.array_equal(ar,lastprices[g]))
    lastprices[g]=ar.copy()
   assert available[np.arange(1000),pred].all() and available[np.arange(1000),ys].all()
   for i,(g,a) in enumerate(zip(gs,pred)):
    if a:nextpos[i]=edges[int(g),int(a)]
   assert np.all(available.any(1));forced+=int(((pred!=0)&~available[:,0]).sum())
   for k,val in [('rows',1000),('stay_available',available[:,0].sum()),('nonstay_available',available[:,1:].any(1).sum()),('sum_actions',available.sum()),('sum_nonstay',available[:,1:].sum())]:evalmask[k]+=int(val)
   legalstay=available[:,0];np.add.at(maskcm,(ys[legalstay],pred[legalstay]),1)
   if j>0:evalmask['post_first_nonstay_available']+=int(available[:,1:].any(1).sum());evalmask['post_first_teacher_nonstay']+=int((ys!=0).sum())
   assert np.allclose(f.maximum_reachable_u1-f.achieved_first_hop_u1,f.reachable_utility_gap,atol=1e-12,rtol=0)
   # For STAY, action-conditioned target maximum is current-grid U1 itself.
   assert np.allclose(f.loc[pred==0,'target_opportunity_regret'],f.loc[pred==0,'reachable_utility_gap'],atol=1e-12,rtol=0)
   assert np.allclose(f.loc[pred==0,'initial_u1'],f.loc[pred==0,'achieved_first_hop_u1'],atol=1e-12,rtol=0)
   assert np.isfinite(f[['achieved_first_hop_u1','one_hop_regret','target_opportunity_regret']]).all().all()
   for k in ['achieved_first_hop_u1','maximum_reachable_u1','one_hop_regret','target_opportunity_regret','masked_ce']:utility[k]+=float(f[k].sum())
   for pref,part in f.groupby('preference'):
    pp=epref.setdefault(pref,{'cm':np.zeros((9,9),int),'N':0,'u':0.,'regret':0.,'target_regret':0.});np.add.at(pp['cm'],(part.label.to_numpy(int),part.action.to_numpy(int)),1);pp['N']+=len(part);pp['u']+=part.achieved_first_hop_u1.sum();pp['regret']+=part.one_hop_regret.sum();pp['target_regret']+=part.target_opportunity_regret.sum()
   origins_eval.extend((idx[t],int(g)) for g in gs)
   slots.append(dict(hop=hop,split='EVALUATION',slot=j+1,timestamp=t,N=1000,teacher_stay=int(cts[0]),teacher_nonstay=int(1000-cts[0]),teacher_entropy_bits=entropy(cts),predicted_stay=int((pred==0).sum()),predicted_moves=int((pred!=0).sum()),accuracy=float((pred==ys).mean()),mean_evaluable_actions=float(available.sum(1).mean()),**{f'teacher_{A[k]}':int(cts[k]) for k in range(9)}))
  assert cm.sum()==624000 and cm[:,1:].sum()==29 and forced==29
  for true in range(9):
   for pred in range(9):confusions.append(dict(hop=hop,teacher_action=true,predicted_action=pred,count=int(cm[true,pred])))
   tp=int(cm[true,true]);nt=int(cm[true].sum());npred=int(cm[:,true].sum());precision=tp/npred if npred else 0.;recall=tp/nt if nt else 0.
   peraction.append(dict(hop=hop,action=true,name=A[true],teacher_count=nt,predicted_count=npred,precision=precision,recall=recall,precision_defined=npred>0,recall_defined=nt>0))
  for pref,q in epref.items():
   for a in range(9):preferences.append(dict(hop=hop,split='EVALUATION',Pmin=pref,action=a,teacher_count=int(q['cm'][a].sum()),predicted_count=int(q['cm'][:,a].sum()),N=q['N'],accuracy=float(q['cm'].trace()/q['N']),achieved_u1=q['u']/q['N'],immediate_regret=q['regret']/q['N'],target_regret=q['target_regret']/q['N']))
  for key,ct in eval_context.items():
   pubrows.append(dict(hop=hop,kind='SAME_ORIGIN_TIME_EVALUATION_CONTEXT_NOT_SAVED_TENSOR',group_id='|'.join(map(str,key)),rows=sum(ct.values()),distinct_labels=len(ct),conditional_entropy_bits=entropy(list(ct.values())),majority_errors=sum(ct.values())-max(ct.values()),distinct_masks=1,preference_levels=len(contextprefs[key]),**{f'label_{a}':ct[a] for a in range(9)}))
  pubsummary.append(dict(hop=hop,kind='SAME_ORIGIN_TIME_EVALUATION_CONTEXT_NOT_SAVED_TENSOR',**public_summary(eval_context)))
  for split,ct in [('TRAIN',train),('EVALUATION',evalcounts)]:
   for a in range(9):teacher.append(dict(hop=hop,split=split,action=a,name=A[a],count=int(ct[a]),N=sum(ct.values()),fraction=ct[a]/sum(ct.values()),label_entropy_bits=entropy([ct[k] for k in range(9)])))
  for split,ms in [('TRAIN',train_mask),('EVALUATION',evalmask)]:maskrows.append(dict(hop=hop,split=split,**ms,mean_evaluable_actions=ms['sum_actions']/ms['rows'],nonstay_available_fraction=ms['nonstay_available']/ms['rows'],evidence='Saved masks independently checked against frozen input join' if split=='TRAIN' else 'Audited join of immutable price bundle and topology; not persisted evaluation masks'))
  # Price comparisons use the source bundle; no target or model calculation.
  for split,observations in [('TRAIN',origins_train),('EVALUATION',origins_eval)]:
   vals=np.array([stats[i,g] for i,g in observations]);ok=np.isfinite(vals).all(1)
   for k,name in enumerate(['mean_price_USD','population_SD_USD']):
    x=vals[ok,k];shift.append(dict(hop=hop,split=split,population='visited origin vehicle-slots',field=name,N=len(vals),finite_rows=int(ok.sum()),mean=float(x.mean()),sd=float(x.std()),minimum=float(x.min()),p25=float(np.quantile(x,.25)),median=float(np.median(x)),p75=float(np.quantile(x,.75)),maximum=float(x.max()),normalization_maximum=float(x.max()/c['normalization_bounds'][k])))
  tv=float(np.abs(np.array([train_spatial[g]/192000 for g in range(142)])-np.array([eval_spatial[g]/624000 for g in range(142)])).sum()/2)
  expected=pd.read_csv(RUN/'comparison/comparison_summary.csv').set_index('hop').loc[hop]
  assert np.isclose(cm.trace()/624000,expected.evaluation_accuracy,atol=1e-14)
  for k in utility:assert np.isclose(utility[k]/624000,expected['evaluation_'+k],atol=1e-12,rtol=0)
  overall.append(dict(hop=hop,train_stay_fraction=train[0]/192000,train_nonstay_fraction=1-train[0]/192000,train_entropy_bits=entropy([train[k] for k in range(9)]),train_ties=dict(ties),evaluation_metrics=measures(cm),supported_stay_subset_metrics=measures(maskcm),forced_first_slot_moves=forced,post_first_nonstay_available=evalmask['post_first_nonstay_available'],post_first_teacher_nonstay=evalmask['post_first_teacher_nonstay'],origin_price_changes=prices_changed,comparable_origin_time_pairs=price_pairs,spatial_total_variation=tv,grid_counts_initial_vs_postmove_differ=int((firstdist!=afterdist).sum()),source_summary_reconciled=True))
  print(json.dumps({'hop':hop,'training_STAY':train[0]/192000,'frozen_accuracy':cm.trace()/624000,'context_majority_error':pubsummary[-1]['empirical_majority_error']}),flush=True)
 for name,rows in [('teacher_action_distribution',teacher),('action_confusion_by_hop',confusions),('per_action_metrics',peraction),('per_slot_action_diagnostics',slots),('teacher_labels_by_grid',bygrid),('teacher_labels_by_price_support',byprice),('preference_group_diagnostics',preferences),('public_private_label_conflicts',pubrows),('public_private_summary',pubsummary),('train_eval_shift',shift),('mask_availability_summary',maskrows),('evaluation_grid_occupancy',spatial)]:pd.DataFrame(rows).to_csv(OUT/f'{name}.csv',index=False)
 js(OUT/'diagnostic_summary.json',overall)
 js(OUT/'provenance.json',dict(source_hashes=hashes,analysis_sha256=digest(__file__),exact_state_key='C-order little-endian float32 bytes of saved normalized_state; no approximate grouping',evaluation_context_key='timestamp + origin; tensor equality not empirically tested because evaluation state vectors absent',mask_evidence='Read-only join of frozen price support and saved topology, matching all saved training masks; no labels regenerated',population_units='vehicle-slot rows',conditional_entropy='Empirical row-weighted Shannon entropy, bits; majority error descriptive on observed groups, not a population Bayes bound',protected_labels_accessed=False,scientific_modules_imported=False))
 js(OUT/'validation.json',dict(status='PASS',arms=3,train_rows_per_arm=192000,evaluation_rows_per_arm=624000,rounds_per_arm=129,checkpoint_payload_hashes=True,all_training_partition_hashes=True,prediction_label_and_mask_checks=True,trajectory_continuity=True,utility_reconciled=True,labels_regenerated=False,inference=False,training=False,protected_access=False,missing=['Evaluation logits/probability vectors','Persisted evaluation normalized state tensors','Persisted evaluation full action masks','Matched counterfactual greedy or STAY trajectory']))
 # Evidence-backed figures.
 plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
 fig,axs=plt.subplots(1,3,figsize=(12,3.4))
 for h,ax in zip((1,2,3),axs):
  rows=[r for r in confusions if r['hop']==h];cm=np.array([r['count'] for r in rows]).reshape(9,9);im=ax.imshow(np.log10(cm+1),cmap='Blues');ax.set(title=f'{h}-hop: log10(count + 1)',xticks=range(9),yticks=range(9),xticklabels=A,yticklabels=A,xlabel='Predicted',ylabel='Teacher');ax.tick_params(axis='x',rotation=90)
 fig.colorbar(im,ax=axs.ravel().tolist(),shrink=.7);fig.savefig(OUT/'figures/confusion.png',dpi=180,bbox_inches='tight');plt.close(fig)
 fig,ax=plt.subplots(figsize=(7,3));xx=np.arange(3);ax.bar(xx-.18,[q['train_stay_fraction']*100 for q in overall],.36,label='Training teacher');ax.bar(xx+.18,[q['evaluation_metrics']['always_stay_label_agreement']*100 for q in overall],.36,label='Development teacher');ax.axhline(99.9953525641,color='black',ls='--',label='Frozen predicted STAY');ax.set(xticks=xx,xticklabels=['1-hop','2-hop','3-hop'],ylabel='STAY (%)',ylim=(0,105));ax.legend();fig.tight_layout();fig.savefig(OUT/'figures/teacher_shift.png',dpi=180);plt.close(fig)
 fig,ax=plt.subplots(figsize=(8,3))
 sf=pd.DataFrame(slots)
 for h in (1,2,3):
  f=sf[(sf.hop==h)&(sf.split=='EVALUATION')];ax.plot(f.slot,f.teacher_nonstay/10,label=f'{h}-hop teacher non-STAY')
 ax.axhline(0,color='black',ls='--',label='Predicted non-STAY, slots 2–624');ax.set(xlabel='Development slot',ylabel='Non-STAY (%)',ylim=(-2,102));ax.legend(fontsize=8);fig.tight_layout();fig.savefig(OUT/'figures/temporal_teacher.png',dpi=180);plt.close(fig)
if __name__=='__main__':
 suite=unittest.defaultTestLoader.loadTestsFromTestCase(AnalyticalTests);r=unittest.TextTestRunner().run(suite);assert r.wasSuccessful();run()
