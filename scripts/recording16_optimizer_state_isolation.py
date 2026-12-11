"""One versioned reset-Adam control; old results are read-only references."""
from pathlib import Path
import os,sys,json,gzip,pickle,hashlib,importlib.util,time,gc,traceback,subprocess,resource,shutil
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
from src.routing_study.optimizer_state_control import ResetAdamLearner,CONTRACT,CE_CONTRACT,logit_metrics
from src.routing_study.checkpoint import atomic,Ownership
from src.routing_study.core import fingerprint
BASE=ROOT/'results_v2/routing_policy/recording_16_standalone_study'
OLD=BASE/'optimization_isolation_v1';DIAG=BASE/'frozen_generalization_diagnosis_v1'
OUT=BASE/'fedavg_optimizer_state_isolation_v1'
def module(path,name):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
old=module(OLD/'study.py','original_isolation_readonly')
sha=old.sha
def js(path,value):atomic(Path(path),json.dumps(value,indent=2,allow_nan=False).encode())
def weights_hash(w):return hashlib.sha256(pickle.dumps(w,protocol=5)).hexdigest()
def model(dim):
    import tensorflow as tf
    return tf.keras.Sequential([tf.keras.layers.Input((dim,)),tf.keras.layers.Dense(64,activation='relu',kernel_initializer='zeros'),tf.keras.layers.Dense(32,activation='relu',kernel_initializer='zeros'),tf.keras.layers.Dense(9,kernel_initializer='zeros')])
def logits(net,x):
    return np.concatenate([net(np.asarray(x[i:i+4096]),training=False).numpy() for i in range(0,len(x),4096)])
def original_weights(h,arm):
    folder=OLD/f'hop{h}_{arm.lower()}';done=json.loads((folder/'complete.json').read_text());rec=done['checkpoint'];p=folder/'checkpoints'/rec['file']
    if sha(p)!=rec['sha256']:raise ValueError('Original checkpoint hash mismatch')
    with gzip.open(p,'rb') as f:s=pickle.load(f)
    if s['identity']!=done['identity'] or s['state']['step']!=192:raise ValueError('Original checkpoint identity/step')
    w=[v.copy() for v in s['state']['learner']['global_weights']];del s;gc.collect()
    return w,dict(path=str(p.relative_to(ROOT)),sha256=rec['sha256'],identity=done['identity'])
def evaluations(z,y,m,hop,arm,population,weights=None):
    met,cm,prec,rec,p,loss=logit_metrics(z,y,m,weights)
    tag=dict(hop=hop,arm=arm,population=population)
    w=np.ones(len(y)) if weights is None else np.asarray(weights)
    classes=[];conf=[]
    for a in range(9):
        use=y==a;ww=w[use]
        classes.append(dict(**tag,action=a,teacher_count=float(cm[a].sum()),predicted_count=float(cm[:,a].sum()),precision=float(prec[a]),recall=float(rec[a]),masked_ce=float(np.average(loss[use],weights=ww)) if ww.sum() else None,mean_probability=float(np.average(p[:,a],weights=w))))
        for b in range(9):conf.append(dict(**tag,teacher=a,predicted=b,count=float(cm[a,b])))
    return dict(**tag,**met),classes,conf,p,loss
def development(net,h,arm,folder):
    _,_,_,x,y,m=old.arrays(h);z=logits(net,x);rows=[];classes=[];conf=[];losses=[]
    for pop,yy,zz,mm,w in [('DEV_PMIN_1',y[:,1],z,m,None),('DEV_MIXTURE',y.ravel(),np.repeat(z,3,0),np.repeat(m,3,0),np.tile([.5,.25,.25],len(y)))]:
        met,cl,co,_,loss=evaluations(zz,yy,mm,h,arm,pop,w);rows.append(met);classes+=cl;conf+=co;losses.append(loss)
    folder.mkdir(exist_ok=True)
    np.savez_compressed(folder/f'hop{h}_{arm.lower()}_development_logits.npz',logits=z,context_index=np.arange(len(z)),ce_pmin1=losses[0],ce_mixture=losses[1].reshape(-1,3))
    return rows,classes,conf
def finite_table(rows):
    f=pd.DataFrame(rows)
    if len(f)==0 or not np.isfinite(f.select_dtypes('number')).all().all():raise ValueError('Nonfinite or empty evaluation table')
    return f
def prepare():
    if (OUT/'frozen_experiment_contract.json').exists():raise RuntimeError('Refuse to overwrite frozen experiment')
    c,ident=old.verify()
    tests=json.loads((OUT/'optimizer_reset_validation.json').read_text())
    if tests['status']!='PASS':raise ValueError('Tests did not pass')
    old_summary=pd.read_csv(OLD/'training_comparison.csv');old_conf=pd.read_csv(OLD/'confusion_matrices.csv')
    correction=OUT/'corrected_evaluation_v1';correction.mkdir(exist_ok=True)
    rows=[];classes=[];conf=[];reconciliation=[];receipts=[]
    import tensorflow as tf
    tf.config.experimental.enable_op_determinism()
    for h in (1,2,3):
        for arm in ('CENTRAL','FRESH_FEDAVG'):
            w,receipt=original_weights(h,arm);receipts.append(receipt)
            net=model({1:18,2:50,3:98}[h]);net.set_weights(w);before=weights_hash(net.get_weights())
            rr,cl,co=development(net,h,arm,correction)
            if weights_hash(net.get_weights())!=before:raise ValueError('Frozen evaluation mutated weights')
            for r in rr:
                original=old_summary[(old_summary.hop==h)&(old_summary.arm==arm)&(old_summary.population==r['population'])].iloc[0]
                for k in ['N','accuracy','balanced_accuracy','stay_fraction','nonstay_recall','invalid_action_fraction']:
                    if abs(r[k]-float(original[k]))>1e-12:raise ValueError('Decision/population mismatch '+k)
                a=old_conf[(old_conf.hop==h)&(old_conf.arm==arm)&(old_conf.population==r['population'])].sort_values(['teacher','predicted'])['count'].values
                b=pd.DataFrame([v for v in co if v['population']==r['population']])
                if not np.array_equal(a,b.sort_values(['teacher','predicted'])['count'].values):raise ValueError('Confusion changed')
                reconciliation.append(dict(hop=h,arm=arm,population=r['population'],N=r['N'],original_ce=float(original.masked_ce),corrected_ce=r['masked_ce'],accuracy=r['accuracy'],accuracy_delta=r['accuracy']-original.accuracy,stay_delta=r['stay_fraction']-original.stay_fraction,zero_teacher_probability_fraction=r['zero_teacher_probability_fraction'],checkpoint_sha256=receipt['sha256']))
            rows+=rr;classes+=cl;conf+=co
            if sha(ROOT/receipt['path'])!=receipt['sha256']:raise ValueError('Checkpoint changed during evaluation')
            del net,w;gc.collect();print(f'Corrected frozen development CE: hop{h} {arm}',flush=True)
    finite_table(rows).to_csv(correction/'metrics.csv',index=False)
    pd.DataFrame(classes).to_csv(correction/'classwise_metrics.csv',index=False);pd.DataFrame(conf).to_csv(correction/'confusion_matrices.csv',index=False)
    pd.DataFrame(reconciliation).to_csv(OUT/'original_evaluation_reconciliation.csv',index=False)
    # The original FedAvg reference already has hash-bound saved logits; no
    # training predictions are regenerated to repair its finite CE.
    refs=[];refcl=[];refco=[]
    for pop in ['TRAIN','DEV_PMIN_1','DEV_MIXTURE']:
        f=pd.read_csv(DIAG/('training_unique_outputs_hop1.csv' if pop=='TRAIN' else 'development_outputs_hop1.csv'),dtype={'mask':str})
        z=f[[f'logit_{a}' for a in range(9)]].values;m=np.array([[c=='1' for c in s] for s in f['mask']])
        if pop=='TRAIN':y=f.teacher.values;ww=f['count'].values
        elif pop=='DEV_PMIN_1':y=f.label_p10.values;ww=None
        else:y=f[['label_p05','label_p10','label_p15']].values.ravel();ww=np.tile([.5,.25,.25],len(f));z=np.repeat(z,3,0);m=np.repeat(m,3,0)
        rr,cl,co,*_=evaluations(z,y,m,1,'ORIGINAL',pop,ww);refs.append(rr);refcl+=cl;refco+=co
        prior=old_summary[(old_summary.hop==1)&(old_summary.arm=='ORIGINAL')&(old_summary.population==pop)].iloc[0]
        if abs(rr['accuracy']-prior.accuracy)>1e-12 or abs(rr['masked_ce']-prior.masked_ce)>1e-6:raise ValueError('Original reference mismatch')
    finite_table(refs).to_csv(correction/'original_hop1_metrics.csv',index=False)
    pd.DataFrame(refcl).to_csv(correction/'original_hop1_classwise.csv',index=False);pd.DataFrame(refco).to_csv(correction/'original_hop1_confusion.csv',index=False)
    original_source_hashes={str((OLD/name).relative_to(ROOT)):sha(OLD/name) for name in ['study.py','source_identity.json','frozen_experiment_contract.json','training_comparison.csv','confusion_matrices.csv']}
    for receipt in receipts:original_source_hashes[receipt['path']]=receipt['sha256']
    for p,d in json.loads((OLD/'source_identity.json').read_text())['hashes'].items():original_source_hashes[str(Path(p).relative_to(ROOT)) if Path(p).is_absolute() else p]=d
    for p,d in c['input_hashes'].items():original_source_hashes[str((OLD/p).relative_to(ROOT))]=d
    correction_hashes={str(p.relative_to(ROOT)):sha(p) for p in correction.iterdir() if p.is_file()}
    phase=dict(status='PASS',ce_contract=CE_CONTRACT,finite_development_populations=12,source_checkpoints=receipts,all_decision_confusions_unchanged=True,training_outputs_unchanged='Original training metrics/actions retained byte-for-byte; affected development only recomputed',rewards='Not applicable: standalone supervised routing has no pricing/dispatch reward; no reward evidence modified',model_weights_unchanged=True,source_hashes=original_source_hashes,correction_hashes=correction_hashes)
    js(OUT/'ce_correction_validation.json',phase)
    cfg=dict(version=CONTRACT,ce_contract=CE_CONTRACT,baseline_study=ident,hop=1,dimension=18,seed=42,architecture=[18,64,32,9],learning_rate=.001,batch_size=64,capacity=1000,clients=1000,slots=192,warmup_slots=63,federation_round_limit=129,optimizer_updates=129000,example_presentations=8256000,examples=192000,privacy='NONPRIVATE',single_change='Discard all per-client Adam moments/iterations immediately before each global broadcast round; inherited Learner otherwise unchanged',action_support_contract=c['action_support_contract'],action_support_fingerprint=c['action_support_fingerprint'],batch_sequence=c['central_batch_sequence'],normalization='Inherited frozen causal price bundle and offline Feb15 normalization; not prospective Jan6-only fitting',protected_labels=False,minimum_free_bytes=5*1024**3,maximum_rss_bytes=6*1024**3,maximum_output_bytes=8*1024**3,maximum_worker_seconds=12*3600,expected_initial_weight_hash=json.loads((OLD/'hop1_fresh_fedavg/initialization.json').read_text())['weight_hash'],source_hashes={**original_source_hashes,**correction_hashes})
    for p in [Path(__file__),ROOT/'src/routing_study/optimizer_state_control.py',ROOT/'tests/test_recording16_optimizer_state_control.py',OUT/'optimizer_reset_validation.json',OUT/'ce_correction_validation.json']:
        cfg['source_hashes'][str(p.relative_to(ROOT))]=sha(p)
    js(OUT/'frozen_experiment_contract.json',cfg)
    js(OUT/'provenance.json',dict(version=CONTRACT,experiment_identity=fingerprint(cfg),source_hashes=cfg['source_hashes'],old_results_preserved=True,single_new_arm=True,reference_training_repeated=False))
    js(OUT/'status.json',dict(state='PREFLIGHT_PASSED',identity=fingerprint(cfg),training_started=False))
    (OUT/'README.md').write_text('# FedAvg optimizer-state isolation — v1\n\nPhase A passed: stable finite logit-space CE, unchanged frozen development decisions. See [CE validation](ce_correction_validation.json) and [reconciliation](original_evaluation_reconciliation.csv). Original artifacts are read-only.\n\nOne 18D NONPRIVATE control is authorized: reset per-client Adam state at each global broadcast. Seed42;192 saved slots;129 federation rounds;129,000 local updates;8,256,000 presentations. All masks, labels, normalization, batch ordering and network architecture remain frozen. No DP or MD3 execution.\n\n[Contract](frozen_experiment_contract.json) · [Tests](optimizer_reset_validation.json) · [Status](status.json). The detached worker writes final comparisons and figures automatically; scientific outcomes remain pending until final_validation.json reports COMPLETE.\n')
    print(json.dumps(dict(status='PREFLIGHT_PASSED',identity=fingerprint(cfg))),flush=True)
def verify():
    c=json.loads((OUT/'frozen_experiment_contract.json').read_text())
    for p,h in c['source_hashes'].items():
        if sha(ROOT/p)!=h:raise ValueError('SOURCE_MISMATCH '+p)
    if c['version']!=CONTRACT or c['slots']!=192 or c['federation_round_limit']!=129:raise ValueError('Hard-stop contract mismatch')
    return c,fingerprint(c)
def guards(c,start=None):
    if shutil.disk_usage(OUT).free<c['minimum_free_bytes']:raise RuntimeError('PHYSICAL_DISK_GUARD')
    rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=='darwin' else 1024)
    if rss>c['maximum_rss_bytes']:raise RuntimeError('RSS_GUARD')
    if sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file())>c['maximum_output_bytes']:raise RuntimeError('OUTPUT_GUARD')
    if start and time.monotonic()-start>c['maximum_worker_seconds']:raise RuntimeError('WALL_CLOCK_GUARD')
class Engine:
    def __init__(self):
        self.l=ResetAdamLearner();self.step=0;self.records=[];self.elapsed=0.;self.deltas=[];self.grads=[]
        apply=self.l.optimizer.apply_gradients
        def traced(pairs,*a,**kw):
            pairs=list(pairs);before=self.l.model.get_weights()
            self.grads.append(float(np.sqrt(sum(np.square(g.numpy().astype(float)).sum() for g,v in pairs))))
            result=apply(pairs,*a,**kw);self.deltas.append(old.normdiff(self.l.model.get_weights(),before));return result
        self.l.optimizer.apply_gradients=traced
    def one(self,x,y,m,r):
        before=[v.copy() for v in self.l.global_weights];self.deltas=[];self.grads=[];start=time.monotonic()
        from src.routing_study.action_support import CONTRACT as SUPPORT
        q=self.l.round([dict(vehicle_id=i,state=x[r,i],label=int(y[r,i]),action_mask=m[r,i],support_contract=SUPPORT) for i in range(1000)])
        expected=0 if r<63 else 1000
        if q['local_optimizer_updates']!=expected or (expected and q['participants']!=list(range(1000))):raise ValueError('Participation/budget mismatch')
        self.step=r+1;self.elapsed+=time.monotonic()-start
        return dict(slot=self.step,optimizer_updates=self.l.optimizer_updates,example_presentations=self.l.optimizer_updates*64,aggregation_round=self.l.federation_rounds,participating_clients=len(q['participants']),updates_in_slot=expected,mean_batch_ce=q['mean_local_ce'],global_parameter_change_l2=old.normdiff(self.l.global_weights,before),mean_local_change_l2=float(np.mean(self.deltas)) if self.deltas else 0.,mean_gradient_l2=float(np.mean(self.grads)) if self.grads else 0.)
    def state(self):return dict(kind=CONTRACT,learner=self.l.state(),step=self.step,records=self.records,elapsed=self.elapsed,rng=old.rng(self.l.tf))
    def restore(self,s):
        if s['kind']!=CONTRACT:raise ValueError('Wrong experiment checkpoint')
        self.l.restore(s['learner']);self.step=s['step'];self.records=s['records'];self.elapsed=s['elapsed'];old.setrng(self.l.tf,s['rng'])
        if self.step!=self.l.slot_rounds or len(self.records)!=self.step or self.step>192 or self.l.federation_rounds!=max(0,self.step-63) or self.l.optimizer_updates!=1000*max(0,self.step-63):raise ValueError('Recovery budget inconsistency')
        self.l.model.set_weights(self.l.global_weights)
def write_slot_metrics(e):
    if len(e.records)!=e.step or [r['slot'] for r in e.records]!=list(range(1,e.step+1)):
        raise ValueError('Checkpoint diagnostic chronology mismatch')
    if e.records:atomic(OUT/'slot_metrics.csv',pd.DataFrame(e.records).to_csv(index=False).encode())
def final_evaluation(e,identity,start=None):
    net=model(18);net.set_weights(e.l.global_weights);before=weights_hash(e.l.global_weights);x,y,m,*_=old.arrays(1);x=x.reshape(-1,18);y=y.ravel();m=m.reshape(-1,9)
    if x.shape!=(192000,18) or len(y)!=192000 or m.shape!=(192000,9):raise ValueError('Final training population mismatch')
    z=logits(net,x);r,classes,conf,p,loss=evaluations(z,y,m,1,CONTRACT,'TRAIN');rows=[r]
    np.savez_compressed(OUT/'training_predictions.npz',logits=z,probabilities=p,ce=loss,prediction=p.argmax(1))
    rr,cl,co=development(net,1,CONTRACT,OUT);rows+=rr;classes+=cl;conf+=co
    if any(r['N']!=7384 for r in rows[1:]):raise ValueError('Final development population mismatch')
    if weights_hash(e.l.global_weights)!=before or weights_hash(net.get_weights())!=before:raise ValueError('Evaluation weight mutation')
    baseline=pd.read_csv(OLD/'training_comparison.csv');baseline=baseline[(baseline.hop==1)&(baseline.population=='TRAIN')&baseline.arm.isin(['CENTRAL','FRESH_FEDAVG'])].copy();baseline['ce_evidence']='Persisted finite training aggregate; not recomputed'
    reference=pd.read_csv(OUT/'corrected_evaluation_v1/original_hop1_metrics.csv')
    train=pd.concat([baseline,reference[reference.population=='TRAIN'],pd.DataFrame([rows[0]])],ignore_index=True)
    train['ce_contract']=CE_CONTRACT;train.loc[train.arm.isin(['CENTRAL','FRESH_FEDAVG']),'ce_contract']='HISTORICAL_FINITE_PROBABILITY_CE'
    dev=pd.concat([pd.read_csv(OUT/'corrected_evaluation_v1/metrics.csv').query('hop == 1'),reference[reference.population!='TRAIN'],pd.DataFrame(rows[1:])],ignore_index=True)
    for f in [train,dev]:
        if not np.isfinite(f[['N','accuracy','balanced_accuracy','masked_ce','nonstay_recall','stay_fraction']]).all().all():raise ValueError('Incomplete/nonfinite final metrics')
    train.to_csv(OUT/'training_comparison.csv',index=False);dev.to_csv(OUT/'frozen_evaluation_comparison.csv',index=False)
    cl=pd.concat([pd.DataFrame(classes),pd.read_csv(OUT/'corrected_evaluation_v1/classwise_metrics.csv').query('hop == 1'),pd.read_csv(OUT/'corrected_evaluation_v1/original_hop1_classwise.csv'),pd.read_csv(OLD/'classwise_metrics.csv').query('hop == 1 and population == "TRAIN" and arm in ["CENTRAL", "FRESH_FEDAVG"]')],ignore_index=True)
    co=pd.concat([pd.DataFrame(conf),pd.read_csv(OUT/'corrected_evaluation_v1/confusion_matrices.csv').query('hop == 1'),pd.read_csv(OUT/'corrected_evaluation_v1/original_hop1_confusion.csv'),pd.read_csv(OLD/'confusion_matrices.csv').query('hop == 1 and population == "TRAIN" and arm in ["CENTRAL", "FRESH_FEDAVG"]')],ignore_index=True)
    for t in pd.concat([train,dev]).itertuples():
        cm=co[(co.arm==t.arm)&(co.population==t.population)].pivot(index='teacher',columns='predicted',values='count').values
        if abs(cm.sum()-t.N)>1e-9 or abs(np.trace(cm)/cm.sum()-t.accuracy)>1e-12:raise ValueError('Final confusion reconciliation failed')
    cl['ce_availability']=np.where(cl.masked_ce.notna(),'STABLE_LOGIT_SPACE_CE','NOT_PERSISTED_ORIGINAL_TRAINING_REFERENCE')
    cl.to_csv(OUT/'classwise_metrics.csv',index=False);co.to_csv(OUT/'confusion_matrices.csv',index=False)
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    folder=OUT/'loss_and_probability_figures';folder.mkdir(exist_ok=True)
    fresh=pd.read_csv(OLD/'hop1_fresh_fedavg/slot_metrics.csv');current=pd.DataFrame(e.records)
    fig,axs=plt.subplots(1,2,figsize=(10,4))
    axs[0].plot(fresh.aggregation_round,fresh.probe_ce,label='Persistent Adam (saved probability CE)');axs[0].plot(current.aggregation_round,current.probe_ce,label='Reset Adam (logit CE)');axs[0].set(xlabel='FedAvg round',ylabel='500-row resubstitution CE (nats)');axs[0].legend(fontsize=7)
    for arm in ['ORIGINAL',CONTRACT]:
        g=cl[(cl.arm==arm)&(cl.population=='TRAIN')].sort_values('action');axs[1].plot(g.action,g.mean_probability,label=arm)
    axs[1].set(xlabel='Relative action (0=STAY)',ylabel='Mean predicted probability');axs[1].legend(fontsize=6);fig.tight_layout();fig.savefig(folder/'loss_and_probability.png',dpi=160);plt.close(fig)
    f=train.set_index('arm');new=f.loc[CONTRACT];orig=f.loc['ORIGINAL'];d=dev.set_index(['arm','population'])
    text='# FedAvg Adam-state isolation — completed\n\nOne new NONPRIVATE 18D arm completed:129 rounds,129,000 updates,8,256,000 presentations,192,000 original rows. No reference was retrained.\n\n|Arm|Accuracy|Balanced accuracy|Non-STAY recall|STAY fraction|CE nats|\n|---|---:|---:|---:|---:|---:|\n'
    for t in train.itertuples():text+=f'|{t.arm}|{t.accuracy:.8f}|{t.balanced_accuracy:.8f}|{t.nonstay_recall:.8f}|{t.stay_fraction:.8f}|{t.masked_ce:.8f}|\n'
    text+=f'\nReset minus original: non-STAY recall {new.nonstay_recall-orig.nonstay_recall:+.8f}; balanced accuracy {new.balanced_accuracy-orig.balanced_accuracy:+.8f}; CE {new.masked_ce-orig.masked_ce:+.8f}. STAY remains {100*new.stay_fraction:.4f}% of predictions. Training teacher-probability underflow fraction (float64): {new.zero_teacher_probability_fraction:.8f}; fraction rounding to zero in float32: {new.probability_rounds_to_float32_zero_fraction:.8f}. CE is computed from logits even if probability underflows.\n'
    for pop in ['DEV_PMIN_1','DEV_MIXTURE']:
        a=d.loc[(CONTRACT,pop)];b=d.loc[('ORIGINAL',pop)];text+=f'\n{pop}: reset accuracy {a.accuracy:.8f}, balanced accuracy {a.balanced_accuracy:.8f}, CE {a.masked_ce:.8f}; changes versus original {a.accuracy-b.accuracy:+.8f}, {a.balanced_accuracy-b.balanced_accuracy:+.8f}, {a.masked_ce-b.masked_ce:+.8f}.\n'
    ref=fresh[fresh.updates_in_slot>0];cur=current[current.updates_in_slot>0]
    text+=f'\nMean global delta norm: persistent {ref.global_parameter_change_l2.mean():.8f}, reset {cur.global_parameter_change_l2.mean():.8f}. Mean local delta norm: persistent {ref.mean_local_or_batch_change_l2.mean():.8f}, reset {cur.mean_local_change_l2.mean():.8f}. Scalar norms do not identify class-gradient cancellation.\n'
    improves=new.nonstay_recall>orig.nonstay_recall and new.balanced_accuracy>orig.balanced_accuracy and d.loc[(CONTRACT,'DEV_PMIN_1'),'masked_ce']<d.loc[('ORIGINAL','DEV_PMIN_1'),'masked_ce']
    text+='\nExpansion decision: '+('This one-seed result provides a reason to consider a separately authorized 2/3-hop replication; it is insufficient for general adoption.' if improves else 'The combined training-recall/balanced-accuracy and development-CE criterion is not met; no expansion is justified by this control alone.')
    text+='\n\nLimitations: one seed; no independent fitting holdout; inherited offline Feb15 normalization; chronological overlapping memory; public/private preference ambiguity on mixed development. Training CE for central/fresh references remains the original finite aggregate; their missing per-example training tails are not fabricated. Different update behavior does not identify averaging alone as causal. No action/reward or model architecture changes. No DP/MD3/protected labels.\n\n'
    for name in ['training_comparison.csv','frozen_evaluation_comparison.csv','classwise_metrics.csv','confusion_matrices.csv','slot_metrics.csv','ce_correction_validation.json','original_evaluation_reconciliation.csv','optimizer_reset_validation.json','frozen_experiment_contract.json','provenance.json','final_validation.json']:
        text+=f'- [{name}]({name})\n'
    text+='\n![Loss and probabilities](loss_and_probability_figures/loss_and_probability.png)\n'
    (OUT/'README.md').write_text(text)
    c,_=verify();guards(c,start)
    artifacts=[OUT/name for name in ['README.md','training_comparison.csv','frozen_evaluation_comparison.csv','classwise_metrics.csv','confusion_matrices.csv','slot_metrics.csv','training_predictions.npz']]+list(folder.glob('*.png'))+list(OUT.glob('*development_logits.npz'))
    if not all(p.is_file() and p.stat().st_size>0 for p in artifacts):raise ValueError('Missing final artifact')
    js(OUT/'final_validation.json',dict(status='COMPLETE',identity=identity,updates=e.l.optimizer_updates,rounds=e.l.federation_rounds,presentations=e.l.optimizer_updates*64,committed_slot=e.step,finite_metrics=True,confusions_reconciled=True,protected_labels_accessed=False,checkpoint=json.loads((OUT/'checkpoints/current.json').read_text()),artifacts={str(p.relative_to(OUT)):sha(p) for p in artifacts}))
def worker(resume=False):
    with Ownership(OUT/'worker.lock'):
        try:
            start=time.monotonic();c,identity=verify();guards(c,start);e=Engine();net=model(18)
            if weights_hash(e.l.global_weights)!=c['expected_initial_weight_hash']:raise ValueError('Initialization differs from original paired control')
            pointer=OUT/'checkpoints/current.json'
            if pointer.exists():
                if not resume:raise ValueError('Existing checkpoint requires explicit resume')
                old.restore(OUT/'checkpoints',identity,e)
            else:
                if resume or (OUT/'launch_previous.json').exists():raise ValueError('Resume requires valid committed checkpoint')
                js(OUT/'initialization.json',dict(seed=42,weight_hash=weights_hash(e.l.global_weights),fresh=True));old.checkpoint(OUT/'checkpoints',identity,e)
            # The checkpoint is authoritative if interruption occurred before
            # the derived CSV commit, including at the final slot.
            write_slot_metrics(e)
            js(OUT/'startup_ready.json',dict(pid=os.getpid(),identity=identity,validated=True,committed_slot=e.step));js(OUT/'status.json',dict(state='RUNNING',pid=os.getpid(),identity=identity,committed_slot=e.step,checkpoint=str(pointer)))
            x,y,m,*_=old.arrays(1);probe=np.arange(0,192000,384)
            for r in range(e.step,192):
                guards(c,start);row=e.one(x,y,m,r)
                if r>=63:
                    net.set_weights(e.l.global_weights);z=logits(net,x.reshape(-1,18)[probe]);met,*_=logit_metrics(z,y.ravel()[probe],m.reshape(-1,9)[probe]);row.update(probe_ce=met['masked_ce'],probe_accuracy=met['accuracy'],probe_stay=met['stay_fraction'])
                else:row.update(probe_ce=None,probe_accuracy=None,probe_stay=None)
                e.records.append(row);old.checkpoint(OUT/'checkpoints',identity,e)
                write_slot_metrics(e)
                js(OUT/'status.json',dict(state='RUNNING',pid=os.getpid(),identity=identity,committed_slot=e.step,optimizer_updates=e.l.optimizer_updates,federation_rounds=e.l.federation_rounds,checkpoint=str(pointer)))
                print(json.dumps(row,allow_nan=False),flush=True)
            if e.step!=192 or e.l.optimizer_updates!=129000 or e.l.federation_rounds!=129 or e.l.experiences!=192000:raise ValueError('Final budget mismatch')
            guards(c,start);js(OUT/'status.json',dict(state='FROZEN_EVALUATION',pid=os.getpid(),identity=identity,committed_slot=192));final_evaluation(e,identity,start)
            js(OUT/'status.json',dict(state='COMPLETE',pid=os.getpid(),identity=identity,committed_slot=192,report=str(OUT/'README.md')))
        except BaseException as exc:
            failure=dict(state='FAILED',pid=os.getpid(),error=str(exc),traceback=traceback.format_exc(),recovery='Explicit launch --resume after diagnosis; no silent restart')
            js(OUT/'failure.json',failure);js(OUT/'status.json',failure);traceback.print_exc();raise
def launch(resume=False):
    c,identity=verify();guards(c)
    with Ownership(OUT/'launcher.lock'):
        with Ownership(OUT/'worker.lock'):pass
        if (OUT/'launch.json').exists():
            previous=json.loads((OUT/'launch.json').read_text())
            try:os.kill(previous['pid'],0)
            except ProcessLookupError:pass
            else:raise RuntimeError('Existing process alive')
            if not resume:raise ValueError('Explicit resume required')
            if json.loads((OUT/'status.json').read_text())['state']=='COMPLETE':raise ValueError('Completed experiment cannot restart')
            js(OUT/'launch_previous.json',previous)
        elif resume:raise ValueError('No original launch to resume')
        if resume:
            rec=json.loads((OUT/'checkpoints/current.json').read_text())
            if rec['identity']!=identity or sha(OUT/'checkpoints'/rec['file'])!=rec['sha256']:raise ValueError('Recovery receipt invalid')
        for name in ['startup_ready.json','failure.json']:
            p=OUT/name
            if p.exists():os.replace(p,OUT/f'{name}.{time.time_ns()}.preserved')
        env=os.environ.copy();env.update(MPLCONFIGDIR='/private/tmp/recording16_mpl',TF_CPP_MIN_LOG_LEVEL='2')
        command=[sys.executable,str(Path(__file__).resolve()),'worker']+(['--resume'] if resume else [])
        with (OUT/'execution.log').open('ab') as log,(OUT/'error.log').open('ab') as err:
            p=subprocess.Popen(command,cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=err,start_new_session=True,close_fds=True,env=env)
        caffeinate=subprocess.Popen(['/usr/bin/caffeinate','-i','-w',str(p.pid)],stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,start_new_session=True).pid if sys.platform=='darwin' else None
        receipt=dict(pid=p.pid,caffeinate_pid=caffeinate,identity=identity,run=str(OUT),status=str(OUT/'status.json'),log=str(OUT/'execution.log'),error_log=str(OUT/'error.log'));js(OUT/'launch.json',receipt)
        # Startup handshake only. Never wait for a scientific slot to finish.
        deadline=time.monotonic()+45
        while time.monotonic()<deadline:
            if p.poll() is not None:raise RuntimeError('Worker exited during startup; inspect error.log')
            if (OUT/'startup_ready.json').exists():
                ready=json.loads((OUT/'startup_ready.json').read_text())
                if ready['pid']!=p.pid or ready['identity']!=identity:raise ValueError('Startup identity mismatch')
                receipt['startup_confirmed']=True;js(OUT/'launch.json',receipt);print(json.dumps(receipt),flush=True);return
            time.sleep(.25)
        raise RuntimeError('Startup not confirmed; process left untouched; do not duplicate launch')
if __name__=='__main__':
    os.chdir(ROOT);import argparse
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['prepare','worker','launch']);parser.add_argument('--resume',action='store_true');a=parser.parse_args()
    {'prepare':prepare,'worker':lambda:worker(a.resume),'launch':lambda:launch(a.resume)}[a.command]()
