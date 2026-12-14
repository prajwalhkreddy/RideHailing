"""One matched E7 arm, bounded pilot, detached execution and automatic comparison."""
from pathlib import Path
import os,sys,json,hashlib,pickle,gzip,time,traceback,contextlib,subprocess,shutil
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
from scripts import recover_recording17_evaluation as recovery
from scripts import recording17_e4 as control
CONTRACT="RECORDING17_E7_18D_NORMALIZED_CAPACITY_128_64_V1"
from src.routing_study.recording17_recovery import load_safe_archive
from src.routing_study.recording17 import FixedMemoryLearner,response_distribution,preference_population,logit_metrics
from src.routing_study.core import fingerprint,ACTIONS
from src.routing_study.checkpoint import Ownership,atomic

runner=recovery.runner;B=recovery.B
OUT=B/'e7_normalized_capacity_128_64_v1'
DEV=recovery.R/'inputs/development_contexts.npz'
E1=recovery.R/'attempt_001'

@contextlib.contextmanager
def destination(path):
    old=runner.OUT;runner.OUT=Path(path)
    try:yield
    finally:runner.OUT=old

def baseline():
    return control.baseline()


def completed_e4():
    c,identity=control.verify();directory=control.OUT
    final=json.loads((directory/'final_validation.json').read_text())
    if (final['status']!='COMPLETE' or final['identity']!=identity or final['rounds']!=500
            or final['optimizer_updates']!=500000 or not final['frozen_state_unchanged']):
        raise ValueError('Invalid E4 completion')
    receipt=json.loads((directory/'checkpoints/current.json').read_text())
    if receipt!=final['checkpoint'] or receipt['identity']!=identity or receipt['round']!=500:
        raise ValueError('E4 checkpoint identity')
    checkpoint=directory/'checkpoints'/receipt['file']
    if runner.sha(checkpoint)!=receipt['sha256']:raise ValueError('E4 checkpoint hash')
    payload=pickle.loads(gzip.decompress(checkpoint.read_bytes()))
    state=payload['state']
    if (state['identity']!=identity or state['federation_rounds']!=500 or state['optimizer_updates']!=500000
            or len(state['optimizers'])!=1000 or any(int(v[0])!=500 for v in state['optimizers'].values())
            or tuple(state['hidden'])!=(64,32)):
        raise ValueError('E4 scientific checkpoint')
    if any(not np.isfinite(v).all() for vs in state['optimizers'].values() for v in vs):raise ValueError('E4 nonfinite optimizer')
    if any(not np.isfinite(v).all() for v in state['global_weights']):raise ValueError('E4 nonfinite weights')
    old=recovery.B
    try:
        recovery.B=directory;round_hashes,variation=recovery.check_rounds(payload,identity)
    finally:recovery.B=old
    for path,h in final['artifacts'].items():
        if runner.sha(ROOT/path)!=h:raise ValueError('E4 artifact mismatch '+path)
    metrics=pd.read_csv(directory/'evaluation_metrics.csv')
    if len(metrics)!=5 or not np.isfinite(metrics.select_dtypes('number')).all().all():raise ValueError('E4 metrics')
    return c,identity,receipt,final,round_hashes


def inputs():
    with np.load(B/'inputs/training_memory.npz',allow_pickle=False) as f:
        x=f['x'];y=f['y'];m=f['masks']
    return x,y,m,load_safe_archive(DEV)


def prepare():
    if OUT.exists():raise ValueError('Refuse to overwrite E7')
    c,identity,receipt,payload,pre,final,dev=baseline()
    round_hashes,variation=recovery.check_rounds(payload,identity)
    c4,id4,receipt4,final4,hashes4=completed_e4()
    with np.load(B/'inputs/training_memory.npz',allow_pickle=False) as f:
        np.testing.assert_array_equal(f['preference_multipliers'],preference_population(42))
        np.testing.assert_array_equal(f['pmin'],f['preference_multipliers']*c['Pbase'])
        if f['x'].shape!=(192,1000,18):raise ValueError('Source population')
        reference_hashes={k:hashlib.sha256(f[k].tobytes()).hexdigest() for k in f.files}
    for arm in [control.OUT,E1]:
        with np.load(arm/'development_outputs.npz',allow_pickle=False) as f:
            np.testing.assert_array_equal(f['labels'],dev['y']);np.testing.assert_array_equal(f['masks'],dev['masks'])
    OUT.mkdir(mode=0o700);(OUT/'checkpoints').mkdir(mode=0o700);(OUT/'rounds').mkdir(mode=0o700)
    (OUT/'per_client_losses').symlink_to('rounds',target_is_directory=True)
    hashes={**pre['source_hashes'],**pre['code_hashes'],**round_hashes,**final['artifacts'],
            **hashes4,**final4['artifacts'],**json.loads((control.OUT/'source_identity.json').read_text())['hashes']}
    paths=[B/'final_validation.json',B/'initialization.json',B/'normalization_bounds.json',B/'geometry_decision.json',DEV,
           B/'checkpoints'/receipt['file'],control.OUT/'checkpoints'/receipt4['file'],
           control.OUT/'final_validation.json',control.OUT/'frozen_experiment_contract.json',control.OUT/'source_identity.json',
           control.OUT/'status.json',B/'status.json',Path(__file__),ROOT/'tests/test_recording17_e7.py',
           ROOT/'notebooks/plan/masterdocument/Final_Routing_Policy_Implementation_Guidelines_Recordings_17_Equation19.docx']
    for path in paths:hashes[runner.rel(path)]=runner.sha(path)
    runner.js(OUT/'source_identity.json',dict(hashes=hashes,baseline_identity=identity,baseline_checkpoint=receipt,
        E4_identity=id4,E4_checkpoint=receipt4,scientific_array_hashes=reference_hashes,
        source_contexts=192000,development_contexts=7384,protected_data_access=False))
    contract=dict(c,version=CONTRACT,hidden=[128,64],source_identity_sha256=runner.sha(OUT/'source_identity.json'),
        baseline_identity=identity,E4_identity=id4,parameter_count=11273,baseline_parameter_count=3593,
        only_scientific_change='Hidden widths64/32 to128/64; normalized unquantized E1 inputs',
        initialization='Architecture-specific deterministic Keras seed42; different tensor shapes from E1',
        higher_hop='BLOCKED; no offsets authorized',indexing='STAY,N,NE,E,SE,S,SW,W,NW; preserve E1 ties',
        source_indexing_limitation='Master left-first differs; alternate tie priority changes5720 historical labels; no remapping')
    runner.js(OUT/'frozen_experiment_contract.json',contract)
    runner.js(OUT/'provenance.json',dict(identity=fingerprint(contract),baseline_identity=identity,E4_identity=id4,
        matched_fields=[k for k in c if k not in ['version','hidden','source_identity_sha256']],
        safe_development_archive=runner.rel(DEV),normalization='Exact E1 training-only Jan6-17; no development fitting',
        empirical_responses='Private raw U1 argmax counts, never model decisions',baseline_preserved=True))
    runner.js(OUT/'control_validation.json',dict(status='PASS',E1_identity=identity,E4_identity=id4,
        actual_rounds_each=500,actual_updates_each=500000,presentations_each=32000000,
        source_contexts=192000,development_contexts=7384,controls_finite=True,identical_labels_masks=True,
        exact_seed42_batch_sequences=True,source_fingerprints_verified=True))
    (OUT/'README.md').write_text('# Recording17 E7 normalized18D capacity comparison — v1\n\n'
        'One NONPRIVATE arm:18→128 ReLU→64 ReLU→9 logits, followed by one masked softmax;11273 parameters versus E1 3593. '
        'Only hidden widths change. Exact E1 normalized unquantized inputs,192000 chronological examples,1000 clients with500/250/250 private preferences,raw unquantized U1 teachers,all nine masks,north-first ties,seed42,batch64,Adam0.001,persistent local moments,equal-client FedAvg and500 actual rounds are frozen. '
        'Architecture-specific initialization is deterministic, not byte-identical to E1.\n\n'
        'Training-only normalization uses Jan6–17; development uses the same7384 February16–28 contexts, including finite out-of-range inputs without clipping. '
        'Completed-trip availability is a research assumption. Modeled U1 is not observed satisfaction. '
        'Master left-first discrepancy affects5720 historical tie labels; unchanged here.36D/54D geometry remains blocked. '
        'Assess fitting, loss stability, frozen probability matching, action behavior and modeled utility independently; falling loss alone is not convergence.\n\n'
        '[Contract](frozen_experiment_contract.json) · [Controls](control_validation.json) · [Sources](source_identity.json) · [Provenance](provenance.json)\n')
    runner.js(OUT/'status.json',dict(state='PREPARED',identity=fingerprint(contract),round_limit=500))
    print(json.dumps(dict(state='PREPARED',identity=fingerprint(contract),parameters=11273)),flush=True)


def verify():
    c=json.loads((OUT/'frozen_experiment_contract.json').read_text())
    if c['version']!=CONTRACT or c['round_limit']!=500 or c['hidden']!=[128,64] or c['input']!='NORMALIZED_ONLY':raise ValueError('E7 boundary')
    if runner.sha(OUT/'source_identity.json')!=c['source_identity_sha256']:raise ValueError('E7 source manifest')
    for path,h in json.loads((OUT/'source_identity.json').read_text())['hashes'].items():
        if runner.sha(ROOT/path)!=h:raise ValueError('SOURCE_MISMATCH '+path)
    base=json.loads((B/'scientific_contract.json').read_text())
    for k,v in base.items():
        if k not in ['version','hidden','source_identity_sha256'] and c[k]!=v:raise ValueError('Unmatched field '+k)
    return c,fingerprint(c)

def guards(c,start):
    with destination(OUT):return runner.guards(c,start)

def compare(out,history):
    """Same export path exercised by pilot; pilot is explicitly not a500-round result."""
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    figdir=out/'figures';figdir.mkdir(exist_ok=True)
    e1=pd.read_csv(B/'aggregation_history.csv');e7=pd.DataFrame(history)
    fig,ax=plt.subplots(figsize=(9,4));ax.plot(e1['round'],e1.mean_local_ce,label='E1 normalized')
    ax.plot(e7['round'],e7.mean_local_ce,label='E7 normalized128–64'+(' technical pilot' if len(history)!=500 else ''))
    ax.set(xlabel='Actual FedAvg communication round',ylabel='Mean pre-update client-local Eq.(19) CE (nats)',title='Raw unsmoothed losses; declining loss alone is not convergence');ax.legend()
    fig.tight_layout();fig.savefig(figdir/'e1_e7_raw_equation19.png',dpi=150);plt.close(fig)
    rows=[]
    for arm,path in [('E1',E1),('E4',control.OUT),('E7',out)]:
        metrics=pd.read_csv(path/'evaluation_metrics.csv');u=pd.read_csv(path/'preference_utility_summary.csv')
        for r in metrics.to_dict('records'):
            v=dict(arm=arm,**r);group=u.loc[u.group==r['population']]
            if len(group):v.update(group.iloc[0].drop('group').to_dict())
            rows.append(v)
    runner.csv(out/'comparison_e1_e4_e7.csv',rows)
    for metric in ['euclidean_distance','policy_expected_u1','policy_greedy_u1']:
        fig,ax=plt.subplots(figsize=(7,4));groups=['H05','H10','H15','MIXED'];xx=np.arange(4)
        for shift,arm in [(-.2,'E1'),(.2,'E7')]:
            vals=[next(r[metric] for r in rows if r['arm']==arm and r['population']==g) for g in groups]
            ax.bar(xx+shift,vals,.4,label=arm)
        ax.set(xticks=xx,xticklabels=groups,ylabel=metric);ax.legend();fig.tight_layout();fig.savefig(figdir/(metric+'.png'),dpi=150);plt.close(fig)
    e1r=pd.read_csv(E1/'response_distributions.csv');e7r=pd.read_csv(out/'response_distributions.csv')
    if not e1r[['context','origin','group']].equals(e7r[['context','origin','group']]):raise ValueError('Unmatched evaluation populations')
    for k in range(9):np.testing.assert_array_equal(e1r[f'response_count_{k}'],e7r[f'response_count_{k}'])
    joined=e1r[['context','origin','group','euclidean_distance']].rename(columns={'euclidean_distance':'E1_distance'})
    joined['E7_distance']=e7r.euclidean_distance;runner.csv(out/'per_state_distance_comparison.csv',joined.to_dict('records'))
    fig,axes=plt.subplots(2,2,figsize=(11,7))
    for ax,group in zip(axes.ravel(),['H05','H10','H15','MIXED']):
        a=e1r[e1r.group==group];b=e7r[e7r.group==group];ix=np.arange(9)
        ax.bar(ix-.25,[a[f'predicted_{k}'].mean() for k in ix],.25,label='E1 model')
        ax.bar(ix,[b[f'predicted_{k}'].mean() for k in ix],.25,label='E7 model')
        ax.bar(ix+.25,[b[f'empirical_{k}'].mean() for k in ix],.25,label='Raw utility responses')
        ax.set(title=group,xticks=ix,xticklabels=ACTIONS,ylabel='Mean probability');ax.legend(fontsize=7)
    fig.tight_layout();fig.savefig(figdir/'nine_action_distributions.png',dpi=150);plt.close(fig)
    selected=e7r[e7r.context.isin([0,3692,7383])]
    runner.csv(out/'genuine_response_examples.csv',selected.to_dict('records'))
    runner.csv(out/'stay_move_comparison.csv',[dict(arm=r['arm'],population=r['population'],stay=r['stay_fraction'],move=1-r['stay_fraction']) for r in rows])
    runner.csv(out/'client_loss_variation.csv',pd.DataFrame(history)[['round','mean_local_ce','std_local_ce']].to_dict('records'))
    quantiles=[]
    for arm,frame in [('E1',e1r),('E7',e7r)]:
        for group,g in frame.groupby('group'):
            quantiles.append(dict(arm=arm,group=group,mean=g.euclidean_distance.mean(),
                **{f'p{p}':g.euclidean_distance.quantile(p/100) for p in [0,25,50,75,95,100]}))
    runner.csv(out/'distance_distribution_summary.csv',quantiles)
    fig,axes=plt.subplots(2,2,figsize=(10,7))
    for ax,group in zip(axes.ravel(),['H05','H10','H15','MIXED']):
        for arm,frame in [('E1',e1r),('E7',e7r)]:
            ax.hist(frame.loc[frame.group==group,'euclidean_distance'],bins=np.linspace(0,2**.5,31),histtype='step',label=arm)
        ax.set(title=group,xlabel='Euclidean distribution distance',ylabel='Common test contexts');ax.legend()
    fig.tight_layout();fig.savefig(figdir/'distance_distributions.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4))
    for arm,frame in [('E1',e1),('E7',e7)]:ax.plot(frame['round'],frame.std_local_ce,label=arm)
    ax.set(xlabel='Actual FedAvg round',ylabel='Across-client standard deviation of local CE');ax.legend()
    fig.tight_layout();fig.savefig(figdir/'client_loss_variation.png',dpi=150);plt.close(fig)
    return rows

def evaluate(learner,c,identity,history,out,start):
    out.mkdir(parents=True,exist_ok=True)
    before=hashlib.sha256(pickle.dumps(learner.state(),5)).hexdigest()
    x,y,m,dev=inputs();rows=[];confusions=[];responses=[]
    z=learner.logits(x.reshape(-1,18));r,cm,*_=logit_metrics(z,y.ravel(),m.reshape(-1,9));rows.append(dict(population='TRAIN',**r))
    confusions.extend(dict(population='TRAIN',teacher=a,predicted=b,count=float(cm[a,b])) for a in range(9) for b in range(9))
    np.savez_compressed(out/'training_outputs.npz',logits=z,labels=y.ravel(),masks=m.reshape(-1,9))
    z=learner.logits(dev['x']);ys=dev['y'];m=dev['masks']
    for group,col in [('H05',0),('H10',1),('H15',2),('MIXED',None)]:
        if col is None:r,cm,*_=logit_metrics(np.repeat(z,3,0),ys.ravel(),np.repeat(m,3,0),np.tile([.5,.25,.25],len(z)))
        else:r,cm,*_=logit_metrics(z,ys[:,col],m)
        rows.append(dict(population=group,**r));confusions.extend(dict(population=group,teacher=a,predicted=b,count=float(cm[a,b])) for a in range(9) for b in range(9))
    _,_,_,_,p,_=logit_metrics(z,ys[:,1],m)
    populations={'H05':np.full(1000,.5),'H10':np.ones(1000),'H15':np.full(1000,1.5),'MIXED':preference_population(42)}
    for j,raw in enumerate(dev['raw']):
        if j%256==0:guards(c,start)
        for group,prefs in populations.items():
            counts,empirical,labels,u=response_distribution(raw,m[j],prefs*c['Pbase']);finite=np.where(m[j],u,0.)
            row=dict(context=j,timestamp=str(dev['times'][j]),origin=int(dev['origins'][j]),group=group,responses=1000,
                euclidean_distance=float(np.linalg.norm(p[j]-empirical)),teacher_mean_u1=float(np.mean(u[np.arange(1000),labels])),
                policy_expected_u1=float(np.mean(finite@p[j])),policy_greedy_u1=float(np.mean(u[:,p[j].argmax()])))
            row.update({f'predicted_{k}':float(p[j,k]) for k in range(9)})
            row.update({f'empirical_{k}':float(empirical[k]) for k in range(9)})
            row.update({f'response_count_{k}':int(counts[k]) for k in range(9)});responses.append(row)
    if before!=hashlib.sha256(pickle.dumps(learner.state(),5)).hexdigest():raise ValueError('Frozen evaluation mutated learner')
    runner.csv(out/'evaluation_metrics.csv',rows);runner.csv(out/'action_confusion.csv',confusions);runner.csv(out/'response_distributions.csv',responses)
    f=pd.DataFrame(responses);summary=f.groupby('group')[['euclidean_distance','teacher_mean_u1','policy_expected_u1','policy_greedy_u1']].mean().reset_index()
    runner.csv(out/'preference_utility_summary.csv',summary.to_dict('records'))
    np.savez_compressed(out/'development_outputs.npz',logits=z,probabilities=p,labels=ys,masks=m)
    independent=recovery.validate_outputs(out,dev)
    comparisons=compare(out,history)
    (out/'scientific_comparison.md').write_text('# E1/E4/E7 matched comparison\n\n'+('Technical pilot only; E7 is not a completed campaign.\n\n' if len(history)!=500 else 'E7 completed500 actual rounds.\n\n')+'Exact metrics are in comparison_e1_e4_e7.csv. Training fit and client-loss variation must be distinguished from frozen probability matching, classwise actions and modeled U1. Homogeneous and mixed utility response counts are computed from identical raw statistics and private preferences independently of network outputs. No convergence or observed-satisfaction claim is implied. E4 differs in quantization; only E1 versus E7 isolates hidden-layer capacity.\n')
    for source,target in [('evaluation_metrics.csv','frozen_evaluation.csv'),('preference_utility_summary.csv','preference_utility.csv')]:
        shutil.copyfile(out/source,out/target)
    runner.csv(out/'training_metrics.csv',[r for r in rows if r['population']=='TRAIN'])
    runner.csv(out/'training_history.csv',history)
    artifacts=[out/'scientific_comparison.md']+list(out.glob('*.csv'))+list(out.glob('*.npz'))+list((out/'figures').glob('*.png'))
    if len(history)!=learner.federation_rounds or learner.optimizer_updates!=1000*len(history):raise ValueError('Round/update accounting')
    runner.js(out/'resource_observations.json',dict(**guards(c,start),elapsed_seconds=time.monotonic()-start,parameters=11273,baseline_parameters=3593))
    artifacts.append(out/'resource_observations.json')
    verify();guards(c,start)
    return dict(status='COMPLETE' if len(history)==500 else 'TECHNICAL_PILOT_COMPLETE',identity=identity,rounds=len(history),
        optimizer_updates=learner.optimizer_updates,evaluation_updates=0,frozen_state_unchanged=True,development_contexts=7384,presentations=learner.optimizer_updates*64,
        parameters=11273,resources=guards(c,start),elapsed_seconds=time.monotonic()-start,
        protected_data_access=False,privacy='NONPRIVATE',independent_validation=independent,
        artifacts={runner.rel(p):runner.sha(p) for p in artifacts},comparisons=comparisons)

def pilot():
    c,identity=verify();start=time.monotonic();p=OUT/'pilot'
    if p.exists():raise ValueError('Do not repeat technical pilot')
    p.mkdir(mode=0o700);x,y,m,_=inputs();a=FixedMemoryLearner(identity,hidden=(128,64))
    initial=hashlib.sha256(pickle.dumps(a.global_weights,5)).hexdigest()
    fresh=FixedMemoryLearner(identity,hidden=(128,64))
    if initial!=hashlib.sha256(pickle.dumps(fresh.global_weights,5)).hexdigest():raise ValueError('E7 initialization nondeterministic')
    if a.model.count_params()!=11273:raise ValueError('E7 parameter count')
    del fresh
    t=time.monotonic();r,clients,idx=a.train_round(x,y,m);duration=time.monotonic()-t
    runner.commit(p/'checkpoints',identity,a,r,clients,idx,[r])
    b=FixedMemoryLearner(identity,hidden=(128,64));runner.restore(p/'checkpoints',identity,b)
    r2,ca,ia=a.train_round(x,y,m);rb,cb,ib=b.train_round(x,y,m)
    if r2!=rb or ca!=cb or not np.array_equal(ia,ib):raise ValueError('Pilot recovery mismatch')
    for aa,bb in zip(a.global_weights,b.global_weights):np.testing.assert_array_equal(aa,bb)
    for client in a.optimizers:
        for aa,bb in zip(a.optimizers[client],b.optimizers[client]):np.testing.assert_array_equal(aa,bb)
    runner.csv(p/'client_variation.csv',clients)
    result=evaluate(a,c,identity,[r,r2],p/'evaluation',start)
    runner.js(p/'evaluation/final_validation.json',result)
    guards(c,start)
    if duration*500>c['maximum_worker_seconds']*.9:raise ValueError('Runtime guard estimate')
    runner.js(OUT/'pilot_validation.json',dict(status='PASS',identity=identity,initial_weights_sha256=initial,
        independent_rounds=2,resumed_rounds=1,total_technical_local_updates=3000,exact_resume=True,
        full_clients=1000,finite_gradients=True,full_export_validation=True,evaluation_contexts=7384,
        architecture=[18,128,64,9],parameter_count=11273,first_round_seconds=duration,estimated_500_round_seconds=duration*500,resources=guards(c,start),
        evaluation_manifest_sha256=runner.sha(p/'evaluation/final_validation.json')))
    print(json.dumps(dict(status='PILOT_PASS',exact_resume=True,contexts=7384,first_round_seconds=duration)),flush=True)

def worker(resume=False):
    with Ownership(OUT/'worker.lock'):
        start=time.monotonic()
        try:
            c,identity=verify();guards(c,start);learner=FixedMemoryLearner(identity,hidden=(128,64));history=[]
            pointer=OUT/'checkpoints/current.json'
            if resume:
                if not pointer.exists():raise ValueError('No validated checkpoint; never restart silently')
                payload=runner.restore(OUT/'checkpoints',identity,learner);history=payload['history']
                with destination(OUT):runner.write_round(payload)
            else:
                if pointer.exists():raise ValueError('Existing checkpoint; explicit recovery required')
                initial=hashlib.sha256(pickle.dumps(learner.global_weights,5)).hexdigest()
                if initial!=json.loads((OUT/'pilot_validation.json').read_text())['initial_weights_sha256']:raise ValueError('Initial weights')
                runner.js(OUT/'initialization.json',dict(identity=identity,weights_sha256=initial,fresh=True,seed=42))
                runner.commit(OUT/'checkpoints',identity,learner,None,[],np.empty((0,0),int),[])
            runner.js(OUT/'status.json',dict(state='RUNNING',pid=os.getpid(),identity=identity,committed_round=learner.federation_rounds,hard_stop=500))
            runner.js(OUT/'startup_ready.json',dict(pid=os.getpid(),identity=identity,committed_round=learner.federation_rounds))
            x,y,m,_=inputs()
            while learner.federation_rounds<500:
                guards(c,start);r,clients,idx=learner.train_round(x,y,m)
                r['timestamp_utc']=pd.Timestamp.now(tz='UTC').isoformat();r['checkpoint_generation']=f"round_{r['round']:04d}"
                history.append(r);receipt=runner.commit(OUT/'checkpoints',identity,learner,r,clients,idx,history)
                with destination(OUT):runner.write_round(dict(identity=identity,record=r,clients=clients,indices=idx,history=history))
                runner.csv(OUT/'training_history.csv',history)
                runner.js(OUT/'status.json',dict(state='RUNNING',pid=os.getpid(),identity=identity,committed_round=learner.federation_rounds,checkpoint=receipt,hard_stop=500))
                print(json.dumps(r,allow_nan=False),flush=True)
            runner.js(OUT/'status.json',dict(state='EVALUATING',pid=os.getpid(),identity=identity,committed_round=500))
            if len(list((OUT/'rounds').glob('round_*.json.gz')))!=500:raise ValueError('Missing committed round evidence')
            result=evaluate(learner,c,identity,history,OUT,start)
            if result['status']!='COMPLETE':raise ValueError('Incomplete arm')
            result['checkpoint']=json.loads(pointer.read_text());result['checkpoint_sha256_verified']=runner.sha(OUT/'checkpoints'/result['checkpoint']['file'])==result['checkpoint']['sha256']
            if not result['checkpoint_sha256_verified']:raise ValueError('Final checkpoint mismatch')
            with (OUT/'README.md').open('a') as f:
                f.write('\n## Completed comparison\n\n500 actual E7 rounds. E1 remains unchanged. Local fitting, probability matching and modeled utility must be assessed separately; no convergence claim follows from loss alone.\n\n')
                for name in ['training_history.csv','frozen_evaluation.csv','response_distributions.csv','preference_utility.csv','comparison_e1_e4_e7.csv','per_state_distance_comparison.csv','classwise_metrics.csv','stay_move_comparison.csv','final_validation.json']:
                    f.write(f'- [{name}]({name})\n')
                for fig in sorted((OUT/'figures').glob('*.png')):f.write(f'\n![{fig.stem}](figures/{fig.name})\n')
            runner.js(OUT/'final_validation.json',result)
            runner.js(OUT/'status.json',dict(state='COMPLETE',pid=os.getpid(),identity=identity,committed_round=500,final_validation=runner.rel(OUT/'final_validation.json')))
        except BaseException as e:
            failure=dict(state='FAILED',pid=os.getpid(),exception=type(e).__name__,message=str(e),traceback=traceback.format_exc(),checkpoint=runner.rel(OUT/'checkpoints/current.json'))
            runner.js(OUT/'failure.json',failure);runner.js(OUT/'status.json',failure);print(failure['traceback'],file=sys.stderr,flush=True);raise

def launch():
    with Ownership(OUT/'launch.lock'):
        c,identity=verify();guards(c,time.monotonic())
        for name in ['pilot_validation.json','test_validation.json']:
            if json.loads((OUT/name).read_text())['status']!='PASS':raise ValueError('Missing validation: '+name)
        if (OUT/'launch.json').exists() or (OUT/'checkpoints/current.json').exists():raise ValueError('Already launched; never duplicate')
        with Ownership(OUT/'worker.lock'):pass
        env=os.environ.copy();env.update(PYTHONDONTWRITEBYTECODE='1',MPLCONFIGDIR='/private/tmp/recording17_mpl',TF_CPP_MIN_LOG_LEVEL='2',TF_NUM_INTEROP_THREADS='1',TF_NUM_INTRAOP_THREADS='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
        with (OUT/'execution.log').open('ab') as log,(OUT/'error.log').open('ab') as err:
            p=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),'worker'],cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=err,start_new_session=True,close_fds=True,env=env)
        caffeinate=subprocess.Popen(['/usr/bin/caffeinate','-i','-w',str(p.pid)],stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,start_new_session=True).pid
        receipt=dict(pid=p.pid,caffeinate_pid=caffeinate,identity=identity,run=str(OUT),status=str(OUT/'status.json'),log=str(OUT/'execution.log'),error=str(OUT/'error.log'),round_limit=500)
        runner.js(OUT/'launch.json',receipt);deadline=time.monotonic()+45
        while time.monotonic()<deadline:
            if p.poll() is not None:raise RuntimeError('Worker exited; inspect error.log, do not duplicate')
            if (OUT/'startup_ready.json').exists():
                ready=json.loads((OUT/'startup_ready.json').read_text())
                if ready['pid']!=p.pid or ready['identity']!=identity:raise ValueError('Startup identity mismatch')
                receipt['startup_confirmed']=True;runner.js(OUT/'launch.json',receipt);print(json.dumps(receipt),flush=True);return
            time.sleep(.25)
        raise RuntimeError('Startup unconfirmed; existing process left untouched')

if __name__=='__main__':
    os.chdir(ROOT);os.umask(0o077)
    import argparse
    p=argparse.ArgumentParser();p.add_argument('command',choices=['prepare','pilot','worker','launch']);p.add_argument('--resume',action='store_true');a=p.parse_args()
    {'prepare':prepare,'pilot':pilot,'worker':lambda:worker(a.resume),'launch':launch}[a.command]()
