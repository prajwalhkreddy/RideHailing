"""One matched E4 arm, bounded pilot, detached execution and automatic comparison."""
from pathlib import Path
import os,sys,json,hashlib,pickle,gzip,time,traceback,contextlib,subprocess,shutil
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
from scripts import recover_recording17_evaluation as recovery
from src.routing_study.recording17_quantization import NormalizedMidpoints,CONTRACT
from src.routing_study.recording17_recovery import load_safe_archive
from src.routing_study.recording17 import FixedMemoryLearner,response_distribution,preference_population,logit_metrics
from src.routing_study.core import fingerprint,ACTIONS
from src.routing_study.checkpoint import Ownership,atomic

runner=recovery.runner;B=recovery.B
OUT=B/'e4_normalized_quantized_10bin_v1'
DEV=recovery.R/'inputs/development_contexts.npz'
E1=recovery.R/'attempt_001'

@contextlib.contextmanager
def destination(path):
    old=runner.OUT;runner.OUT=Path(path)
    try:yield
    finally:runner.OUT=old

def baseline():
    c,identity,receipt,payload=recovery.checked_checkpoint()
    final=json.loads((B/'final_validation.json').read_text())
    if (final['status']!='COMPLETE' or final['identity']!=identity or final['rounds']!=500
            or final['optimizer_updates']!=500000 or final['checkpoint']!=receipt
            or not final['original_partial_training_logits_exact']):raise ValueError('Invalid E1 completion')
    pre=json.loads((recovery.R/'preflight_validation.json').read_text());recovery.verify_preservation(pre)
    for p,h in final['artifacts'].items():
        if runner.sha(ROOT/p)!=h:raise ValueError('E1 output mismatch: '+p)
    if runner.sha(DEV)!=final['timestamp_protocol']['corrected_sha256']:raise ValueError('Safe timestamp mismatch')
    data=load_safe_archive(DEV)
    metrics=pd.read_csv(E1/'evaluation_metrics.csv')
    if len(metrics)!=5 or not np.isfinite(metrics.select_dtypes('number')).all().all():raise ValueError('E1 metrics')
    return c,identity,receipt,payload,pre,final,data

def inputs():
    with np.load(B/'inputs/training_memory.npz',allow_pickle=False) as f:
        y=f['y'];m=f['masks']
    with np.load(OUT/'inputs/quantized_states.npz',allow_pickle=False) as f:
        x=f['training_x'];dx=f['development_x']
    dev=load_safe_archive(DEV);dev['x']=dx
    return x,y,m,dev

def prepare():
    if OUT.exists():raise ValueError('Refuse to overwrite E4')
    c,identity,receipt,payload,pre,final,dev=baseline()
    round_hashes,_=recovery.check_rounds(payload,identity)
    with np.load(B/'inputs/training_memory.npz',allow_pickle=False) as f:
        x=f['x'];raw=f['raw'];prefs=f['preference_multipliers'];pmin=f['pmin']
        np.testing.assert_array_equal(prefs,preference_population(42));np.testing.assert_array_equal(pmin,prefs*c['Pbase'])
        # Teachers, utilities, masks and all private fields remain referenced, never rewritten.
        reference_hashes={k:hashlib.sha256(f[k].tobytes()).hexdigest() for k in
            ['raw','utilities','y','masks','geographic_masks','origins','grids','pmin','preference_multipliers','times']}
    present=np.isfinite(raw).reshape(x.shape)
    q=NormalizedMidpoints.fit(x,present);qx,_,train_diag=q.apply(x,present)
    dx,_,dev_diag=q.apply(dev['x'],np.isfinite(dev['raw']).reshape(dev['x'].shape))
    OUT.mkdir(mode=0o700);(OUT/'inputs').mkdir(mode=0o700);(OUT/'checkpoints').mkdir(mode=0o700)
    (OUT/'rounds').mkdir(mode=0o700);(OUT/'per_client_losses').symlink_to('rounds',target_is_directory=True)
    import io
    buffer=io.BytesIO();np.savez_compressed(buffer,training_x=qx,development_x=dx)
    atomic(OUT/'inputs/quantized_states.npz',buffer.getvalue())
    runner.js(OUT/'quantization_bounds.json',dict(**q.state(),normalization_sha256=runner.sha(B/'normalization_bounds.json'),
        training_population_sha256=runner.sha(B/'inputs/training_memory.npz'),fit_population=192000))
    runner.csv(OUT/'quantization_diagnostics.csv',[dict(population=pop,**r) for pop,rows in [('TRAIN',train_diag),('DEVELOPMENT',dev_diag)] for r in rows])
    hashes={**pre['source_hashes'],**pre['code_hashes'],**round_hashes,**final['artifacts']}
    for p in [B/'final_validation.json',B/'initialization.json',B/'normalization_bounds.json',B/'geometry_decision.json',
              DEV,OUT/'quantization_bounds.json',OUT/'inputs/quantized_states.npz',OUT/'quantization_diagnostics.csv',
              Path(__file__),ROOT/'src/routing_study/recording17_quantization.py',ROOT/'tests/test_recording17_e4.py']:
        hashes[runner.rel(p)]=runner.sha(p)
    runner.js(OUT/'source_identity.json',dict(hashes=hashes,baseline_identity=identity,baseline_checkpoint=receipt,
        scientific_array_hashes=reference_hashes,source_contexts=192000,development_contexts=7384,protected_data_access=False))
    e4=dict(c,version=CONTRACT,input='NORMALIZED_QUANTIZED_10BIN',source_identity_sha256=runner.sha(OUT/'source_identity.json'),
        baseline_identity=identity,quantization_bounds_sha256=runner.sha(OUT/'quantization_bounds.json'),
        sigma_floor=1e-6,only_scientific_change='Ten-bin midpoint quantization of training-fitted normalized public features',
        higher_hop='BLOCKED; no offsets authorized',indexing='STAY,N,NE,E,SE,S,SW,W,NW; preserve E1 ties',
        source_indexing_limitation='Master left-first differs; alternate tie priority changes5720 historical labels; no remapping')
    runner.js(OUT/'frozen_experiment_contract.json',e4)
    runner.js(OUT/'provenance.json',dict(identity=fingerprint(e4),baseline_identity=identity,source_identity_sha256=e4['source_identity_sha256'],
        baseline_preserved=True,matched_fields=[k for k in c if k not in ['version','input','source_identity_sha256']],
        safe_development_archive=runner.rel(DEV),normalization='Exact E1; no development fitting',
        empirical_responses='Private raw U1 argmax counts, never model decisions'))
    (OUT/'README.md').write_text('# Recording 17 E4 normalized-plus-quantized 18D — v1\n\nOne matched NONPRIVATE arm. E1 is complete and preserved. Only normalized public input features change: ten midpoint bins fitted on supported training values; float64 edges and arithmetic, float32 inputs. Labels, raw U1, masks, preferences, seed42,64–32–9,Adam0.001,persistent moments,batch64,1000clients and500rounds match E1.\n\nMissing observations stay masked/zero-encoded; ranges exclude them. Under/overflow saturates to edge-bin midpoint and is counted separately from normalization values above one. Exact maximum uses last bin; constants stay constant. No development refit.\n\nNorth-first actions/ties retained. Master left-first discrepancy and5720 affected labels remain documented;36D/54D blocked. No DP,capacity,DQN or MD3 arms. Completed-trip information availability remains a research assumption. U1 is modeled price utility, not observed satisfaction. Falling loss alone is not convergence.\n\n[Contract](frozen_experiment_contract.json) · [Bounds](quantization_bounds.json) · [Quantization diagnostics](quantization_diagnostics.csv) · [Sources](source_identity.json) · [Provenance](provenance.json)\n')
    runner.js(OUT/'status.json',dict(state='PREPARED',identity=fingerprint(e4),round_limit=500))
    print(json.dumps(dict(state='PREPARED',identity=fingerprint(e4),E1=identity)),flush=True)

def verify():
    c=json.loads((OUT/'frozen_experiment_contract.json').read_text())
    if c['version']!=CONTRACT or c['round_limit']!=500 or c['hidden']!=[64,32] or c['input']!='NORMALIZED_QUANTIZED_10BIN':raise ValueError('E4 boundary')
    if runner.sha(OUT/'source_identity.json')!=c['source_identity_sha256']:raise ValueError('E4 source manifest')
    for p,h in json.loads((OUT/'source_identity.json').read_text())['hashes'].items():
        if runner.sha(ROOT/p)!=h:raise ValueError('SOURCE_MISMATCH '+p)
    baseline_c=json.loads((B/'scientific_contract.json').read_text())
    for k,v in baseline_c.items():
        if k not in ['version','input','source_identity_sha256'] and c[k]!=v:raise ValueError('Unmatched field '+k)
    return c,fingerprint(c)

def guards(c,start):
    with destination(OUT):return runner.guards(c,start)

def compare(out,history):
    """Same export path exercised by pilot; pilot is explicitly not a500-round result."""
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    figdir=out/'figures';figdir.mkdir(exist_ok=True)
    e1=pd.read_csv(B/'aggregation_history.csv');e4=pd.DataFrame(history)
    fig,ax=plt.subplots(figsize=(9,4));ax.plot(e1['round'],e1.mean_local_ce,label='E1 normalized')
    ax.plot(e4['round'],e4.mean_local_ce,label='E4 quantized'+(' technical pilot' if len(history)!=500 else ''))
    ax.set(xlabel='Actual FedAvg communication round',ylabel='Mean pre-update client-local Eq.(19) CE (nats)',title='Raw unsmoothed losses; declining loss alone is not convergence');ax.legend()
    fig.tight_layout();fig.savefig(figdir/'e1_e4_raw_equation19.png',dpi=150);plt.close(fig)
    rows=[]
    for arm,path in [('E1',E1),('E4',out)]:
        metrics=pd.read_csv(path/'evaluation_metrics.csv');u=pd.read_csv(path/'preference_utility_summary.csv')
        for r in metrics.to_dict('records'):
            v=dict(arm=arm,**r);group=u.loc[u.group==r['population']]
            if len(group):v.update(group.iloc[0].drop('group').to_dict())
            rows.append(v)
    runner.csv(out/'comparison_e1_e4.csv',rows)
    for metric in ['euclidean_distance','policy_expected_u1','policy_greedy_u1']:
        fig,ax=plt.subplots(figsize=(7,4));groups=['H05','H10','H15','MIXED'];xx=np.arange(4)
        for shift,arm in [(-.2,'E1'),(.2,'E4')]:
            vals=[next(r[metric] for r in rows if r['arm']==arm and r['population']==g) for g in groups]
            ax.bar(xx+shift,vals,.4,label=arm)
        ax.set(xticks=xx,xticklabels=groups,ylabel=metric);ax.legend();fig.tight_layout();fig.savefig(figdir/(metric+'.png'),dpi=150);plt.close(fig)
    e1r=pd.read_csv(E1/'response_distributions.csv');e4r=pd.read_csv(out/'response_distributions.csv')
    if not e1r[['context','origin','group']].equals(e4r[['context','origin','group']]):raise ValueError('Unmatched evaluation populations')
    for k in range(9):np.testing.assert_array_equal(e1r[f'response_count_{k}'],e4r[f'response_count_{k}'])
    joined=e1r[['context','origin','group','euclidean_distance']].rename(columns={'euclidean_distance':'E1_distance'})
    joined['E4_distance']=e4r.euclidean_distance;runner.csv(out/'per_state_distance_comparison.csv',joined.to_dict('records'))
    fig,axes=plt.subplots(2,2,figsize=(11,7))
    for ax,group in zip(axes.ravel(),['H05','H10','H15','MIXED']):
        a=e1r[e1r.group==group];b=e4r[e4r.group==group];ix=np.arange(9)
        ax.bar(ix-.25,[a[f'predicted_{k}'].mean() for k in ix],.25,label='E1 model')
        ax.bar(ix,[b[f'predicted_{k}'].mean() for k in ix],.25,label='E4 model')
        ax.bar(ix+.25,[b[f'empirical_{k}'].mean() for k in ix],.25,label='Raw utility responses')
        ax.set(title=group,xticks=ix,xticklabels=ACTIONS,ylabel='Mean probability');ax.legend(fontsize=7)
    fig.tight_layout();fig.savefig(figdir/'nine_action_distributions.png',dpi=150);plt.close(fig)
    selected=e4r[e4r.context.isin([0,3692,7383])]
    runner.csv(out/'genuine_response_examples.csv',selected.to_dict('records'))
    runner.csv(out/'stay_move_comparison.csv',[dict(arm=r['arm'],population=r['population'],stay=r['stay_fraction'],move=1-r['stay_fraction']) for r in rows])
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
    for source,target in [('evaluation_metrics.csv','frozen_evaluation.csv'),('preference_utility_summary.csv','preference_utility.csv')]:
        shutil.copyfile(out/source,out/target)
    runner.csv(out/'training_metrics.csv',[r for r in rows if r['population']=='TRAIN'])
    runner.csv(out/'training_history.csv',history)
    shutil.copyfile(OUT/'quantization_diagnostics.csv',out/'quantization_diagnostics.csv') if out!=OUT else None
    artifacts=list(out.glob('*.csv'))+list(out.glob('*.npz'))+list((out/'figures').glob('*.png'))
    if len(history)!=learner.federation_rounds or learner.optimizer_updates!=1000*len(history):raise ValueError('Round/update accounting')
    verify();guards(c,start)
    return dict(status='COMPLETE' if len(history)==500 else 'TECHNICAL_PILOT_COMPLETE',identity=identity,rounds=len(history),
        optimizer_updates=learner.optimizer_updates,evaluation_updates=0,frozen_state_unchanged=True,development_contexts=7384,
        protected_data_access=False,privacy='NONPRIVATE',independent_validation=independent,
        artifacts={runner.rel(p):runner.sha(p) for p in artifacts},comparisons=comparisons)

def pilot():
    c,identity=verify();start=time.monotonic();p=OUT/'pilot'
    if p.exists():raise ValueError('Do not repeat technical pilot')
    p.mkdir(mode=0o700);x,y,m,_=inputs();a=FixedMemoryLearner(identity)
    initial=hashlib.sha256(pickle.dumps(a.global_weights,5)).hexdigest()
    if initial!=json.loads((B/'initialization.json').read_text())['weights_sha256']:raise ValueError('E1/E4 initialization mismatch')
    t=time.monotonic();r,clients,idx=a.train_round(x,y,m);duration=time.monotonic()-t
    runner.commit(p/'checkpoints',identity,a,r,clients,idx,[r])
    b=FixedMemoryLearner(identity);runner.restore(p/'checkpoints',identity,b)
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
        first_round_seconds=duration,estimated_500_round_seconds=duration*500,resources=guards(c,start),
        evaluation_manifest_sha256=runner.sha(p/'evaluation/final_validation.json')))
    print(json.dumps(dict(status='PILOT_PASS',exact_resume=True,contexts=7384,first_round_seconds=duration)),flush=True)

def worker(resume=False):
    with Ownership(OUT/'worker.lock'):
        start=time.monotonic()
        try:
            c,identity=verify();guards(c,start);learner=FixedMemoryLearner(identity);history=[]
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
                f.write('\n## Completed comparison\n\n500 actual E4 rounds. E1 remains unchanged. Local fitting, probability matching and modeled utility must be assessed separately; no convergence claim follows from loss alone.\n\n')
                for name in ['training_history.csv','frozen_evaluation.csv','response_distributions.csv','preference_utility.csv','comparison_e1_e4.csv','per_state_distance_comparison.csv','classwise_metrics.csv','stay_move_comparison.csv','final_validation.json']:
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
