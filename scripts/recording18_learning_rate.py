"""One approved inverse-round LR treatment; reuse E7 scientific machinery unchanged."""
from pathlib import Path
import os,sys,json,pickle,gzip,time,traceback,contextlib,subprocess,hashlib
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
from scripts import recording17_e7 as e7
from src.routing_study.recording18_learning_rate import ScheduledLearner,CONTRACT,SCHEDULE,DIVERGENCE_GUARDS,round_rate
from src.routing_study.recording17 import FixedMemoryLearner,preference_population
from src.routing_study.core import fingerprint
from src.routing_study.checkpoint import Ownership,encode
from src.routing_study.distribution_validation import masked_log_softmax,distribution_metrics,summarize
runner=e7.runner;REF=e7.OUT;B=e7.B
OUT=ROOT/'results_v2/routing_policy/recording_18_learning_rate_v1'
DIST=ROOT/'results_v2/routing_policy/recording_18_distribution_validation_v1'
GROUPS=['H05','H10','H15','MIXED']


def read(path):return json.loads(Path(path).read_text())
def weights_hash(learner):return hashlib.sha256(pickle.dumps(learner.global_weights,5)).hexdigest()


def prepare():
    if OUT.exists():raise ValueError('Refuse to overwrite this versioned arm')
    base,identity=e7.verify();final=read(REF/'final_validation.json');receipt=read(REF/'checkpoints/current.json')
    if (final['status']!='COMPLETE' or final['identity']!=identity or final['rounds']!=500
        or final['optimizer_updates']!=500000 or final['presentations']!=32000000
        or receipt!=final['checkpoint'] or receipt['round']!=500):raise ValueError('E7 completion/receipt')
    hashes=dict(read(REF/'source_identity.json')['hashes'])
    hashes.update(final['artifacts'])
    dist=read(DIST/'final_validation.json')
    if dist['status']!='PASS':raise ValueError('Recording18 distribution validation')
    hashes.update(read(DIST/'provenance.json')['source_sha256'])
    hashes.update({runner.rel(DIST/p):h for p,h in dist['artifacts'].items()})
    hashes[runner.rel(REF/'checkpoints'/receipt['file'])]=receipt['sha256']
    for directory in [REF,DIST]:
        for p in directory.glob('*.json'):hashes[runner.rel(p)]=runner.sha(p)
    # Every E7 batch and per-client record is frozen; no trained weights are loaded.
    hist=pd.read_csv(REF/'training_history.csv')
    if hist['round'].tolist()!=list(range(1,501)) or not (hist.participants==1000).all():raise ValueError('E7 rounds')
    probe=FixedMemoryLearner('schedule-verification',hidden=(128,64))
    if weights_hash(probe)!=read(REF/'initialization.json')['weights_sha256']:raise ValueError('Fresh E7 initialization')
    for n in range(1,501):
        path=REF/'rounds'/f'round_{n:04d}.json.gz';d=json.loads(gzip.decompress(path.read_bytes()))
        if d['identity']!=identity or d['record']['round']!=n or len(d['clients'])!=1000:raise ValueError('E7 round provenance')
        np.testing.assert_array_equal(probe.batches(1000,192),d['batch_indices'])
        if [v['client_id'] for v in d['clients']]!=list(range(1000)):raise ValueError('Client identities/order')
        if d['record']['optimizer_updates']!=n*1000:raise ValueError('E7 update budget')
        hashes[runner.rel(path)]=runner.sha(path)
    del probe
    with np.load(B/'inputs/training_memory.npz',allow_pickle=False) as f:
        arrays={k:hashlib.sha256(f[k].tobytes()).hexdigest() for k in f.files}
        if arrays!=read(REF/'source_identity.json')['scientific_array_hashes']:raise ValueError('Training population')
        if f['x'].shape!=(192,1000,18):raise ValueError('192000 original training examples')
        np.testing.assert_array_equal(f['preference_multipliers'],preference_population(42))
    _,_,_,dev=e7.inputs()
    if dev['x'].shape!=(7384,18) or not all(t.startswith('2026-02-') for t in dev['times']):raise ValueError('Development boundary')
    for path in [Path(__file__),ROOT/'src/routing_study/recording18_learning_rate.py',ROOT/'tests/test_recording18_learning_rate.py',
                 ROOT/'src/routing_study/distribution_validation.py',ROOT/'scripts/recording17_e7.py',
                 ROOT/'src/routing_study/recording17.py',ROOT/'scripts/recording17_routing_study.py']:
        hashes[runner.rel(path)]=runner.sha(path)
    for path,h in hashes.items():
        if runner.sha(ROOT/path)!=h:raise ValueError('Reference hash mismatch '+path)
    OUT.mkdir(mode=0o700);(OUT/'rounds').mkdir();(OUT/'checkpoints').mkdir()
    decision=dict(version='RECORDING18_DISTRIBUTION_EVALUATION_DECISION_V1',status='FROZEN_BY_USER_DECISION',
        primary='Mean per-context KL(q || p)',direction='utility-generated empirical responses to model',units='nats',
        weights='EQUAL_CONTEXT',contexts=7384,scenarios=GROUPS,mixed_shares=[.5,.25,.25],
        secondary=['mean context Euclidean','MSE / 9 actions','masked CE','teacher / policy-expected / greedy modeled U1'],
        supplementary='Fixed legacy Recording16 hop1 simulated occupancy, policy dependent, not observed human counts',
        occupancy_weights_sha256=runner.sha(DIST/'vehicle_context_weights.csv'),
        occupancy_matching='Exact UTC timestamp and origin grid; 52000 roster observations, 204 explicit zero contexts, no missing',
        occupancy_limitations='Older STAY-dominated policy; same spatial weights for scenarios, not preference-specific trajectories',
        zero_policy=read(DIST/'metric_definitions.json')['zero_policy'],
        identity='KL=CE-H(q) under identical weights; homogeneous one-hot KL=CE',
        aggregate_vector_distance='Not a substitute for primary mean context discrepancy',
        selection='No post-result weighting or metric changes; no significance/convergence claims from one seed')
    runner.js(OUT/'evaluation_metric_decision.json',decision)
    runner.js(OUT/'source_identity.json',dict(hashes=hashes,reference_identity=identity,reference_checkpoint=receipt,
        scientific_array_hashes=arrays,source_contexts=192000,clients=1000,development_contexts=7384,
        exact_500_round_minibatch_sequence=True,initialization_sha256=read(REF/'initialization.json')['weights_sha256'],protected_data_access=False))
    c=dict(base,version=CONTRACT,learning_rate=SCHEDULE,source_identity_sha256=runner.sha(OUT/'source_identity.json'),
        evaluation_metric_decision_sha256=runner.sha(OUT/'evaluation_metric_decision.json'),reference_E7_identity=identity,
        only_scientific_change='Constant Adam0.001 -> one common rate0.1/r at actual communication round r=1..500',
        treatment_status='One user-authorized test of a suggested schedule; not optimized or established as effective',
        initialization='Fresh identical E7 architecture and seed42; never trained reference weights',
        divergence_guards=DIVERGENCE_GUARDS,pilot='Two full-client rounds plus exact resumed round2; complete7384-context evaluation',
        divergence_guard_interpretation='Predeclared catastrophic numerical stops, not clipping or statistical convergence thresholds',
        optimizer_parameters=dict(beta_1=.9,beta_2=.999,epsilon=1e-7,weight_decay=None,amsgrad=False,clipnorm=None,clipvalue=None,global_clipnorm=None))
    runner.js(OUT/'scientific_contract.json',c)
    runner.js(OUT/'provenance.json',dict(identity=fingerprint(c),reference_E7_identity=identity,
        source_identity_sha256=runner.sha(OUT/'source_identity.json'),metric_decision_sha256=c['evaluation_metric_decision_sha256'],
        immutable_reference=runner.rel(REF),immutable_distribution_validation=runner.rel(DIST),
        changed_fields=['learning_rate'],unchanged='Architecture, raw teachers, masks, north-first ties, client identities, memories, schedules, Adam moments and equal-client averaging',
        numerical_guard_policy='Stop without tuning, clipping, replacing scientific settings or launching another arm'))
    runner.js(OUT/'preflight_validation.json',dict(status='PASS',identity=fingerprint(c),reference_identity=identity,
        source_hashes_verified=len(hashes),source_examples=192000,clients=1000,preferences=[500,250,250],
        development_contexts=7384,all500_batch_sequences_matched=True,reference_rounds=500))
    (OUT/'README.md').write_text('''# Recording 18 — E7 inverse-round learning-rate experiment v1

One NONPRIVATE arm tests the suggested Adam rate **0.1/r**, r=1..500 actual FedAvg rounds, against unchanged E7 Adam0.001. It is not an optimized rate. Fresh seed42 18D→128→64→9 initialization, raw U1 teachers, north-first masks/ties, 1000 clients (500/250/250), batch64, persistent local Adam and equal-client averaging are frozen. Historical E7 weights are never used to initialize training.

The primary metric is now **frozen mean equal-context KL(q||p), nats**, over the identical7384 February contexts, separately for H05/H10/H15/MIXED. Secondary metrics: mean context L2, MSE/9, stable masked CE and modeled U1. Legacy simulated occupancy is supplementary and policy dependent, not observed human frequency. No smoothing/clipping. KL=CE−entropy; homogeneous one-hot KL=CE.

The full-client technical pilot is separate from the campaign. Predeclared catastrophic stops: local CE>1e6, gradient norm>1e6, absolute weight>1e4, global change norm>1e4, or any nonfinite scientific value. These engineering limits do not define convergence. No gradient clipping or automatic tuning is permitted. Existing guards remain:5GiB free disk,6GiB RSS,4GiB output,24h worker limit; current and previous atomic checkpoints retained.

[Metric decision](evaluation_metric_decision.json) · [Scientific contract](scientific_contract.json) · [Source identity](source_identity.json) · [Preflight](preflight_validation.json) · [Provenance](provenance.json)

Execution ends at500 actual aggregations,500000 local updates,32000000 presentations; automatic frozen evaluation and reference comparison follow. Recover only explicitly from a validated checkpoint, never silently restart. Scientific fit, probability matching, utility and loss stability are separate findings. Homogeneous groups are evaluations of the mixed-trained network. Teacher responses are modeled utility choices, not human observations.

North-first action order and the known left-first discrepancy (5720 historical tie labels), higher-hop geometry blockers, historical population SD versus master EWMA absolute deviation, and unapproved smoothing changes remain unchanged. No DP, Z, protected March labels or integrated MD3 changes.
''')
    runner.js(OUT/'status.json',dict(state='PREPARED',identity=fingerprint(c),round_limit=500))
    print(json.dumps({'state':'PREPARED','identity':fingerprint(c),'reference':identity,'hashes':len(hashes)}),flush=True)


def verify():
    c=read(OUT/'scientific_contract.json')
    if c['version']!=CONTRACT or c['learning_rate']!=SCHEDULE or c['divergence_guards']!=DIVERGENCE_GUARDS:raise ValueError('Schedule identity')
    for name,key in [('source_identity.json','source_identity_sha256'),('evaluation_metric_decision.json','evaluation_metric_decision_sha256')]:
        if runner.sha(OUT/name)!=c[key]:raise ValueError('Manifest identity '+name)
    for path,h in read(OUT/'source_identity.json')['hashes'].items():
        if runner.sha(ROOT/path)!=h:raise ValueError('SOURCE_MISMATCH '+path)
    base=read(REF/'frozen_experiment_contract.json')
    changed={'version','learning_rate','source_identity_sha256','only_scientific_change','initialization'}
    for k,v in base.items():
        if k not in changed and c[k]!=v:raise ValueError('Changed scientific field '+k)
    return c,fingerprint(c)


@contextlib.contextmanager
def bound_evaluation():
    # Redirect only this process's reporting paths; old source and files untouched.
    old=(e7.OUT,e7.verify,e7.compare)
    e7.OUT=OUT;e7.verify=verify;e7.compare=compare
    try:yield
    finally:e7.OUT,e7.verify,e7.compare=old


def guards(c,start):
    with e7.destination(OUT):return runner.guards(c,start)


def compare(out,history):
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    figures=out/'figures';figures.mkdir(exist_ok=True)
    result=[];per=[];utility=[]
    dev=e7.inputs()[3]
    w=pd.read_csv(DIST/'vehicle_context_weights.csv')
    weight_column='vehicle_count' if 'vehicle_count' in w else 'historical_vehicle_count'
    weights=w[weight_column].to_numpy()
    reference_responses=pd.read_csv(REF/'response_distributions.csv')
    for arm,path in [('E7_REFERENCE',REF),('E7_INVERSE_ROUND',out)]:
        responses=pd.read_csv(path/'response_distributions.csv')
        if not responses[['context','timestamp','origin','group']].equals(reference_responses[['context','timestamp','origin','group']]):raise ValueError('Response context mismatch')
        with np.load(path/'development_outputs.npz',allow_pickle=False) as z:
            np.testing.assert_array_equal(z['labels'],dev['y']);np.testing.assert_array_equal(z['masks'],dev['masks'])
            lp=masked_log_softmax(z['logits'],z['masks']);np.testing.assert_allclose(np.exp(lp),z['probabilities'],atol=1e-12,rtol=0)
        metrics=pd.read_csv(path/'evaluation_metrics.csv').set_index('population')
        for group in GROUPS:
            f=responses[responses.group==group].sort_values('context');ref=reference_responses[reference_responses.group==group].sort_values('context')
            q=f[[f'empirical_{i}' for i in range(9)]].to_numpy()
            np.testing.assert_array_equal(q,ref[[f'empirical_{i}' for i in range(9)]].to_numpy())
            counts=f[[f'response_count_{i}' for i in range(9)]].to_numpy();np.testing.assert_array_equal(counts.sum(1),1000)
            np.testing.assert_array_equal(q,counts/1000)
            d=distribution_metrics(q,lp,dev['masks'])
            if not all(np.isfinite(a).all() for a in d.values()):raise FloatingPointError('Nonfinite distribution metrics')
            np.testing.assert_allclose(d['euclidean'],f.euclidean_distance,atol=1e-12,rtol=0)
            np.testing.assert_allclose(d['cross_entropy'].mean(),metrics.loc[group,'masked_ce'],atol=1e-10,rtol=0)
            if group!='MIXED':np.testing.assert_array_equal(d['kl_q_p'],d['cross_entropy'])
            for weighting,ww in [('EQUAL_CONTEXT',None),('LEGACY_RECORDING16_HOP1_VEHICLE_FREQUENCY',weights)]:
                vals=summarize(q,lp,dev['masks'],ww)
                if abs(vals['kl_q_p']-(vals['cross_entropy']-vals['response_entropy']))>1e-12:raise ValueError('KL identity')
                if arm=='E7_REFERENCE':
                    old=pd.read_csv(DIST/'preference_group_comparison.csv')
                    r=old[(old.arm=='E7')&(old.scenario==group)&(old.weighting==weighting)].iloc[0]
                    for k in ['kl_q_p','cross_entropy','euclidean','mse_per_action','aggregate_euclidean']:
                        np.testing.assert_allclose(vals[k],r[k],atol=1e-12,rtol=0)
                result.append(dict(arm=arm,scenario=group,weighting=weighting,**vals))
            per.extend(dict(arm=arm,scenario=group,context=int(i),**{k:float(v[i]) for k,v in d.items()}) for i in range(len(q)))
            utility.append(dict(arm=arm,scenario=group,**f[['teacher_mean_u1','policy_expected_u1','policy_greedy_u1']].mean().to_dict()))
    runner.csv(out/'kl_comparison.csv',result);runner.csv(out/'per_context_distribution_comparison.csv',per)
    runner.csv(out/'preference_utility_comparison.csv',utility)
    action=[]
    for arm,path in [('E7_REFERENCE',REF),('E7_INVERSE_ROUND',out)]:
        action.extend(dict(arm=arm,**r) for r in pd.read_csv(path/'evaluation_metrics.csv').to_dict('records'))
    runner.csv(out/'action_metric_comparison.csv',action)
    reference=pd.read_csv(REF/'training_history.csv');new=pd.DataFrame(history)
    fig,axes=plt.subplots(3,1,figsize=(10,10),constrained_layout=True)
    for name,f in [('E7 constant0.001',reference),('Inverse-round0.1/r'+(' pilot' if len(new)<500 else ''),new)]:
        axes[0].plot(f['round'],f.mean_local_ce,label=name)
        axes[1].plot(f['round'],f.std_local_ce,label=name)
        rates=f.learning_rate if 'learning_rate' in f else np.full(len(f),.001)
        axes[2].plot(f['round'],rates,label=name)
    for ax,label in zip(axes,['Raw mean client-local Eq.(19) CE (nats)','Across-client CE standard deviation','Intended common Adam learning rate']):
        ax.set(xlabel='Actual FedAvg round',ylabel=label);ax.legend()
    axes[2].set_yscale('log');fig.savefig(figures/'reference_schedule_loss_variation.png',dpi=150);plt.close(fig)
    frame=pd.DataFrame(result);u=pd.DataFrame(utility)
    for metric,data in [('kl_q_p',frame[frame.weighting=='EQUAL_CONTEXT']),('euclidean',frame[frame.weighting=='EQUAL_CONTEXT']),('policy_expected_u1',u),('policy_greedy_u1',u)]:
        fig,ax=plt.subplots(figsize=(8,4),constrained_layout=True)
        for shift,arm in [(-.2,'E7_REFERENCE'),(.2,'E7_INVERSE_ROUND')]:
            f=data[data.arm==arm].set_index('scenario').loc[GROUPS]
            ax.bar(np.arange(4)+shift,f[metric],.4,label=arm)
        ax.set(xticks=np.arange(4),xticklabels=GROUPS,ylabel=metric)
        fig.legend(*ax.get_legend_handles_labels(),loc='outside lower center',ncol=2)
        fig.savefig(figures/(metric+'.png'),dpi=150);plt.close(fig)
    trend=[]
    for arm,f in [('E7_REFERENCE',reference),('E7_INVERSE_ROUND',new)]:
        tail=f.tail(min(100,len(f)))
        trend.append(dict(arm=arm,rounds=len(f),late_round_count=len(tail),first_ce=float(f.mean_local_ce.iloc[0]),last_ce=float(f.mean_local_ce.iloc[-1]),
            late_mean=float(tail.mean_local_ce.mean()),late_sd=float(tail.mean_local_ce.std(ddof=0)),
            late_min=float(tail.mean_local_ce.min()),late_max=float(tail.mean_local_ce.max()),
            late_slope=float(np.polyfit(tail['round'],tail.mean_local_ce,1)[0]) if len(tail)>1 else 0))
    runner.csv(out/'late_round_stability.csv',trend)
    runner.csv(out/'client_loss_variation.csv',[
        dict(arm=arm,**row) for arm,f in [('E7_REFERENCE',reference),('E7_INVERSE_ROUND',new)]
        for row in f[['round','mean_local_ce','std_local_ce','participants','optimizer_updates','presentations']].to_dict('records')])
    fig,axes=plt.subplots(2,2,figsize=(12,8),constrained_layout=True)
    for ax,group in zip(axes.flat,GROUPS):
        base=reference_responses[reference_responses.group==group]
        current=responses[responses.group==group]
        xx=np.arange(9)
        ax.bar(xx-.25,[base[f'predicted_{k}'].mean() for k in xx],.25,label='E7 reference')
        ax.bar(xx,[current[f'predicted_{k}'].mean() for k in xx],.25,label='Inverse-round')
        ax.bar(xx+.25,[current[f'empirical_{k}'].mean() for k in xx],.25,label='Raw-utility responses')
        ax.set(title=group,xticks=xx,xticklabels=e7.ACTIONS,ylabel='Mean probability / response frequency')
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc='outside lower center',ncol=3)
    fig.savefig(figures/'nine_action_response_comparison.png',dpi=150);plt.close(fig)
    return result


def interpretation(out,rounds):
    """Report from saved tables only, independently testable without model inference."""
    comp=pd.read_csv(out/'kl_comparison.csv');action=pd.read_csv(out/'action_metric_comparison.csv');util=pd.read_csv(out/'preference_utility_comparison.csv')
    lines=['# Recording18 E7 learning-rate comparison','',('TECHNICAL PILOT ONLY' if rounds!=500 else 'Completed500 actual NONPRIVATE FedAvg rounds'),'',
        'Primary: equal-context KL(q||p),7384 fixed February contexts, nats. Historical E7 reconciles exactly. All raw curves retained. One seed; no significance or convergence claim.']
    for group in GROUPS:
        s=comp[(comp.scenario==group)&(comp.weighting=='EQUAL_CONTEXT')].set_index('arm')
        a=action[action.population==group].set_index('arm');u=util[util.scenario==group].set_index('arm')
        numeric=['kl_q_p','euclidean','mse_per_action']
        delta=s.loc['E7_INVERSE_ROUND',numeric]-s.loc['E7_REFERENCE',numeric]
        lines.append(f"\n{group}: ΔKL={delta.kl_q_p:+.9g} nats; Δmean L2={delta.euclidean:+.9g}; ΔMSE/action={delta.mse_per_action:+.9g}; Δdevelopment CE={a.at['E7_INVERSE_ROUND','masked_ce']-a.at['E7_REFERENCE','masked_ce']:+.9g}; Δexpected U1={u.at['E7_INVERSE_ROUND','policy_expected_u1']-u.at['E7_REFERENCE','policy_expected_u1']:+.9g}; Δgreedy U1={u.at['E7_INVERSE_ROUND','policy_greedy_u1']-u.at['E7_REFERENCE','policy_greedy_u1']:+.9g}. Deltas are treatment minus reference.")
    tr=action[action.population=='TRAIN'].set_index('arm')
    lines.append(f"\nTraining fit Δmasked CE={tr.at['E7_INVERSE_ROUND','masked_ce']-tr.at['E7_REFERENCE','masked_ce']:+.9g}. Compare development changes separately. Late-round slope, variability and range are in late_round_stability.csv; falling loss alone is not convergence. Modeled U1 is not observed satisfaction. No treatment selection based on supplementary weighting.")
    (out/'scientific_comparison.md').write_text('\n'.join(lines)+'\n')


def evaluate(learner,c,identity,history,out,start):
    with bound_evaluation(): result=e7.evaluate(learner,c,identity,history,out,start)
    resources=read(out/'resource_observations.json');resources['baseline_parameters']=11273
    resources['baseline']='E7 constant Adam0.001';runner.js(out/'resource_observations.json',resources)
    result.update(experiment=CONTRACT,reference_identity=c['reference_E7_identity'],metric_decision_sha256=c['evaluation_metric_decision_sha256'])
    interpretation(out,len(history))
    result['artifacts']={runner.rel(p):runner.sha(p) for p in [out/'scientific_comparison.md']+list(out.glob('*.csv'))+list(out.glob('*.npz'))+list((out/'figures').glob('*.png'))+[out/'resource_observations.json']}
    return result


def pilot():
    c,identity=verify();start=time.monotonic();p=OUT/'pilot'
    if p.exists():raise ValueError('One technical pilot only; no automatic retry')
    p.mkdir(mode=0o700)
    try:
        guards(c,start);x,y,m,_=e7.inputs();a=ScheduledLearner(identity);b=ScheduledLearner(identity)
        initial=weights_hash(a)
        if initial!=weights_hash(b) or initial!=read(REF/'initialization.json')['weights_sha256']:raise ValueError('Fresh matching initialization')
        config=a.optimizer.get_config()
        for k,v in c['optimizer_parameters'].items():
            if config[k]!=v:raise ValueError('Adam setting mismatch '+k)
        del b
        t=time.monotonic();r,clients,idx=a.train_round(x,y,m);duration=time.monotonic()-t
        if r['global_change_l2']<=0:raise ValueError('No actual global update')
        runner.commit(p/'checkpoints',identity,a,r,clients,idx,[r])
        b=ScheduledLearner(identity);runner.restore(p/'checkpoints',identity,b)
        r2,ca,ia=a.train_round(x,y,m);rb,cb,ib=b.train_round(x,y,m)
        if r2!=rb or ca!=cb or not np.array_equal(ia,ib) or encode(a.state())!=encode(b.state()):raise ValueError('Exact recovery mismatch')
        for n,indices in [(1,idx),(2,ia)]:
            np.testing.assert_array_equal(indices,json.loads(gzip.decompress((REF/'rounds'/f'round_{n:04d}.json.gz').read_bytes()))['batch_indices'])
        runner.csv(p/'training_history.csv',[r,r2]);runner.csv(p/'client_round1.csv',clients);runner.csv(p/'client_round2.csv',ca)
        result=evaluate(a,c,identity,[r,r2],p/'evaluation',start)
        runner.js(p/'evaluation/final_validation.json',result)
        if duration*500>c['maximum_worker_seconds']*.9:raise RuntimeError('Runtime estimate violates unchanged guard')
        verify()
        runner.js(OUT/'pilot_validation.json',dict(status='PASS',identity=identity,initial_weights_sha256=initial,
            full_clients=1000,independent_rounds=2,resumed_rounds=1,total_technical_local_updates=3000,exact_resume=True,
            rates=[r['learning_rate'],r2['learning_rate']],first_round_seconds=duration,estimated500_seconds=duration*500,
            numerical_records=[r,r2],evaluation_contexts=7384,evaluation_updates=0,evaluation_manifest_sha256=runner.sha(p/'evaluation/final_validation.json'),resources=guards(c,start)))
        print(json.dumps(dict(status='PILOT_PASS',first_round_seconds=duration,exact_resume=True,contexts=7384)),flush=True)
    except BaseException as ex:
        failure=dict(status='FAILED',identity=identity,exception=type(ex).__name__,message=str(ex),traceback=traceback.format_exc(),training_launched=False)
        runner.js(OUT/'pilot_validation.json',failure);runner.js(OUT/'final_validation.json',failure);runner.js(OUT/'status.json',dict(state='BLOCKED_PILOT',**failure))
        (OUT/'failure_report.md').write_text('# Pilot stopped\n\n'+str(ex)+'\n\nNo campaign launched. No schedule tuning or automatic retry. See pilot_validation.json for traceback.\n')
        raise


def worker(resume=False):
    with Ownership(OUT/'worker.lock'):
        start=time.monotonic()
        try:
            c,identity=verify();guards(c,start)
            for name in ['pilot_validation.json','test_validation.json']:
                if read(OUT/name)['status']!='PASS':raise ValueError('Missing passed prerequisite '+name)
            learner=ScheduledLearner(identity);history=[];pointer=OUT/'checkpoints/current.json'
            if resume:
                if not pointer.exists():raise ValueError('No validated checkpoint; never restart silently')
                payload=runner.restore(OUT/'checkpoints',identity,learner);history=payload['history']
                with e7.destination(OUT):runner.write_round(payload)
            else:
                if pointer.exists():raise ValueError('Existing checkpoint requires explicit recovery')
                initial=weights_hash(learner)
                if initial!=read(OUT/'pilot_validation.json')['initial_weights_sha256']:raise ValueError('Initial weights')
                runner.js(OUT/'initialization.json',dict(identity=identity,weights_sha256=initial,fresh=True,seed=42,reference_initialization_identical=True))
                runner.commit(OUT/'checkpoints',identity,learner,None,[],np.empty((0,0),int),[])
            runner.js(OUT/'status.json',dict(state='RUNNING',pid=os.getpid(),identity=identity,committed_round=learner.federation_rounds,hard_stop=500))
            runner.js(OUT/'startup_ready.json',dict(pid=os.getpid(),identity=identity,committed_round=learner.federation_rounds))
            x,y,m,_=e7.inputs()
            while learner.federation_rounds<500:
                guards(c,start);r,clients,idx=learner.train_round(x,y,m)
                reference=json.loads(gzip.decompress((REF/'rounds'/f"round_{r['round']:04d}.json.gz").read_bytes()))
                np.testing.assert_array_equal(idx,reference['batch_indices'])
                if len(clients)!=1000 or r['optimizer_updates']!=1000*r['round']:raise ValueError('Actual round budget')
                r['timestamp_utc']=pd.Timestamp.now(tz='UTC').isoformat();history.append(r)
                receipt=runner.commit(OUT/'checkpoints',identity,learner,r,clients,idx,history)
                with e7.destination(OUT):runner.write_round(dict(identity=identity,record=r,clients=clients,indices=idx,history=history))
                runner.csv(OUT/'training_history.csv',history)
                runner.js(OUT/'status.json',dict(state='RUNNING',pid=os.getpid(),identity=identity,committed_round=learner.federation_rounds,checkpoint=receipt,hard_stop=500))
                print(json.dumps(r,allow_nan=False),flush=True)
            runner.js(OUT/'status.json',dict(state='EVALUATING',pid=os.getpid(),identity=identity,committed_round=500))
            if len(list((OUT/'rounds').glob('round_*.json.gz')))!=500:raise ValueError('Incomplete round evidence')
            result=evaluate(learner,c,identity,history,OUT,start)
            if result['status']!='COMPLETE' or result['optimizer_updates']!=500000 or result['presentations']!=32000000:raise ValueError('Incomplete budget')
            result['checkpoint']=read(pointer)
            if runner.sha(OUT/'checkpoints'/result['checkpoint']['file'])!=result['checkpoint']['sha256']:raise ValueError('Checkpoint hash')
            verify();runner.js(OUT/'final_validation.json',result)
            with (OUT/'README.md').open('a') as f:
                f.write('\n## Completed outputs\n\n')
                for name in ['training_history.csv','frozen_evaluation.csv','kl_comparison.csv','preference_utility_comparison.csv','action_metric_comparison.csv','late_round_stability.csv','scientific_comparison.md','final_validation.json']:
                    f.write(f'- [{name}]({name})\n')
            runner.js(OUT/'status.json',dict(state='COMPLETE',pid=os.getpid(),identity=identity,committed_round=500,final_validation=runner.rel(OUT/'final_validation.json')))
        except BaseException as ex:
            failure=dict(state='FAILED',pid=os.getpid(),exception=type(ex).__name__,message=str(ex),traceback=traceback.format_exc(),checkpoint=str(OUT/'checkpoints/current.json'))
            runner.js(OUT/'failure.json',failure);runner.js(OUT/'status.json',failure)
            runner.js(OUT/'final_validation.json',dict(status='FAILED',**failure))
            print(failure['traceback'],file=sys.stderr,flush=True);raise


def launch():
    with Ownership(OUT/'launch.lock'):
        c,identity=verify();guards(c,time.monotonic())
        for name in ['pilot_validation.json','test_validation.json']:
            if read(OUT/name)['status']!='PASS':raise ValueError('Missing validation '+name)
        if (OUT/'launch.json').exists() or (OUT/'checkpoints/current.json').exists():raise ValueError('Already launched; no duplicate')
        with Ownership(OUT/'worker.lock'):pass
        env=os.environ.copy();env.update(PYTHONDONTWRITEBYTECODE='1',MPLCONFIGDIR='/private/tmp/recording18_mpl',TF_CPP_MIN_LOG_LEVEL='2',TF_NUM_INTEROP_THREADS='1',TF_NUM_INTRAOP_THREADS='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
        with (OUT/'execution.log').open('ab') as log,(OUT/'error.log').open('ab') as err:
            p=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),'worker'],cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=err,start_new_session=True,close_fds=True,env=env)
        caffeine=subprocess.Popen(['/usr/bin/caffeinate','-i','-w',str(p.pid)],stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,start_new_session=True).pid
        receipt=dict(pid=p.pid,caffeinate_pid=caffeine,identity=identity,run=str(OUT),status=str(OUT/'status.json'),log=str(OUT/'execution.log'),error=str(OUT/'error.log'),round_limit=500)
        runner.js(OUT/'launch.json',receipt);deadline=time.monotonic()+45
        while time.monotonic()<deadline:
            if p.poll() is not None:raise RuntimeError('Worker exited; inspect error.log; do not duplicate')
            if (OUT/'startup_ready.json').exists():
                ready=read(OUT/'startup_ready.json')
                if ready['pid']!=p.pid or ready['identity']!=identity:raise ValueError('Startup mismatch')
                receipt['startup_confirmed']=True;runner.js(OUT/'launch.json',receipt);print(json.dumps(receipt),flush=True);return
            time.sleep(.25)
        raise RuntimeError('Startup unconfirmed; process left untouched')

if __name__=='__main__':
    os.chdir(ROOT);os.umask(0o077)
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['prepare','pilot','worker','launch']);parser.add_argument('--resume',action='store_true');args=parser.parse_args()
    {'prepare':prepare,'pilot':pilot,'worker':lambda:worker(args.resume),'launch':launch}[args.command]()
