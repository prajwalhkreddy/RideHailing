"""Seed43 paired capacity replication; one sequential campaign, immutable references."""
from pathlib import Path
import os,sys,json,gzip,pickle,hashlib,time,traceback,subprocess,io,gc
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
from scripts import recording17_e7 as e7
from src.routing_study.recording17 import FixedMemoryLearner
from src.routing_study.recording17_recovery import utc_strings
from src.routing_study.optimizer_state_control import logit_metrics
from src.routing_study.core import fingerprint,ACTIONS,u1
from src.routing_study.checkpoint import Ownership,atomic,encode
from src.routing_study.distribution_validation import masked_log_softmax,distribution_metrics,summarize
runner=e7.runner;B=e7.B;E1=e7.E1;E7=e7.OUT
LR=ROOT/'results_v2/routing_policy/recording_18_learning_rate_v1'
DIST=ROOT/'results_v2/routing_policy/recording_18_distribution_validation_v1'
OUT=ROOT/'results_v2/routing_policy/recording_18_seed_replication_v1'
VERSION='RECORDING18_PAIRED_CAPACITY_SEED43_V1'
ARMS={'R1':(64,32),'R2':(128,64)}
GROUPS=['H05','H10','H15','MIXED']

def read(p):return json.loads(Path(p).read_text())
def weight_hash(l):return hashlib.sha256(pickle.dumps(l.global_weights,5)).hexdigest()
def array_hash(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def arm_identity(c,arm):return fingerprint(dict(campaign=fingerprint(c),arm=arm,hidden=ARMS[arm]))
def learner(identity,arm):return FixedMemoryLearner(identity,seed=43,hidden=ARMS[arm])

def schedule_hashes(seed=43):
    rng=np.random.default_rng(seed);rows=[]
    for n in range(1,501):
        if (n-1)%3==0:orders=np.stack([rng.permutation(192) for _ in range(1000)])
        start=((n-1)%3)*64
        rows.append(dict(round=n,batch_indices_sha256=array_hash(orders[:,start:start+64])))
    return rows


def reference_arrays(dev):
    """Copy original teachers. Compute only U1 scores needed to value new policies.
    No teacher()/response_distribution() calls, new argmax labels or resampling.
    """
    source=pd.read_csv(E7/'response_distributions.csv');qs=[];counts=[];teacher=[];utilities=[]
    pbase=read(B/'scientific_contract.json')['Pbase'];m=dev['masks']
    for group in GROUPS:
        f=source[source.group==group].sort_values('context')
        np.testing.assert_array_equal(f.context,np.arange(7384));np.testing.assert_array_equal(f.origin,dev['origins'])
        np.testing.assert_array_equal(utc_strings(f.timestamp.tolist())[1],dev['times_utc_ns'])
        q=f[[f'empirical_{k}' for k in range(9)]].to_numpy();n=f[[f'response_count_{k}' for k in range(9)]].to_numpy()
        np.testing.assert_array_equal(q,n/1000);np.testing.assert_array_equal(n.sum(1),1000)
        if (q[~m]!=0).any():raise ValueError('Teacher outside action support')
        qs.append(q);counts.append(n);teacher.append(f.teacher_mean_u1.to_numpy())
    for j,mult in enumerate([.5,1.,1.5]):
        u=np.zeros(m.shape)
        for i,k in zip(*np.nonzero(m)):
            u[i,k]=u1(mult*pbase,*dev['raw'][i,k],sigma_floor=1e-6)
        # Verify original recorded teachers, without generating new teacher actions.
        np.testing.assert_array_equal(qs[j][np.arange(len(m)),dev['y'][:,j]],1.)
        selected=u[np.arange(len(m)),dev['y'][:,j]]
        np.testing.assert_allclose(selected,teacher[j],atol=1e-12,rtol=0)
        np.testing.assert_allclose(selected,np.max(np.where(m,u,-np.inf),1),atol=1e-12,rtol=0)
        utilities.append(u)
    np.testing.assert_array_equal(qs[3],.5*qs[0]+.25*qs[1]+.25*qs[2])
    utilities.append(.5*utilities[0]+.25*utilities[1]+.25*utilities[2])
    np.testing.assert_allclose(teacher[3],.5*teacher[0]+.25*teacher[1]+.25*teacher[2],atol=1e-12,rtol=0)
    with np.load(E7/'development_outputs.npz',allow_pickle=False) as z:
        np.testing.assert_array_equal(z['labels'],dev['y']);np.testing.assert_array_equal(z['masks'],m)
        p=z['probabilities']
    for j,group in enumerate(GROUPS):
        f=source[source.group==group].sort_values('context')
        np.testing.assert_allclose((p*utilities[j]).sum(1),f.policy_expected_u1,atol=1e-12,rtol=0)
        np.testing.assert_allclose(utilities[j][np.arange(len(m)),p.argmax(1)],f.policy_greedy_u1,atol=1e-12,rtol=0)
    return dict(q=np.array(qs),counts=np.array(counts),utilities=np.array(utilities),teacher_u1=np.array(teacher))


def prepare():
    if OUT.exists():raise ValueError('Refuse to overwrite replication version')
    base,id7=e7.verify();hashes=dict(read(E7/'source_identity.json')['hashes'])
    identities={}
    for name,d,cp in [('E1',E1,B),('E7',E7,E7),('NEGATIVE_LR',LR,LR)]:
        final=read(cp/'final_validation.json');receipt=read(cp/'checkpoints/current.json')
        if (final['status']!='COMPLETE' or final['rounds']!=500 or final['optimizer_updates']!=500000
            or final['checkpoint']!=receipt or receipt['round']!=500):raise ValueError('Invalid reference '+name)
        for p,h in final['artifacts'].items():hashes[p]=h
        hashes[runner.rel(cp/'checkpoints'/receipt['file'])]=receipt['sha256']
        for p in [cp/'final_validation.json',cp/'status.json',cp/'checkpoints/current.json',cp/'initialization.json']:
            hashes[runner.rel(p)]=runner.sha(p)
        identities[name]=dict(identity=final['identity'],checkpoint=receipt,rounds=500,updates=500000)
    if identities['E7']['identity']!=id7:raise ValueError('E7 identity')
    final=read(DIST/'final_validation.json')
    if final['status']!='PASS':raise ValueError('Distribution reference')
    hashes.update(read(DIST/'provenance.json')['source_sha256'])
    hashes.update({runner.rel(DIST/p):h for p,h in final['artifacts'].items()})
    hashes.update(read(LR/'source_identity.json')['hashes'])
    for p in [LR/'scientific_contract.json',LR/'evaluation_metric_decision.json',LR/'source_identity.json',DIST/'final_validation.json',
              Path(__file__),ROOT/'tests/test_recording18_seed_replication.py']:
        hashes[runner.rel(p)]=runner.sha(p)
    negative=pd.read_csv(LR/'kl_comparison.csv');behavior=pd.read_csv(LR/'evaluation_metrics.csv')
    negative_rows=[]
    for g in GROUPS:
        f=negative[(negative.scenario==g)&(negative.weighting=='EQUAL_CONTEXT')].set_index('arm')
        if f.at['E7_INVERSE_ROUND','kl_q_p']<=f.at['E7_REFERENCE','kl_q_p']:raise ValueError('Negative LR premise mismatch')
        stay=float(behavior.loc[behavior.population==g,'stay_fraction'].iloc[0])
        if stay<.95:raise ValueError('STAY premise mismatch')
        negative_rows.append(dict(scenario=g,reference_kl=float(f.at['E7_REFERENCE','kl_q_p']),inverse_round_kl=float(f.at['E7_INVERSE_ROUND','kl_q_p']),stay_fraction=stay))
    with np.load(B/'inputs/training_memory.npz',allow_pickle=False) as f:
        array_ids={k:array_hash(f[k]) for k in f.files}
        if array_ids!=read(E7/'source_identity.json')['scientific_array_hashes']:raise ValueError('Original memory identity')
        if f['x'].shape!=(192,1000,18) or np.unique(f['preference_multipliers'],return_counts=True)[1].tolist()!=[500,250,250]:raise ValueError('Fixed clients/memory')
        if not np.take_along_axis(f['masks'],f['y'][...,None],2).all():raise ValueError('Teacher/mask mismatch')
    dev=e7.inputs()[3]
    if dev['x'].shape!=(7384,18) or not all(t.startswith('2026-02-') for t in dev['times']):raise ValueError('Frozen February contexts')
    arrays=reference_arrays(dev)
    for path,h in hashes.items():
        if runner.sha(ROOT/path)!=h:raise ValueError('Source hash '+path)
    OUT.mkdir(mode=0o700);(OUT/'inputs').mkdir()
    b=io.BytesIO();np.savez_compressed(b,**arrays);atomic(OUT/'inputs/evaluation_reference.npz',b.getvalue())
    runner.csv(OUT/'inputs/seed43_schedule.csv',schedule_hashes())
    runner.js(OUT/'reference_identities.json',dict(references=identities,hashes=hashes,scientific_array_hashes=array_ids,
        preference_identity='Original seed42 assignment is retained; seed43 changes model initialization and minibatch permutations only',negative_lr_result=negative_rows,
        labels='Copied immutable original labels; no teacher/response regeneration',utility_values='Same scalar raw U1 formula re-evaluated for scoring new probabilities; original response counts preserved'))
    c=dict(version=VERSION,seed=43,arms={k:list(v) for k,v in ARMS.items()},dimension=18,actions=list(ACTIONS),privacy='NONPRIVATE',
        clients=1000,preference_composition=[500,250,250],preference_assignment='UNCHANGED_ORIGINAL_ASSIGNMENT',
        source_examples=192000,development_contexts=7384,input='NORMALIZED_ONLY_TRAINING_FIT',optimizer='Adam',learning_rate=.001,batch_size=64,
        local_optimizer_state=base['local_optimizer_state'],aggregation=base['aggregation'],source_slots=192,local_steps_per_round=1,
        round_limit_each=500,combined_round_limit=1000,updates_each=500000,combined_updates=1000000,presentations_each=32000000,
        action_support_contract=base['action_support_contract'],action_support_fingerprint=base['action_support_fingerprint'],Pbase=base['Pbase'],
        indexing='STAY,N,NE,E,SE,S,SW,W,NW; original first-maximum ties, known left-first discrepancy unchanged',
        primary='Equal-context mean KL(q || p), nats',scenarios=GROUPS,selection='Final round500 only; never development-selected',
        seed_interpretation='One new paired seed; architecture-specific fresh initialization; no significance or repeated-context independence CI',
        minimum_free_bytes=base['minimum_free_bytes'],maximum_rss_bytes=base['maximum_rss_bytes'],maximum_output_bytes=base['maximum_output_bytes'],maximum_worker_seconds=base['maximum_worker_seconds'],
        execution='Sequential R1 then R2; R2 starts only after verified R1 terminal success; no further arms',
        reference_identities_sha256=runner.sha(OUT/'reference_identities.json'),
        evaluation_reference_sha256=runner.sha(OUT/'inputs/evaluation_reference.npz'),schedule_sha256=runner.sha(OUT/'inputs/seed43_schedule.csv'),
        pilot='Two full-client rounds per architecture plus one resumed round per architecture; separate from campaign budgets',
        metric_decision_sha256=runner.sha(LR/'evaluation_metric_decision.json'))
    runner.js(OUT/'scientific_contract.json',c);identity=fingerprint(c)
    for arm in ARMS:
        (OUT/arm/'rounds').mkdir(parents=True);(OUT/arm/'checkpoints').mkdir()
    runner.js(OUT/'provenance.json',dict(identity=identity,references=identities,reference_identities_sha256=c['reference_identities_sha256'],
        source_preservation=True,protected_data_access=False,raw_teachers_unchanged=True,private_preferences_unchanged=True,
        new_seed_applies_to=['model initialization','local fixed-memory permutations'],new_seed_does_not_apply_to=['preferences','utility teachers','input sources','development contexts']))
    runner.js(OUT/'preflight_validation.json',dict(status='PASS',identity=identity,hashes_verified=len(hashes),source_examples=192000,development_contexts=7384,negative_lr_verified=True))
    (OUT/'README.md').write_text('''# Recording18 — one paired seed43 capacity replication

Exactly two sequential NONPRIVATE arms: R1 18–64–32–9, then R2 18–128–64–9. Constant Adam0.001, batch64,1000 clients, persistent Adam states and equal-client FedAvg. Each arm stops at500 actual rounds/500000 updates/32000000 presentations. Combined campaign ceiling:1000 rounds/1000000 updates. No seed42 checkpoint initializes training.

Seed43 changes architecture-specific fresh weights and matched local minibatch ordering. Original192000 examples, raw-U1 teachers, masks, normalization and500/250/250 private preference assignments remain unchanged. The original7384 February contexts and four preference scenarios are frozen. Homogeneous scenarios evaluate mixed-trained models; they are not additional training arms.

The prior0.1/r treatment worsened development KL and caused near-universal STAY (97.43% development). It is preserved and will not be repeated. No learning-rate search, E4 repeat, higher-hop geometry, DP, charging Z or integrated MD3 changes.

Primary: equal-context mean KL(q||p), nats. Secondary: mean context L2, MSE/9, stable masked CE, actions and modeled teacher/expected/greedy U1. The uniform reference assigns equal probability to each feasible action and zero elsewhere; it has no fitted parameters. Existing response frequencies are copied, never generated from learned choices. Raw U1 scores are evaluated only to value probabilities, without regenerating teacher labels.

Compare E7−E1 within seed42 and within seed43, then report their variation descriptively. Two seeds do not support significance claims or repeated-context independence confidence intervals. Final round500 is evaluated without checkpoint selection from February outcomes. Training fit, distribution matching and modeled U1 are separate findings; falling loss alone is not useful convergence. Modeled utility is not observed human satisfaction.

Historical population SD is not master EWMA absolute deviation. North-first ties, the5720-label left-first discrepancy, higher-hop blockers and all historical scientific settings remain unchanged.

[Contract](scientific_contract.json) · [References](reference_identities.json) · [Provenance](provenance.json) · [Preflight](preflight_validation.json)
''')
    runner.js(OUT/'status.json',dict(state='PREPARED',identity=identity,arms=['R1','R2']))
    uniform_reference()
    print(json.dumps(dict(status='PREPARED',identity=identity,references=identities,hashes=len(hashes))),flush=True)


def verify():
    c=read(OUT/'scientific_contract.json')
    if (c['version']!=VERSION or c['seed']!=43 or c['arms']!={k:list(v) for k,v in ARMS.items()}
        or c['learning_rate']!=.001 or c['round_limit_each']!=500 or c['combined_updates']!=1000000):raise ValueError('Campaign boundary')
    for file,key in [('reference_identities.json','reference_identities_sha256'),('inputs/evaluation_reference.npz','evaluation_reference_sha256'),('inputs/seed43_schedule.csv','schedule_sha256')]:
        if runner.sha(OUT/file)!=c[key]:raise ValueError('Contract input hash '+file)
    for path,h in read(OUT/'reference_identities.json')['hashes'].items():
        if runner.sha(ROOT/path)!=h:raise ValueError('SOURCE_MISMATCH '+path)
    return c,fingerprint(c)


def refs():
    with np.load(OUT/'inputs/evaluation_reference.npz',allow_pickle=False) as f:return {k:f[k] for k in f.files}


def metrics(logits,dev,ref,arm,seed):
    lp=masked_log_softmax(logits,dev['masks']);p=np.exp(lp);rows=[];confusion=[];per=[]
    for j,group in enumerate(GROUPS):
        if group=='MIXED':
            cm,conf,*_=logit_metrics(np.repeat(logits,3,0),dev['y'].ravel(),np.repeat(dev['masks'],3,0),np.tile([.5,.25,.25],len(lp)))
        else:cm,conf,*_=logit_metrics(logits,dev['y'][:,j],dev['masks'])
        q=ref['q'][j];values=summarize(q,lp,dev['masks']);d=distribution_metrics(q,lp,dev['masks'])
        if not all(np.isfinite(v).all() for v in d.values()):raise FloatingPointError('Nonfinite development metric')
        np.testing.assert_allclose(cm['masked_ce'],values['cross_entropy'],atol=1e-10,rtol=0)
        np.testing.assert_allclose(values['kl_q_p'],values['cross_entropy']-values['response_entropy'],atol=1e-12,rtol=0)
        if j<3:np.testing.assert_array_equal(d['kl_q_p'],d['cross_entropy'])
        expected=(ref['utilities'][j]*p).sum(1);greedy=ref['utilities'][j][np.arange(len(lp)),p.argmax(1)]
        row=dict(arm=arm,seed=seed,scenario=group,**cm,**values,teacher_mean_u1=float(ref['teacher_u1'][j].mean()),
            policy_expected_u1=float(expected.mean()),policy_greedy_u1=float(greedy.mean()))
        rows.append(row)
        confusion.extend(dict(scenario=group,teacher=a,predicted=b,count=float(conf[a,b])) for a in range(9) for b in range(9))
        for i in range(len(lp)):
            r=dict(context=i,timestamp=str(dev['times'][i]),origin=int(dev['origins'][i]),scenario=group,
                kl_q_p=float(d['kl_q_p'][i]),euclidean=float(d['euclidean'][i]),mse_per_action=float(d['mse_per_action'][i]),
                policy_expected_u1=float(expected[i]),policy_greedy_u1=float(greedy[i]),teacher_mean_u1=float(ref['teacher_u1'][j,i]))
            for a in range(9):r.update({f'predicted_{a}':float(p[i,a]),f'empirical_{a}':float(q[i,a]),f'response_count_{a}':int(ref['counts'][j,i,a])})
            per.append(r)
    return rows,confusion,per,p


def uniform_reference():
    dev=e7.inputs()[3];ref=refs();z=np.zeros((len(dev['x']),9))
    rows,_,_,p=metrics(z,dev,ref,'UNIFORM_FEASIBLE',None)
    np.testing.assert_allclose(p,dev['masks']/dev['masks'].sum(1,keepdims=True),atol=1e-15,rtol=0)
    runner.csv(OUT/'uniform_reference.csv',rows)


def evaluate(l,arm,directory,history,c):
    directory.mkdir(parents=True,exist_ok=True)
    before=encode(l.state());x,y,m,dev=e7.inputs();ref=refs()
    z=l.logits(x.reshape(-1,18));train,conf,*_=logit_metrics(z,y.ravel(),m.reshape(-1,9))
    np.savez_compressed(directory/'training_outputs.npz',logits=z,labels=y.ravel(),masks=m.reshape(-1,9))
    dz=l.logits(dev['x']);rows,confusion,per,p=metrics(dz,dev,ref,arm,43)
    if before!=encode(l.state()):raise ValueError('Frozen evaluation changed state')
    np.savez_compressed(directory/'development_outputs.npz',logits=dz,probabilities=p,labels=dev['y'],masks=dev['masks'])
    runner.csv(directory/'development_metrics.csv',rows);runner.csv(directory/'training_metrics.csv',[dict(arm=arm,seed=43,**train)])
    runner.csv(directory/'action_confusion.csv',confusion);runner.csv(directory/'response_distributions.csv',per)
    runner.csv(directory/'training_history.csv',history)
    runner.csv(directory/'training_confusion.csv',[dict(teacher=a,predicted=b,count=float(conf[a,b])) for a in range(9) for b in range(9)])
    # Independent numerical and identity checks on exported files, with no response regeneration.
    saved=pd.read_csv(directory/'response_distributions.csv')
    for j,group in enumerate(GROUPS):
        f=saved[saved.scenario==group]
        np.testing.assert_array_equal(f.context,np.arange(7384));np.testing.assert_array_equal(f.origin,dev['origins'])
        np.testing.assert_array_equal(utc_strings(f.timestamp.tolist())[1],dev['times_utc_ns'])
        np.testing.assert_array_equal(f[[f'response_count_{a}' for a in range(9)]],ref['counts'][j])
        np.testing.assert_allclose(f[[f'predicted_{a}' for a in range(9)]],p,rtol=0,atol=1e-15)
        np.testing.assert_allclose(f.kl_q_p.mean(),rows[j]['kl_q_p'],rtol=0,atol=1e-12)
    if len(history)!=l.federation_rounds or l.optimizer_updates!=1000*len(history):raise ValueError('Round/update budget')
    result=dict(status='COMPLETE' if len(history)==500 else 'TECHNICAL_PILOT_COMPLETE',identity=l.identity,arm=arm,seed=43,rounds=len(history),
        optimizer_updates=l.optimizer_updates,presentations=l.optimizer_updates*64,development_contexts=7384,evaluation_updates=0,
        frozen_state_unchanged=True,original_response_counts_exact=True,protected_data_access=False,metrics=rows,
        artifacts={runner.rel(p):runner.sha(p) for p in list(directory.glob('*.csv'))+list(directory.glob('*.npz'))})
    runner.js(directory/'final_validation.json',result);return result


def guards(c,start,directory):
    with e7.destination(directory):return runner.guards(c,start)


def pilot():
    c,identity=verify();p=OUT/'pilot'
    if p.exists():raise ValueError('No repeat of the technical pilot')
    p.mkdir();x,y,m,_=e7.inputs();expected=pd.read_csv(OUT/'inputs/seed43_schedule.csv');results=[]
    try:
        for arm in ARMS:
            start=time.monotonic();path=p/arm;path.mkdir();aid=arm_identity(c,arm)
            a=learner(aid,arm);b=learner(aid,arm)
            initial=weight_hash(a)
            if initial!=weight_hash(b):raise ValueError('Seed43 initialization not deterministic')
            config=a.optimizer.get_config()
            if not np.isclose(config['learning_rate'],.001,rtol=1e-7) or config['beta_1']!=.9 or config['beta_2']!=.999 or config['epsilon']!=1e-7 or config['weight_decay'] is not None:raise ValueError('Adam parity')
            del b
            guards(c,start,OUT);t=time.monotonic();r,clients,ix=a.train_round(x,y,m);duration=time.monotonic()-t
            runner.commit(path/'checkpoints',aid,a,r,clients,ix,[r]);b=learner(aid,arm);runner.restore(path/'checkpoints',aid,b)
            r2,ca,ia=a.train_round(x,y,m);rb,cb,ib=b.train_round(x,y,m)
            if r2!=rb or ca!=cb or not np.array_equal(ia,ib) or encode(a.state())!=encode(b.state()):raise ValueError('Exact pilot recovery')
            for n,indices in [(1,ix),(2,ia)]:
                if array_hash(indices)!=expected.iloc[n-1].batch_indices_sha256:raise ValueError('Seed43 batch correspondence')
            for rec,cs in [(r,clients),(r2,ca)]:
                if rec['global_change_l2']<=0 or not np.isfinite(pd.DataFrame(cs).select_dtypes('number')).all().all():raise ValueError('No finite genuine updates')
            runner.csv(path/'client_round1.csv',clients);runner.csv(path/'client_round2.csv',ca)
            runner.js(path/'recovery_validation.json',dict(status='PASS',identity=aid,initial_weights_sha256=initial,exact_resume=True,
                rounds=2,resumed_rounds=1,full_clients=1000,additional_evaluation_updates=0,first_round_seconds=duration))
            ev=evaluate(a,arm,path/'evaluation',[r,r2],c)
            if duration*500>c['maximum_worker_seconds']*.9:raise RuntimeError('Pilot runtime estimate exceeds unchanged guard')
            results.append(dict(arm=arm,status='PASS',identity=aid,initial_weights_sha256=initial,full_clients=1000,independent_rounds=2,resumed_rounds=1,
                technical_updates=3000,exact_resume=True,first_round_seconds=duration,estimated500_seconds=duration*500,
                evaluation_contexts=7384,evaluation_manifest_sha256=runner.sha(path/'evaluation/final_validation.json'),resources=guards(c,start,OUT)))
            del a,b;gc.collect()
        verify();runner.js(OUT/'pilot_validation.json',dict(status='PASS',identity=identity,arms=results,technical_updates=6000,campaign_updates=0))
        print(json.dumps(dict(status='PILOT_PASS',arms=results)),flush=True)
    except BaseException as ex:
        fail=dict(status='FAILED',exception=type(ex).__name__,message=str(ex),traceback=traceback.format_exc(),completed_pilot_arms=results,campaign_started=False)
        runner.js(OUT/'pilot_validation.json',fail);runner.js(OUT/'final_validation.json',fail);runner.js(OUT/'status.json',dict(state='BLOCKED',**fail));raise


def validate_arm(arm,c):
    d=OUT/arm;f=read(d/'final_validation.json');receipt=read(d/'checkpoints/current.json')
    aid=arm_identity(c,arm)
    if (f['status']!='COMPLETE' or f['identity']!=aid or f['rounds']!=500 or f['optimizer_updates']!=500000 or f['presentations']!=32000000
        or not f['frozen_state_unchanged'] or not f['original_response_counts_exact'] or f.get('checkpoint')!=receipt
        or receipt['identity']!=aid or receipt['round']!=500 or runner.sha(d/'checkpoints'/receipt['file'])!=receipt['sha256']):raise ValueError('Invalid terminal arm '+arm)
    for path,h in f['artifacts'].items():
        if runner.sha(ROOT/path)!=h:raise ValueError('Arm artifact '+path)
    return f


def run_arm(arm,c,resume=False):
    d=OUT/arm;aid=arm_identity(c,arm);start=time.monotonic()
    with Ownership(d/'worker.lock'):
        l=learner(aid,arm);history=[];pointer=d/'checkpoints/current.json'
        if resume:
            if not pointer.exists():raise ValueError('No validated checkpoint for recovery')
            payload=runner.restore(d/'checkpoints',aid,l);history=payload['history']
            if not 0<=l.federation_rounds<=500 or len(history)!=l.federation_rounds or l.optimizer_updates!=1000*l.federation_rounds:
                raise ValueError('Checkpoint exceeds frozen arm budget')
            with e7.destination(d):runner.write_round(payload)
        else:
            if pointer.exists():raise ValueError('Existing checkpoint; explicit resume required')
            pilot=next(r for r in read(OUT/'pilot_validation.json')['arms'] if r['arm']==arm)
            if weight_hash(l)!=pilot['initial_weights_sha256']:raise ValueError('Fresh seed43 initialization')
            runner.js(d/'initialization.json',dict(identity=aid,seed=43,fresh=True,hidden=ARMS[arm],weights_sha256=weight_hash(l)))
            runner.commit(d/'checkpoints',aid,l,None,[],np.empty((0,0),int),[])
        def status(state,receipt=None):
            value=dict(state=state,pid=os.getpid(),arm=arm,identity=aid,committed_round=l.federation_rounds,checkpoint=receipt,round_limit=500)
            runner.js(d/'status.json',value)
            runner.js(OUT/'status.json',dict(**value,campaign_identity=fingerprint(c),combined_committed_rounds=(500 if arm=='R2' else 0)+l.federation_rounds,combined_round_limit=1000))
        status('RUNNING',read(pointer))
        if not (OUT/'startup_ready.json').exists():runner.js(OUT/'startup_ready.json',dict(pid=os.getpid(),identity=fingerprint(c),first_arm=arm,checkpoint=read(pointer),sequential=True))
        x,y,m,_=e7.inputs();expected=pd.read_csv(OUT/'inputs/seed43_schedule.csv')
        with (d/'training.log').open('a') as log:
            while l.federation_rounds<500:
                guards(c,start,OUT);r,clients,ix=l.train_round(x,y,m)
                if array_hash(ix)!=expected.iloc[r['round']-1].batch_indices_sha256:raise ValueError('Paired schedule mismatch')
                if r['participants']!=1000 or r['optimizer_updates']!=1000*r['round']:raise ValueError('Actual update accounting')
                r.update(learning_rate=.001,seed=43,timestamp_utc=pd.Timestamp.now(tz='UTC').isoformat());history.append(r)
                receipt=runner.commit(d/'checkpoints',aid,l,r,clients,ix,history)
                with e7.destination(d):runner.write_round(dict(identity=aid,record=r,clients=clients,indices=ix,history=history))
                runner.csv(d/'training_history.csv',history);status('RUNNING',receipt)
                log.write(json.dumps(r,allow_nan=False)+'\n');log.flush()
        status('EVALUATING',read(pointer))
        if len(list((d/'rounds').glob('round_*.json.gz')))!=500:raise ValueError('Missing committed rounds')
        final=evaluate(l,arm,d,history,c);final['checkpoint']=read(pointer);final['resources']=guards(c,start,OUT)
        runner.js(d/'final_validation.json',final);verify();validate_arm(arm,c);status('COMPLETE',read(pointer))
        del l;gc.collect()


def sequential(run,validate,publish):
    """Testable fail-closed controller: never skip an incomplete first arm."""
    for arm in ARMS:
        run(arm)
        if validate(arm)['status']!='COMPLETE':raise ValueError('Incomplete arm '+arm)
    return publish()


def comparison(c):
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from src.routing_study.distribution_validation import masked_log_softmax
    for arm in ARMS:validate_arm(arm,c)
    dev=e7.inputs()[3];ref=refs();rows=[];history=[]
    originals=pd.read_csv(DIST/'preference_group_comparison.csv')
    for arm,path,seed in [('E1',E1,42),('E7',E7,42),('E1',OUT/'R1',43),('E7',OUT/'R2',43)]:
        if seed==42:
            with np.load(path/'development_outputs.npz',allow_pickle=False) as f:
                np.testing.assert_array_equal(f['labels'],dev['y']);np.testing.assert_array_equal(f['masks'],dev['masks'])
                rs,_,_,_=metrics(f['logits'],dev,ref,arm,seed)
            old=pd.read_csv(path/'evaluation_metrics.csv').set_index('population');u=pd.read_csv(path/'preference_utility_summary.csv').set_index('group')
            for r in rs:
                group=r['scenario'];prior=originals[(originals.arm==arm)&(originals.scenario==group)&(originals.weighting=='EQUAL_CONTEXT')].iloc[0]
                for key in ['kl_q_p','euclidean','mse_per_action']:np.testing.assert_allclose(r[key],prior[key],atol=1e-12,rtol=0)
                for key in ['masked_ce','accuracy','balanced_accuracy','nonstay_recall','stay_fraction']:np.testing.assert_allclose(r[key],old.loc[group,key],atol=1e-12,rtol=0)
                for key in ['teacher_mean_u1','policy_expected_u1','policy_greedy_u1']:np.testing.assert_allclose(r[key],u.loc[group,key],atol=1e-12,rtol=0)
        else:
            rs=pd.read_csv(path/'development_metrics.csv').to_dict('records')
            for r in rs:r['arm']=arm
        rows.extend(rs)
        h=pd.read_csv((B if seed==42 and arm=='E1' else path)/'aggregation_history.csv')
        if h['round'].tolist()!=list(range(1,501)):raise ValueError('History hard boundary')
        history.extend(dict(v,architecture=arm,seed=seed) for v in h.to_dict('records'))
    frame=pd.DataFrame(rows);runner.csv(OUT/'development_metrics.csv',rows)
    runner.csv(OUT/'preference_utility_comparison.csv',frame[['seed','arm','scenario','teacher_mean_u1','policy_expected_u1','policy_greedy_u1']].to_dict('records'))
    pairs=[];keys=['kl_q_p','euclidean','mse_per_action','masked_ce','accuracy','balanced_accuracy','nonstay_recall','stay_fraction','policy_expected_u1','policy_greedy_u1']
    for group in GROUPS:
        for key in keys:
            diffs=[]
            for seed in [42,43]:
                f=frame[(frame.seed==seed)&(frame.scenario==group)].set_index('arm');diff=float(f.loc['E7',key]-f.loc['E1',key]);diffs.append(diff)
                pairs.append(dict(scenario=group,metric=key,seed=seed,E1=float(f.loc['E1',key]),E7=float(f.loc['E7',key]),E7_minus_E1=diff))
            pairs.append(dict(scenario=group,metric=key,seed='two_seed_descriptive',mean_paired_difference=float(np.mean(diffs)),minimum_difference=min(diffs),maximum_difference=max(diffs),difference_seed43_minus_seed42=diffs[1]-diffs[0]))
    runner.csv(OUT/'seed_pair_comparison.csv',pairs)
    runner.csv(OUT/'per_arm_training_history.csv',history)
    h=pd.DataFrame(history);figures=OUT/'figures';figures.mkdir(exist_ok=True)
    fig,axes=plt.subplots(2,1,figsize=(11,8),constrained_layout=True)
    trends=[]
    for (seed,arm),f in h.groupby(['seed','architecture']):
        axes[0].plot(f['round'],f.mean_local_ce,label=f'{arm} seed{seed}')
        axes[1].plot(f['round'],f.std_local_ce,label=f'{arm} seed{seed}')
        tail=f.tail(100);trends.append(dict(seed=int(seed),arm=arm,first_ce=float(f.mean_local_ce.iloc[0]),last_ce=float(f.mean_local_ce.iloc[-1]),late100_mean=float(tail.mean_local_ce.mean()),late100_sd=float(tail.mean_local_ce.std(ddof=0)),late100_slope=float(np.polyfit(tail['round'],tail.mean_local_ce,1)[0])))
    for ax,label in zip(axes,['Raw mean client-local Eq.(19) CE (nats)','Across-client local CE standard deviation']):ax.set(xlabel='Actual FedAvg round',ylabel=label);ax.legend()
    fig.savefig(figures/'paired_raw_loss_variation.png',dpi=150);plt.close(fig);runner.csv(OUT/'late_round_trends.csv',trends)
    uniform=pd.read_csv(OUT/'uniform_reference.csv').set_index('scenario')
    for metric in ['kl_q_p','euclidean','policy_expected_u1','policy_greedy_u1']:
        fig,ax=plt.subplots(figsize=(10,5),constrained_layout=True);positions=np.arange(4)
        for i,(seed,arm) in enumerate([(42,'E1'),(42,'E7'),(43,'E1'),(43,'E7')]):
            f=frame[(frame.seed==seed)&(frame.arm==arm)].set_index('scenario').loc[GROUPS]
            ax.bar(positions+(i-1.5)*.18,f[metric],.18,label=f'{arm} seed{seed}')
        ax.plot(positions,uniform.loc[GROUPS,metric],color='black',marker='x',ls='--',label='Uniform feasible')
        ax.set(xticks=positions,xticklabels=GROUPS,ylabel=metric)
        fig.legend(*ax.get_legend_handles_labels(),loc='outside lower center',ncol=3)
        fig.savefig(figures/(metric+'.png'),dpi=150);plt.close(fig)
    text=['# Seed43 capacity replication — final scientific comparison','',
        'Primary: equal-context KL(q||p), nats. Identical7384 contexts and immutable empirical responses. Final round500 only. No statistical significance or independence confidence intervals from repeated clients/contexts. The uniform policy is a zero-training descriptive reference.']
    for group in GROUPS:
        text.append('\n'+group+':')
        for key in ['kl_q_p','masked_ce','policy_expected_u1','policy_greedy_u1','stay_fraction']:
            ds=[r['E7_minus_E1'] for r in pairs if r['scenario']==group and r['metric']==key and isinstance(r['seed'],int)]
            text.append(f'- {key}: E7−E1 seed42={ds[0]:+.9g}; seed43={ds[1]:+.9g}.')
        a=frame[(frame.seed==43)&(frame.scenario==group)].set_index('arm')
        direction='reproduces descriptively' if a.at['E7','kl_q_p']<a.at['E1','kl_q_p'] else 'does not reproduce'
        text.append(f'Capacity improvement in primary KL {direction} for this scenario under seed43.')
    text.append('\nTraining fit, loss variation, development classification, probability matching and modeled U1 must be interpreted separately. Two seeds are insufficient for significance or broad generalization. No human-behavior or useful-convergence guarantee. The negative0.1/r treatment remains frozen; no additional treatment is triggered. Next action: review paired seed differences and freeze the subsequent research decision without automatically expanding experiments.')
    (OUT/'scientific_report.md').write_text('\n'.join(text)+'\n')
    verify()
    final=dict(status='COMPLETE',comparison_ready=True,identity=fingerprint(c),arms={a:read(OUT/a/'final_validation.json')['identity'] for a in ARMS},
        combined_rounds=1000,combined_optimizer_updates=1000000,combined_presentations=64000000,seed=43,reference_seed=42,
        primary='EQUAL_CONTEXT_MEAN_KL_Q_P',contexts=7384,teacher_responses_unchanged=True,reference_metrics_reconciled=True,
        protected_data_access=False,source_hashes_unchanged=True,no_additional_arms=True,
        artifacts={runner.rel(p):runner.sha(p) for p in list(OUT.glob('*.csv'))+list(figures.glob('*.png'))+[OUT/'scientific_report.md']})
    runner.js(OUT/'final_validation.json',final)
    with (OUT/'README.md').open('a') as f:
        f.write('\n## Completed paired comparison\n\n')
        for name in ['development_metrics.csv','seed_pair_comparison.csv','uniform_reference.csv','preference_utility_comparison.csv','per_arm_training_history.csv','late_round_trends.csv','scientific_report.md','final_validation.json']:f.write(f'- [{name}]({name})\n')
    return final


def supervisor(resume=False):
    with Ownership(OUT/'worker.lock'):
        active=None
        try:
            c,identity=verify()
            for name in ['pilot_validation.json','test_validation.json']:
                if read(OUT/name)['status']!='PASS' or read(OUT/name)['identity']!=identity:raise ValueError('Prerequisite '+name)
            def execute(arm):
                nonlocal active
                active=arm
                final=OUT/arm/'final_validation.json';pointer=OUT/arm/'checkpoints/current.json'
                if final.exists() and read(final).get('status')=='COMPLETE':
                    if not resume:raise ValueError('Existing completed experiment; never overwrite')
                    validate_arm(arm,c);return
                if resume and not pointer.exists() and (OUT/arm/'initialization.json').exists():raise ValueError('Interrupted initialization without committed checkpoint')
                run_arm(arm,c,resume=resume and pointer.exists())
            sequential(execute,lambda a:validate_arm(a,c),lambda:comparison(c))
            runner.js(OUT/'status.json',dict(state='COMPLETE',pid=os.getpid(),identity=identity,combined_rounds=1000,combined_updates=1000000,final_validation=runner.rel(OUT/'final_validation.json')))
        except BaseException as ex:
            failure=dict(state='FAILED',pid=os.getpid(),arm=active,exception=type(ex).__name__,message=str(ex),traceback=traceback.format_exc())
            runner.js(OUT/'failure.json',failure);runner.js(OUT/'status.json',failure);runner.js(OUT/'final_validation.json',dict(status='FAILED',**failure))
            if active:
                runner.js(OUT/active/'status.json',failure);runner.js(OUT/active/'failure.json',failure)
            print(failure['traceback'],file=sys.stderr,flush=True);raise


def launch():
    with Ownership(OUT/'launch.lock'):
        c,identity=verify();guards(c,time.monotonic(),OUT)
        for name in ['pilot_validation.json','test_validation.json']:
            if read(OUT/name)['status']!='PASS' or read(OUT/name)['identity']!=identity:raise ValueError('Prerequisite '+name)
        if (OUT/'launch.json').exists() or any((OUT/a/'checkpoints/current.json').exists() for a in ARMS):raise ValueError('Already launched; no duplicate')
        with Ownership(OUT/'worker.lock'):pass
        env=os.environ.copy();env.update(PYTHONDONTWRITEBYTECODE='1',MPLCONFIGDIR='/private/tmp/recording18_seed_mpl',TF_CPP_MIN_LOG_LEVEL='2',TF_NUM_INTEROP_THREADS='1',TF_NUM_INTRAOP_THREADS='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
        with (OUT/'execution.log').open('ab') as log,(OUT/'error.log').open('ab') as err:
            p=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),'supervisor'],cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=err,start_new_session=True,close_fds=True,env=env)
        caffeine=subprocess.Popen(['/usr/bin/caffeinate','-i','-w',str(p.pid)],stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,start_new_session=True).pid
        receipt=dict(pid=p.pid,caffeinate_pid=caffeine,identity=identity,run=str(OUT),status=str(OUT/'status.json'),log=str(OUT/'execution.log'),error=str(OUT/'error.log'),sequential_arms=['R1','R2'],rounds_each=500,combined_rounds=1000)
        runner.js(OUT/'launch.json',receipt);deadline=time.monotonic()+45
        while time.monotonic()<deadline:
            if p.poll() is not None:raise RuntimeError('Supervisor exited; inspect error.log; no duplicate launch')
            if (OUT/'startup_ready.json').exists():
                ready=read(OUT/'startup_ready.json')
                if ready['pid']!=p.pid or ready['identity']!=identity:raise ValueError('Startup identity')
                receipt['startup_confirmed']=True;runner.js(OUT/'launch.json',receipt);print(json.dumps(receipt),flush=True);return
            time.sleep(.25)
        raise RuntimeError('Startup unconfirmed; process left untouched')

if __name__=='__main__':
    os.chdir(ROOT);os.umask(0o077)
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['prepare','pilot','supervisor','launch']);parser.add_argument('--resume',action='store_true');args=parser.parse_args()
    {'prepare':prepare,'pilot':pilot,'supervisor':lambda:supervisor(args.resume),'launch':launch}[args.command]()
