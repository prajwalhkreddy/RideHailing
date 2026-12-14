"""Prepare, validate and launch only the first Recording 17 normalized 18D arm."""
from pathlib import Path
import os,sys,json,hashlib,gzip,pickle,time,traceback,subprocess,resource,shutil
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
from src.routing_study.core import Topology,Normalizer,fingerprint,ACTIONS,OFFSETS
from src.routing_study.action_support import supported_decision,validate_binding,CONTRACT as SUPPORT,FINGERPRINT
from src.routing_study.checkpoint import atomic,Ownership
from src.routing_study.recording17 import (CONTRACT,CE_CONTRACT,Transform,raw_context,teacher,
    preference_population,response_distribution,FixedMemoryLearner,logit_metrics)

BASE=ROOT/'results_v2/routing_policy/recording_16_standalone_study'
OLD=BASE/'action_support_v1/activation_v1/comparison_campaign_v1'
OUT=ROOT/'results_v2/routing_policy/recording_17_eq19_routing_v1'

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

def js(p,v):atomic(Path(p),json.dumps(v,indent=2,allow_nan=False).encode())
def csv(p,rows):atomic(Path(p),pd.DataFrame(rows).to_csv(index=False).encode())
def rel(p):return str(Path(p).resolve().relative_to(ROOT))
def numeric_list(a):
    return [None if not np.isfinite(v) else float(v) for v in np.asarray(a).ravel()]

def memory_annotations(utilities,masks,labels,grids):
    ordered=np.sort(np.where(masks,utilities,-np.inf),axis=-1)
    best=ordered[...,-1];second=np.where(masks.sum(-1)>1,ordered[...,-2],np.nan)
    return dict(max_utility=best,second_best_utility=second,utility_gap=best-second,
        tie_count=np.sum(np.where(masks,utilities,-np.inf)==best[...,None],axis=-1),
        selected_target=np.take_along_axis(grids,labels[...,None],axis=-1)[...,0],
        executed_next_grid=np.take_along_axis(grids,labels[...,None],axis=-1)[...,0],
        manuscript_y=labels+1)

def source_configuration():
    c=json.loads((OLD/'hop1/frozen_configuration.json').read_text());validate_binding(c)
    if c['fleet_count']!=1000 or len(c['training_times'])!=192 or len(c['evaluation_times'])!=624:
        raise ValueError('Historical schedule/population mismatch')
    return c

def prepare():
    if OUT.exists():raise RuntimeError('Refuse to overwrite versioned study')
    OUT.mkdir(parents=True,mode=0o700);os.chmod(OUT,0o700)
    (OUT/'inputs').mkdir(mode=0o700);(OUT/'checkpoints').mkdir(mode=0o700);(OUT/'rounds').mkdir(mode=0o700)
    c=source_configuration();hashes={}
    def bind(p,expected=None):
        p=Path(p);h=sha(p)
        if expected and h!=expected:raise ValueError('SOURCE_MISMATCH '+str(p))
        hashes[rel(p)]=h
    bind(OLD/'hop1/frozen_configuration.json')
    receipts=OLD/'recovery_001/checkpoint_integrity_validation.json';bind(receipts)
    original=json.loads(receipts.read_text())['1']['partition_hashes']
    for p,h in c['source_hashes'].items():bind(ROOT/p,h)
    bind(ROOT/c['topology'],c['historical_source_hashes'][c['topology']])
    bind(ROOT/c['bundle'],c['bundle_sha256']);bind(ROOT/c['bundle_manifest'],c['bundle_manifest_sha256'])
    sources=[]
    for name in ['Final_Routing_Policy_Implementation_Guidelines_Recordings_17_Equation19.docx',
                 'FINAL_COMBINED_MASTER_DOCUMENT_NO_CONTENT_OMITTED.docx','MASTER DOCUMENT1.docx',
                 'MASTER DOCUMENT2.docx','Recording_16_16_2_Implementation_Roadmap.docx']:
        p=ROOT/'notebooks/plan/masterdocument'/name
        if p.exists():bind(p);sources.append(rel(p))
    for p in [ROOT/'results_v2/publication/recording_16_learning_review_v1/Recording_16_Learning_Review_Meeting_Edition_v1_1.pdf',
              BASE/'optimization_result_audit_v1/validation.json',BASE/'fedavg_optimizer_state_isolation_v1/final_validation.json']:
        bind(p)
    with np.load(ROOT/c['bundle'],allow_pickle=False) as f:
        stats=f['statistics'];times=pd.to_datetime(f['times'].astype(str),utc=True)
        cut=pd.to_datetime(f['observation_cutoffs'].astype(str),utc=True)
    if not (cut<=times).all() or times.max()>=pd.Timestamp('2026-03-01T05:00Z'):
        raise ValueError('Causal/protected time boundary')
    ix={str(t):i for i,t in enumerate(times)}
    top=Topology(pd.read_parquet(ROOT/c['topology']))
    prefs=preference_population(c['seed']);pmins=prefs*c['Pbase']
    raw=np.empty((192,1000,9,2));origins=np.empty((192,1000),np.int64)
    grids=np.empty((192,1000,9),np.int64);geo=np.empty((192,1000,9),bool)
    masks=np.empty_like(geo);utilities=np.empty_like(masks,dtype=float);labels=np.empty((192,1000),np.int64)
    original_check_count=0;cache={};rows_unique=set()
    for j,t in enumerate(c['training_times']):
        p=OLD/f'hop1/partitions/round_{j+1:04d}.json.gz';bind(p,original[p.name])
        rows=json.loads(gzip.decompress(p.read_bytes()))['restricted_decisions']
        if len(rows)!=1000 or [r['vehicle_id'] for r in rows]!=list(range(1000)):
            raise ValueError('Original local-memory identity/order')
        for i,r in enumerate(rows):
            if r['timestamp']!=t or r['preference']!=c['Pbase']:raise ValueError('Historical identity')
            key=(j,int(r['grid']))
            if key not in cache:cache[key]=raw_context(top,key[1],stats[ix[t]])
            a,g,gg,m=cache[key]
            u,y,_,_=teacher(a,m,pmins[i]);old_u,old_y,_,_=teacher(a,m,c['Pbase'])
            if not np.array_equal(m,r['valid_action_mask']) or old_y!=r['learning_label']:
                raise ValueError('Approved mask/teacher reconciliation')
            for candidate in r['candidates']:
                action=candidate['first_action']
                if candidate['available'] and (not np.allclose(a[action],[candidate['mean'],candidate['sd']],rtol=0,atol=1e-12) or old_u[action]!=candidate['utility']):
                    raise ValueError('Raw source/utility reconciliation')
            raw[j,i]=a;grids[j,i]=g;geo[j,i]=gg;masks[j,i]=m;utilities[j,i]=u;labels[j,i]=y;origins[j,i]=r['grid']
            original_check_count+=1
            rows_unique.add((t,i,r['grid']))
    transform=Transform.fit(raw);x,_=transform.apply(raw)
    # Keep all raw private evidence once, rather than duplicate expanded CSVs.
    np.savez_compressed(OUT/'inputs/training_memory.npz',raw=raw,x=x,origins=origins,grids=grids,
        geographic_masks=geo,masks=masks,utilities=utilities,y=labels,pmin=pmins,
        preference_multipliers=prefs,times=np.array(c['training_times']),
        **memory_annotations(utilities,masks,labels,grids))
    contexts=BASE/'frozen_generalization_diagnosis_v1/development_outputs_hop1.csv';bind(contexts)
    f=pd.read_csv(contexts,dtype={'mask':str});devraw=[];devmask=[];devgrids=[];devy=[]
    for r in f.itertuples():
        if r.timestamp not in c['evaluation_times']:raise ValueError('Nondevelopment context')
        a,g,gg,m=raw_context(top,int(r.origin),stats[ix[r.timestamp]])
        ys=[teacher(a,m,c['Pbase']*q)[1] for q in [.5,1.,1.5]]
        if ''.join(map(str,m.astype(int)))!=r.mask or ys!=[r.label_p05,r.label_p10,r.label_p15]:
            raise ValueError('Development teacher/support changed')
        devraw.append(a);devmask.append(m);devgrids.append(g);devy.append(ys)
    devraw=np.array(devraw);devx,range_counts=transform.apply(devraw)
    if len(f)!=7384:raise ValueError('Fixed development population')
    np.savez_compressed(OUT/'inputs/development_contexts.npz',raw=devraw,x=devx,masks=devmask,
        grids=devgrids,y=devy,origins=f.origin.values,times=f.timestamp.values.astype(str))
    js(OUT/'normalization_bounds.json',dict(**transform.state(),fit_population='192000 fixed Jan6-17 training experiences',
        fit_start=c['training_times'][0],fit_end=c['training_times'][-1],units='USD mean and population SD',
        source='raw training memories reconstructed from verified causal bundle',missing='NaN raw; zero encoded public state with unavailable action masked',
        development={k:v for k,v in range_counts.items() if k!='bin_indices'},
        exceedance='Keep finite normalized values outside training range; count explicitly; no clipping or refit',retrospective_feb15_scaling_reused=False))
    js(OUT/'quantization_contract.json',dict(version='TRAIN_FEATURE_MIDPOINT_10_V1',bins=10,
        fit='Per-relative-feature supported training values only',low=transform.low.tolist(),high=transform.high.tolist(),
        edges='Left closed/right open; final right endpoint included; under/overflow map to edge-bin midpoint and are counted explicitly',
        constant_features='Preserve constant value',missing='Retain missing observation mask; zero model encoding',
        utility='Always raw; never quantized',execution='Implemented/tested; E4 not launched'))
    # Genuine stratified examples, with explicit gaps and unsupported null utilities.
    gaps=np.empty_like(labels,dtype=float)
    sorted_u=np.sort(np.where(masks,utilities,-np.inf),axis=2)
    gaps[:]=sorted_u[:,:,-1]-sorted_u[:,:,-2]
    chosen=[]
    conditions={'STAY':labels==0,'MOVE':labels!=0,'TIE':gaps==0,
        'SMALL_POSITIVE_GAP':(gaps>0)&(gaps<.01),'LARGE_GAP':gaps>.5,
        'BOUNDARY':~geo.all(2),'PRICE_UNAVAILABLE':geo.any(2)&(geo!=masks).any(2)}
    for name,condition in conditions.items():
        for multiplier in [.5,1.,1.5]:
            hits=np.argwhere(condition & (prefs[None,:]==multiplier))
            if len(hits):chosen.append((name,*map(int,hits[0])))
    examples=[]
    for category,j,i in chosen:
        a=raw[j,i];u,y,best,second=teacher(a,masks[j,i],pmins[i]);q,qi=transform.apply(a,True)
        row=dict(category=category,client_id=i,source_slot=j+1,timestamp=c['training_times'][j],origin_grid=int(origins[j,i]),
            pmin=float(pmins[i]),preference_multiplier=float(prefs[i]),raw_state=json.dumps(numeric_list(a)),
            normalized_state=json.dumps(x[j,i].tolist()),quantized_state=json.dumps(q.tolist()),
            quantization_bin_indices=json.dumps(qi['bin_indices'].ravel().tolist()),
            candidate_grids=json.dumps(grids[j,i].tolist()),geographic_mask=json.dumps(geo[j,i].tolist()),
            price_support_mask=json.dumps(masks[j,i].tolist()),feasible_action_mask=json.dumps(masks[j,i].tolist()),
            chosen_y_zero_based=y,chosen_y_one_based=y+1,next_grid=int(grids[j,i,y]),target_grid=int(grids[j,i,y]),
            max_utility=best,second_best_utility=second,utility_gap=None if second is None else best-second,
            ties=int(np.sum(u[masks[j,i]]==best)),tie_rule='STAY then clockwise first-hop order',
            utility_units='Normal-tail probability',source_partition=f'round_{j+1:04d}.json.gz')
        row.update({f'utility_{k}':None if not masks[j,i,k] else float(u[k]) for k in range(9)})
        examples.append(row)
    csv(OUT/'local_memory_examples.csv',examples)
    js(OUT/'local_memory_validation.json',dict(status='PASS',examples=192000,unique_source_client_slot_origin=len(rows_unique),
        original_teacher_and_mask_reconciliations=original_check_count,development_contexts=len(f),
        development_labels_unchanged=True,empty_masks=int((~masks.any(2)).sum()),
        new_mixed_teacher_counts=np.bincount(labels.ravel(),minlength=9).tolist(),
        illustrative_categories={k:int(v.sum()) for k,v in conditions.items()},
        own_distance_or_private_features_in_network=False,source_population='Original hop1 occupancy contexts; mixed preferences relabeled explicitly, not a new physical rollout'))
    js(OUT/'training_population_manifest.json',dict(original_examples=192000,unique_identity_examples=len(rows_unique),
        clients=1000,examples_per_client=192,batch_size=64,collection_warmup='All 192 records/client prepared before offline fitting; no invented new slots',
        schedule='Each client independently shuffles 192 indices; three consecutive batches of64 exhaust each epoch; repeat deterministically',
        rounds=500,global_broadcasts=500,local_optimizer_updates=500000,example_presentations=32000000,
        repeat_presentations_beyond_first_exposure=31808000,training_times=c['training_times'],development_times=c['evaluation_times'],
        fit='Offline fixed dataset, not prospective online Jan6 fitting',original_homogeneous_comparison='Historical reference only; preferences and normalization differ'))
    js(OUT/'preference_protocol.json',dict(training='Heterogeneous primary population',multipliers=[.5,1.,1.5],counts=[500,250,250],
        assignment_seed=42,assignment='Independent default_rng(42) shuffle; fixed client IDs',Pbase=c['Pbase'],
        prior_identity='Same 50/25/25 group proportions and Pbase as Recording16 frozen mixture; new assignment, not identical historical trajectories',
        evaluation='All same 7384 states; each supplied to 1000 simulated clients in each homogeneous group and the fixed mixture',
        targets='Utility teacher only, never model-selected actions',public_features='18 mean/SD entries; no Pmin or client ID',
        privacy='NONPRIVATE; local memory, preferences and checkpoints restricted permissions; not DP'))
    for p in [Path(__file__),ROOT/'src/routing_study/recording17.py',ROOT/'src/routing_study/optimizer_state_control.py',ROOT/'tests/test_recording17_routing_study.py']:
        bind(p)
    for p in sorted((OUT/'inputs').glob('*.npz')):bind(p)
    for name in ['normalization_bounds.json','quantization_contract.json','training_population_manifest.json','preference_protocol.json']:
        bind(OUT/name)
    js(OUT/'source_identity.json',dict(hashes=hashes,documents=sources,
        original_paper_and_recording17_transcripts='Not separately found in repository/document locations searched; Documents/Downloads access denied by macOS. Printed equation verified through available guide and masters; no claim of independent transcript verification.',
        raw_quarter_parquet='Not opened; prior source lineage retained in verified bundle manifest',protected_labels_accessed=False))
    config=dict(version=CONTRACT,ce_contract=CE_CONTRACT,action_support_contract=SUPPORT,action_support_fingerprint=FINGERPRINT,
        source_identity_sha256=sha(OUT/'source_identity.json'),seed=42,clients=1000,dimension=18,hidden=[64,32],actions=list(ACTIONS),
        privacy='NONPRIVATE',utilities=['U1'],charging_Z=False,optimizer='Adam',learning_rate=.001,local_optimizer_state='Persistent per-client moments/iterations across global broadcasts',
        batch_size=64,local_steps_per_round=1,round_limit=500,source_slots=192,
        aggregation='Float64 accumulation of equal-client parameters; float32 global broadcast',
        loss='Mean pre-update local masked logit CE; one conditional softmax',input='NORMALIZED_ONLY',
        minimum_free_bytes=5*1024**3,maximum_rss_bytes=6*1024**3,maximum_output_bytes=4*1024**3,maximum_worker_seconds=24*3600,
        checkpoint='Atomic round payload + full learner/RNG checkpoint + current pointer; current and previous retained',
        evaluation='Fixed 7384 development contexts, full192000 training examples; no rollout',Pbase=c['Pbase'],
        additional_experiments_authorized=False)
    js(OUT/'scientific_contract.json',config)
    (OUT/'geometry_reconciliation.md').write_text('# Geometry reconciliation\n\n18D verified: '+str(list(OFFSETS))+'; interleaved mean/SD; actions '+str(ACTIONS)+'. One-based1–9 maps exactly to code0–8.\n\n36D/54D BLOCKED: guide gives18/27 positions but no explicit offsets, ordering or first-hop mapping. Prior topology has25/49 positions and50D/98D; these are not renamed, cropped or padded. Missing one-hop geographic observations are masked structural entries, not fabricated grids.\n')
    (OUT/'requirements_traceability.md').write_text('# Recording17 contract traceability\n\nGuide §1/master Eq19: routing-only Y mean CE implemented; Z/OR excluded. Eq21: equal participating-client parameter average, distinct from scalar loss averaging. §2:18D supported;36/54 blocked by unspecified geometry. §3:64–32 baseline and128–64 interface; only baseline authorized now. §§4–6: raw memory, population SD, U1 sigma floor1e-6, train-only normalization and10-bin midpoint interface tested. §§8–10:500 true aggregations, per-client pre-update CE and frozen model/teacher response distributions. §§13–14: NONPRIVATE only; DP, capacity, quantized and higher-hop campaigns remain unlaunched.\n\nOriginal paper/transcripts unavailable separately; guide and masters provide equation/source interpretation. Causal completed-trip availability is an assumption, not TLC publication latency. January6–17/February16–28 boundaries preserved; March labels unopened.\n')
    (OUT/'README.md').write_text('# Recording17 routing-only Equation19 — v1\n\nNew isolated18D, normalized, NONPRIVATE study. Fresh64–32–9, Adam0.001; fixed192000 historical client/slot/origin contexts with explicitly new50/25/25 preferences. No MD3 modification. Offline fixed-memory training; 500 actual equal-client FedAvg rounds,500000 local steps,32million presentations; not500 chronological slots. Persistent local Adam is retained; the negative reset experiment is not repeated.\n\nTraining-only mean/SD maxima replace retrospective February15 scaling. Finite out-of-training-range normalized development values are retained and counted, never refitted. Quantizer is implemented/tested but not run. Unsupported raw observations remain null with explicit masks and zero public encoding, never invented U1. Local outputs/checkpoints contain private research information and are mode600 under a mode700 study directory. No DP claim.\n\nHigher-hop36D/54D are blocked: no source-supported offsets. Guide available; original paper/17 transcripts not separately accessible. No additional matrix arm starts automatically.\n\nFrozen evaluation uses identical7384 public states for homogeneous0.5/1/1.5 and mixed1000-client utility responses. Expected policy U1 and greedy U1 are modeled values, not realized trips or observed satisfaction. Historical homogeneous FedAvg is not directly matched. Falling loss alone will not be called convergence.\n\n')
    for name in ['scientific_contract.json','source_identity.json','geometry_reconciliation.md','requirements_traceability.md','local_memory_examples.csv','local_memory_validation.json','normalization_bounds.json','quantization_contract.json','training_population_manifest.json','preference_protocol.json']:
        with (OUT/'README.md').open('a') as f:f.write(f'- [{name}]({name})\n')
    js(OUT/'status.json',dict(state='PREPARED_NOT_LAUNCHED',identity=fingerprint(config)))
    print(json.dumps(dict(status='PREPARED',examples=len(rows_unique),development=len(devraw),bounds=transform.bounds.tolist(),development_exceedances={k:v for k,v in range_counts.items() if k!='bin_indices'})))

def verify():
    c=json.loads((OUT/'scientific_contract.json').read_text());validate_binding(c)
    if c['version']!=CONTRACT or c['round_limit']!=500 or c['clients']!=1000 or c['input']!='NORMALIZED_ONLY':
        raise ValueError('Study boundary mismatch')
    if sha(OUT/'source_identity.json')!=c['source_identity_sha256']:raise ValueError('Source manifest mismatch')
    m=json.loads((OUT/'source_identity.json').read_text())
    for p,h in m['hashes'].items():
        if sha(ROOT/p)!=h:raise ValueError('SOURCE_MISMATCH '+p)
    return c,fingerprint(c)

def guards(c,start):
    if shutil.disk_usage(OUT).free<c['minimum_free_bytes']:raise RuntimeError('PHYSICAL_DISK_GUARD')
    rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=='darwin' else 1024)
    if rss>c['maximum_rss_bytes']:raise RuntimeError('RSS_GUARD')
    size=sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file())
    if size>c['maximum_output_bytes']:raise RuntimeError('OUTPUT_GUARD')
    if time.monotonic()-start>c['maximum_worker_seconds']:raise RuntimeError('WALL_CLOCK_GUARD')
    return dict(peak_rss_bytes=rss,output_bytes=size,free_bytes=shutil.disk_usage(OUT).free)

def commit(directory,identity,learner,record,clients,indices,history):
    directory=Path(directory);directory.mkdir(exist_ok=True,parents=True)
    n=learner.federation_rounds
    payload=dict(identity=identity,state=learner.state(),record=record,clients=clients,indices=indices,history=history)
    blob=gzip.compress(pickle.dumps(payload,protocol=5),compresslevel=1,mtime=0)
    file=directory/f'round_{n:04d}.pkl.gz'
    if file.exists():raise ValueError('Refuse to overwrite committed generation')
    atomic(file,blob);receipt=dict(file=file.name,sha256=sha(file),identity=identity,round=n)
    js(directory/'current.json',receipt)
    for p in directory.glob('round_*.pkl.gz'):
        if int(p.name.split('_')[1].split('.')[0])<n-1:p.unlink()
    return receipt

def restore(directory,identity,learner):
    directory=Path(directory);r=json.loads((directory/'current.json').read_text())
    if r['identity']!=identity or Path(r['file']).name!=r['file']:raise ValueError('Checkpoint identity/path')
    p=directory/r['file']
    if sha(p)!=r['sha256']:raise ValueError('Checkpoint hash mismatch')
    s=pickle.loads(gzip.decompress(p.read_bytes()))
    if s['identity']!=identity or s['state']['federation_rounds']!=r['round']:raise ValueError('Checkpoint round/contract')
    learner.restore(s['state']);return s

def write_round(s):
    if not s['record']:return
    n=s['record']['round'];path=OUT/'rounds'/f'round_{n:04d}.json.gz'
    payload=dict(identity=s['identity'],record=s['record'],clients=s['clients'],batch_indices=s['indices'].tolist())
    blob=gzip.compress(json.dumps(payload,allow_nan=False).encode(),mtime=0)
    if path.exists() and path.read_bytes()!=blob:raise ValueError('Conflicting scientific round evidence')
    atomic(path,blob)
    csv(OUT/'aggregation_history.csv',s['history'])

def pilot():
    c,identity=verify();start=time.monotonic()
    with np.load(OUT/'inputs/training_memory.npz',allow_pickle=False) as f:x=f['x'];y=f['y'];m=f['masks']
    # Full participating population once; a tiny second-round fork checks resume.
    l=FixedMemoryLearner(identity);w0=hashlib.sha256(pickle.dumps(l.global_weights,5)).hexdigest()
    rec,clients,ix=l.train_round(x,y,m);duration=time.monotonic()-start
    directory=OUT/'pilot_checkpoint';commit(directory,identity,l,rec,clients,ix,[rec])
    resumed=FixedMemoryLearner(identity);restore(directory,identity,resumed)
    # Continue with the same complete population and schedule: exact real round2.
    a,ac,ai=l.train_round(x,y,m);b,bc,bi=resumed.train_round(x,y,m)
    equal=all(np.array_equal(v,w) for v,w in zip(l.global_weights,resumed.global_weights))
    equal=equal and np.array_equal(ai,bi) and a==b and ac==bc
    for i in l.optimizers:
        equal=equal and all(np.array_equal(v,w) for v,w in zip(l.optimizers[i],resumed.optimizers[i]))
    if not equal:raise ValueError('Pilot resumed round differs')
    if len(set(y.ravel()))<2 or not all(v['gradient_l2']>0 for v in clients):raise ValueError('Pilot gradients/labels')
    z=l.logits(x[0]);metrics,*_=logit_metrics(z,y[0],m[0])
    resources=guards(c,start)
    result=dict(status='PASS',technical_only=True,published_experiment=False,full_clients=1000,
        independent_rounds_executed=2,resumed_rounds_executed=1,exact_resume=True,
        first_round_seconds=duration,estimated_500_round_seconds=duration*500,
        initial_weights_sha256=w0,teacher_classes=int(len(set(y.ravel()))),mean_gradient=float(np.mean([v['gradient_l2'] for v in clients])),
        finite_probe_metrics=metrics,resources=resources,checkpoint_bytes=sum(p.stat().st_size for p in directory.glob('*')))
    if result['estimated_500_round_seconds']>c['maximum_worker_seconds']*.9:raise RuntimeError('Pilot runtime estimate exceeds worker bound')
    js(OUT/'pilot_validation.json',result);print(json.dumps(result),flush=True)

def evaluate(learner,c,identity,history,start):
    rows=[];confusions=[];responses=[]
    before=hashlib.sha256(pickle.dumps(learner.state(),5)).hexdigest()
    with np.load(OUT/'inputs/training_memory.npz',allow_pickle=False) as f:
        x=f['x'].reshape(-1,18);y=f['y'].ravel();m=f['masks'].reshape(-1,9)
        z=learner.logits(x);r,cm,*_=logit_metrics(z,y,m);rows.append(dict(population='TRAIN',**r))
        for a in range(9):
            for b in range(9):confusions.append(dict(population='TRAIN',teacher=a,predicted=b,count=float(cm[a,b])))
        np.savez_compressed(OUT/'training_outputs.npz',logits=z,labels=y,masks=m)
    with np.load(OUT/'inputs/development_contexts.npz',allow_pickle=False) as f:
        raw=f['raw'];x=f['x'];ys=f['y'];m=f['masks'];origins=f['origins'];times=f['times']
    z=learner.logits(x) # exactly one frozen network pass per common public state
    group_multipliers={'H05':np.full(1000,.5),'H10':np.ones(1000),'H15':np.full(1000,1.5),'MIXED':preference_population()}
    for group,pref in group_multipliers.items():
        if group=='MIXED':
            r,cm,_,_,_,_=logit_metrics(np.repeat(z,3,0),ys.ravel(),np.repeat(m,3,0),np.tile([.5,.25,.25],len(z)))
        else:r,cm,_,_,_,_=logit_metrics(z,ys[:,['H05','H10','H15'].index(group)],m)
        rows.append(dict(population=group,**r))
        for a in range(9):
            for b in range(9):confusions.append(dict(population=group,teacher=a,predicted=b,count=float(cm[a,b])))
    _,_,_,_,probs,_=logit_metrics(z,ys[:,1],m)
    for j,a in enumerate(raw):
        if j%256==0:guards(c,start)
        for group,pref in group_multipliers.items():
            counts,empirical,labels,utils=response_distribution(a,m[j],pref*c['Pbase'])
            if counts.sum()!=1000 or counts[~m[j]].sum()!=0:raise ValueError('Response denominator/feasibility')
            finite_utils=np.where(m[j],utils,0.)
            row=dict(context=j,timestamp=str(times[j]),origin=int(origins[j]),group=group,responses=1000,
                euclidean_distance=float(np.linalg.norm(probs[j]-empirical)),
                teacher_mean_u1=float(np.mean(utils[np.arange(1000),labels])),
                policy_expected_u1=float(np.mean(finite_utils@probs[j])),
                policy_greedy_u1=float(np.mean(utils[:,probs[j].argmax()])))
            row.update({f'predicted_{k}':float(probs[j,k]) for k in range(9)})
            row.update({f'response_count_{k}':int(counts[k]) for k in range(9)})
            row.update({f'empirical_{k}':float(empirical[k]) for k in range(9)})
            responses.append(row)
    after=hashlib.sha256(pickle.dumps(learner.state(),5)).hexdigest()
    if before!=after:raise ValueError('Frozen evaluation changed learner/RNG')
    csv(OUT/'evaluation_metrics.csv',rows);csv(OUT/'action_confusion.csv',confusions)
    csv(OUT/'response_distributions.csv',responses)
    f=pd.DataFrame(responses);summary=f.groupby('group')[['euclidean_distance','teacher_mean_u1','policy_expected_u1','policy_greedy_u1']].mean().reset_index()
    atomic(OUT/'preference_utility_summary.csv',summary.to_csv(index=False).encode())
    np.savez_compressed(OUT/'development_outputs.npz',logits=z,probabilities=probs,labels=ys,masks=m)
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    figdir=OUT/'figures';figdir.mkdir(exist_ok=True)
    fig,ax=plt.subplots(figsize=(8,4));fround=pd.DataFrame(history)
    ax.plot(fround['round'],fround.mean_local_ce,linewidth=1)
    ax.set(xlabel='Actual FedAvg communication round',ylabel='Mean client-local Eq. (19) loss (nats)',title='Routing-only Y objective; pre-update, raw unsmoothed mean')
    fig.tight_layout();fig.savefig(figdir/'equation19_loss.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(11,7))
    for ax,group in zip(axes.ravel(),group_multipliers):
        r=f[(f.context==0)&(f.group==group)].iloc[0];a=np.arange(9)
        ax.bar(a-.2,[r[f'predicted_{k}'] for k in a],.4,label='Frozen model')
        ax.bar(a+.2,[r[f'empirical_{k}'] for k in a],.4,label='Simulated utility responses')
        ax.set(title=f'{group}; context0; distance={r.euclidean_distance:.4f}',xticks=a,xticklabels=ACTIONS,ylabel='Probability');ax.legend(fontsize=7)
    fig.tight_layout();fig.savefig(figdir/'response_distributions.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(12,4))
    for ax,j in zip(axes,[0,len(raw)//2,len(raw)-1]):
        r=f[(f.context==j)&(f.group=='MIXED')].iloc[0];actions=np.arange(9)
        ax.bar(actions-.2,[r[f'predicted_{k}'] for k in actions],.4,label='Frozen model')
        ax.bar(actions+.2,[r[f'empirical_{k}'] for k in actions],.4,label='Utility responses')
        ax.set(title=f'Context {j}, origin {origins[j]}',xticks=actions,xticklabels=ACTIONS,ylabel='Probability')
        ax.legend(fontsize=7)
    fig.tight_layout();fig.savefig(figdir/'multiple_context_response_examples.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,4));axes[0].bar(summary.group,summary.euclidean_distance)
    axes[0].set(ylabel='Mean nine-class Euclidean distance',title='7384 identical public contexts')
    axes[1].bar(summary.group,summary.policy_expected_u1);axes[1].set(ylabel='Policy expected U1',title='Modeled utility; not observed satisfaction')
    fig.tight_layout();fig.savefig(figdir/'response_and_utility_summary.png',dpi=160);plt.close(fig)
    verify();guards(c,start)
    if learner.federation_rounds!=500 or learner.optimizer_updates!=500000 or len(history)!=500:
        raise ValueError('Final communication/update count mismatch')
    if len(list((OUT/'rounds').glob('round_*.json.gz')))!=500:raise ValueError('Missing round evidence')
    with (OUT/'README.md').open('a') as f:
        f.write('\n## Completed normalized one-hop arm\n\n500 actual FedAvg rounds;500000 local updates;32million presentations. Fixed-source training and7384 frozen development contexts evaluated. Quantized/capacity/higher-hop arms remain unrun. No inference of convergence from loss alone.\n\n')
        f.write('|'+ '|'.join(summary.columns)+'|\n|'+'|'.join(['---']*len(summary.columns))+'|\n')
        for row in summary.itertuples(index=False,name=None):f.write('|'+ '|'.join(map(str,row))+'|\n')
        f.write('\n')
        for name in ['aggregation_history.csv','evaluation_metrics.csv','action_confusion.csv','response_distributions.csv','preference_utility_summary.csv','final_validation.json']:
            f.write(f'- [{name}]({name})\n')
        for p in sorted(figdir.glob('*.png')):f.write(f'\n![{p.stem}](figures/{p.name})\n')
    artifacts=[OUT/n for n in ['aggregation_history.csv','evaluation_metrics.csv','action_confusion.csv','response_distributions.csv','preference_utility_summary.csv','training_outputs.npz','development_outputs.npz']]+list(figdir.glob('*.png'))
    js(OUT/'final_validation.json',dict(status='COMPLETE',identity=identity,rounds=500,optimizer_updates=500000,
        presentations=32000000,development_contexts=7384,response_scenarios=4,valid_responses_per_context=1000,
        frozen_state_unchanged=True,source_hashes_unchanged=True,protected_data_access=False,privacy='NONPRIVATE',
        artifacts={rel(p):sha(p) for p in artifacts}))

def worker(resume=False):
    with Ownership(OUT/'worker.lock'):
        start=time.monotonic()
        try:
            c,identity=verify();guards(c,start);l=FixedMemoryLearner(identity)
            history=[];pointer=OUT/'checkpoints/current.json'
            if pointer.exists():
                if not resume:raise ValueError('Existing scientific checkpoint requires explicit --resume')
                s=restore(OUT/'checkpoints',identity,l);history=s['history'];write_round(s)
                # Preserve uncommitted generations for audit, never silently use them.
                for p in (OUT/'checkpoints').glob('round_*.pkl.gz'):
                    if int(p.name.split('_')[1].split('.')[0])>l.federation_rounds:
                        p.rename(p.with_name(p.name+f'.uncommitted.{time.time_ns()}'))
            else:
                if resume:raise ValueError('No valid checkpoint to resume')
                initial_hash=hashlib.sha256(pickle.dumps(l.global_weights,5)).hexdigest()
                if initial_hash!=json.loads((OUT/'pilot_validation.json').read_text())['initial_weights_sha256']:
                    raise ValueError('Fresh initialization differs from validated pilot')
                js(OUT/'initialization.json',dict(identity=identity,seed=42,weights_sha256=initial_hash,fresh=True))
                commit(OUT/'checkpoints',identity,l,None,[],np.empty((0,0),int),[])
            with np.load(OUT/'inputs/training_memory.npz',allow_pickle=False) as f:x=f['x'];y=f['y'];m=f['masks']
            js(OUT/'status.json',dict(state='RUNNING',pid=os.getpid(),identity=identity,committed_round=l.federation_rounds,hard_stop=500))
            js(OUT/'startup_ready.json',dict(pid=os.getpid(),identity=identity,checkpoint=rel(pointer),fresh=not resume))
            while l.federation_rounds<500:
                guards(c,start);rec,clients,indices=l.train_round(x,y,m)
                rec['timestamp_utc']=pd.Timestamp.now(tz='UTC').isoformat();rec['checkpoint_generation']=f'round_{l.federation_rounds:04d}'
                history.append(rec);receipt=commit(OUT/'checkpoints',identity,l,rec,clients,indices,history)
                write_round(dict(identity=identity,record=rec,clients=clients,indices=indices,history=history))
                js(OUT/'status.json',dict(state='RUNNING',pid=os.getpid(),identity=identity,committed_round=l.federation_rounds,checkpoint=receipt,hard_stop=500))
                print(json.dumps(rec,allow_nan=False),flush=True)
            js(OUT/'status.json',dict(state='EVALUATING',pid=os.getpid(),committed_round=500,identity=identity))
            evaluate(l,c,identity,history,start)
            js(OUT/'status.json',dict(state='COMPLETE',pid=os.getpid(),committed_round=500,identity=identity,final_validation=rel(OUT/'final_validation.json')))
        except BaseException as e:
            trace=traceback.format_exc();print(trace,file=sys.stderr,flush=True)
            failure=dict(state='FAILED',pid=os.getpid(),exception=type(e).__name__,message=str(e),traceback=trace,
                         checkpoint=rel(OUT/'checkpoints/current.json'))
            js(OUT/'failure.json',failure);js(OUT/'status.json',failure);raise

def launch(resume=False):
    with Ownership(OUT/'launch.lock'):
        c,identity=verify();guards(c,time.monotonic())
        for name in ['pilot_validation.json','test_validation.json']:
            if json.loads((OUT/name).read_text())['status']!='PASS':raise ValueError('Missing passed validation '+name)
        with Ownership(OUT/'worker.lock'):pass
        if (OUT/'launch.json').exists() and not resume:raise ValueError('Existing launch; validated recovery only')
        if (OUT/'final_validation.json').exists():raise ValueError('Completed arm cannot relaunch')
        if resume and not (OUT/'checkpoints/current.json').exists():raise ValueError('Resume without checkpoint')
        for name in ['startup_ready.json','failure.json','launch.json']:
            p=OUT/name
            if p.exists():p.rename(p.with_name(p.name+f'.preserved.{time.time_ns()}'))
        env=os.environ.copy();env.update(TF_CPP_MIN_LOG_LEVEL='2',TF_NUM_INTEROP_THREADS='1',TF_NUM_INTRAOP_THREADS='1',OMP_NUM_THREADS='1',MPLCONFIGDIR='/private/tmp/recording17_mpl')
        command=[sys.executable,str(Path(__file__).resolve()),'worker']+(['--resume'] if resume else [])
        with (OUT/'execution.log').open('ab') as log,(OUT/'error.log').open('ab') as err:
            p=subprocess.Popen(command,cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=err,start_new_session=True,close_fds=True,env=env)
        caffeinate=subprocess.Popen(['/usr/bin/caffeinate','-i','-w',str(p.pid)],stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,start_new_session=True).pid if sys.platform=='darwin' else None
        receipt=dict(pid=p.pid,caffeinate_pid=caffeinate,identity=identity,run=str(OUT),status=str(OUT/'status.json'),log=str(OUT/'execution.log'),error=str(OUT/'error.log'),round_limit=500)
        js(OUT/'launch.json',receipt)
        deadline=time.monotonic()+45
        while time.monotonic()<deadline:
            if p.poll() is not None:raise RuntimeError('Worker exited at startup; inspect error.log')
            if (OUT/'startup_ready.json').exists():
                ready=json.loads((OUT/'startup_ready.json').read_text())
                if ready['pid']!=p.pid or ready['identity']!=identity:raise ValueError('Startup identity')
                receipt['startup_confirmed']=True;js(OUT/'launch.json',receipt);print(json.dumps(receipt),flush=True);return
            time.sleep(.25)
        raise RuntimeError('Startup not confirmed; existing process left untouched, do not duplicate')

if __name__=='__main__':
    os.chdir(ROOT)
    os.umask(0o077)
    import argparse
    p=argparse.ArgumentParser();p.add_argument('command',choices=['prepare','pilot','worker','launch']);p.add_argument('--resume',action='store_true');a=p.parse_args()
    {'prepare':prepare,'pilot':pilot,'worker':lambda:worker(a.resume),'launch':lambda:launch(a.resume)}[a.command]()
