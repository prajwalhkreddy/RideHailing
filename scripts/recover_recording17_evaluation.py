"""Bounded round-500 frozen evaluation recovery. No training commands."""
from pathlib import Path
import os,sys,json,gzip,pickle,hashlib,importlib.util,time,traceback,shutil
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
from src.routing_study.checkpoint import Ownership,atomic
from src.routing_study.recording17_recovery import (
    migrate,load_safe_archive,utc_strings,FrozenPolicy,isolated_outputs,record_failure)

spec=importlib.util.spec_from_file_location('recording17_original',ROOT/'scripts/recording17_routing_study.py')
runner=importlib.util.module_from_spec(spec);spec.loader.exec_module(runner)
B=runner.OUT
R=B/'evaluation_recovery_v1'
SOURCE=runner.BASE/'frozen_generalization_diagnosis_v1/development_outputs_hop1.csv'


def checked_checkpoint():
    c,identity=runner.verify()
    receipt=json.loads((B/'checkpoints/current.json').read_text())
    if (receipt['identity']!=identity or receipt['round']!=500 or receipt['file']!='round_0500.pkl.gz'):
        raise ValueError('Required round-500 recovery identity unavailable')
    path=B/'checkpoints'/receipt['file']
    if runner.sha(path)!=receipt['sha256']:
        raise ValueError('Checkpoint hash mismatch')
    # Existing trusted local checkpoint format, only after immutable identity/hash checks.
    payload=pickle.loads(gzip.decompress(path.read_bytes()))
    state=payload['state']
    if (payload['identity']!=identity or state['identity']!=identity or
        state['federation_rounds']!=500 or state['optimizer_updates']!=500000 or
        len(state['optimizers'])!=1000 or len(payload['history'])!=500):
        raise ValueError('Final state incomplete')
    if set(state['optimizers'])!=set(range(1000)) or any(int(v[0])!=500 for v in state['optimizers'].values()):
        raise ValueError('Client optimizer iteration mismatch')
    if any(not np.isfinite(a).all() for vs in state['optimizers'].values() for a in vs):
        raise ValueError('Nonfinite saved optimizer state')
    if [w.shape for w in state['global_weights']]!=[(18,64),(64,),(64,32),(32,),(32,9),(9,)]:
        raise ValueError('Network architecture mismatch')
    if any(not np.isfinite(w).all() for w in state['global_weights']):
        raise ValueError('Nonfinite final weights')
    return c,identity,receipt,payload


def check_rounds(payload,identity):
    hashes={};summary=[]
    expected_rng=np.random.default_rng(42);orders=None;cursor=192
    if len(list((B/'rounds').glob('round_*.json.gz')))!=500:
        raise ValueError('Incomplete committed round population')
    for n,history in enumerate(payload['history'],1):
        path=B/'rounds'/f'round_{n:04d}.json.gz'
        value=json.loads(gzip.decompress(path.read_bytes()))
        clients=value['clients'];record=value['record']
        if (value['identity']!=identity or record!=history or record['round']!=n or
            record['optimizer_updates']!=n*1000 or record['presentations']!=n*64000 or
            [v['client_id'] for v in clients]!=list(range(1000))):
            raise ValueError('Committed round/participation mismatch')
        if cursor==192:
            orders=np.stack([expected_rng.permutation(192) for _ in range(1000)]);cursor=0
        expected=orders[:,cursor:cursor+64];cursor+=64
        if not np.array_equal(value['batch_indices'],expected):
            raise ValueError('Recorded sampling sequence mismatch')
        losses=np.array([v['local_ce'] for v in clients])
        if not np.isfinite(losses).all() or (losses<0).any():raise ValueError('Invalid client Eq19 loss')
        if float(losses.mean())!=record['mean_local_ce'] or float(losses.std())!=record['std_local_ce']:
            raise ValueError('Per-client/mean loss mismatch')
        if not all(v['examples']==64 and sum(v[f'class_{k}_count'] for k in range(9))==64 for v in clients):
            raise ValueError('Client denominator mismatch')
        if not np.allclose([sum(v[f'class_{k}_ce_sum'] for k in range(9))/64 for v in clients],losses,rtol=1e-5,atol=1e-6):
            raise ValueError('Classwise loss reconciliation')
        for key in ['gradient_l2','local_change_l2']:
            a=np.array([v[key] for v in clients])
            if not np.isfinite(a).all() or not (a>0).any():raise ValueError('No genuine update evidence')
        hashes[runner.rel(path)]=runner.sha(path)
        summary.append(dict(round=n,clients=1000,mean_ce=losses.mean(),std_ce=losses.std(),
            minimum_ce=losses.min(),p25_ce=np.quantile(losses,.25),median_ce=np.median(losses),
            p75_ce=np.quantile(losses,.75),maximum_ce=losses.max()))
    if not np.array_equal(payload['indices'],expected) or payload['clients']!=clients:
        raise ValueError('Checkpoint last round differs from committed evidence')
    original=pd.read_csv(B/'aggregation_history.csv')
    if len(original)!=500 or not np.array_equal(original['round'],np.arange(1,501)):
        raise ValueError('History CSV round population')
    for key in ['mean_local_ce','std_local_ce','optimizer_updates','presentations']:
        np.testing.assert_allclose(original[key],[v[key] for v in payload['history']],rtol=1e-14,atol=1e-14)
    return hashes,summary


def prepare():
    if R.exists():raise ValueError('Recovery version exists; do not overwrite')
    with Ownership(B/'worker.lock'):
        c,identity,receipt,payload=checked_checkpoint()
        round_hashes,summary=check_rounds(payload,identity)
        original_status=json.loads((B/'status.json').read_text())
        if original_status['state']!='FAILED' or (B/'final_validation.json').exists():
            raise ValueError('Not the expected failed evaluation')
        R.mkdir(mode=0o700);(R/'inputs').mkdir(mode=0o700)
        for name in ['status.json','failure.json','execution.log','error.log']:
            path=B/name
            if path.exists():shutil.copy2(path,R/('original_'+name))
        source=pd.read_csv(SOURCE,dtype={'mask':str})
        migration=migrate(B,R/'inputs/development_contexts.npz',source,runner.sha)
        arrays=load_safe_archive(R/'inputs/development_contexts.npz')
        # Source-derived chronological schedule, not inferred from a display string.
        config=runner.source_configuration()
        expected=[(t,g) for t in config['evaluation_times'][::12] for g in range(142)]
        if list(zip(source.timestamp.tolist(),source.origin.tolist()))!=expected:
            raise ValueError('Original 52 x 142 schedule mismatch')
        times=pd.to_datetime(arrays['times_utc_ns'],unit='ns',utc=True)
        if times.max()>=pd.Timestamp('2026-03-01T05:00Z'):
            raise ValueError('Protected boundary violation')
        # Verify raw grid/time joins from the already-frozen causal bundle; no new examples.
        with np.load(ROOT/config['bundle'],allow_pickle=False) as bundle:
            bundle_times=utc_strings(bundle['times'].astype(str))[1]
            cuts=utc_strings(bundle['observation_cutoffs'].astype(str))[1]
            stats=bundle['statistics']
        if (cuts>bundle_times).any():raise ValueError('Causal source cutoff')
        index={int(t):i for i,t in enumerate(bundle_times)}
        top=runner.Topology(pd.read_parquet(ROOT/config['topology']))
        for j,(t,origin) in enumerate(zip(arrays['times_utc_ns'],arrays['origins'])):
            raw,grids,_,mask=runner.raw_context(top,int(origin),stats[index[int(t)]])
            np.testing.assert_array_equal(raw,arrays['raw'][j])
            np.testing.assert_array_equal(grids,arrays['grids'][j])
            np.testing.assert_array_equal(mask,arrays['masks'][j])
        transform=runner.Transform(**{k:v for k,v in json.loads((B/'normalization_bounds.json').read_text()).items() if k in ['bounds','low','high','bins']})
        np.testing.assert_array_equal(transform.apply(arrays['raw'])[0],arrays['x'])
        # Read-only links let the original evaluator validate original scientific bindings.
        for name in ['scientific_contract.json','source_identity.json','rounds','aggregation_history.csv']:
            (R/name).symlink_to(os.path.relpath(B/name,R))
        (R/'inputs/training_memory.npz').symlink_to(os.path.relpath(B/'inputs/training_memory.npz',R/'inputs'))
        runner.csv(R/'client_loss_variation.csv',summary)
        runner.js(R/'timestamp_migration.json',migration)
        preserved={**json.loads((B/'source_identity.json').read_text())['hashes'],**round_hashes}
        for path in [B/'scientific_contract.json',B/'source_identity.json',B/'checkpoints/current.json',
                     B/'checkpoints'/receipt['file'],B/'training_outputs.npz',B/'failure.json',B/'aggregation_history.csv']:
            preserved[runner.rel(path)]=runner.sha(path)
        report=dict(status='PASS',identity=identity,checkpoint=receipt,rounds_verified=500,
            client_records_verified=500000,optimizer_updates=500000,presentations=32000000,
            exact_batch_sequence=True,source_hashes=preserved,timestamp_migration=migration,
            no_training_updates=True,protected_data_access=False,
            serialization_cause='pandas 3.0.5 ArrowStringArray.astype(str) remains an extension array; np.asarray yields object dtype',
            source_time_definition='Original UTC evaluation_times, every twelfth 30-minute slot, February16-28 at 00/06/12/18 America/New_York; all142 grids per time',
            code_hashes={runner.rel(p):runner.sha(p) for p in [Path(__file__),ROOT/'src/routing_study/recording17_recovery.py',ROOT/'tests/test_recording17_recovery.py']})
        runner.js(R/'preflight_validation.json',report)
        (R/'README.md').write_text('# Recording 17 frozen evaluation recovery v1\n\nRecovery only from the original round-500 checkpoint. No optimizer is constructed by the inference-only policy. Original inputs, training code, checkpoints and failed-run evidence are preserved. The versioned safe development archive uses explicit Unicode UTC ISO-8601 timestamps and auxiliary int64 UTC nanoseconds; all other arrays are byte-identical.\n\nNorth-first actions and tie priority remain unchanged. Master left-first indexing differs; changing tie priority affected 5,720 saved labels in the prior static audit. No 36D/54D offsets are authorized.\n\nCompleted-trip availability is a research assumption. U1 is modeled utility, not realized trips or observed satisfaction. Homogeneous evaluation scenarios use the same mixed-trained model and common states, not separately trained homogeneous models.\n\nSee [preflight](preflight_validation.json), [migration](timestamp_migration.json) and [client variation](client_loss_variation.csv).\n')
        print(json.dumps(dict(status='RECOVERY_PREFLIGHT_PASS',rounds=500,contexts=7384,unchanged_scientific_members=migration['scientific_members_byte_identical'])),flush=True)


def verify_preservation(report):
    for path,digest in {**report['source_hashes'],**report['code_hashes']}.items():
        if runner.sha(ROOT/path)!=digest:raise ValueError('Preservation mismatch: '+path)
    if runner.sha(R/'inputs/development_contexts.npz')!=report['timestamp_migration']['corrected_sha256']:
        raise ValueError('Corrected archive mismatch')


def validate_outputs(directory,arrays):
    metrics=pd.read_csv(directory/'evaluation_metrics.csv')
    if metrics.population.tolist()!=['TRAIN','H05','H10','H15','MIXED'] or not np.isfinite(metrics.select_dtypes('number')).all().all():
        raise ValueError('Missing/nonfinite evaluation metrics')
    with np.load(directory/'development_outputs.npz',allow_pickle=False) as f:
        p=f['probabilities'];z=f['logits']
        np.testing.assert_array_equal(f['labels'],arrays['y']);np.testing.assert_array_equal(f['masks'],arrays['masks'])
    if p.shape!=(7384,9) or not np.isfinite(z).all() or not np.isfinite(p).all() or (p<0).any():raise ValueError('Policy probabilities')
    np.testing.assert_allclose(p.sum(1),1,rtol=0,atol=1e-12)
    if np.any(p[~arrays['masks']]!=0):raise ValueError('Infeasible policy mass')
    frame=pd.read_csv(directory/'response_distributions.csv');aggregate=[]
    if len(frame)!=7384*4:raise ValueError('Missing response scenarios')
    for group,pref in [('H05',[.5]*1000),('H10',[1.]*1000),('H15',[1.5]*1000),('MIXED',[.5]*500+[1.]*250+[1.5]*250)]:
        g=frame.loc[frame.group==group];indices=g.context.to_numpy()
        np.testing.assert_array_equal(indices,np.arange(7384));np.testing.assert_array_equal(g.origin,arrays['origins'])
        np.testing.assert_array_equal(utc_strings(g.timestamp.tolist())[1],arrays['times_utc_ns'])
        counts=g[[f'response_count_{k}' for k in range(9)]].to_numpy()
        empirical=g[[f'empirical_{k}' for k in range(9)]].to_numpy()
        predicted=g[[f'predicted_{k}' for k in range(9)]].to_numpy()
        expected=np.zeros_like(counts)
        weights=([1000,0,0] if group=='H05' else [0,1000,0] if group=='H10' else [0,0,1000] if group=='H15' else [500,250,250])
        for k,w in enumerate(weights):np.add.at(expected,(np.arange(7384),arrays['y'][:,k]),w)
        np.testing.assert_array_equal(counts,expected)
        np.testing.assert_allclose(empirical,counts/1000,rtol=0,atol=1e-15)
        np.testing.assert_allclose(predicted,p,rtol=0,atol=1e-15)
        np.testing.assert_allclose(g.euclidean_distance,np.linalg.norm(p-empirical,axis=1),rtol=0,atol=1e-14)
        if not np.isfinite(g.select_dtypes('number')).all().all():raise ValueError('Nonfinite response metric')
        # Independently check U1 and labels for three private preference values, using raw data.
        import math
        pbase=json.loads((B/'scientific_contract.json').read_text())['Pbase']
        u=[]
        for k,multiplier in enumerate([.5,1.,1.5]):
            raw=arrays['raw'];mask=arrays['masks'];a=np.zeros(mask.shape)
            q=(pbase*multiplier-raw[...,0])/np.maximum(raw[...,1],1e-6)/np.sqrt(2)
            a[mask]=np.fromiter((.5*math.erfc(v) for v in q[mask]),float,count=int(mask.sum()))
            np.testing.assert_array_equal(np.argmax(np.where(mask,a,-np.inf),axis=1),arrays['y'][:,k]);u.append(a)
        mix=sum(a*w/1000 for a,w in zip(u,weights))
        expected_u=(mix*p).sum(1);greedy_u=mix[np.arange(7384),p.argmax(1)]
        best=sum(a[np.arange(7384),arrays['y'][:,k]]*weights[k]/1000 for k,a in enumerate(u))
        for field,ref in [('policy_expected_u1',expected_u),('policy_greedy_u1',greedy_u),('teacher_mean_u1',best)]:
            np.testing.assert_allclose(g[field],ref,rtol=1e-12,atol=1e-12)
        row=dict(group=group,contexts=7384,responses_per_context=1000,
            mean_context_distance=float(g.euclidean_distance.mean()),
            distance_between_aggregate_distributions=float(np.linalg.norm(p.mean(0)-empirical.mean(0))))
        row.update({f'mean_predicted_{k}':float(p[:,k].mean()) for k in range(9)})
        row.update({f'mean_empirical_{k}':float(empirical[:,k].mean()) for k in range(9)})
        aggregate.append(row)
    runner.csv(directory/'aggregate_response_comparison.csv',aggregate)
    cm=pd.read_csv(directory/'action_confusion.csv');classrows=[]
    for row in metrics.itertuples():
        g=cm.loc[cm.population==row.population]
        if len(g)!=81:raise ValueError('Incomplete class confusion')
        a=g['count'].to_numpy().reshape(9,9);den=a.sum()
        np.testing.assert_allclose(den,row.N,rtol=0,atol=1e-8)
        np.testing.assert_allclose(np.trace(a)/den,row.accuracy,rtol=0,atol=1e-12)
        for k in range(9):classrows.append(dict(population=row.population,action=k,
            teacher_mass=float(a[k].sum()),predicted_mass=float(a[:,k].sum()),
            recall=None if a[k].sum()==0 else float(a[k,k]/a[k].sum())))
    runner.csv(directory/'classwise_metrics.csv',classrows)
    return dict(metrics=metrics.to_dict('records'),response_summary=aggregate,
                probability_and_response_validation='PASS',independent_raw_utility_validation='PASS')


def evaluate():
    report=json.loads((R/'preflight_validation.json').read_text())
    tests=json.loads((R/'regression_validation.json').read_text())
    if tests['status']!='PASS':raise ValueError('Recovery tests must pass before inference')
    with Ownership(B/'worker.lock'),Ownership(R/'recovery.lock'):
        verify_preservation(report);c,identity,receipt,payload=checked_checkpoint()
        if receipt!=report['checkpoint']:raise ValueError('Recovery checkpoint changed')
        if (B/'final_validation.json').exists():raise ValueError('Do not overwrite completed evaluation')
        n=1
        while (R/f'attempt_{n:03d}').exists():n+=1
        attempt=R/f'attempt_{n:03d}';attempt.mkdir(mode=0o700)
        # New attempts preserve any failed evaluation outputs and never replay training.
        for name in ['inputs','rounds','scientific_contract.json','source_identity.json','aggregation_history.csv']:
            (attempt/name).symlink_to(os.path.relpath(R/name,attempt))
        (attempt/'README.md').write_text('# Frozen evaluation attempt\n\nNo learning updates. See [recovery report](../README.md).\n')
        start=time.monotonic()
        try:
            runner.js(B/'status.json',dict(state='EVALUATING',phase='RECOVERY_ONLY',pid=os.getpid(),identity=identity,committed_round=500,recovery=runner.rel(attempt)))
            runner.guards(c,start)
            arrays=load_safe_archive(R/'inputs/development_contexts.npz')
            policy=FrozenPolicy(payload['state'],identity)
            before=hashlib.sha256(pickle.dumps(policy.state(),5)).hexdigest()
            probe=policy.logits(arrays['x'][:32]);np.testing.assert_array_equal(probe,policy.logits(arrays['x'][:32]))
            with isolated_outputs(runner,attempt):runner.evaluate(policy,c,identity,payload['history'],start)
            results=validate_outputs(attempt,arrays)
            after=hashlib.sha256(pickle.dumps(policy.state(),5)).hexdigest()
            if before!=after:raise ValueError('Saved scientific state mutated')
            for a,b in zip(policy.model.get_weights(),payload['state']['global_weights']):np.testing.assert_array_equal(a,b)
            # Original partial training output is independent exact forward-pass evidence.
            with np.load(B/'training_outputs.npz',allow_pickle=False) as old,np.load(attempt/'training_outputs.npz',allow_pickle=False) as new:
                for k in old.files:np.testing.assert_array_equal(old[k],new[k])
            verify_preservation(report);runner.guards(c,start)
            manifest=json.loads((attempt/'evaluation_generated_manifest.json').read_text())
            for path,h in manifest['artifacts'].items():
                if runner.sha(ROOT/path)!=h:raise ValueError('Output hash mismatch')
            for name in ['aggregate_response_comparison.csv','classwise_metrics.csv']:
                manifest['artifacts'][runner.rel(attempt/name)]=runner.sha(attempt/name)
            manifest.update(status='COMPLETE',recovery='FROZEN_EVALUATION_TIMESTAMP_RECOVERY_V1',
                checkpoint=receipt,timestamp_protocol=report['timestamp_migration'],
                training_updates_during_recovery=0,optimizer_constructed=False,
                original_partial_training_logits_exact=True,deterministic_probe_exact=True,
                preserved_state_sha256=before,independent_validation=results,
                recovery_preflight=runner.rel(R/'preflight_validation.json'),
                tests=tests,elapsed_seconds=time.monotonic()-start)
            runner.js(attempt/'final_validation.json',manifest)
            runner.js(R/'final_validation.json',manifest)
            # Only now publish scientific completion at the original study entry point.
            runner.js(B/'final_validation.json',manifest)
            runner.js(B/'status.json',dict(state='COMPLETE',phase='FROZEN_EVALUATION_RECOVERED',pid=os.getpid(),identity=identity,committed_round=500,final_validation=runner.rel(B/'final_validation.json'),recovery=runner.rel(attempt)))
            with (R/'README.md').open('a') as f:
                f.write('\n## Validated completion\n\n500 original rounds verified; zero new updates. All 7,384 contexts retained. All saved scientific arrays and original weights preserved. Original partial training logits reproduced exactly.\n\n')
                f.write(f'[Evaluation tables and figures]({attempt.name}/README.md) · [Final validation](final_validation.json) · [Tests](regression_validation.json)\n\n')
                f.write('Raw mean client-local Eq. (19) loss: '+str(payload['history'][0]['mean_local_ce'])+' → '+str(payload['history'][-1]['mean_local_ce'])+'. This does not alone establish convergence.\n')
            print(json.dumps(dict(state='COMPLETE',recovery=runner.rel(attempt),metrics=results['metrics'])),flush=True)
        except BaseException as error:
            record_failure(runner,B,attempt,error,traceback.format_exc());raise


if __name__=='__main__':
    os.chdir(ROOT);os.umask(0o077)
    import argparse
    p=argparse.ArgumentParser();p.add_argument('command',choices=['prepare','evaluate']);args=p.parse_args()
    {'prepare':prepare,'evaluate':evaluate}[args.command]()
