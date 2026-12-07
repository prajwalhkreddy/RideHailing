"""Unattended orchestration only; scientific controller remains unchanged."""
import argparse, hashlib, json, os, shutil, subprocess, sys, time, traceback, uuid
from pathlib import Path
from src.simulation.continuation_storage import atomic_json, lock, file_hash, check_space, GIB, report_json
ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'results_v2/pricing_dqn/corrected_md3_two_episode_review'
IDENTITY='CORRECTED_MD3_TWO_EPISODE_REVIEW_SEED42'
VERSION='CORRECTED_MD3_UNATTENDED_REVIEW_V1'
PYTHON=Path('/Users/prajwalhk/miniconda3/envs/ridehailing-phd/bin/python')
STATES={'PREFLIGHT','RUNNING','RECOVERING','TRAINING_COMPLETE','REVIEW_VALIDATING','REVIEW_READY','REVIEW_INCOMPLETE','FAILED','BLOCKED'}
PACKAGE_BUDGET=2*GIB # separate from the frozen scientific-evidence budget

def read(p):return json.loads(Path(p).read_text())
def text_atomic(p,text):
    p=Path(p);t=p.with_name('.'+p.name+'.tmp')
    with t.open('w') as f:f.write(text);f.flush();os.fsync(f.fileno())
    os.replace(t,p)
    fd=os.open(p.parent,os.O_RDONLY)
    try:os.fsync(fd)
    finally:os.close(fd)

def source_identity():
    paths=['src/review/md3_unattended.py','src/review/md3_package.py','scripts/launch_md3_two_episode_unattended.py','scripts/md3_two_episode_worker.py','scripts/export_md3_two_episode_review.py']
    return {p:file_hash(ROOT/p) for p in paths}

def committed(run):
    p=Path(run)/'scientific/roles.json'
    n=read(p)['sequence'] if p.exists() else 0
    if not isinstance(n,int) or not 0<=n<=32:raise ValueError('Invalid committed cursor')
    return n

def status(run,state,**extra):
    if state not in STATES:raise ValueError('Unknown status')
    run=Path(run);p=run/'run_status.json';old=read(p) if p.exists() else {}
    n=committed(run)
    value=dict(old,version=VERSION,experiment=IDENTITY,state=state,committed_slots=n,
        completed_episodes=n//16,updated_utc=__import__('datetime').datetime.now(__import__('datetime').timezone.utc).isoformat())
    value.update(extra);value['committed_slots']=n
    value.setdefault('TRAINING_COMPLETE',False);value.setdefault('REVIEW_EVIDENCE_COMPLETE',False);value.setdefault('REVIEW_READY',False)
    atomic_json(p,value)
    print(report_json(value),flush=True)
    return value

def preflight():
    os.chdir(ROOT)
    if Path(sys.executable).resolve()!=PYTHON.resolve():raise ValueError('Use the frozen ridehailing-phd Python environment')
    from importlib.metadata import distributions
    reporting={d.metadata['Name']:d.version for d in distributions(path=[str(ROOT/'.runtime_dependencies/md3_review')])}
    if reporting.get('python-docx')!='1.2.0':raise ValueError('Pinned Word exporter missing/incompatible')
    p=read(BASE/'provenance.json')
    for name,h in (p['source_hashes']|p['input_hashes']).items():
        if file_hash(ROOT/name)!=h:raise ValueError('Frozen source/input changed: '+name)
    validated=read(BASE/'bounded_restore_003/state/exposure_0001/manifest.json')
    for name,h in validated['sources'].items():
        if file_hash(ROOT/name)!=h:raise ValueError('Validated scientific source changed: '+name)
    calibration=read(ROOT/'data/processed/passenger_sensitivity/md3_weather_clusters_v2/contract.json')
    for kind in ['source','fallback']:
        if file_hash(ROOT/calibration[kind+'_path'])!=calibration[kind+'_sha256']:raise ValueError('Calibration data fingerprint mismatch')
    from src.simulation import md3_two_episode_review as review
    from src.simulation.information_cutoff import validate_manifest
    from src.routing.online_provenance import validate
    from src.simulation.corrected_md3_civil import contract
    from src.pricing.distance_pricing import sensitivity_identity
    review.contract(read(BASE/'frozen_two_episode_config.json'))
    if contract()!=p['civil_time']:raise ValueError('Civil-time provenance mismatch')
    if sensitivity_identity()!=p['sensitivity']:raise ValueError('Calibration mismatch')
    info=read(BASE/'launch_inputs/information_contract.json');routing=read(BASE/'launch_inputs/routing_initialization.json')
    validate_manifest(info);validate(routing)
    if Path(info['artifacts']['routing']['path']).resolve()!=(BASE/'launch_inputs/routing_initialization.json').resolve():raise ValueError('Routing identity mismatch')
    b=read(BASE/'resource_budget.json')
    if b['status']!='PASS' or b['estimated_total_bytes']>2*GIB:raise ValueError('Scientific budget not validated')
    check_space(BASE,initial=True,required=PACKAGE_BUDGET)
    review.base.guard(BASE)
    approved=read(BASE/'unattended_contract.json')
    if approved['source_hashes']!=source_identity() or not approved['bounded_validation_passed']:raise ValueError('Unattended implementation not validated at current fingerprints')
    for rel,h in approved['dependency_hashes'].items():
        if file_hash(ROOT/rel)!=h:raise ValueError('Reporting dependency fingerprint changed')
    return dict(version=VERSION,experiment=IDENTITY,science=read(BASE/'frozen_two_episode_config.json'),source_hashes=source_identity(),provenance_sha256=file_hash(BASE/'provenance.json'),package_budget_bytes=PACKAGE_BUDGET)

def command(run,token,*,resume=False):
    cmd=[str(PYTHON),'-B',str(ROOT/'scripts/md3_two_episode_worker.py'),'--experiment',IDENTITY,'--run',str(Path(run).resolve()),'--token',token]
    if resume:cmd.append('--resume')
    return cmd

def detached(cmd,run):
    env=dict(os.environ,PYTHONPATH=str(ROOT),TF_CPP_MIN_LOG_LEVEL='3',MPLCONFIGDIR='/private/tmp/md3-review-mpl')
    with (Path(run)/'training.log').open('ab',buffering=0) as out,(Path(run)/'error.log').open('ab',buffering=0) as err:
        return subprocess.Popen(cmd,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=out,stderr=err,start_new_session=True,close_fds=True)

def resume_admission(run):
    if committed(run)>0:return
    root=Path(run)/'scientific';p=root/'transaction.json'
    if not p.exists():raise ValueError('No committed recovery checkpoint; explicit reconciliation required')
    tx=read(p)
    if tx.get('previous_sequence')!=0 or tx.get('sequence')!=1 or tx.get('checkpoint')!='exposure_0001':raise ValueError('Invalid initial recovery transaction')
    from src.simulation.continuation_storage import verify
    verify(root/'exposure_0001')
    # Only admission: unchanged controller validates receipts and finishes the atomic commit.


def launch(run,*,resume=False):
    run=Path(run).resolve()
    if run.parent!=BASE or not run.name.startswith('unattended_run_'):raise ValueError('Run must use dedicated unattended_run_* namespace')
    BASE.mkdir(exist_ok=True)
    ownership=lock(BASE/'unattended_experiment.lock') # held across preflight/startup; worker takes inherited FD below
    if run.exists() and not (run/'launch_identity.json').exists():raise ValueError('Refuse unowned run namespace')
    if run.exists() and not resume:raise ValueError('Existing run requires explicit --resume')
    run.mkdir(exist_ok=True)
    for name in ['training.log','error.log']:(run/name).touch(exist_ok=True)
    try:
        status(run,'PREFLIGHT')
        binding=preflight();identity=run/'launch_identity.json'
        if identity.exists() and read(identity)!=binding:raise ValueError('Launcher/checkpoint provenance changed')
        atomic_json(identity,binding)
        if committed(run)==32:raise ValueError('Training already complete; use offline exporter only')
        if resume:resume_admission(run)
        token=uuid.uuid4().hex;cmd=command(run,token,resume=resume)
        env=dict(os.environ,PYTHONPATH=str(ROOT),TF_CPP_MIN_LOG_LEVEL='3',MPLCONFIGDIR='/private/tmp/md3-review-mpl',MD3_OWNERSHIP_FD=str(ownership.fileno()))
        with (run/'training.log').open('ab',buffering=0) as out,(run/'error.log').open('ab',buffering=0) as err:
            child=subprocess.Popen(cmd,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=out,stderr=err,start_new_session=True,pass_fds=(ownership.fileno(),))
        started=dict(pid=child.pid,token=token,command=cmd,experiment=IDENTITY,session_id=child.pid,started_at=time.time(),resume=resume)
        if sys.platform=='darwin':
            try:
                c=subprocess.Popen(['/usr/bin/caffeinate','-i','-w',str(child.pid)],stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,start_new_session=True)
                started['caffeinate_pid']=c.pid
            except OSError as exc:started['caffeinate_error']=str(exc)
        atomic_json(run/'process_identity.json',started);text_atomic(run/'run.pid',str(child.pid)+'\n')
        time.sleep(1) # one startup liveness check; no slot monitoring
        if child.poll() is not None:
            error='Worker exited during startup; inspect error.log'
            status(run,'FAILED',error=error)
            atomic_json(run/'final_validation.json',dict(TRAINING_COMPLETE=False,REVIEW_READY=False,error=error))
            text_atomic(run/'final_report.md','# Startup failed\n\n'+error)
            raise RuntimeError(error)
        atomic_json(run/'startup_validation.json',dict(process_alive=True,detached_session=True,pid=child.pid,checked_once=True))
        return started
    except Exception:
        if not (run/'process_identity.json').exists():status(run,'BLOCKED',error=traceback.format_exc())
        raise
    finally:ownership.close() # child holds the same flock until worker exit

def worker_loop(controller,store,factory,provenance,run,*,resume=False):
    """Only the existing controller performs initialization, reset, learning or recovery."""
    if store.roles()['sequence']==32:
        store.complete();return
    if resume:
        old=read(Path(run)/'run_status.json').get('recovery_history',[])
        status(run,'RECOVERING',recovery_history=old+[dict(from_committed=store.roles()['sequence'],mode='existing_atomic_journal_recovery')])
        try:r=store.recover()
        except controller.ReviewComplete:return
    else:r=controller.fresh(factory,provenance,store)
    while store.roles()['sequence']<32:
        status(run,'RUNNING')
        if r.slots==16:r=controller.advance(r,factory,store)
        controller.train_slot(r,store)
        status(run,'RUNNING') # pointer updated only by atomic controller commit
    store.complete()

def finish_export(run,exporter):
    run=Path(run)
    status(run,'TRAINING_COMPLETE',TRAINING_COMPLETE=True,REVIEW_EVIDENCE_COMPLETE=True,REVIEW_READY=False)
    try:
        status(run,'REVIEW_VALIDATING')
        result=exporter(run/'scientific',run/'packages')
        if result.get('REVIEW_READY') is not True:raise ValueError('Exporter did not certify package readiness')
        atomic_json(run/'final_validation.json',result)
        text_atomic(run/'final_report.md',f"# Two-episode review\n\nTraining: complete (32 committed slots).\n\nPackage: {result['package']}\n\nVisual QA: {result['visual_qa']}\n")
        status(run,'REVIEW_READY',REVIEW_READY=True,package=result['package'],error=None)
        return result
    except Exception:
        error=traceback.format_exc()
        with (run/'error.log').open('a') as f:f.write(error);f.flush();os.fsync(f.fileno())
        result=dict(TRAINING_COMPLETE=True,REVIEW_EVIDENCE_COMPLETE=True,REVIEW_READY=False,error=error)
        atomic_json(run/'final_validation.json',result);text_atomic(run/'final_report.md','# Review incomplete\n\nScientific training remains complete. Retry offline export only.\n\n'+error)
        status(run,'REVIEW_INCOMPLETE',REVIEW_READY=False,error=error)
        return result

def worker(run,token,*,resume=False):
    run=Path(run).resolve();os.chdir(ROOT)
    fd=int(os.environ.pop('MD3_OWNERSHIP_FD'))
    ownership=os.fdopen(fd,'a+') # inherited exclusive ownership; cannot invoke worker standalone
    if os.fstat(ownership.fileno()).st_ino!=(BASE/'unattended_experiment.lock').stat().st_ino:raise ValueError('Invalid ownership descriptor')
    local=lock(run/'worker.lock')
    try:
        if read(run/'launch_identity.json')!=preflight():raise ValueError('Worker preflight/fingerprint mismatch')
        from src.simulation import md3_two_episode_review as c
        from src.review.md3_package import export_package
        config=read(BASE/'frozen_two_episode_config.json')
        store=c.Commits(run/'scientific',IDENTITY,config)
        make=c.base.runtime_factory(read(BASE/'launch_inputs/information_contract.json'),fleet_size=5000)
        status(run,'PREFLIGHT',pid=os.getpid(),process_token=token)
        worker_loop(c,store,make,read(BASE/'launch_inputs/routing_initialization.json'),run,resume=resume)
        finish_export(run,export_package)
    except Exception:
        error=traceback.format_exc();traceback.print_exc()
        n=committed(run)
        result=dict(TRAINING_COMPLETE=False,REVIEW_EVIDENCE_COMPLETE=False,REVIEW_READY=False,committed_slots=n,error=error)
        atomic_json(run/'final_validation.json',result);text_atomic(run/'final_report.md','# Worker failed\n\nNo automatic retry of unclassified errors. Latest authoritative checkpoint is preserved.\n\n'+error)
        status(run,'FAILED',**result)
        raise
    finally:local.close();ownership.close()
