"""One-time saved-output repair of the pre-launch text-column subtraction error.
No learner creation, inference, optimizer updates or technical-pilot repetition.
"""
from pathlib import Path
import sys,json,shutil,time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
from scripts import recording18_learning_rate as r

def main():
    out=r.OUT;failure=r.read(out/'pilot_validation.json')
    if (failure['status']!='FAILED' or failure['exception']!='TypeError'
        or "unsupported operand type(s) for -: 'str' and 'str'" not in failure['message']):
        raise ValueError('Not the specific reporting failure; stop without repeating pilot')
    tests=r.read('/private/tmp/recording18_lr_final_tests.json')
    if tests['status']!='PASS' or tests['run']!=44:raise ValueError('Final regression gate')
    executed_identity=failure['identity'];original=r.read(out/'source_identity.json')
    changed={'scripts/recording18_learning_rate.py','tests/test_recording18_learning_rate.py'}
    for path,h in original['hashes'].items():
        if path not in changed and r.runner.sha(ROOT/path)!=h:raise ValueError('Source preservation '+path)
    # The original pilot writes these files only AFTER exact full-state resume equality.
    # Its traceback reached interpretation(), downstream of E7's full frozen evaluator.
    if 'interpretation' not in failure['traceback'] and 'delta=s.loc' not in failure['traceback']:
        raise ValueError('Unexpected failure stage')
    p=out/'pilot';history=pd.read_csv(p/'training_history.csv')
    if history['round'].tolist()!=[1,2] or history.optimizer_updates.tolist()!=[1000,2000]:raise ValueError('Pilot accounting')
    for n in [1,2]:
        clients=pd.read_csv(p/f'client_round{n}.csv')
        if clients.client_id.tolist()!=list(range(1000)) or not (clients.examples==64).all():raise ValueError('Pilot participation')
        rec=history.iloc[n-1]
        np.testing.assert_allclose(clients.local_ce.mean(),rec.mean_local_ce,atol=1e-12,rtol=0)
        np.testing.assert_allclose(clients.effective_learning_rate,float(np.float32(.1/n)),rtol=0,atol=1e-16)
        if not np.isfinite(clients.select_dtypes('number')).all().all():raise ValueError('Nonfinite pilot')
    if not np.isfinite(history.select_dtypes('number')).all().all() or not (history.global_change_l2>0).all():raise ValueError('No genuine finite global update')
    receipt=r.read(p/'checkpoints/current.json')
    if receipt['round']!=1 or receipt['identity']!=executed_identity or r.runner.sha(p/'checkpoints'/receipt['file'])!=receipt['sha256']:raise ValueError('Pilot checkpoint hash')
    dev=r.e7.inputs()[3]
    independent=r.e7.recovery.validate_outputs(p/'evaluation',dev)
    r.compare(p/'evaluation',history.to_dict('records'))
    r.interpretation(p/'evaluation',2)
    archive=out/'preflight_revisions/export_numeric_delta_fix';archive.mkdir(parents=True,exist_ok=False)
    for name in ['source_identity.json','scientific_contract.json','provenance.json','preflight_validation.json','status.json','pilot_validation.json','final_validation.json','failure_report.md','test_validation.json','pilot_execution.log']:
        shutil.copy2(out/name,archive/name)
    original['hashes'].update({path:r.runner.sha(ROOT/path) for path in changed})
    original['hashes'][str(Path(__file__).relative_to(ROOT))]=r.runner.sha(Path(__file__))
    r.runner.js(out/'source_identity.json',original)
    c=r.read(out/'scientific_contract.json');c['source_identity_sha256']=r.runner.sha(out/'source_identity.json');r.runner.js(out/'scientific_contract.json',c)
    identity=r.fingerprint(c)
    for name in ['provenance.json','preflight_validation.json']:
        v=r.read(out/name);v['identity']=identity
        if name=='provenance.json':v['source_identity_sha256']=c['source_identity_sha256']
        r.runner.js(out/name,v)
    resources=r.read(p/'evaluation/resource_observations.json')
    upper=resources['elapsed_seconds']/3*500
    if upper>c['maximum_worker_seconds']*.9:raise ValueError('Conservative runtime estimate')
    # Rebind reporting provenance only. The learning implementation and all scientific
    # settings match the executed pilot; its original identity and failure are retained.
    result=dict(status='PASS',identity=identity,executed_pilot_identity=executed_identity,
        initial_weights_sha256=original['initialization_sha256'],full_clients=1000,independent_rounds=2,resumed_rounds=1,
        total_technical_local_updates=3000,exact_resume=True,
        exact_resume_evidence='Original pilot executed record/client/index/full-state equality assertions before writing both client CSVs; subsequent traceback is strictly downstream in reporting',
        report_recovery='Saved arrays/CSVs only; zero additional inference or optimizer updates',
        unchanged_learning_code_sha256=original['hashes']['src/routing_study/recording18_learning_rate.py'],
        source_preservation=True,rates=[.1,.05],numerical_records=history.to_dict('records'),
        evaluation_contexts=7384,evaluation_updates=0,independent_evaluation_validation=independent,
        estimated500_seconds_upper_bound=upper,estimate_definition='Total original pilot+evaluation elapsed /3 full-client technical rounds *500; conservative, not measured campaign speed',
        resources=resources)
    ev=p/'evaluation'
    r.runner.js(ev/'final_validation.json',dict(status='TECHNICAL_PILOT_COMPLETE',identity=identity,executed_identity=executed_identity,
        rounds=2,optimizer_updates=2000,evaluation_updates=0,development_contexts=7384,independent_validation=independent,
        reporting_repair_no_training=True,artifacts={r.runner.rel(f):r.runner.sha(f) for f in ev.rglob('*') if f.is_file() and f.name!='final_validation.json'}))
    result['evaluation_manifest_sha256']=r.runner.sha(ev/'final_validation.json')
    r.runner.js(out/'pilot_validation.json',result)
    tests['identity']=identity;tests['log']='final_regression_tests.log';r.runner.js(out/'test_validation.json',tests)
    shutil.copy2('/private/tmp/recording18_lr_final_tests.log',out/'final_regression_tests.log')
    r.runner.js(out/'status.json',dict(state='READY_TO_LAUNCH',identity=identity,pilot='PASS',tests=44))
    r.runner.js(out/'final_validation.json',dict(status='AWAITING_AUTHORIZED_CAMPAIGN',identity=identity,pilot_passed=True,training_started=False))
    (out/'failure_report.md').write_text('# Resolved pre-launch reporting defect\n\nThe single technical pilot reached reporting after finite updates, exact full-client resume checks and frozen evaluation. Subtracting entire mixed-type table rows raised TypeError. Only numeric metric columns are now subtracted. Saved outputs were republished without repeating training or inference. Original failure and manifests: preflight_revisions/export_numeric_delta_fix/. Learning code and scientific settings unchanged.\n')
    with (out/'README.md').open('a') as f:
        f.write('\n## Preflight and single technical pilot\n\n44 regression tests pass. Two full-client rounds plus one resumed duplicate round validated exact recovery; no campaign rounds have yet run. The initial reporting-only failure was repaired using saved outputs, without new inference or training. [Pilot](pilot_validation.json), [tests](test_validation.json), [report repair](failure_report.md). Round1/2 mean CE:1.8827975/3.6006505; finite numerical gates passed, but this increase is not evidence of convergence or improvement.\n')
    r.verify();r.guards(c,time.monotonic())
    print(json.dumps({'status':'PILOT_AND_REPORT_PASS','tests':44,'identity':identity,'executed_pilot_identity':executed_identity,'additional_training_updates':0,'additional_inference':0,'estimated500_seconds_upper_bound':upper}),flush=True)

if __name__=='__main__':main()
