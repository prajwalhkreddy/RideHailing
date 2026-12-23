"""Reporting-only recovery of the completed full-client technical preflight.

Preserves the execution source fingerprint and failed reporting evidence. No
learner creation, checkpoint weight loading, optimizer updates or inference.
"""
from pathlib import Path
import io
import json
import re
import sys
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.validate_recording18_54d_full_client import OUT, read, js
from src.routing_study.recording18_multihop import sha, verify_sources
from src.routing_study.core import fingerprint
from src.routing_study.recording18_full_client_preflight import verify_proposal, validate_binding


def linked_paths(directory, *, allow_final_reference=False):
    directory=Path(directory)
    links=re.findall(r'\]\(([^)]+)\)',(directory/'README.md').read_text())
    for link in links:
        target=directory/link
        if allow_final_reference and target.resolve()==(directory/'final_validation.json').resolve():
            continue
        if not target.is_file():
            raise ValueError('Missing linked file: '+link)
    return links


def publish(directory, result):
    """Validate ordinary links first, then create and validate the self-reference."""
    directory=Path(directory)
    if (directory/'final_validation.json').exists():
        raise ValueError('Preserve existing final validation')
    links=linked_paths(directory,allow_final_reference=True)
    result=dict(result,linked_files=len(links),artifacts={
        str(p.relative_to(directory)):sha(p) for p in directory.rglob('*') if p.is_file()})
    js(directory/'final_validation.json',result)
    linked_paths(directory)
    verify_sources(directory,result['artifacts'])
    return result


def run():
    if (OUT/'final_validation.json').exists():
        raise ValueError('Final manifest already exists; no overwrite')
    prior_status=read(OUT/'status.json')
    if prior_status.get('error')!='README link missing':
        raise ValueError('This recovery handles only the confirmed reporting-order failure')
    reports={n:read(OUT/n) for n in ['full_client_pilot_validation.json','recovery_validation.json',
        'evaluation_adapter_validation.json','resource_validation.json','source_preservation.json','tests.json']}
    if any(r['status']!='PASS' for r in reports.values()):
        raise ValueError('Scientific evidence must already pass')
    c=read(OUT/'proposed_54d_contract.json'); verify_proposal(c)
    scientific=read(OUT/'scientific_fingerprint.json')
    if scientific['fingerprint']!=c['fingerprint'] or scientific['contract_sha256']!=sha(OUT/'proposed_54d_contract.json'):
        raise ValueError('Scientific manifest mismatch')
    b=read(OUT/'pilot_execution_contract.json');validate_binding(b);verify_sources(ROOT,b['source_hashes'])
    verify_sources(ROOT,reports['source_preservation.json']['source_hashes'])
    p=reports['full_client_pilot_validation.json'];e=reports['evaluation_adapter_validation.json']
    if (p['scientific_fingerprint']!=c['fingerprint'] or p['execution_identity']!=fingerprint(b)
            or (p['clients'],p['logical_technical_rounds'],p['unique_committed_updates'],p['committed_presentations'],
                p['actual_local_updates_including_recovery_replay'],p['actual_presentations_including_recovery_replay'])
            !=(1000,1,1000,64000,2000,128000) or e['contexts']!=7384 or e['export_rows']!=29536
            or e['optimizer_updates']!=0 or p['campaign_authorized'] or p['campaign_rounds']):
        raise ValueError('Scientific count/identity mismatch')
    receipt=read(OUT/'pilot_checkpoints/current.json')
    if (receipt!=p['pilot_checkpoint'] or receipt!=reports['recovery_validation.json']['checkpoint']
            or sha(OUT/'pilot_checkpoints'/receipt['file'])!=receipt['sha256']):
        raise ValueError('Committed checkpoint mismatch')
    # Preserve the exact status and traceback of the reporting failure.
    d=OUT/'reporting_recovery';d.mkdir(mode=0o700)
    (d/'initial_status.json').write_bytes((OUT/'status.json').read_bytes())
    stream=io.StringIO()
    tests=unittest.TextTestRunner(stream=stream,verbosity=1).run(
        unittest.defaultTestLoader.loadTestsFromName('tests.test_recording18_full_client_reporting'))
    (d/'tests.log').write_text(stream.getvalue())
    if not tests.wasSuccessful() or tests.skipped:raise ValueError('Reporting regression gate')
    js(d/'tests.json',dict(status='PASS',tests_run=tests.testsRun,failures=0,errors=0,skips=0))
    js(d/'provenance.json',dict(status='PASS',reason='README final_validation link checked before manifest creation',
        execution_source_unchanged=True,checkpoint_unchanged=True,additional_optimizer_updates=0,
        additional_model_inference=0,original_traceback_sha256=sha(OUT/'failure_traceback.txt'),
        reporting_source_sha256={name:sha(ROOT/name) for name in [
            'scripts/finalize_recording18_54d_full_client.py','tests/test_recording18_full_client_reporting.py']}))
    count=reports['tests.json']['tests_run']+tests.testsRun
    text=(OUT/'README.md').read_text()
    text += (f'\n## Reporting validation\n\nThe initial link check ran before the linked final manifest was written. '
        f'This reporting-order error was recovered from already validated saved outputs, without repeating updates or inference. '
        f'The original [traceback](failure_traceback.txt), [failure status](reporting_recovery/initial_status.json) and '
        f'[reporting provenance](reporting_recovery/provenance.json) are preserved. '
        f'{reports["tests.json"]["tests_run"]} scientific/interface regression tests plus '
        f'{tests.testsRun} focused reporting tests pass ({count} total). '
        f'[Reporting tests](reporting_recovery/tests.json).\n')
    (OUT/'README.md').write_text(text)
    linked_paths(OUT,allow_final_reference=True)
    js(OUT/'status.json',dict(status='TECHNICAL_PREFLIGHT_COMPLETE',scientific_status='PROPOSED_54D',
        campaign_authorized=False,logical_technical_rounds=1,reporting_recovered_without_execution=True))
    result=publish(OUT,dict(status='FULL_CLIENT_TECHNICAL_PREFLIGHT_VALIDATED_APPROVAL_REQUIRED',
        scientific_fingerprint=c['fingerprint'],tests_passed=count,
        full_client_pilot=True,recovery=True,frozen_evaluation=True,source_preservation=True,
        reporting_recovery=True,campaign_authorized=False,campaign_launched=False,
        remaining=['Explicit approval of proposed 54D scientific conventions',
            'Separate fresh500-round execution authorization and versioned campaign lifecycle binding; pilot endpoint rejects campaign execution']))
    print(json.dumps(dict(status=result['status'],fingerprint=c['fingerprint'],tests=count,
        artifacts=len(result['artifacts']),links=result['linked_files'],additional_updates=0,additional_inference=0)),flush=True)


if __name__=='__main__':run()
