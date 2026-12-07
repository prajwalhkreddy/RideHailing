"""Bind the existing approved source exclusion policy to fresh MD3 campaigns."""
from functools import lru_cache
from pathlib import Path
import json
from src.simulation.civil_timestamp_policy import VERSION
from src.simulation.diagnostic_capture import file_hash
from src.simulation.historical_request_replay import SOURCE
MANIFEST=Path('results_v2/pricing_dqn/2026-11-26_md3_episode03_ep50_continuation/civil_time_policy/policy_manifest.json')
POLICY=Path('src/simulation/civil_timestamp_policy.py')

@lru_cache(maxsize=4)
def _verified_source(path,signature):return file_hash(path)

def contract():
 m=json.loads(MANIFEST.read_text());source=Path(m['source_dataset'])
 if m['version']!=VERSION or source.resolve()!=SOURCE.resolve():raise ValueError('Civil policy/source mismatch')
 stat=source.stat();actual=_verified_source(str(source),(stat.st_size,stat.st_mtime_ns,stat.st_ctime_ns))
 if actual!=m['source_sha256']:raise ValueError('Changed civil source dataset')
 return dict(version=VERSION,source_dataset=str(source.resolve()),source_sha256=actual,policy_sha256=file_hash(POLICY),approval_manifest=str(MANIFEST),approval_manifest_sha256=file_hash(MANIFEST),timezone='America/New_York',elapsed_time='UTC',eligibility_precedence=m['eligibility_precedence'])

def activate(r):
 # Reuse the authoritative activation, not a different timestamp interpretation.
 from scripts.continue_md3_training import activate_civil_policy
 activate_civil_policy(r)
 expected=contract()
 if hasattr(r,'civil_time_contract') and r.civil_time_contract!=expected:raise ValueError('Incompatible runtime civil contract')
 r.civil_time_contract=expected
 return r

def validate(r,manifest_contract=None):
 expected=contract()
 if getattr(r,'civil_time_contract',None)!=expected or r.demand_state.get('civil_time_policy')!=VERSION:raise ValueError('Missing/incompatible campaign civil policy')
 if manifest_contract is not None and manifest_contract!=expected:raise ValueError('Checkpoint civil provenance mismatch')
 if r.demand_state['source']!=expected['source_dataset']:raise ValueError('Runtime source mismatch')
 for report in getattr(r,'demand_audit',[]):
  excluded=report['civil_timestamp_exclusions']
  if report['excluded_invalid_civil_timestamp_rows']!=len(excluded) or report['source_rows']!=report['eligible_rows']+report['excluded_existing_trip_rows']+len(excluded):raise ValueError('Civil exclusion reconciliation')
  if len({x['source_trip_id'] for x in excluded})!=len(excluded):raise ValueError('Duplicate civil exclusion')
  for row in excluded:
   if row['temporal_policy']!=VERSION or row['timezone']!='America/New_York' or not row['exclusion_reasons']:raise ValueError('Invalid exclusion evidence')
 return expected
