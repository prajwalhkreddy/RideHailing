"""One real-data slot with 20 vehicles, then exact full-state restoration; not a campaign."""
import os
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL','3')
from pathlib import Path
import json,gc,time,hashlib
import pyarrow.dataset as ds
import pandas as pd
from src.simulation import md3_two_episode_review as c
from src.simulation.continuation_storage import atomic_json
from src.routing.online_provenance import SOURCES,validate
from src.simulation.information_cutoff import validate_manifest
from src.simulation.corrected_md3_civil import contract as civil
from src.simulation.historical_request_replay import SOURCE
from scripts.run_distance_two_episode import digest
OUT=Path('results_v2/pricing_dqn/corrected_md3_two_episode_review')

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    run=OUT/'bounded_restore_003'
    if run.exists():raise FileExistsError('Preserve previous validation attempt')
    run.mkdir()
    source=ds.dataset(SOURCE,format='parquet')
    n=source.count_rows(filter=(ds.field('tpep_pickup_datetime')>=pd.Timestamp('2026-03-01'))&(ds.field('tpep_pickup_datetime')<pd.Timestamp('2026-03-01 16:00')))
    estimate=n*8192+32*23818*320+32*2*1024**2
    resource=dict(status='PASS' if estimate<=c.evidence.BUDGET else 'NO_GO',estimated_total_bytes=estimate,source_rows_two_episode_window=n,assumed_source_and_passenger_bytes_per_row=8192,transition_bytes_per_context=320,contexts_per_slot=23818,diagnostic_allowance_per_slot_bytes=2*1024**2,budget_bytes=c.evidence.BUDGET,method='Conservative uncompressed payload allowances; measured allocation guard remains authoritative; interrupted retained evidence also counts')
    atomic_json(OUT/'resource_budget.json',resource)
    if resource['status']!='PASS':raise RuntimeError('Budget approval needed')
    atomic_json(OUT/'frozen_two_episode_config.json',c.CONFIG)
    base=Path('results_v2/pricing_dqn/2026-11-20_multi_episode_orchestration')
    routing=json.loads((base/'routing_initialization.json').read_text());routing['source_sha256']={p:c.base.file_hash(p) for p in SOURCES};routing['activation']='One-slot reduced-fleet review-export restoration fixture, not campaign'
    atomic_json(run/'routing_initialization.json',routing);validate(routing)
    info=json.loads((base/'information_contract.json').read_text());info['artifacts']['routing'].update(path=str((run/'routing_initialization.json').resolve()),sha256=c.base.file_hash(run/'routing_initialization.json'))
    atomic_json(run/'information_contract.json',info);validate_manifest(info)
    make=c.base.runtime_factory(info,fleet_size=20)
    r=c.base.fresh(make,routing,'TWO_EPISODE_REVIEW_BOUNDED_RESTORE_FIXTURE')
    # Explicit reduced-fleet validation fixture, never the public fresh-launch API.
    r.review_contract=c.contract()
    store=c.Commits(run/'state','TWO_EPISODE_REVIEW_BOUNDED_RESTORE_FIXTURE');store.attach(r)
    start=time.monotonic();rows,updates,cp=c.train_slot(r,store)
    elapsed=time.monotonic()-start
    expected=digest(r);review_identity=r.review_contract;lineage=r.civil_time_contract
    del r;gc.collect();start=time.monotonic();r=store.recover();restore_seconds=time.monotonic()-start
    assert digest(r)==expected and r.review_contract==review_identity and r.civil_time_contract==lineage
    assert store.validate_all()==1
    manifest=json.loads((store.root/'review/000001/manifest.json').read_text())
    result=dict(status='PASS',fixture_fleet=20,fixture_EV=2,actual_slots_executed=1,actual_two_episode_run_launched=False,requests=len(rows),source_rows=manifest['source_rows'],excluded=manifest['excluded'],contexts=manifest['contexts'],pricing_updates=r.learner.training_steps,local_updates=sum(x.gradient_updates for x in r.engine.driver_hierarchy._locals.values()),full_state_digest=expected,restored_digest=digest(r),full_state_restore_exact=True,civil_time_contract=civil(),elapsed_slot_commit_seconds=elapsed,restore_seconds=restore_seconds,checkpoint_bytes=c.base.size(cp),review_and_diagnostic_allocated_bytes=c.evidence.budget(store.root),peak_RSS_bytes=c.base.guard(run),limitation='Reduced-fleet one-slot export/restore test. Full-fleet initialization/resource evidence is inherited; no two-episode run or 32-slot scientific execution.')
    atomic_json(OUT/'export_validation.json',result)
    resource.update(measured_first_slot_allocated_bytes=result['review_and_diagnostic_allocated_bytes'],measured_checkpoint_bytes=result['checkpoint_bytes'],measured_peak_RSS_bytes=result['peak_RSS_bytes'])
    atomic_json(OUT/'resource_budget.json',resource)
    print(json.dumps(result),flush=True)
if __name__=='__main__':
    try:main()
    except Exception:
        import traceback
        atomic_json(OUT/'export_validation.json',dict(status='FAILED',traceback=traceback.format_exc()));raise
