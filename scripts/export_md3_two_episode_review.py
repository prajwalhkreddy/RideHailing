"""Retry a completed review export without loading scientific runtime state."""
import argparse
from pathlib import Path
from src.review.md3_unattended import BASE,finish_export,read
from src.review.md3_package import export_package,validate_science
from src.simulation.continuation_storage import lock
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True);a=p.parse_args()
    run=a.run.resolve()
    if run.parent!=BASE or not run.name.startswith('unattended_run_'):p.error('Dedicated owned run required')
    owner=lock(BASE/'unattended_experiment.lock');local=lock(run/'worker.lock')
    if read(run/'launch_identity.json')['experiment']!='CORRECTED_MD3_TWO_EPISODE_REVIEW_SEED42':p.error('Wrong experiment')
    validate_science(run/'scientific')
    result=finish_export(run,export_package)
    raise SystemExit(0 if result['REVIEW_READY'] else 1)
