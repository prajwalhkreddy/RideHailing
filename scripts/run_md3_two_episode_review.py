"""Explicitly gated review launcher. Invoking without --execute does not initialize."""
import argparse,json
from pathlib import Path
from src.simulation import md3_two_episode_review as review

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--execute',action='store_true');p.add_argument('--resume',action='store_true')
    p.add_argument('--root',type=Path);p.add_argument('--information',type=Path);p.add_argument('--routing',type=Path)
    p.add_argument('--config',type=Path);p.add_argument('--resource-budget',type=Path)
    a=p.parse_args()
    if not a.execute:
        print('DISABLED: no initialization or training. Requires separate launch authorization and --execute.');return
    if any(x is None for x in [a.root,a.information,a.routing,a.config,a.resource_budget]):p.error('Explicit frozen config, budget, input manifests and new run root required')
    config=json.loads(a.config.read_text());review.contract(config)
    resource=json.loads(a.resource_budget.read_text())
    if resource.get('status')!='PASS' or resource.get('estimated_total_bytes',review.evidence.BUDGET+1)>review.evidence.BUDGET:raise ValueError('Review evidence budget not approved')
    from src.simulation.information_cutoff import validate_manifest
    from src.routing.online_provenance import validate
    info=json.loads(a.information.read_text());routing=json.loads(a.routing.read_text());validate_manifest(info);validate(routing)
    if Path(info['artifacts']['routing']['path']).resolve()!=a.routing.resolve():raise ValueError('Routing provenance mismatch')
    make=review.base.runtime_factory(info,fleet_size=5000)
    store=review.Commits(a.root,'CORRECTED_MD3_TWO_EPISODE_REVIEW_SEED42',config)
    r=store.recover() if a.resume else review.fresh(make,routing,store)
    review.run(r,store,make,enabled=True)
if __name__=='__main__':main()
