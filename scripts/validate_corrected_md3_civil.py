"""Bounded source replay only: no model construction, optimizer or simulation."""
import json,hashlib
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import pandas as pd
from src.simulation import corrected_md3_civil as c,historical_request_replay as h
from scripts.continue_md3_training import activate_civil_policy
from src.simulation.continuation_storage import atomic_json
OUT=Path('results_v2/pricing_dqn/corrected_md3_campaign_adapter/dst_resolution')
def main():
 OUT.mkdir(exist_ok=False)
 contract=c.contract();pairs=[(a,b) for a in range(142) for b in range(142)]
 records=[]
 for t in ['2026-03-01T05:00Z','2026-03-07T07:30Z','2026-03-08T06:30Z','2026-03-08T07:00Z']:
  frame=h.read_slot(t,utc_mode=True)
  old=SimpleNamespace(demand_state=h.initial_state(t,utc_mode=True));activate_civil_policy(old)
  new=SimpleNamespace(demand_state=h.initial_state(t,utc_mode=True),demand_audit=[]);c.activate(new)
  with patch.object(h,'read_slot',return_value=frame):
   a,ar=h.realize(old.demand_state,t,pairs,utc_mode=True)
   b,br=h.realize(new.demand_state,t,pairs,utc_mode=True)
  assert [vars(x) for x in a]==[vars(x) for x in b] and ar==br
  new.demand_audit.append(br);c.validate(new)
  h.commit(new.demand_state,t,len(b),br,h.PROTOCOL,utc_mode=True)
  restored=json.loads(json.dumps(new.demand_state));assert restored==new.demand_state
  records.append(dict(start_utc=t,start_local=str(pd.Timestamp(t).tz_convert('America/New_York')),end_local=str((pd.Timestamp(t)+pd.Timedelta(minutes=30)).tz_convert('America/New_York')),exact_historical_identity_and_order_match=True,**br))
 atomic_json(OUT/'population_reconciliation.json',dict(status='PASS',windows=records,source_and_policy_contract=contract,all_pairs_used='Eligibility comparison only; OD support does not change timestamp/numeric eligibility. No pricing decisions or simulation.'))
 print(json.dumps([{k:r[k] for k in ['start_utc','source_rows','eligible_rows','excluded_existing_trip_rows','excluded_invalid_civil_timestamp_rows']} for r in records]))
if __name__=='__main__':main()
