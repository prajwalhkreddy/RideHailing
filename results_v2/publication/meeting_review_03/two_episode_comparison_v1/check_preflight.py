import json, hashlib
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch
import numpy as np
import pandas as pd
from src.simulation.multi_episode_od import advance_episode, START
from src.routing.research_hierarchy import DriverHierarchy
from src.pricing.distance_pricing import validate_state
out=Path('results_v2/publication/meeting_review_03/two_episode_comparison_v1')
# Exercise the real reset helper with bounded physical fixtures, no simulation.
end=START+pd.Timedelta(hours=8)
profiles=pd.DataFrame({'driver':[1]})
h=NS(round=16,_memory={})
def engine():return NS(timestamp=end,driver_hierarchy=h,fleet=NS(vehicles=[NS(vehicle_id=1,is_ev=True)]),profiles=profiles.copy(),passengers={},missions={},charging=NS(vehicle_station={}))
r=NS(multi_episode=True,slots=16,evaluation_mode=False,engine=engine(),learner=object(),provider=object(),slot_audit=[])
new=NS(engine=engine(),pairs=((0,1),),states={(0,1,0):np.zeros(18)})
legacy=np.array([0,0,0,1,0,0,0,0,0,0,0,0,1],dtype=np.float32)
with patch('src.pricing.od_contract.od_states',return_value={(0,1):legacy}):
 result=advance_episode(r,lambda start,h:new)
rejected=False
try:validate_state(next(iter(result.states.values())))
except ValueError:rejected=True
assert rejected and list(result.states)==[(0,1)]
# The base loader silently ignores online extension fields. No model created.
s=DriverHierarchy(mode='UTILITY',seed=42,updates_enabled=False).snapshot()
s.update(online_provenance={'sentinel':'must not be discarded'},event_times={},experience_cutoff=end,global_version=16)
restored=DriverHierarchy.restore(s)
missing=[k for k in ('provenance','_event_times','experience_cutoff','global_version') if not hasattr(restored,k)]
assert len(missing)==4
files=['src/simulation/multi_episode_od.py','src/simulation/distance_pricing_checkpoint.py','src/routing/research_hierarchy.py','src/routing/online_provenance.py']
evidence=dict(status='BLOCKED_FINAL_SOURCE_PREFLIGHT',training_started=False,optimizer_updates=0,simulations_run=0,reset_fixture=dict(state_dimension=13,context_key_arity=2,required_dimension=18,required_key_arity=3,revised_validator_rejects=rejected),restore_fixture=dict(restorer='DriverHierarchy.restore',discarded_online_fields=missing,scope='base-restorer field handling; no learned model or optimizer steps'),sources={f:hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in files},remaining_preflight='Not executed after confirmed correctness failures; no request-population or completed-run claims')
(out/'manifest.json').write_text(json.dumps(evidence,indent=2)+'\n')
print(json.dumps(evidence,indent=2))
