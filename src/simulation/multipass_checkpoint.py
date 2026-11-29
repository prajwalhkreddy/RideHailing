"""Explicit Episode-2 migration and versioned multi-pass full-runtime checkpoints."""
import copy,json,os,tempfile
from pathlib import Path
import numpy as np,pandas as pd
from src.simulation.v3_checkpoint import ENGINE_EXTERNAL,rng_bundle,restore_rng,write_json,software
from src.simulation.v3_checkpoint_codec import encode,decode
from src.simulation.utc_od_codec import adapt
from src.simulation.operational_state import OperationalGridState
from src.simulation.master_operational_state import MasterOperationalGridState
from src.simulation.final_production import ProductionExperiment
from src.simulation.distance_pricing_runtime import DistancePricingRuntime
from src.pricing.distance_pricing import VERSION,OUT,DIM,DistanceSensitivity,sha
from src.rl.distance_pricing_dqn import DistancePricingDQN
from src.rl.pricing_dqn import PricingDQN
SOURCES=['src/simulation/multi_episode_od.py','src/simulation/multi_episode_rng.py','src/routing/online_provenance.py','src/routing/research_hierarchy.py','src/pricing/distance_pricing.py','src/pricing/distance_request.py','src/rl/distance_pricing_dqn.py','src/simulation/distance_pricing_runtime.py','src/simulation/distance_pricing_checkpoint.py','src/simulation/od_pricing_runtime.py','src/simulation/final_production.py','src/dispatch/dispatch.py']
def restore_hierarchy(snapshot, expected):
 from src.routing.multipass_exposure import MultipassHierarchy,VERSION as EXPOSURE
 if expected.get('exposure_version')==EXPOSURE:
  h=MultipassHierarchy.restore(snapshot)
  if h.contract()!=expected:raise ValueError('Hierarchy contract mismatch')
  return h
 from src.routing.research_hierarchy import DriverHierarchy
 from src.routing.online_provenance import OnlineHierarchy
 if 'online_provenance_sha256' in expected:
  if 'online_provenance' not in snapshot:raise ValueError('Missing online routing provenance')
  h=OnlineHierarchy.restore(snapshot)
 else:
  if 'online_provenance' in snapshot or snapshot.get('mode')!='UTILITY':raise ValueError('Incompatible hierarchy type')
  h=DriverHierarchy.restore(snapshot)
 if h.contract()!=expected:raise ValueError('Hierarchy contract mismatch')
 return h

SOURCES += ['src/simulation/civil_timestamp_policy.py','src/simulation/historical_request_replay.py','results_v2/pricing_dqn/2026-11-26_md3_episode03_ep50_continuation/civil_time_policy/policy_manifest.json','src/routing/multipass_exposure.py','src/simulation/multipass_checkpoint.py','src/simulation/continuation_storage.py','scripts/continue_md3_training.py']

def boundary(r):
 e=r.engine
 if r.checkpoint_phase!='OD_POST_SLOT_COMMIT' or e.clock!=e.timestamp or e.operational.timestamp!=e.timestamp or r.slots!=e.slot_index:raise ValueError('Unsafe revised boundary')
 if r.demand_state['requests_consumed']!=len(r.audit) or len(r.learner.replay)!=min(100000,len(r.states)*(getattr(r,'episode_offset',0)+r.slots)):raise ValueError('Replay/demand mismatch')
 if any(len(k)!=3 or v.shape!=(DIM,) for k,v in r.states.items()):raise ValueError('Invalid revised state/context dimension')
 if any(not np.array_equal(r.states[k],v) for k,v in r.build_states().items()):raise ValueError('State mismatch')
 if sum(getattr(v,'is_ev',True) for v in e.fleet.vehicles)!=e.ev_composition['ev_count']:raise ValueError('Composition mismatch')
 for row in r.audit:
  if row['accepted']!=(row['P_offer']<=row['P_max']) or row['reward_contribution']!=(row['P_offer'] if row['dispatch_outcome']=='ACCEPTED_AND_ASSIGNED' else 0):raise ValueError('Reward/acceptance mismatch')

def save(r,path):
 boundary(r);p=Path(path)
 if p.exists():raise FileExistsError(p)
 temp=Path(tempfile.mkdtemp(dir=p.parent,prefix='.distance_'))
 runtime={k:v for k,v in vars(r).items() if k not in {'engine','learner','provider'}}
 runtime['sampler_rng']=r.provider.rng.bit_generator.state;runtime['fallback_sampler_rng']=r.provider.fallback.rng.bit_generator.state
 engine={k:v for k,v in vars(r.engine).items() if k not in ENGINE_EXTERNAL}
 engine['driver_hierarchy']=r.engine.driver_hierarchy.snapshot()
 state=copy.copy(r.engine.operational);state.__class__=OperationalGridState;engine['operational']=state
 write_json(temp/'runtime.json',encode(adapt(dict(runtime=runtime,engine=engine,rng=rng_bundle()))))
 r.learner.save(temp/'learner');r.engine.dqn.save(temp/'inactive_engine_learner')
 m=dict(hierarchy=r.engine.driver_hierarchy.contract(),action_masks_sha256=__import__('hashlib').sha256(r.action_masks.tobytes()).hexdigest(),version=VERSION,state_dimension=DIM,software=software(),contract_sha256=sha(OUT/'methodology_contract.json'),sources={s:sha(s) for s in SOURCES},information_contract=r.information_contract,components={str(f.relative_to(temp)):sha(f) for f in temp.rglob('*') if f.is_file()})
 write_json(temp/'manifest.json',m);os.rename(temp,p)

def load(path, *, migrate=False):
 p=Path(path);m=json.loads((p/'manifest.json').read_text())
 if migrate:
  authoritative=Path('models/pricing_dqn/md3_distance_two_episode_seed42_v2/latest_episode02_slot16').resolve()
  if p.resolve()!=authoritative:raise ValueError('Unapproved migration source')
  if sha(p/'manifest.json')!=ORIGINAL_MANIFEST_SHA:raise ValueError('Changed migration manifest')
 if m.get('version')!=VERSION or m.get('state_dimension')!=DIM or m.get('contract_sha256')!=sha(OUT/'methodology_contract.json') or m.get('software')!=software():raise ValueError('Incompatible revised checkpoint')
 for name,h in m['sources'].items():
  if sha(name)!=h:
   historical_migration=migrate and name=='src/simulation/multi_episode_od.py' and h==ORIGINAL_ORCHESTRATOR_SHA
   reporting_migration=reporting_source_compatible(p,name,h)
   if not (historical_migration or reporting_migration or civil_source_compatible(p,name,h)):raise ValueError('Changed checkpoint source')
 for name,h in m['components'].items():
  f=(p/name).resolve()
  if not f.is_relative_to(p.resolve()) or sha(f)!=h:raise ValueError('Corrupt checkpoint')
 revised=json.loads((OUT/'methodology_contract.json').read_text())
 for name,h in revised['source_hashes'].items():
  if sha(name)!=h:raise ValueError('Changed revised calibration/context source')
 from src.simulation.information_cutoff import validate_manifest
 validate_manifest(m['information_contract'])
 previous=rng_bundle()
 try:
  payload=adapt(decode(json.loads((p/'runtime.json').read_text())),restore=True)
  r=object.__new__(DistancePricingRuntime);r.__dict__.update(payload['runtime'])
  e=object.__new__(ProductionExperiment);e.__dict__.update(payload['engine']);r.engine=e;e.operational.__class__=MasterOperationalGridState
  e.driver_hierarchy=restore_hierarchy(e.driver_hierarchy,m['hierarchy'])
  if hasattr(e.driver_hierarchy,'provenance') and e.driver_hierarchy.provenance!=json.loads(Path(r.routing_checkpoint_path).read_text()):raise ValueError('Routing lineage mismatch')
  from src.pricing.distance_pricing import masks
  if not np.array_equal(r.action_masks,masks()) or __import__('hashlib').sha256(r.action_masks.tobytes()).hexdigest()!=m['action_masks_sha256']:raise ValueError('Action mask fingerprint mismatch')
  import geopandas as gpd
  e.grid=gpd.read_parquet('data/processed/grid_lookup.parquet');e.neighbours=pd.read_parquet(e.base/'neighbour_map.parquet');e.policy=None
  e.dqn=PricingDQN.load(p/'inactive_engine_learner');e.current_states.ledger=e.ledger
  r.provider=DistanceSensitivity(r.seed+1);r.provider.rng.bit_generator.state=r.__dict__.pop('sampler_rng');r.provider.fallback.rng.bit_generator.state=r.__dict__.pop('fallback_sampler_rng')
  r.learner=DistancePricingDQN.load(p/'learner',master_math=True,utc_mode=True,exploration_contract="MASTER_UPDATE_STAIRCASE_V1")
  boundary(r)
 except Exception:
  restore_rng(previous);raise
 if migrate:
  from src.routing.multipass_exposure import MultipassHierarchy
  if r.slots!=16 or r.episode_offset!=16 or r.learner.training_steps!=256 or r.learner.epsilon!=.875:raise ValueError('Unexpected source cursor')
  r.engine.driver_hierarchy=MultipassHierarchy.migrate(r.engine.driver_hierarchy)
  r.exposure_contract='MULTIPASS_TRAINING_EXPOSURE_V1'
 restore_rng(payload['rng']);return r

ORIGINAL_MANIFEST_SHA='bc476c2680cc7441e30c5673b542e8d2d95724e0e764aa3782529b32b47982cd'
ORIGINAL_ORCHESTRATOR_SHA='7fe7b0b89bfeca6f3d0812793416a9e048069ad12c0d82201f353a2eccca206d'

# Exact pre-fix recovery generation; only reporting/compatibility source changes.
# Component hashes, scientific sources, software and methodology remain mandatory.
REPORTING_SOURCE_MANIFEST='13cf52103b1aead7f1e6f199e01332e9ab9be5d1a718e6f2e8d763676f583ad3'
REPORTING_SOURCE_HASHES={
 'src/simulation/multipass_checkpoint.py':'4768324321249e9b16284f00d4df7807de7c68111148bb7aa1478be3710283f6',
 'scripts/continue_md3_training.py':'678549cdd5219439e24b39f5134d5d941709d75ce769095ef2f37f769491bb23',
 'src/simulation/continuation_storage.py':'f6a94742ff6c4bdbf41091479eb1dd742a9324590fbb003ea4ce22a2a5cdf260'}

def reporting_source_compatible(path,name,expected):
 return sha(Path(path)/'manifest.json')==REPORTING_SOURCE_MANIFEST and REPORTING_SOURCE_HASHES.get(name)==expected

CIVIL_SOURCE_MANIFEST='10c4b976bf7c14300c588acefae0e14e133999f38517d7268a4e485571b867c0'
CIVIL_SOURCE_HASHES={'src/simulation/multipass_checkpoint.py': 'c50aa02fc57ed58d11ab8d868e34fd46c49f4c6d55ea916808e719126a6500b9', 'scripts/continue_md3_training.py': 'fd77d63a6a5dbce0e9899564c74845ade0c3208e9e4b70111cccb204a2d2c9fa'}
def civil_source_compatible(path,name,expected):
 return sha(Path(path)/'manifest.json')==CIVIL_SOURCE_MANIFEST and CIVIL_SOURCE_HASHES.get(name)==expected
