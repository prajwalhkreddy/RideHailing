"""Approved development evaluation gate; no campaign launch or training here."""
import hashlib,json,math,traceback
from pathlib import Path
from src.simulation.continuation_storage import atomic_json,verify
from src.simulation.diagnostic_capture import file_hash

EPISODES=(7,14,21,28,35,42,49,50)
PROTOCOL=dict(version='CORRECTED_MD3_GATED_EVALUATION_V1',episodes=list(EPISODES),training_episodes=50,slots_per_episode=16,
 windows=['2026-03-13T04:00Z','2026-03-14T12:00Z','2026-03-15T20:00Z'],window_slots=16,seed=42,sensitivity_seed=43,
 selection='mean_successful_assignment_system_revenue',tie_break='earliest_episode',pricing='masked_greedy_18D',routing='frozen',early_stopping=False,
 march16='development_confirmation_only',march17_31='protected_not_accessed')

def fingerprint(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def require_complete(store):
 """Called before any new slot/reset, including attempts to skip a milestone."""
 sequence=store.roles()['sequence']
 for episode in EPISODES:
  if episode*16>sequence:break
  p=store.root/'evaluations'/f'episode_{episode:02d}'/'status.json'
  if not p.exists():raise ValueError(f'Required evaluation {episode} NOT_STARTED')
  state=json.loads(p.read_text())
  if state.get('status')!='COMPLETE' or state.get('protocol_hash')!=fingerprint(PROTOCOL) or state.get('campaign_hash')!=fingerprint(store.identity):raise ValueError(f'Required evaluation {episode} incomplete/incompatible')
  result=p.parent/'result.json'
  if not result.exists() or file_hash(result)!=state.get('result_hash'):raise ValueError('Evaluation receipt mismatch')

def validate_windows(windows):
 if len(windows)!=3:raise ValueError('Incomplete evaluation windows')
 revenues=[]
 for w,start in zip(windows,PROTOCOL['windows']):
  if w['start']!=start or w['slots']!=16 or w['pricing_updates']!=0 or w['routing_updates']!=0 or w['replay_size']!=0:raise ValueError('Invalid frozen window')
  for field in ('system_revenue','supported_reward','fallback_revenue'):
   if not isinstance(w[field],(int,float)) or not math.isfinite(w[field]):raise ValueError('Missing/nonfinite revenue')
  if not math.isclose(w['system_revenue'],w['supported_reward']+w['fallback_revenue'],rel_tol=1e-12,abs_tol=1e-7):raise ValueError('Revenue reconciliation')
  revenues.append(w['system_revenue'])
 return math.fsum(revenues)/3

def run_window(training,start,factory):
 from src.simulation.corrected_md3_campaign import evaluation
 from scripts.run_distance_two_episode import digest
 before=digest(training)
 totals=dict(system_revenue=0.,supported_reward=0.,fallback_revenue=0.)
 with evaluation(training,start,factory) as (e,step):
  for _ in range(16):
   rows=step()
   if not math.isclose(sum(x['reward_contribution'] for x in rows),e.system_revenue,rel_tol=1e-12,abs_tol=1e-7):raise ValueError('Assignment reward mismatch')
   if any(x['valid_action_mask'] is not None and x['selected_action'] is not None and not x['valid_action_mask'][x['selected_action']] for x in rows):raise ValueError('Invalid masked action')
   totals['system_revenue']+=e.system_revenue;totals['supported_reward']+=e.environment_reward;totals['fallback_revenue']+=e.system_revenue-e.environment_reward
  result=dict(start=start,slots=e.slots,pricing_updates=e.learner.training_steps,routing_updates=sum(x.gradient_updates for x in e.engine.driver_hierarchy._locals.values()),replay_size=len(e.learner.replay),**totals)
 if digest(training)!=before:raise ValueError('Evaluation mutated training state/RNG')
 return result

def evaluate(store,training,factory,*,window_runner=run_window,fault=lambda _:None):
 """Incomplete attempts are retained and rerun in full; COMPLETE is idempotent."""
 roles=store.roles();sequence=roles['sequence'];episode=sequence//16
 if sequence%16 or episode not in EPISODES:raise ValueError('Not an approved committed evaluation boundary')
 if training.episode_offset+training.slots!=sequence:raise ValueError('Runtime/checkpoint cursor mismatch')
 cp=store.root/roles['latest'];verify(cp)
 identity=dict(episode=episode,checkpoint=cp.name,checkpoint_hash=file_hash(cp/'manifest.json'),protocol_hash=fingerprint(PROTOCOL),campaign_hash=fingerprint(store.identity))
 root=store.root/'evaluations'/f'episode_{episode:02d}';root.mkdir(parents=True,exist_ok=True)
 status=root/'status.json';old=json.loads(status.read_text()) if status.exists() else None
 if old:
  if any(old.get(k)!=v for k,v in identity.items()):raise ValueError('Incompatible evaluation lineage')
  if old['status']=='COMPLETE':
   require_complete(store);return json.loads((root/'result.json').read_text())
  attempt=old.get('attempt',0)+1
 else:
  attempt=1;atomic_json(status,dict(identity,status='NOT_STARTED',attempt=0))
 # Keep the evaluation checkpoint pinned through interruption.
 roles['milestone']=cp.name;atomic_json(store.pointer,roles)
 attempt_dir=root/f'attempt_{attempt:03d}';attempt_dir.mkdir()
 state=dict(identity,status='RUNNING',attempt=attempt);atomic_json(status,state)
 try:
  windows=[]
  for start in PROTOCOL['windows']:
   windows.append(window_runner(training,start,factory));atomic_json(attempt_dir/'windows.json',windows);fault('window')
  score=validate_windows(windows)
  result=dict(identity,windows=windows,score=score,attempt=attempt)
  atomic_json(root/'result.json',result);fault('result')
  store.select_best(score,episode);fault('selection')
  atomic_json(status,dict(state,status='COMPLETE',result_hash=file_hash(root/'result.json')))
  return result
 except BaseException:
  failure=dict(state,status='FAILED',traceback=traceback.format_exc())
  atomic_json(attempt_dir/'failure.json',failure);atomic_json(status,failure);raise
