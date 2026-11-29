"""Bounded actual checkpoint round trip and cross-episode RNG validation; no slots."""
import gc,hashlib,json
import numpy as np
from src.simulation.v3_checkpoint import rng_bundle,restore_rng
from src.simulation.v3_checkpoint_codec import encode
from src.simulation.multi_episode_rng import advance_with_environment_rng
from src.simulation.multipass_checkpoint import save,load
from src.simulation.continuation_storage import publish,atomic_json

def fingerprint(r):
 streams={label+'.'+name:value.bit_generator.state for label,owner in [('engine',r.engine),('charging',r.engine.charging),('customer',r.engine.customer)] for name,value in vars(owner).items() if isinstance(value,np.random.Generator)}
 payload=dict(rng=rng_bundle(),environment_rng=streams,states=r.states,fleet=r.engine.fleet,
  routing=r.engine.driver_hierarchy.snapshot(),online=r.learner.online.get_weights(),
  target=r.learner.target.get_weights(),optimizer=[v.numpy() for v in r.learner.online.optimizer.variables],
  replay=list(r.learner.replay),identities=list(r.learner.identities),
  updates=r.learner.training_steps,epsilon=r.learner.epsilon,learner_rng=r.learner.rng.bit_generator.state,
  sampler=r.provider.rng.bit_generator.state,fallback=r.provider.fallback.rng.bit_generator.state)
 h=hashlib.sha256()
 for part in json.JSONEncoder(sort_keys=True).iterencode(encode(payload)):h.update(part.encode())
 return h.hexdigest()

def verify_recovery(r,make,out,root):
 before=fingerprint(r);path=publish(r,root,save)
 # Uninterrupted reset compared with a real serialized checkpoint restoration.
 a=advance_with_environment_rng(r,make);after=fingerprint(a)
 del a,r;gc.collect()
 restored=load(path)
 if fingerprint(restored)!=before:raise ValueError('Actual checkpoint state/RNG discrepancy')
 b=advance_with_environment_rng(restored,make)
 if fingerprint(b)!=after:raise ValueError('Cross-episode resumed/uninterrupted discrepancy')
 del b,restored;gc.collect()
 atomic_json(out/'recovery_validation.json',dict(status='PASS',checkpoint=str(path),checkpoint_state_sha256=before,episode3_state_sha256=after,optimizer_steps_executed=0,simulation_slots_executed=0))
 return load(path)
