"""Approved opt-in U1 support semantics for the standalone study."""
import numpy as np
from .core import decision,u1,fingerprint
from .checkpoint import encode
CONTRACT='APPROVED_ACTION_SUPPORT_V1'

def supported_decision(topology,origin,hops,stats,pmin,normalizer):
 d=decision(topology,origin,hops,stats,pmin,normalizer)
 geographic=d['action_mask'].copy();support=np.zeros(9,bool)
 for act in range(9):
  if geographic[act]:
   grid=origin if act==0 else topology.edges[origin][act]
   raw=np.asarray(stats[topology.ids.index(grid)])
   support[act]=bool(np.isfinite(raw).all() and (raw>=0).all())
 evaluable=geographic & support
 eligible=[r for r in d['candidates'] if r['available'] and evaluable[r['first_action']]]
 if not eligible or not evaluable.any():raise ValueError('NO_UTILITY_EVALUABLE_ACTION: no fabricated utility')
 best=min(eligible,key=lambda r:(-r['utility'],len(r['path']),r['path']))
 old=d['label'];label=best['first_action'];next_grid=origin if label==0 else topology.edges[origin][label]
 raw=stats[topology.ids.index(next_grid)]
 d.update(support_contract=CONTRACT,geographic_action_mask=geographic,causal_price_support_mask=support,utility_evaluable_action_mask=evaluable,action_mask=evaluable,label=label,action_manuscript=label+1,next_grid=next_grid,best_destination=best['destination'],maximum_reachable_u1=best['utility'],target_u1=best['utility'],achieved_label_u1=u1(pmin,*raw,sigma_floor=1e-6),original_label=old,original_maximum_reachable_u1=d['maximum_reachable_u1'],eligible_targets=eligible,original_best_destination=d['best_destination'])
 return d

def frozen_evaluate(learner,topology,origin,hops,stats,pmin,normalizer):
 """Identical support mask as local training observations; no learning or RNG calls."""
 before=fingerprint(encode(learner.state()));d=supported_decision(topology,origin,hops,stats,pmin,normalizer)
 prob=learner.predict([d['state']],[d['action_mask']])[0]
 if np.asarray(prob).shape!=(9,) or not np.isfinite(prob).all() or (prob<0).any() or abs(prob.sum()-1)>1e-6 or (prob[~d['action_mask']]>1e-8).any():raise ValueError('Invalid masked response')
 act=int(np.argmax(prob));grid=origin if act==0 else topology.edges[origin][act]
 achieved=u1(pmin,*stats[topology.ids.index(grid)],sigma_floor=1e-6)
 immediate=max(r['utility'] for r in d['eligible_targets'] if len(r['path'])<=1)
 action_best=max(r['utility'] for r in d['eligible_targets'] if r['first_action']==act)
 if fingerprint(encode(learner.state()))!=before:raise ValueError('Frozen learner changed')
 return dict(action=act,next_grid=grid,masked_ce=float(-np.log(max(prob[d['label']],np.finfo(float).tiny))),action_agreement=act==d['label'],achieved_immediate_u1=achieved,optimal_immediate_u1=immediate,immediate_regret=immediate-achieved,optimal_supported_target_u1=d['target_u1'],action_conditioned_best_target_u1=action_best,target_opportunity_regret=d['target_u1']-action_best,target_minus_immediate_gap=d['target_u1']-achieved,geographic_action_mask=d['geographic_action_mask'],causal_price_support_mask=d['causal_price_support_mask'],utility_evaluable_action_mask=d['action_mask'])

# Semantic fingerprint excludes incidental source formatting; source hashes are bound separately.
SPEC = dict(version=CONTRACT, mask="geographic AND causal executed-grid price support", target="supported destination AND supported deterministic first hop", path="existing shortest then lexicographic; no rerouting", tie="max target U1, shortest, lexicographic", missing="unavailable; fail empty", regret="immediate one-hop regret; action-conditioned target opportunity regret; horizon gap separate", actions=9)
FINGERPRINT = fingerprint(SPEC)
def validate_binding(config):
 if config.get('action_support_contract') != CONTRACT or config.get('action_support_fingerprint') != FINGERPRINT:
  raise ValueError('Incompatible action support contract/fingerprint')
