"""Opt-in optimizer-state isolation and versioned, finite logit-space reporting.

Historical Learner and its checkpoint/reporting contracts remain unchanged.
"""
import copy
import numpy as np
from .learning import Learner

CONTRACT = 'FEDAVG_ADAM_RESET_PER_BROADCAST_V1'
CE_CONTRACT = 'MASKED_LOGIT_SPACE_CE_V1'

class ResetAdamLearner(Learner):
    def __init__(self, dimension=18, seed=42, batch=64, capacity=1000):
        if dimension != 18:
            raise ValueError('Only the approved 18D control is supported')
        super().__init__(dimension, seed, batch, capacity)

    def round(self, observations, evaluation=False):
        if evaluation:
            raise ValueError('Frozen evaluation may not update or append replay')
        # The inherited path broadcasts the same global weights and restores
        # zero_optimizer when a client has no retained optimizer entry.
        # Only moments/iterations are reset: weights and memory are untouched.
        self.optimizers = {}
        return super().round(observations, evaluation=False)

    def state(self):
        s = super().state()
        s['optimizer_state_contract'] = CONTRACT
        return s

    def restore(self, state):
        if state.get('optimizer_state_contract') != CONTRACT:
            raise ValueError('Incompatible optimizer-state checkpoint contract')
        state = copy.deepcopy(state)
        del state['optimizer_state_contract']
        super().restore(state)

def logit_metrics(logits, labels, masks, weights=None):
    """Finite CE from logits; zero probabilities from exponent underflow are valid.

Do not derive CE from rounded probabilities. Reject invalid scientific input.
    """
    z = np.asarray(logits, dtype=np.float64)
    y = np.asarray(labels)
    m = np.asarray(masks)
    if (z.ndim != 2 or z.shape[1] != 9 or len(z) == 0 or
            m.shape != z.shape or m.dtype != np.bool_ or
            y.shape != (len(z),) or not np.issubdtype(y.dtype, np.integer)):
        raise ValueError('Invalid evaluation shapes/types')
    if not np.isfinite(z).all() or not m.any(1).all():
        raise ValueError('Nonfinite logits or empty mask')
    if ((y < 0) | (y > 8)).any() or not m[np.arange(len(y)), y].all():
        raise ValueError('Invalid teacher action')
    w = np.ones(len(y)) if weights is None else np.asarray(weights, dtype=float)
    if w.shape != y.shape or not np.isfinite(w).all() or (w < 0).any() or not np.isfinite(w.sum()) or w.sum() <= 0:
        raise ValueError('Invalid evaluation weights')
    z = np.where(m, z, -np.inf)
    with np.errstate(over='ignore', invalid='ignore'):
        shifted = z - z.max(1, keepdims=True)
        logp = shifted - np.log(np.exp(shifted).sum(1, keepdims=True))
    loss = -logp[np.arange(len(y)), y]
    p = np.exp(logp)
    if not np.isfinite(loss).all() or not np.isfinite(p).all() or not np.allclose(p.sum(1), 1, atol=1e-12, rtol=0):
        raise ValueError('Nonfinite or invalid evaluation output')
    prediction = p.argmax(1)
    cm = np.zeros((9,9)); np.add.at(cm,(y,prediction),w)
    true = cm.sum(1); pred = cm.sum(0)
    recall = np.divide(cm.diagonal(),true,out=np.zeros(9),where=true>0)
    precision = np.divide(cm.diagonal(),pred,out=np.zeros(9),where=pred>0)
    entropy = -(p*np.where(m, logp, 0)).sum(1)
    avg = lambda a: float(np.average(a,weights=w))
    metrics = dict(N=float(w.sum()),input_rows=len(y),accuracy=avg(prediction==y),
        balanced_accuracy=float(recall[true>0].mean()),stay_fraction=avg(prediction==0),
        nonstay_recall=float(cm.diagonal()[1:].sum()/true[1:].sum()) if true[1:].sum() else 0.,
        masked_ce=avg(loss),teacher_probability=avg(p[np.arange(len(y)),y]),
        prediction_entropy=avg(entropy),invalid_action_fraction=0.,
        zero_teacher_probability_fraction=avg(p[np.arange(len(y)),y]==0),
        probability_rounds_to_float32_zero_fraction=avg(p[np.arange(len(y)),y].astype(np.float32)==0),
        median_ce=float(_quantile(loss,w,.5)),
        p99_ce=float(_quantile(loss,w,.99)),max_ce=float(loss.max()))
    if not all(np.isfinite(v) for v in metrics.values()):
        raise ValueError('Nonfinite evaluation summary')
    return metrics,cm,precision,recall,p,loss

def _quantile(x,w,q):
    order=np.argsort(x)
    return x[order[np.searchsorted(np.cumsum(w[order]),q*w.sum())]]
