"""Recording 18 descriptive metrics on saved distributions; no model dependency.

The action axis is always the frozen nine actions, including masked positions.
No smoothing, clipping, renormalization, or model forward pass is performed.
"""
import numpy as np

CONTRACT = 'RECORDING18_SAVED_DISTRIBUTION_METRICS_V1'
ACTIONS = ('STAY', 'N', 'NE', 'E', 'SE', 'S', 'SW', 'W', 'NW')
TOLERANCE = 1e-12


def _matrix(value, name):
    a = np.asarray(value, dtype=np.float64)
    if a.ndim != 2 or a.shape[1] != 9 or not len(a):
        raise ValueError(f'{name} must have nonempty shape (N, 9)')
    return a


def _mask(mask, shape):
    m = np.asarray(mask)
    if m.dtype != np.bool_ or m.shape != shape or not m.any(axis=1).all():
        raise ValueError('Invalid or empty boolean action mask')
    return m


def masked_log_softmax(logits, mask):
    """Stable float64 log probabilities. Supported -inf means a true zero.

    Finite-logit probabilities may underflow when exponentiated; their log
    probabilities remain finite and must be used for KL. NaN/+inf and
    unrepresentable log differences fail explicitly.
    """
    z = _matrix(logits, 'logits')
    m = _mask(mask, z.shape)
    if np.isnan(z).any() or np.isposinf(z).any():
        raise ValueError('NaN or positive infinity in logits')
    z = np.where(m, z, -np.inf)
    if not np.isfinite(z).any(axis=1).all():
        raise ValueError('No finite supported logit')
    with np.errstate(over='raise', invalid='raise', under='ignore'):
        shifted = z - np.max(z, axis=1, keepdims=True)
        return shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))


def distribution_metrics(q, log_p, mask):
    """Directed KL(q||p), CE(q,p), entropy(q), L2 and nine-action MSE.

    q=0 contributes exactly zero. q>0 with a supported log_p=-inf
    contributes +inf, retained with an explicit flag. Unsupported response
    mass is a population/contract error and fails instead of being masked away.
    """
    q = _matrix(q, 'q')
    lp = _matrix(log_p, 'log_p')
    if q.shape != lp.shape:
        raise ValueError('Distribution shape mismatch')
    m = _mask(mask, q.shape)
    if not np.isfinite(q).all() or (q < 0).any():
        raise ValueError('Nonfinite or negative response probabilities')
    if not np.allclose(q.sum(1), 1., atol=TOLERANCE, rtol=0):
        raise ValueError('q does not sum to one')
    if (q[~m] != 0).any():
        raise ValueError('Positive response on unsupported action')
    if np.isnan(lp).any() or np.isposinf(lp).any() or (lp > TOLERANCE).any():
        raise ValueError('Invalid model log probabilities')
    if not np.isneginf(lp[~m]).all():
        raise ValueError('Model assigns probability to unsupported action')
    with np.errstate(under='ignore'):
        p = np.exp(lp)
    if not np.allclose(p.sum(1), 1., atol=TOLERANCE, rtol=0):
        raise ValueError('p does not sum to one')
    positive = q > 0
    entropy_terms = np.zeros_like(q)
    ce_terms = np.zeros_like(q)
    entropy_terms[positive] = -q[positive] * np.log(q[positive])
    ce_terms[positive] = -q[positive] * lp[positive]
    entropy = entropy_terms.sum(1)
    ce = ce_terms.sum(1)
    kl = ce - entropy
    if np.isnan(kl).any() or np.isneginf(kl).any() or (kl < -TOLERANCE).any():
        raise ArithmeticError('Invalid directed KL')
    delta = p - q
    return dict(kl_q_p=kl, cross_entropy=ce, response_entropy=entropy,
                euclidean=np.linalg.norm(delta, axis=1),
                mse_per_action=np.square(delta).sum(1) / 9,
                true_zero_response_actions=(positive & np.isneginf(lp)).sum(1),
                numerical_underflow_actions=(m & np.isfinite(lp) & (p == 0)).sum(1))


def summarize(q, log_p, mask, weights=None):
    """No weights means equal contexts. Explicit weights must be nonnegative.

    Zero-weight contexts are excluded only from the weighted estimand. An
    infinite KL on positive weight stays infinite; no finite-only substitution.
    """
    result = distribution_metrics(q, log_p, mask)
    if weights is None:
        w = np.ones(len(q), dtype=float)
    else:
        w = np.asarray(weights, dtype=float)
    if w.shape != (len(q),) or not np.isfinite(w).all() or (w < 0).any():
        raise ValueError('Invalid context weights')
    if not np.isfinite(w.sum()) or w.sum() <= 0:
        raise ValueError('Nonpositive or nonfinite total context weight')
    active = w > 0
    means = {key: float(np.average(value[active], weights=w[active]))
             for key, value in result.items() if key in
             ('kl_q_p', 'cross_entropy', 'response_entropy', 'euclidean', 'mse_per_action')}
    with np.errstate(under='ignore'):
        delta = np.exp(log_p) - np.asarray(q)
    means['aggregate_euclidean'] = float(np.linalg.norm(
        np.average(delta[active], weights=w[active], axis=0)))
    means['contexts'] = len(q)
    means['positive_weight_contexts'] = int(active.sum())
    means['total_weight'] = float(w.sum())
    means['infinite_kl_contexts'] = int(np.isposinf(result['kl_q_p']).sum())
    return means
