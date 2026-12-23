"""Standalone Eq. (5)/(6) audit boundary; never installed in a runtime.

Reuse the existing independent scalar recurrence. The caller supplies explicit
coefficients; 0.1 is a proposed experiment, not an integrated-system default.
The closed [0,1] reference domain includes the mathematical endpoint cases and
does not change the integrated SmoothingParameters domain (0,1].
"""
from dataclasses import dataclass
import math
from numbers import Real
from types import SimpleNamespace

import numpy as np
import pandas as pd

from src.simulation.research_observability import ewma_reference

VERSION = 'RECORDING18_EQ05_EQ06_REFERENCE_VALIDATION_V1'
OUTCOMES = {'ACCEPTED_AND_ASSIGNED', 'PASSENGER_REJECTED', 'ACCEPTED_BUT_UNMATCHED'}


def _nonnegative(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(f'{name} must be a real number')
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise ValueError(f'{name} must be finite and nonnegative')
    return value


@dataclass(frozen=True)
class PriceUpdate:
    mu_previous: float
    sigma_previous: float
    alpha: float
    beta: float
    successful_dispatch_count: int
    successful_dispatch_revenue: float
    mean_sample: float | None
    deviation_sample: float | None
    mu_new: float
    sigma_new: float
    zero_dispatch: bool


def price_update(mu_previous, sigma_previous, successful_prices, *, alpha, beta):
    """Validate and reuse Eq. (5)/(6), in USD; sigma is absolute deviation.

    Empty dispatches carry both estimates forward and return null sample
    statistics plus an explicit flag. This is the proposed convention requested
    for this reference, not a zero-denominator rule prescribed by the journal.
    This function neither filters events nor establishes their provenance.
    """
    mu = _nonnegative(mu_previous, 'mu_previous')
    sigma = _nonnegative(sigma_previous, 'sigma_previous')
    alpha = _nonnegative(alpha, 'alpha')
    beta = _nonnegative(beta, 'beta')
    if alpha > 1 or beta > 1:
        raise ValueError('alpha and beta must be in [0,1]')
    prices = [_nonnegative(x, 'successful price') for x in successful_prices]
    try:
        revenue = math.fsum(prices)
        deviation_sum = math.fsum(abs(x - mu) for x in prices)
    except OverflowError as exc:
        raise ValueError('Nonfinite aggregate measurement') from exc
    n = len(prices)
    # F and H are neutral unused arguments of the pre-existing four-equation
    # helper. No frequency/wait estimate or charging observation is produced.
    parameters = SimpleNamespace(alpha=alpha, beta=beta, delta=0., kappa=0.)
    updated = ewma_reference([mu, sigma, 0., 0.], prices, None, parameters)
    if not all(math.isfinite(x) and x >= 0 for x in updated[:2]):
        raise ValueError('Nonfinite reference update')
    return PriceUpdate(mu, sigma, alpha, beta, n, revenue,
                       revenue/n if n else None,
                       deviation_sum/n if n else None,
                       updated[0], updated[1], not n)


def _instant(value):
    t = pd.Timestamp(value)
    if pd.isna(t) or t.tzinfo is None:
        raise ValueError('Explicit aware timestamp required')
    return t.tz_convert('UTC')


def saved_slot_update(mu_previous, sigma_previous, records, *, grid,
                      slot_start, slot_end, update_at, alpha, beta):
    """Audit one grid from final, source-bound, prior-slot passenger outcomes.

    All supplied records must belong to that grid and the completed half-hour.
    source_pickup is the request-event timestamp, NOT an invented dispatch time.
    Outcome availability at slot_end must be established from the saved commit
    by the caller. We require update_at == slot_end and reject foreign/future
    records, duplicates, unknown outcomes and inconsistent recorded rewards.
    No original TLC fare is interpreted as successful simulator revenue.
    """
    start, end, at = map(_instant, [slot_start, slot_end, update_at])
    if start != start.floor('30min') or end-start != pd.Timedelta(minutes=30) or at != end:
        raise ValueError('Use exactly the completed previous elapsed slot')
    seen, prices = set(), []
    for r in records:
        identity = r['request_id']
        if identity is None or identity in seen:
            raise ValueError('Missing or duplicate request identity')
        seen.add(identity)
        if r['origin_grid'] != grid or _instant(r['slot']) != start:
            raise ValueError('Foreign grid or slot')
        if not start <= _instant(r['source_pickup']) < end:
            raise ValueError('Request outside previous slot')
        outcome = r['dispatch_outcome']
        if outcome not in OUTCOMES:
            raise ValueError('Unknown recorded dispatch outcome')
        if not isinstance(r['accepted'], (bool, np.bool_)):
            raise ValueError('Recorded acceptance must be boolean')
        if bool(r['accepted']) != (outcome != 'PASSENGER_REJECTED'):
            raise ValueError('Acceptance/outcome mismatch')
        reward = _nonnegative(r['reward_contribution'], 'recorded reward')
        if outcome == 'ACCEPTED_AND_ASSIGNED':
            price = _nonnegative(r['P_offer'], 'assigned price')
            if not math.isclose(price, reward, rel_tol=1e-12, abs_tol=1e-12):
                raise ValueError('Successful-dispatch revenue mismatch')
            prices.append(price)
        elif reward != 0:
            raise ValueError('Unsuccessful dispatch has nonzero reward')
    return price_update(mu_previous, sigma_previous, prices, alpha=alpha, beta=beta)
