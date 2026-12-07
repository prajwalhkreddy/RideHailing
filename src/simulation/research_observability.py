"""Read-only diagnostic primitives; not attached to scientific checkpoint state."""
import numpy as np
from src.fleet.state import VehicleStatus

VERSION = 'CORRECTED_MD3_OBSERVABILITY_V1'
STATES = ('idle_available', 'passenger_busy', 'repositioning', 'charging_navigation', 'charging_queue', 'charging')


def supply_snapshot(engine):
    """Call before decisions/requests; transit grids mean last occupied grid."""
    counts = {g: dict.fromkeys(STATES, 0) for g in range(142)}
    seen = set()
    for v in engine.fleet.vehicles:
        if v.vehicle_id in seen or v.current_grid not in counts:
            raise ValueError('Invalid fleet identity/grid')
        seen.add(v.vehicle_id)
        if v.vehicle_id in engine.charging.vehicle_station:
            state = v.current_action
            if state not in ('charging', 'charging_queue') or v.trip_status is not VehicleStatus.CHARGING:
                raise ValueError('Inconsistent charging state')
        elif v.vehicle_id in engine.missions:
            state = 'charging_navigation'
        elif v.vehicle_id in engine.passengers:
            if v.trip_status is not VehicleStatus.BUSY:
                raise ValueError('Passenger commitment without busy vehicle')
            state = 'passenger_busy'
        elif v.trip_status is VehicleStatus.IDLE:
            state = 'idle_available'
        elif v.trip_status is VehicleStatus.BUSY and v.current_action == 'repositioning':
            state = 'repositioning'
        else:
            raise ValueError('Unclassified vehicle state')
        if state.startswith('charging') and not getattr(v, 'is_ev', True):
            raise ValueError('Non-EV charging state')
        counts[v.current_grid][state] += 1
    if len(seen) != engine.fleet_size:
        raise ValueError('Fleet conservation failure')
    return [dict(grid=g, **v, fleet_total=sum(v.values())) for g, v in counts.items()]


def verify_supply_flow(before, after, transitions):
    """Transitions are actual state/grid changes, never inferred from endpoints."""
    expected = {(r['grid'], s): r[s] for r in before for s in STATES}
    for event in transitions:
        for prefix, sign in [('from', -1), ('to', 1)]:
            key = (event[prefix+'_grid'], event[prefix+'_state'])
            if key not in expected:
                raise ValueError('Invalid event state/grid')
            expected[key] += sign
    if any(expected[(r['grid'], s)] != r[s] for r in after for s in STATES):
        raise ValueError('Unreconciled supply transitions')
    return True


def ewma_reference(previous, fares, wait, parameters):
    """Independent scalar reference for logging validation, not a producer."""
    mu, deviation, frequency, old_wait = map(float, previous)
    fares = list(map(float, fares))
    if not np.isfinite([*previous, *fares]).all() or any(x < 0 for x in [*previous, *fares]):
        raise ValueError('Invalid measurements')
    if wait is not None and (not np.isfinite(wait) or wait < 0):
        raise ValueError('Invalid wait')
    n = len(fares)
    return [parameters.alpha*sum(fares)/n+(1-parameters.alpha)*mu if n else mu,
            parameters.beta*sum(abs(x-mu) for x in fares)/n+(1-parameters.beta)*deviation if n else deviation,
            parameters.delta*n/30+(1-parameters.delta)*frequency,
            old_wait if wait is None else parameters.kappa*wait+(1-parameters.kappa)*old_wait]


def bounded_keys(keys, limit):
    """Deterministic selection with no random draws or dependence on outcomes."""
    if limit < 0:
        raise ValueError('Negative sample limit')
    return sorted(keys)[:limit]
