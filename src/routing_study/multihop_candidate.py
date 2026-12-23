"""Static Recording 18 candidates, not an approved training/label contract.

Reuse historical graph paths/offsets and raw U1. No learner or runtime is wired
to this module. Raster coordinates, not arithmetic on compact GridID, locate cells.
"""
from dataclasses import dataclass
from numbers import Integral
import math
import numpy as np
import pandas as pd

from .core import ACTIONS, OFFSETS, EVAL_END, TRAIN_END, fingerprint, instant, u1
from .action_support import CONTRACT as SUPPORT_CONTRACT, FINGERPRINT as SUPPORT_FINGERPRINT

VERSION = 'RECORDING18_STATIC_MULTIHOP_CANDIDATE_V1'
SIGMA_FLOOR = 1e-6  # Existing Recording 16/17 U1 safeguard, not a new floor.


def _integer(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        raise ValueError(f'{name} must be an integer')
    return int(value)


def _identity(value):
    if not isinstance(value, str) or len(value) != 64 or any(c not in '0123456789abcdef' for c in value):
        raise ValueError('Explicit SHA256 source identity required')
    return value


def _validate_templates(templates):
    if set(templates) != {1, 2, 3}:
        raise ValueError('Exactly the historical 1/2/3-hop templates are required')
    result = {}
    for h in (1, 2, 3):
        offsets = tuple(tuple(_integer(x, 'offset') for x in pair) for pair in templates[h])
        # This verifies the supplied historical template; it does not choose a
        # subset to manufacture the missing 18/27-position specification.
        square = {(r, c) for r in range(-h, h+1) for c in range(-h, h+1)}
        order = tuple(OFFSETS) + tuple(sorted(square-set(OFFSETS), key=lambda q: (max(map(abs, q)), q)))
        if offsets != order:
            raise ValueError('Historical cumulative-square offset identity/order mismatch')
        result[h] = offsets
    return result


def historical_templates(topology):
    """Derive from the existing implementation, then verify exact 9/25/49 sets."""
    return _validate_templates({h: topology.offsets(h) for h in (1, 2, 3)})


class CandidateGeometry:
    def __init__(self, topology, raster, *, shape, cell_size_m, templates):
        self.templates = _validate_templates(templates)
        self.shape = tuple(_integer(x, 'raster extent') for x in shape)
        if len(self.shape) != 2 or min(self.shape) <= 0 or not math.isfinite(cell_size_m) or cell_size_m <= 0:
            raise ValueError('Invalid physical raster')
        self.cell_size_m = float(cell_size_m)
        self.topology = topology
        self.coordinates, self.cells = {}, {}
        for row in raster.itertuples(index=False):
            r, c = _integer(row.Row, 'row'), _integer(row.Column, 'column')
            if not 0 <= r < self.shape[0] or not 0 <= c < self.shape[1] or (r, c) in self.cells:
                raise ValueError('Invalid or duplicate raster cell')
            if _integer(row.LatticeID, 'LatticeID') != r*self.shape[1]+c:
                raise ValueError('Lattice translation mismatch')
            if not isinstance(row.ValidMask, (bool, np.bool_)):
                raise ValueError('Raster validity must be boolean')
            grid = None
            if row.ValidMask:
                grid = _integer(row.GridID, 'GridID')
                if grid in self.coordinates:
                    raise ValueError('Duplicate grid assignment')
                self.coordinates[grid] = (r, c)
            elif not pd.isna(row.GridID):
                raise ValueError('Unused raster cell cannot contain a GridID')
            self.cells[r, c] = grid
        if len(self.cells) != self.shape[0]*self.shape[1]:
            raise ValueError('Incomplete raster definition')
        if len(set(topology.ids)) != len(topology.ids) or set(self.coordinates) != set(topology.ids):
            raise ValueError('Raster/topology grid identity mismatch')
        for g in topology.ids:
            r, c = self.coordinates[g]
            for a, d in topology.edges[g].items():
                dr, dc = OFFSETS[a]
                if self.coordinates[d] != (r+dr, c+dc):
                    raise ValueError('Edge violates physical raster direction')
        self.identity = fingerprint(self.contract())

    def contract(self):
        return dict(version=VERSION, scientific_status='PROPOSED', training_authorized=False,
                    topology_hash=self.topology.identity, shape=self.shape, cell_size_m=self.cell_size_m,
                    raster_grids=sorted((g, *rc) for g, rc in self.coordinates.items()),
                    offsets={str(h): v for h, v in self.templates.items()},
                    dimensions={'1': 18, '2': 50, '3': 98}, actions=ACTIONS,
                    path='fewest directed graph edges, then lexicographic north-first action sequence; no price-based rerouting',
                    target_tie='maximum raw U1, then shortest path, then lexicographic path; exact float ties',
                    boundary='fixed historical slots; absent/unreachable/unsupported raw pairs are NaN; zero encoding plus mandatory masks',
                    support_contract=SUPPORT_CONTRACT, support_fingerprint=SUPPORT_FINGERPRINT,
                    new_higher_hop_scientific_approval=False)

    def layout(self, origin, hops):
        origin, hops = _integer(origin, 'origin'), _integer(hops, 'hops')
        if origin not in self.coordinates or hops not in self.templates:
            raise ValueError('Unknown origin/hop')
        paths = self.topology.paths(origin, hops)  # Existing historical BFS/path tie rule.
        r, c = self.coordinates[origin]
        rows = []
        for i, (dr, dc) in enumerate(self.templates[hops]):
            rc = r+dr, c+dc
            inside = rc in self.cells
            grid = self.cells.get(rc)
            path = paths.get(grid)
            reachable = path is not None
            if reachable:
                end = origin
                for a in path:
                    end = self.topology.edges[end][a]
                if end != grid:
                    raise ValueError('Path/raster target mismatch')
            first = (path[0] if path else 0) if reachable else None
            nxt = (origin if first == 0 else self.topology.edges[origin][first]) if reachable else None
            rows.append(dict(position=i, dr=dr, dc=dc, row=rc[0], column=rc[1], grid=grid,
                             lattice_id=rc[0]*self.shape[1]+rc[1] if inside else None,
                             exists=grid is not None, reachable=reachable,
                             reason='REACHABLE' if reachable else 'OUTSIDE_RASTER' if not inside else 'UNUSED_CELL' if grid is None else 'UNREACHABLE_WITHIN_HOP_LIMIT',
                             path=path, first_action=first, next_grid=nxt,
                             centre_distance_m=self.cell_size_m*math.hypot(dr, dc),
                             path_distance_m=sum(self.cell_size_m*math.hypot(*OFFSETS[a]) for a in path) if reachable else None))
        assigned = [x['grid'] for x in rows if x['exists']]
        if len(assigned) != len(set(assigned)) or {x['grid'] for x in rows if x['reachable']} != set(paths):
            raise ValueError('Duplicate assignment or omitted reachable grid')
        return rows


@dataclass(frozen=True)
class PriceSnapshot:
    grid_ids: tuple
    statistics: np.ndarray
    decision_time: object
    observation_cutoff: object
    source_sha256: str

    def __post_init__(self):
        ids = tuple(_integer(g, 'price grid') for g in self.grid_ids)
        a = np.array(self.statistics, dtype=float, copy=True)
        decision, cutoff = instant(self.decision_time), instant(self.observation_cutoff)
        if pd.isna(decision) or pd.isna(cutoff) or not pd.Timestamp('2026-01-01T05:00Z') <= decision < EVAL_END or cutoff > decision:
            raise ValueError('Future, protected, or invalid price timestamp')
        if len(set(ids)) != len(ids) or a.shape != (len(ids), 2):
            raise ValueError('Price grid population/shape mismatch')
        finite = np.isfinite(a).all(1)
        if not (finite | np.isnan(a).all(1)).all() or (a[finite] < 0).any():
            raise ValueError('Raw pairs must be finite nonnegative or both missing')
        _identity(self.source_sha256)
        a.setflags(write=False)
        object.__setattr__(self, 'statistics', a)
        object.__setattr__(self, 'grid_ids', ids)
        object.__setattr__(self, 'decision_time', decision)
        object.__setattr__(self, 'observation_cutoff', cutoff)


@dataclass(frozen=True)
class FrozenScale:
    bounds: tuple
    fit_end: object
    source_sha256: str

    def __post_init__(self):
        b = np.asarray(self.bounds, float)
        end = instant(self.fit_end)
        if b.shape != (2,) or not np.isfinite(b).all() or (b <= 0).any() or pd.isna(end) or end >= TRAIN_END:
            raise ValueError('Invalid frozen training-only channel scale')
        _identity(self.source_sha256)
        object.__setattr__(self, 'bounds', tuple(map(float, b)))
        object.__setattr__(self, 'fit_end', end)


def public_state(geometry, origin, hops, snapshot, scale):
    """Public input contains no private preference. No fitting, clipping or quantization."""
    if snapshot.grid_ids != geometry.topology.ids:
        raise ValueError('Price row order differs from topology GridIDs')
    layout = geometry.layout(origin, hops)
    lookup = dict(zip(snapshot.grid_ids, snapshot.statistics))
    raw = np.full((len(layout), 2), np.nan)
    for row in layout:
        g = row['grid']
        row['price_supported'] = g is not None and bool(np.isfinite(lookup[g]).all())
        row['observed'] = row['reachable'] and row['price_supported']
        if row['observed']:
            raw[row['position']] = lookup[g]
    observed = np.array([r['observed'] for r in layout], bool)
    with np.errstate(over='ignore', invalid='ignore'):
        model = np.where(observed[:, None], raw / scale.bounds, 0.).astype(np.float32).ravel()
    if not np.isfinite(model).all():
        raise ValueError('Nonfinite normalized state')
    # First nine positions retain the exact physical one-hop action layout.
    geographic = np.array([r['reachable'] for r in layout[:9]], bool)
    support = np.array([r['price_supported'] for r in layout[:9]], bool)
    evaluable = geographic & support
    identity = fingerprint(dict(geometry=geometry.identity, prices=snapshot.source_sha256,
                               normalization=scale.source_sha256, decision=str(snapshot.decision_time),
                               cutoff=str(snapshot.observation_cutoff), origin=int(origin), hops=int(hops)))
    return dict(version=VERSION, scientific_status='PROPOSED', geometry_identity=geometry.identity,
                source_identity=identity, origin=int(origin), hops=int(hops), layout=layout,
                raw=raw, state=model, candidate_observation_mask=observed,
                geographic_action_mask=geographic, causal_price_support_mask=support,
                utility_evaluable_action_mask=evaluable,
                normalized_above_one=int((observed[:, None] & (raw > scale.bounds)).sum()),
                missing_feature_encoding='zero plus mandatory observation/geometry masks; raw remains NaN')


def candidate_teacher(context, pmin):
    """Restricted static utility diagnostic; never writes campaign teacher labels."""
    if isinstance(pmin, (bool, np.bool_)) or not math.isfinite(pmin) or pmin < 0:
        raise ValueError('Invalid private Pmin')
    if context['version'] != VERSION or context['scientific_status'] != 'PROPOSED':
        raise ValueError('Not a static candidate context')
    rows = []
    mask = context['utility_evaluable_action_mask']
    for r in context['layout']:
        row = dict(r)
        a = r['first_action']
        row['target_u1'] = u1(pmin, *context['raw'][r['position']], sigma_floor=SIGMA_FLOOR) if r['observed'] else None
        row['eligible_target'] = r['observed'] and bool(mask[a])
        row['first_hop_u1'] = u1(pmin, *context['raw'][a], sigma_floor=SIGMA_FLOOR) if a is not None and mask[a] else None
        rows.append(row)
    eligible = [r for r in rows if r['eligible_target']]
    if not eligible:
        raise ValueError('NO_UTILITY_EVALUABLE_ACTION: no fabricated STAY/fallback')
    best = min(eligible, key=lambda r: (-r['target_u1'], len(r['path']), r['path']))
    immediate_best = max(r['target_u1'] for r in eligible if len(r['path']) <= 1)
    return dict(status='PROPOSED_STATIC_TEACHER_ONLY', candidate_label=best['first_action'],
                next_grid=best['next_grid'], target_grid=best['grid'], path=best['path'],
                target_u1=best['target_u1'], executed_first_hop_u1=best['first_hop_u1'],
                optimal_immediate_u1=immediate_best,
                immediate_regret=immediate_best-best['first_hop_u1'],
                target_regret=0.0, target_minus_immediate_gap=best['target_u1']-best['first_hop_u1'],
                candidates=rows)


def require_training_approval():
    raise ValueError('BLOCKED: geometry D1-D6 unresolved; STATIC candidate is not a training contract')
