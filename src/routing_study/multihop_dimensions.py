"""Selected 18D/36D/54D dimensions; explicit spatial/path inputs remain mandatory.

No model construction or training integration. The square geometry is a lookup
backend, never a substitute for the caller's complete ordered specification.
"""
from dataclasses import dataclass
import math
import numpy as np

from .core import ACTIONS, OFFSETS, fingerprint, u1
from .multihop_candidate import (
    _integer, SIGMA_FLOOR, public_state as historical_public_state)

VERSION = 'RECORDING18_EXPLICIT_OFFSET_DIMENSIONS_V1'
POSITION_COUNTS = {1: 9, 2: 18, 3: 27}
PATH_MODES = ('UNIQUE_SHORTEST_ONLY', 'HISTORICAL_FEWEST_EDGES_LEXICOGRAPHIC', 'EXPLICIT_GRAPH_PATHS')
TIE_MODES = ('REJECT_EXACT_UTILITY_TIES', 'HISTORICAL_MAX_U1_SHORTEST_LEXICOGRAPHIC')


def architecture(hops):
    hops = _integer(hops, 'hops')
    if hops not in POSITION_COUNTS:
        raise ValueError('Only selected one/two/three-hop dimensions are supported')
    width = 2*POSITION_COUNTS[hops]
    return dict(input=width, hidden=[128, 64], hidden_activation='ReLU',
                output_logits=9, output_actions=list(ACTIONS), masked_softmax_count=1,
                parameter_count=(width+1)*128+129*64+65*9)


def _reference(text):
    if not isinstance(text, str) or not text.strip():
        raise ValueError('Explicit specification source/reference is required')
    return text


@dataclass(frozen=True)
class OffsetSpecification:
    hops: int
    ordered_offsets: tuple
    source_reference: str

    def __post_init__(self):
        h = _integer(self.hops, 'hops')
        architecture(h)
        if self.ordered_offsets is None:
            raise ValueError('ORDERED_OFFSETS_REQUIRED: dimensions do not select positions')
        values = []
        for pair in self.ordered_offsets:
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                raise ValueError('Each offset must be an explicit (row, column) integer pair')
            dr, dc = (_integer(v, 'offset') for v in pair)
            if max(abs(dr), abs(dc)) > h:
                raise ValueError('Offset cannot be reached in the specified one-hop edge budget')
            values.append((dr, dc))
        if len(values) != POSITION_COUNTS[h] or len(set(values)) != len(values):
            raise ValueError('Exact selected position count and unique offsets required; no truncation/padding')
        if h == 1 and tuple(values) != OFFSETS:
            raise ValueError('Preserve historical north-first one-hop input ordering')
        _reference(self.source_reference)
        object.__setattr__(self, 'hops', h)
        object.__setattr__(self, 'ordered_offsets', tuple(values))

    def identity(self):
        return fingerprint(dict(version=VERSION,hops=self.hops,offsets=self.ordered_offsets,
                                source_reference=self.source_reference))


@dataclass(frozen=True)
class PathRule:
    mode: str
    source_reference: str
    # (origin GridID, target GridID, full relative-action path), never a jump.
    explicit_paths: tuple = ()

    def __post_init__(self):
        if self.mode not in PATH_MODES:
            raise ValueError('PATH_RULE_REQUIRED: no implicit equal-path tie decision')
        _reference(self.source_reference)
        entries, seen = [], set()
        for origin, target, actions in self.explicit_paths:
            g, d = _integer(origin,'origin'), _integer(target,'target')
            path = tuple(_integer(a,'action') for a in actions)
            if any(a not in range(1,9) for a in path) or (g,d) in seen:
                raise ValueError('Invalid/duplicate explicit graph path')
            seen.add((g,d)); entries.append((g,d,path))
        if self.mode != 'EXPLICIT_GRAPH_PATHS' and entries:
            raise ValueError('Explicit paths cannot be ignored by a different rule')
        object.__setattr__(self,'explicit_paths',tuple(sorted(entries)))

    def contract(self):
        return dict(mode=self.mode,source_reference=self.source_reference,explicit_paths=self.explicit_paths,
                    new_scientific_approval=False)

    def resolve(self, geometry, origin, target, hops):
        historical = geometry.topology.paths(origin,hops).get(target)
        if historical is None:
            raise ValueError('Target unreachable within actual graph/hop limit')
        if self.mode == 'HISTORICAL_FEWEST_EDGES_LEXICOGRAPHIC':
            return historical
        if self.mode == 'EXPLICIT_GRAPH_PATHS':
            provided = {(g,d):p for g,d,p in self.explicit_paths}
            path = provided.get((origin,target))
            if path is None:
                if len(historical) <= 1:  # Unique direct physical action, no path tie.
                    return historical
                raise ValueError('EXPLICIT_PATH_REQUIRED for farther target')
            if len(path)>hops:
                raise ValueError('Explicit path exceeds hop budget')
            grid, visited = origin, {origin}
            for a in path:
                if a not in geometry.topology.edges[grid]:
                    raise ValueError('Explicit path contains a nonexistent physical edge')
                grid=geometry.topology.edges[grid][a]
                if grid in visited:
                    raise ValueError('Explicit path repeats a grid')
                visited.add(grid)
            if grid!=target:
                raise ValueError('Explicit path does not end at target')
            return path
        alternatives=[]
        def visit(grid,path,visited):
            if len(path)==len(historical):
                if grid==target:
                    alternatives.append(path)
                return
            for a,d in sorted(geometry.topology.edges[grid].items()):
                if d not in visited:
                    visit(d,path+(a,),visited|{d})
        visit(origin,(),{origin})
        if len(alternatives)!=1:
            raise ValueError(f'AMBIGUOUS_SHORTEST_PATH: {len(alternatives)} paths; explicit rule required')
        return alternatives[0]


class ConfigurableBuilder:
    def __init__(self, geometry, offsets, *, path_rule):
        if not isinstance(offsets,OffsetSpecification):
            raise ValueError('Explicit OffsetSpecification required; no default 18/27 subset')
        if not isinstance(path_rule,PathRule):
            raise ValueError('PATH_RULE_REQUIRED')
        self.geometry, self.offsets, self.path_rule = geometry, offsets, path_rule
        self.identity=fingerprint(dict(version=VERSION,geometry=geometry.identity,
                                       offsets=offsets.identity(),path=path_rule.contract()))

    def build(self, origin, snapshot, scale):
        full=historical_public_state(self.geometry,origin,self.offsets.hops,snapshot,scale)
        index={pair:i for i,pair in enumerate(self.geometry.templates[self.offsets.hops])}
        positions=[index[p] for p in self.offsets.ordered_offsets]
        layout=[]
        for i,j in enumerate(positions):
            row=dict(full['layout'][j],position=i,reference_position=j)
            if row['reachable']:
                path=self.path_rule.resolve(self.geometry,origin,row['grid'],self.offsets.hops)
                a=path[0] if path else 0
                row.update(path=path,first_action=a,next_grid=origin if a==0 else self.geometry.topology.edges[origin][a],
                           path_distance_m=sum(self.geometry.cell_size_m*math.hypot(*OFFSETS[x]) for x in path))
            layout.append(row)
        raw=full['raw'][positions].copy()
        state=full['state'].reshape(-1,2)[positions].ravel().copy()
        assert state.shape==(architecture(self.offsets.hops)['input'],)
        return dict(version=VERSION,status='STATIC_CONFIGURED_ONLY',builder_identity=self.identity,
                    source_identity=fingerprint(dict(builder=self.identity,source=full['source_identity'])),
                    origin=int(origin),hops=self.offsets.hops,layout=layout,raw=raw,state=state,
                    candidate_observation_mask=full['candidate_observation_mask'][positions].copy(),
                    geographic_action_mask=full['geographic_action_mask'].copy(),
                    causal_price_support_mask=full['causal_price_support_mask'].copy(),
                    utility_evaluable_action_mask=full['utility_evaluable_action_mask'].copy(),
                    # Separate diagnostic data, never appended to network inputs.
                    physical_raw=full['raw'][:9].copy(),
                    normalized_above_one=int((np.isfinite(raw)&(raw>scale.bounds)).sum()))


def static_teacher(context,pmin,*,tie_rule):
    """No campaign labels persisted; raw private U1 is independent of encoding."""
    if context['version']!=VERSION or context['status']!='STATIC_CONFIGURED_ONLY':
        raise ValueError('Incompatible configured context')
    if tie_rule not in TIE_MODES:
        raise ValueError('TEACHER_TIE_RULE_REQUIRED')
    if isinstance(pmin,(bool,np.bool_)) or not math.isfinite(pmin) or pmin<0:
        raise ValueError('Invalid private Pmin')
    mask=context['utility_evaluable_action_mask']
    physical_u=np.full(9,np.nan)
    for a in np.flatnonzero(mask):
        physical_u[a]=u1(pmin,*context['physical_raw'][a],sigma_floor=SIGMA_FLOOR)
    rows=[]
    for r in context['layout']:
        a=r['first_action']
        value=u1(pmin,*context['raw'][r['position']],sigma_floor=SIGMA_FLOOR) if r['observed'] else None
        eligible=r['observed'] and a is not None and bool(mask[a])
        rows.append(dict(r,target_u1=value,eligible_target=eligible,
                         first_hop_u1=float(physical_u[a]) if a is not None and mask[a] else None))
    eligible=[r for r in rows if r['eligible_target']]
    if not eligible:
        raise ValueError('NO_REPRESENTED_EVALUABLE_TARGET: no invented target or STAY')
    best_value=max(r['target_u1'] for r in eligible)
    tied=[r for r in eligible if r['target_u1']==best_value]
    if len(tied)>1 and tie_rule=='REJECT_EXACT_UTILITY_TIES':
        raise ValueError('AMBIGUOUS_TARGET_UTILITY: explicit priority required')
    best=min(tied,key=lambda r:(len(r['path']),r['path']))
    action=best['first_action']
    return dict(status='STATIC_TEACHER_ONLY_NOT_FROZEN_LABEL',candidate_label=action,
                target_grid=best['grid'],next_grid=best['next_grid'],path=best['path'],
                target_u1=best_value,executed_first_hop_u1=float(physical_u[action]),
                target_regret=best_value-max(r['target_u1'] for r in eligible if r['first_action']==action),
                immediate_regret=float(np.max(physical_u[mask])-physical_u[action]),
                exact_tied_targets=len(tied),candidates=rows)


def require_training_contract():
    raise ValueError('BLOCKED: dimensions selected; exact ordered offsets and approved path/tie rules remain unresolved')
