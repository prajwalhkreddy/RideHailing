"""Confirmed Recording 18 membership; pending conventions, static use only.

This module binds existing state builders. It is not a training/evaluation
runner and never changes historical support or teacher implementations.
"""
import copy
import math
import numpy as np

from .core import ACTIONS, fingerprint, u1
from .multihop_candidate import FrozenScale, SIGMA_FLOOR
from .multihop_dimensions import ConfigurableBuilder, OffsetSpecification, PathRule

VERSION = 'RECORDING18_CONFIRMED_MEMBERSHIP_PENDING_CONVENTIONS_V1'
FIRST_MAX = 'FIRST_MAXIMUM_IN_ORDERED_DESTINATION_LIST_V1'
PATH = 'HISTORICAL_FEWEST_EDGES_LEXICOGRAPHIC'


def verify_contract(contract):
    c = copy.deepcopy(contract)
    saved = c.pop('fingerprint', None)
    if saved != fingerprint(c):
        raise ValueError('Scientific contract fingerprint mismatch')
    if c.get('version') != VERSION or c.get('membership_status') != 'CONFIRMED':
        raise ValueError('Unconfirmed/incompatible membership contract')
    if c.get('convention_status') != 'PROPOSED_NOT_APPROVED' or c.get('training_authorized') is not False:
        raise ValueError('Static pending-convention version cannot authorize training')
    if tuple(c['action_order']) != ACTIONS or c['path_rule']['mode'] != PATH or c['utility_tie']['mode'] != FIRST_MAX:
        raise ValueError('Incompatible proposed action/path/tie convention')
    if c['teacher_destination_rule'] != 'SAME_ORDERED_POSITIONS_AS_OBSERVATIONS':
        raise ValueError('Explicit teacher destination scope required')
    for h in (1, 2, 3):
        OffsetSpecification(h, c['ordered_offsets'][str(h)], c['source_proposal']['fingerprint'])
        if c['network'][str(h)]['input'] != 18*h or c['network'][str(h)]['output_logits'] != 9:
            raise ValueError('Selected dimension/action mismatch')
    if c['ordered_offsets']['2'][:9] != c['ordered_offsets']['1'] or c['ordered_offsets']['3'][:18] != c['ordered_offsets']['2']:
        raise ValueError('Nested membership/order mismatch')
    if c['private_network_features'] != []:
        raise ValueError('Private preferences cannot enter public state')
    return saved


class BoundMembershipBuilder:
    """Source-bound static adapter; dimensions alone never enable execution."""
    def __init__(self, geometry, contract, hops):
        self.contract = copy.deepcopy(contract)
        self.fingerprint = verify_contract(self.contract)
        if geometry.identity != contract['geometry_identity']:
            raise ValueError('Raster/topology source identity mismatch')
        self.hops = hops
        self.geometry = geometry
        n = contract['normalization']
        self.scale = FrozenScale(tuple(n['bounds']), n['fit_end'], n['sha256'])
        self.builder = ConfigurableBuilder(geometry,
            OffsetSpecification(hops, contract['ordered_offsets'][str(hops)], self.fingerprint),
            path_rule=PathRule(PATH, self.fingerprint+'; PROPOSED_NOT_APPROVED'))

    def build(self, origin, snapshot):
        if snapshot.source_sha256 != self.contract['price_source']['sha256']:
            raise ValueError('Causal price source mismatch')
        result = self.builder.build(origin, snapshot, self.scale)
        result.update(membership_contract_fingerprint=self.fingerprint,
                      convention_status='PROPOSED_NOT_APPROVED',
                      proposed_utility_tie=FIRST_MAX)
        return result


def proposed_utility_decision(context, pmin):
    """Diagnostic raw U1 calculation, not persisted historical teacher data.

    Ties choose the first eligible maximum in the explicit destination order.
    Path ties are resolved separately by the source-bound builder.
    """
    if context.get('convention_status') != 'PROPOSED_NOT_APPROVED' or context.get('proposed_utility_tie') != FIRST_MAX:
        raise ValueError('Explicit pending first-maximum convention required')
    if isinstance(pmin, (bool, np.bool_)) or not math.isfinite(pmin) or pmin < 0:
        raise ValueError('Invalid private price preference')
    candidates = []
    mask = context['utility_evaluable_action_mask']
    for row, pair in zip(context['layout'], context['raw']):
        a = row['first_action']
        target = u1(pmin, *pair, sigma_floor=SIGMA_FLOOR) if row['observed'] else None
        eligible = bool(row['observed'] and a is not None and mask[a])
        immediate = u1(pmin,*context['physical_raw'][a],sigma_floor=SIGMA_FLOOR) if a is not None and mask[a] else None
        candidates.append(dict(position=row['position'],grid=row['grid'],path=row['path'],
            first_action=a,next_grid=row['next_grid'],target_u1=target,immediate_u1=immediate,eligible=eligible))
    eligible = [r for r in candidates if r['eligible']]
    if not eligible:
        raise ValueError('NO_UTILITY_EVALUABLE_TARGET: no fabricated label or STAY')
    # Python max retains the first item on equality; no rounding/tolerance ties.
    best = max(eligible, key=lambda r: r['target_u1'])
    historical = min(eligible, key=lambda r: (-r['target_u1'], len(r['path']), r['path']))
    return dict(status='STATIC_DIAGNOSTIC_NOT_TRAINING_LABEL',tie_rule=FIRST_MAX,
        selected_position=best['position'],target_grid=best['grid'],action=best['first_action'],
        next_grid=best['next_grid'],path=best['path'],target_u1=best['target_u1'],
        immediate_u1=best['immediate_u1'],exact_maximum_ties=sum(r['target_u1']==best['target_u1'] for r in eligible),
        historical_tie_action=historical['first_action'],historical_tie_target=historical['grid'],
        candidates=candidates)


def checkpoint_binding(contract, hops):
    identity = verify_contract(contract)
    return dict(version=VERSION,scientific_contract_fingerprint=identity,input_dimension=18*hops,
        ordered_offsets_fingerprint=fingerprint(contract['ordered_offsets'][str(hops)]),
        actions=list(ACTIONS),hidden=[128,64],normalization_sha256=contract['normalization']['sha256'],
        price_sha256=contract['price_source']['sha256'],memory_sha256=contract['memory_source']['sha256'],
        path_rule=PATH,utility_tie=FIRST_MAX,convention_status='PROPOSED_NOT_APPROVED')


def validate_checkpoint_binding(metadata, contract, hops):
    if metadata != checkpoint_binding(contract,hops):
        raise ValueError('Incompatible dimension, source, normalization or path/tie checkpoint identity')


def require_training_approval(contract):
    verify_contract(contract)
    raise ValueError('TRAINING_BLOCKED: path/tie conventions require explicit approval; this static contract has no launch authority')
