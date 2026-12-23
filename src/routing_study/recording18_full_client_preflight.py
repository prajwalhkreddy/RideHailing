"""One-round full-client envelope around the preserved 54D technical kernel.

No campaign role or launch entrypoint exists. The old kernel's two-round ceiling
is retained internally for source compatibility; this envelope enforces ONE.
"""
import copy
from pathlib import Path

import numpy as np

from .core import ACTIONS, fingerprint
from .multihop_contract import verify_contract, PATH
from .recording18_multihop import HISTORICAL
from . import recording18_threehop as kernel

VERSION = 'RECORDING18_54D_FULL_CLIENT_TECHNICAL_PREFLIGHT_V1'
SCIENTIFIC_VERSION = 'RECORDING18_PROPOSED_54D_SCIENTIFIC_CONTRACT_V1'


def verify_proposal(c):
    body = copy.deepcopy(c)
    identity = body.pop('fingerprint')
    if fingerprint(body) != identity:
        raise ValueError('Proposed scientific fingerprint mismatch')
    if (c['version'] != SCIENTIFIC_VERSION or c['status'] != 'PROPOSED_54D'
            or c['campaign_authorized'] is not False
            or c['architecture'] != [54, 128, 64, 9] or c['parameters'] != 15881
            or c['action_order'] != list(ACTIONS) or c['teacher_rule'] != HISTORICAL
            or c['path_rule'] != PATH or c['private_network_features'] != []
            or c['clients'] != 1000 or c['preference_counts'] != [500, 250, 250]
            or c['batch_size'] != 64 or c['learning_rate'] != .001
            or c['intended_campaign_rounds'] != 500 or c['intended_campaign_seed'] != 42
            or c['pilot_round_limit'] != 1 or c['pilot_initialization_seed'] != 43
            or c['sampling_seed'] != 42 or c['privacy'] != 'NONPRIVATE'
            or c['persistent_local_adam'] is not True):
        raise ValueError('Proposed 54D scientific conditions changed')


def pilot_binding(c, membership, source_hashes):
    verify_proposal(c)
    verify_contract(membership)
    if (c['membership_fingerprint'] != membership['fingerprint']
            or c['ordered_offsets'] != membership['ordered_offsets']['3']
            or c['ordered_reference_ids'] != membership['ordered_reference_ids']['3']
            or c['normalization'] != membership['normalization']):
        raise ValueError('54D membership or normalization changed')
    b = kernel.technical_binding(membership, source_hashes, list(range(1000)), c['memory_digest'])
    b.update(execution_contract=VERSION, execution_role='FULL_CLIENT_TECHNICAL_PILOT',
             execution_round_limit=1, proposed_scientific_fingerprint=c['fingerprint'],
             pilot_weights_eligible_for_campaign=False)
    validate_binding(b)
    return b


def validate_binding(b):
    kernel.validate_binding(b)
    if (b.get('execution_contract') != VERSION
            or b.get('execution_role') != 'FULL_CLIENT_TECHNICAL_PILOT'
            or b.get('execution_round_limit') != 1
            or b.get('pilot_weights_eligible_for_campaign') is not False
            or b['technical_client_ids'] != list(range(1000))
            or b['privacy'] != 'NONPRIVATE' or b['persistent_adam'] is not True
            or len(b.get('proposed_scientific_fingerprint', '')) != 64):
        raise ValueError('Full-client 54D technical identity; no campaign role')


def validate_state(s, b):
    validate_binding(b)
    kernel.validate_state(s, b)
    if not 0 <= s['federation_rounds'] <= 1:
        raise ValueError('ONE_ROUND_TECHNICAL_HARD_STOP')


class FullClientPilot(kernel.ThreeHopLearner):
    def __init__(self, b):
        validate_binding(b)
        super().__init__(b)
        for key, value in dict(beta_1=.9, beta_2=.999, epsilon=1e-7, amsgrad=False).items():
            if self.optimizer.get_config()[key] != value:
                raise ValueError('Frozen Adam defaults changed')

    def train_round(self, x, y, masks):
        validate_binding(self.binding)
        if self.federation_rounds >= 1:
            raise ValueError('ONE_ROUND_TECHNICAL_HARD_STOP; campaign not authorized')
        if x.shape != (192, 1000, 54):
            raise ValueError('Exact full-client chronological memory required')
        result, rows, indices = super().train_round(x, y, masks)
        if ([r['client_id'] for r in rows] != list(range(1000))
                or result['optimizer_updates'] != 1000 or result['presentations'] != 64000
                or not all(np.isfinite(r[k]) for r in rows
                           for k in ('local_ce', 'gradient_l2', 'local_change_l2'))):
            raise ValueError('Full-client accounting/finite metrics')
        return result, rows, indices

    def restore(self, s):
        validate_state(s, self.binding)
        super().restore(s)


def save(directory, learner, evidence):
    validate_state(learner.state(), learner.binding)
    return kernel.save(directory, learner, evidence)


def load(directory, b, root):
    validate_binding(b)
    payload = kernel.load(directory, b, root)
    validate_state(payload['state'], b)
    if payload['identity'] != fingerprint(b):
        raise ValueError('Full-client checkpoint payload identity')
    return payload


def recovery_mode(directory, b, root):
    payload = load(directory, b, root)
    return ('EVALUATION_ONLY' if payload['state']['federation_rounds'] == 1
            else 'RESUME_COMMITTED_INITIAL_STATE'), payload


class FrozenFullClientPolicy:
    def __init__(self, s, b):
        validate_state(s, b)
        if s['federation_rounds'] != 1:
            raise ValueError('One full technical round must be committed')
        import tensorflow as tf
        self.binding = copy.deepcopy(b)
        self.identity = fingerprint(b)
        self.model = tf.keras.Sequential([
            tf.keras.layers.Input((54,)),
            tf.keras.layers.Dense(128, activation='relu', kernel_initializer='zeros'),
            tf.keras.layers.Dense(64, activation='relu', kernel_initializer='zeros'),
            tf.keras.layers.Dense(9, kernel_initializer='zeros')])
        self.model.set_weights(s['global_weights'])
        self.model.trainable = False

    def logits(self, x):
        return kernel.forward(self.model, x)


def initialization_digest(seed):
    """Initialization only; no forward inference, optimizer or saved model."""
    import tensorflow as tf
    from .recording18_campaign import state_digest
    tf.keras.utils.set_random_seed(seed)
    model = tf.keras.Sequential([tf.keras.layers.Input((54,)),
        tf.keras.layers.Dense(128, activation='relu'),
        tf.keras.layers.Dense(64, activation='relu'), tf.keras.layers.Dense(9)])
    if model.count_params() != 15881:
        raise ValueError('54D parameter count')
    return state_digest(model.get_weights())
