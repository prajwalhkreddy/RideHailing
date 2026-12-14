"""Versioned Recording 17 Y-only fixed-memory study; no production integration."""
import copy
import math
import random
import numpy as np

from .core import ACTIONS, OFFSETS, fingerprint, u1
from .action_support import CONTRACT as SUPPORT, FINGERPRINT
from .learning import Learner
from .optimizer_state_control import logit_metrics

CONTRACT = 'RECORDING17_ROUTING_Y_EQ19_V1'
CE_CONTRACT = 'MASKED_LOGIT_SPACE_CE_V1'
SIGMA_FLOOR = 1e-6


def action_to_code(label):
    if not isinstance(label, (int, np.integer)) or not 1 <= label <= 9:
        raise ValueError('Manuscript Y must be an integer in 1..9')
    return int(label) - 1


def action_to_manuscript(label):
    if not isinstance(label, (int, np.integer)) or not 0 <= label < 9:
        raise ValueError('Code Y must be an integer in 0..8')
    return int(label) + 1


def raw_context(topology, origin, statistics):
    """Nine raw pairs; missing observations stay NaN, not fabricated fares."""
    if origin not in topology.ids:
        raise ValueError('Unknown origin')
    grids = np.full(9, -1, np.int64)
    grids[0] = origin
    for action, grid in topology.edges[origin].items():
        grids[action] = grid
    geographic = grids >= 0
    raw = np.full((9, 2), np.nan)
    lookup = {g: j for j, g in enumerate(topology.ids)}
    for a in np.flatnonzero(geographic):
        raw[a] = statistics[lookup[int(grids[a])]]
    support = geographic & np.isfinite(raw).all(1) & (raw >= 0).all(1)
    if not support.any():
        raise ValueError('No utility-evaluable action')
    return raw, grids, geographic, support


def teacher(raw, mask, pmin):
    """Same erfc, sigma floor and shortest/lexicographic tie rule as support V1."""
    raw = np.asarray(raw, float); mask = np.asarray(mask, bool)
    if raw.shape != (9, 2) or mask.shape != (9,) or not mask.any():
        raise ValueError('Invalid teacher context')
    utilities = np.full(9, np.nan)
    for a in np.flatnonzero(mask):
        utilities[a] = u1(pmin, *raw[a], sigma_floor=SIGMA_FLOOR)
    label = int(np.argmax(np.where(mask, utilities, -np.inf)))
    ordered = np.sort(utilities[mask])
    second = float(ordered[-2]) if len(ordered) > 1 else None
    return utilities, label, float(ordered[-1]), second


class Transform:
    """Training-only maxima by channel; quantizer ranges by relative feature."""
    def __init__(self, bounds, low, high, bins=10):
        self.bounds = np.asarray(bounds, float)
        self.low = np.asarray(low, float); self.high = np.asarray(high, float)
        self.bins = bins
        if (self.bounds.shape != (2,) or self.low.shape != (9, 2)
                or self.high.shape != (9, 2) or bins != 10
                or not np.isfinite(self.bounds).all() or (self.bounds <= 0).any()
                or not np.isfinite(self.low).all() or not np.isfinite(self.high).all()
                or (self.low < 0).any() or (self.high < self.low).any()):
            raise ValueError('Invalid frozen transform')

    @classmethod
    def fit(cls, raw):
        a = np.asarray(raw, float)
        if a.shape[-2:] != (9, 2) or np.isinf(a).any() or (a[np.isfinite(a)] < 0).any():
            raise ValueError('Invalid training statistics')
        a = a.reshape(-1, 9, 2)
        low = np.nanmin(a, axis=0); high = np.nanmax(a, axis=0)
        bounds = np.nanmax(a, axis=(0, 1))
        return cls(np.where(bounds == 0, 1., bounds), low, high)

    def apply(self, raw, quantized=False):
        a = np.asarray(raw, float)
        if a.shape[-2:] != (9, 2) or np.isinf(a).any() or (a[np.isfinite(a)] < 0).any():
            raise ValueError('Invalid raw state')
        present = np.isfinite(a)
        below = present & (a < self.low); above = present & (a > self.high)
        indices = np.full(a.shape, -1, np.int16)
        if quantized:
            width = (self.high - self.low) / self.bins
            safe = np.where(width == 0, 1., width)
            index = np.floor((np.where(present, a, self.low) - self.low) / safe)
            indices = np.where(present, np.clip(index, 0, self.bins-1), -1).astype(np.int16)
            q = self.low + (indices + .5) * width
            a = np.where(width == 0, self.low, q)
        # Missing structural entries are explicitly zero-encoded, never used for U1.
        x = np.where(present, a / self.bounds, 0.).astype(np.float32)
        if not np.isfinite(x).all():
            raise ValueError('Nonfinite model state')
        return x.reshape(*x.shape[:-2], 18), dict(
            below_training_range=int(below.sum()), above_training_range=int(above.sum()),
            normalized_above_one=int((present & (np.asarray(raw) > self.bounds)).sum()),
            bin_indices=indices)

    def state(self):
        return dict(bounds=self.bounds.tolist(), low=self.low.tolist(), high=self.high.tolist(), bins=self.bins)


def preference_population(seed=42):
    values = np.array([.5]*500 + [1.]*250 + [1.5]*250)
    np.random.default_rng(seed).shuffle(values)
    return values


def response_distribution(raw, mask, preferences):
    """Actual utility-rule responses of supplied simulated clients; no model input."""
    preferences = np.asarray(preferences, float)
    if preferences.ndim != 1 or not len(preferences) or not np.isfinite(preferences).all():
        raise ValueError('Invalid response population')
    # Reuse identical numerical teacher outputs for identical preferences,
    # then expand to every actual client (not probabilistic/resampled targets).
    unique, inverse = np.unique(preferences, return_inverse=True)
    values = [teacher(raw, mask, v) for v in unique]
    labels = np.array([v[1] for v in values])[inverse]
    utilities = np.array([v[0] for v in values])[inverse]
    counts = np.bincount(labels, minlength=9)
    return counts, counts / len(preferences), labels, utilities


def masked_loss(tf, logits, labels, masks):
    tf.debugging.assert_all_finite(logits, 'Nonfinite logits')
    tf.debugging.assert_equal(tf.shape(logits)[1], 9)
    tf.debugging.assert_equal(tf.reduce_all(tf.reduce_any(masks, 1)), True)
    tf.debugging.assert_greater_equal(labels, 0)
    tf.debugging.assert_less(labels, 9)
    tf.debugging.assert_equal(tf.reduce_all(tf.gather(masks, labels, batch_dims=1)), True)
    # Exact conditional masked softmax, used once inside stable logit-space CE.
    z = tf.where(masks, logits, tf.constant(-np.inf, logits.dtype))
    losses = tf.nn.sparse_softmax_cross_entropy_with_logits(labels=labels, logits=z)
    tf.debugging.assert_all_finite(losses, 'Nonfinite CE')
    return tf.reduce_mean(losses), losses


class FixedMemoryLearner(Learner):
    """Equal-client FedAvg with fixed local datasets and persistent local Adam."""
    def __init__(self, identity, seed=42, hidden=(64, 32)):
        if tuple(hidden) not in [(64, 32), (128, 64)]:
            raise ValueError('Unsupported capacity')
        super().__init__(18, seed, 64, 1000)
        tf = self.tf
        if tuple(hidden) != (64, 32):
            tf.keras.utils.set_random_seed(seed)
            self.model = tf.keras.Sequential([tf.keras.layers.Input((18,)),
                tf.keras.layers.Dense(hidden[0], activation='relu'),
                tf.keras.layers.Dense(hidden[1], activation='relu'), tf.keras.layers.Dense(9)])
            self.optimizer = tf.keras.optimizers.Adam(.001)
            self.optimizer.build(self.model.trainable_variables)
            self.zero_optimizer = [v.numpy().copy() for v in self.optimizer.variables]
            self.global_weights = self.model.get_weights()
        self.identity = identity; self.hidden = tuple(hidden)
        self.rng = np.random.default_rng(seed)
        self.orders = None; self.cursor = 0

        @tf.function(input_signature=[tf.TensorSpec((64,18),tf.float32),
                                      tf.TensorSpec((64,),tf.int32),tf.TensorSpec((64,9),tf.bool)])
        def step(x, y, m):
            with tf.GradientTape() as tape:
                z = self.model(x, training=True)
                loss, individual = masked_loss(tf,z,y,m)
            grads = tape.gradient(loss,self.model.trainable_variables)
            for g in grads:
                tf.debugging.assert_all_finite(g,'Nonfinite gradient')
            norm = tf.linalg.global_norm(grads)
            self.optimizer.apply_gradients(zip(grads,self.model.trainable_variables))
            sums = tf.math.unsorted_segment_sum(individual,y,9)
            return loss,norm,sums
        self.step = step

    def batches(self, clients, examples):
        if examples < 64 or examples % 64:
            raise ValueError('Frozen replay schedule needs complete 64-row blocks')
        if self.orders is None or self.cursor == examples:
            self.orders = np.stack([self.rng.permutation(examples) for _ in range(clients)])
            self.cursor = 0
        if self.orders.shape != (clients, examples):
            raise ValueError('Changed client memory population')
        indices = self.orders[:,self.cursor:self.cursor+64].copy(); self.cursor += 64
        return indices

    def train_round(self, x, y, masks):
        x=np.asarray(x); y=np.asarray(y); masks=np.asarray(masks)
        if (x.ndim!=3 or x.shape[2]!=18 or y.shape!=x.shape[:2] or
                masks.shape!=(*y.shape,9) or masks.dtype!=np.bool_ or
                not np.issubdtype(y.dtype,np.integer) or not np.isfinite(x).all() or
                (y<0).any() or (y>8).any() or
                not np.take_along_axis(masks,y[...,None],axis=2).all()):
            raise ValueError('Invalid fixed local memories')
        indices = self.batches(x.shape[1], x.shape[0]); sums=None; rows=[]
        before=[v.copy() for v in self.global_weights]
        for i, batch in enumerate(indices):
            self.model.set_weights(before)
            for var,val in zip(self.optimizer.variables,self.optimizers.get(i,self.zero_optimizer)):
                var.assign(val)
            loss,norm,class_sums=self.step(x[batch,i].astype(np.float32),y[batch,i].astype(np.int32),masks[batch,i])
            w=self.model.get_weights()
            if any(not np.isfinite(v).all() for v in w):raise ValueError('Nonfinite local parameters')
            if sums is None:sums=[v.astype(np.float64) for v in w]
            else:
                for a,b in zip(sums,w):a+=b
            self.optimizers[i]=[v.numpy().copy() for v in self.optimizer.variables]
            counts=np.bincount(y[batch,i],minlength=9)
            row=dict(client_id=i,examples=64,local_ce=float(loss),gradient_l2=float(norm),
                     local_change_l2=math.sqrt(sum(np.square(a.astype(float)-b).sum() for a,b in zip(w,before))))
            row.update({f'class_{k}_count':int(counts[k]) for k in range(9)})
            row.update({f'class_{k}_ce_sum':float(class_sums[k]) for k in range(9)})
            rows.append(row)
            self.optimizer_updates+=1
        self.global_weights=[(v/len(rows)).astype(np.float32) for v in sums]
        self.federation_rounds+=1; self.slot_rounds=self.federation_rounds
        return dict(round=self.federation_rounds,participants=len(rows),local_examples=64,
            mean_local_ce=float(np.mean([r['local_ce'] for r in rows])),
            std_local_ce=float(np.std([r['local_ce'] for r in rows])),
            global_change_l2=math.sqrt(sum(np.square(a.astype(float)-b).sum() for a,b in zip(self.global_weights,before))),
            optimizer_updates=self.optimizer_updates,presentations=self.optimizer_updates*64), rows, indices

    def state(self):
        return copy.deepcopy(dict(contract=CONTRACT,identity=self.identity,hidden=self.hidden,
            global_weights=self.global_weights,optimizers=self.optimizers,
            federation_rounds=self.federation_rounds,optimizer_updates=self.optimizer_updates,
            rng=self.rng.bit_generator.state,orders=self.orders,cursor=self.cursor,
            python_rng=random.getstate(),numpy_rng=np.random.get_state(),
            tf_rng=self.tf.random.get_global_generator().state.numpy()))

    def restore(self,s):
        if s.get('contract')!=CONTRACT or s.get('identity')!=self.identity or tuple(s.get('hidden',()))!=self.hidden:
            raise ValueError('Incompatible Recording17 checkpoint')
        if s['optimizer_updates']!=s['federation_rounds']*len(s['optimizers']):
            raise ValueError('Checkpoint update counts')
        self.global_weights=copy.deepcopy(s['global_weights']);self.optimizers=copy.deepcopy(s['optimizers'])
        self.federation_rounds=s['federation_rounds'];self.slot_rounds=self.federation_rounds
        self.optimizer_updates=s['optimizer_updates'];self.rng.bit_generator.state=copy.deepcopy(s['rng'])
        self.orders=copy.deepcopy(s['orders']);self.cursor=s['cursor']
        random.setstate(s['python_rng']);np.random.set_state(s['numpy_rng'])
        self.tf.random.get_global_generator().state.assign(s['tf_rng'])
        self.model.set_weights(self.global_weights)

    def logits(self,x):
        x=np.asarray(x,np.float32)
        if x.ndim!=2 or x.shape[1]!=18 or not np.isfinite(x).all():raise ValueError('Public state must be finite 18D')
        self.model.set_weights(self.global_weights)
        return np.concatenate([self.model(x[i:i+4096],training=False).numpy() for i in range(0,len(x),4096)])
