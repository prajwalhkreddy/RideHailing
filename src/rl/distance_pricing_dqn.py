"""Versioned 18D distance-context learner with masked squared Bellman targets."""
from dataclasses import asdict
from collections import deque
from pathlib import Path
import json
import numpy as np
import tensorflow as tf
from src.rl.slot_pricing_v3 import SlotDQN
from src.rl.pricing_dqn import DQNConfig, action_index, bellman_targets, soft_update
from src.pricing.slot_v3 import load_contract, sha, CONTRACT
from src.pricing.distance_pricing import VERSION, validate_state, DIM, masks
from src.pricing.dispatch_reward import REWARD_VERSION
from src.pricing.dqn_contract import grid, timestamp


class DistancePricingDQN(SlotDQN):
    # Preserve optimizer and soft-target settings; reject historical state contracts.
    def __init__(self, seed=42, *, master_math=True, config=None, utc_mode=False, exploration_contract="MASTER_UPDATE_STAIRCASE_V1"):
        if exploration_contract not in {"HISTORICAL_LINEAR_V1", "MASTER_UPDATE_STAIRCASE_V1"}: raise ValueError("Unknown exploration contract")
        self.exploration_contract=exploration_contract
        self.utc_mode=bool(utc_mode)
        if not master_math:raise ValueError('Revised learner requires master Bellman loss')
        self.master_math = True
        self.loss_contract = "MASTER_HALF_SQUARED_BELLMAN_V1" if master_math else "HISTORICAL_OD_HUBER_V1"
        self.contract = load_contract(); self.contract_hash = sha(CONTRACT)
        self.config = config or DQNConfig(seed=seed); self.rng = np.random.default_rng(seed)
        self.replay = deque(maxlen=self.config.replay_capacity); self.identities = deque(maxlen=self.config.replay_capacity)
        self.action_masks=masks()
        self.training_steps = 0; self.decisions = 0
        tf.keras.utils.set_random_seed(seed)
        def build():
            return tf.keras.Sequential([tf.keras.Input((DIM,)), tf.keras.layers.Dense(64, activation='relu'), tf.keras.layers.Dense(64, activation='relu'), tf.keras.layers.Dense(7)])
        self.online = build(); self.target = build(); self.target.set_weights(self.online.get_weights())
        self.online.compile(optimizer=tf.keras.optimizers.Adam(self.config.learning_rate), loss="mse" if self.master_math else tf.keras.losses.Huber())
        self.online.optimizer.build(self.online.trainable_variables)

    def train_step(self):
        if not self.master_math:
            return super().train_step()
        c = self.config
        if len(self.replay) < c.minimum_replay_size:
            return None
        ix = self.rng.choice(len(self.replay), c.batch_size, replace=False)
        states, actions, rewards, following, dones, current_masks, next_masks = zip(*(self.replay[i] for i in ix))
        y = masked_targets(rewards, dones, self.target(np.stack(following), training=False).numpy(), next_masks, c.gamma)
        with tf.GradientTape() as tape:
            q = tf.gather(self.online(np.stack(states), training=True), actions, axis=1, batch_dims=1)
            loss = .5 * tf.reduce_mean(tf.square(tf.stop_gradient(tf.cast(y,q.dtype))-q))
        grads = tape.gradient(loss, self.online.trainable_variables)
        if not np.isfinite(float(loss)) or any(g is None or not np.isfinite(g.numpy()).all() for g in grads):
            raise ValueError('Nonfinite Bellman update')
        self.online.optimizer.apply_gradients(zip(grads, self.online.trainable_variables))
        soft_update(self.online, self.target, c.soft_target_tau)
        self.training_steps += 1
        if any(not np.isfinite(w).all() for w in self.online.get_weights()+self.target.get_weights()):raise ValueError('Nonfinite updated weights')
        self.last_update_diagnostics=dict(positive_reward_count=int(np.count_nonzero(rewards)),batch_size=len(ix),gradient_norm=float(tf.linalg.global_norm(grads)),sampled_indices=ix.tolist())
        return float(loss)

    @property
    def epsilon(self):
        c = self.config
        if self.exploration_contract == "MASTER_UPDATE_STAIRCASE_V1":
            return max(.1, 1.-.005*(self.training_steps//10))
        return max(c.epsilon_end, c.epsilon_start-(c.epsilon_start-c.epsilon_end)*self.training_steps/c.epsilon_decay_steps)

    def select_actions(self, states, action_masks, explore=True):
        values=np.stack([validate_state(s) for s in states]);mask=np.asarray(action_masks,bool)
        if mask.shape!=(len(values),7) or not mask.any(1).all():raise ValueError('Empty/invalid decision mask')
        q=np.concatenate([self.online(values[i:i+1024],training=False).numpy() for i in range(0,len(values),1024)])
        if not np.isfinite(q).all():raise ValueError('Invalid Q')
        actions=[]
        for row,m in zip(q,mask):
            ix=np.flatnonzero(m)
            actions.append(int(self.rng.choice(ix)) if explore and self.rng.random()<self.epsilon else int(np.where(m,row,-np.inf).argmax()))
        self.decisions+=len(actions)
        return actions

    def select_action(self,state,action_mask,explore=True):
        return self.select_actions([state],[action_mask],explore)[0]

    def store(self,s,a,r,n,done,*,identity,action_mask,next_mask):
        s=validate_state(s);n=validate_state(n);a=action_index(a)
        m=np.asarray(action_mask,bool);nm=np.asarray(next_mask,bool)
        if m.shape!=(7,) or nm.shape!=(7,) or not m[a] or (not done and not nm.any()):raise ValueError('Invalid replay action mask')
        slot,o,d,cat=identity
        from src.simulation.utc_od_state import instant
        identity=(str(instant(slot,True)),grid(o),grid(d),int(cat))
        if cat not in range(6) or not np.array_equal(m,self.action_masks[cat]) or not np.array_equal(nm,self.action_masks[cat]):raise ValueError('Replay mask provenance mismatch')
        if not isinstance(done,(bool,np.bool_)) or not np.isfinite(r) or r<0:raise ValueError('Invalid transition')
        self.replay.append((s.copy(),a,float(r),n.copy(),bool(done),m.copy(),nm.copy()));self.identities.append(identity)

    def save(self, path):
        p = Path(path); p.mkdir(parents=True, exist_ok=False)
        self.online.save(p/'online.keras'); self.target.save(p/'target.keras')
        rows = list(self.replay)
        np.savez_compressed(p/'replay.npz', s=np.array([r[0] for r in rows]).reshape(-1,DIM), a=np.array([r[1] for r in rows]), r=np.array([r[2] for r in rows]), n=np.array([r[3] for r in rows]).reshape(-1,DIM), d=np.array([r[4] for r in rows],bool), m=np.array([r[5] for r in rows],bool).reshape(-1,7), nm=np.array([r[6] for r in rows],bool).reshape(-1,7))
        (p/'checkpoint.json').write_text(json.dumps(dict(exploration_contract=self.exploration_contract, utc_mode=self.utc_mode, loss_contract=self.loss_contract, config=asdict(self.config), version=VERSION, reward_contract=REWARD_VERSION, contract_hash=self.contract_hash, seed=self.config.seed, training_steps=self.training_steps, decisions=self.decisions, rng=self.rng.bit_generator.state, identities=list(self.identities))))

    @classmethod
    def load(cls, path, *, master_math=True, utc_mode=False, exploration_contract="MASTER_UPDATE_STAIRCASE_V1"):
        p = Path(path); m = json.loads((p/'checkpoint.json').read_text())
        if m.get('exploration_contract','HISTORICAL_LINEAR_V1') != exploration_contract: raise ValueError('Incompatible exploration checkpoint')
        if m.get('utc_mode') != utc_mode or m.get('loss_contract') != ('MASTER_HALF_SQUARED_BELLMAN_V1' if master_math else 'HISTORICAL_OD_HUBER_V1') or m.get('version') != VERSION or m.get('reward_contract') != REWARD_VERSION or m.get('contract_hash') != sha(CONTRACT):
            raise ValueError('Incompatible OD learner checkpoint')
        obj = cls(m['seed'], master_math=master_math, config=DQNConfig(**m['config']),utc_mode=utc_mode,exploration_contract=exploration_contract); obj.online = tf.keras.models.load_model(p/'online.keras'); obj.target = tf.keras.models.load_model(p/'target.keras', compile=False)
        for net in (obj.online, obj.target):
            if net.input_shape != (None,DIM) or net.output_shape != (None,7) or [l.units for l in net.layers] != [64,64,7] or any(not np.isfinite(w).all() for w in net.get_weights()): raise ValueError('Invalid OD network')
        with np.load(p/'replay.npz', allow_pickle=False) as z:
            if len({len(z[k]) for k in ('s','a','r','n','d','m','nm')} | {len(m['identities'])}) != 1 or len(z['s']) > 100000: raise ValueError('Invalid OD replay')
            current=z['m'];following=z['nm']
            for row, identity,cm,nm in zip(zip(z['s'],z['a'],z['r'],z['n'],z['d']), m['identities'],current,following): obj.store(*row, identity=identity, action_mask=cm, next_mask=nm)
        obj.training_steps = m['training_steps']; obj.decisions = m['decisions']; obj.rng.bit_generator.state = m['rng']
        if int(obj.online.optimizer.iterations) != obj.training_steps or any(not np.isfinite(v.numpy()).all() for v in obj.online.optimizer.variables): raise ValueError('Invalid OD optimizer')
        return obj


def masked_targets(rewards,dones,q,masks_,gamma):
    q=np.asarray(q,float);m=np.asarray(masks_,bool);d=np.asarray(dones,bool)
    if q.shape!=m.shape or q.ndim!=2 or q.shape[1]!=7 or not np.isfinite(q).all() or ((~d)&(~m.any(1))).any():raise ValueError('Invalid bootstrap mask')
    maximum=np.max(np.where(m,q,-np.inf),axis=1)
    return np.asarray(rewards)+gamma*np.where(d,0,maximum)
