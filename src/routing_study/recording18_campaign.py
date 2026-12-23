"""Approved 36D campaign lifecycle; preserved preflight/E7 kernels are reused."""
import copy
import gzip
import json
import pickle
import random
from pathlib import Path

import numpy as np

from .checkpoint import atomic
from .core import ACTIONS, fingerprint
from .multihop_contract import PATH
from .recording17 import masked_loss
from .recording18_multihop import (TwoHopLearner, HISTORICAL, SHAPES, sha,
    verify_sources, memory_fingerprint, forward)

VERSION='RECORDING18_APPROVED_36D_HISTORICAL_TEACHER_CAMPAIGN_V1'


def validate_binding(b):
    role=b.get('role')
    if (b.get('version')!=VERSION or role not in ('CAMPAIGN','FULL_CLIENT_PILOT')
            or b.get('dimension')!=36 or b.get('hidden')!=[128,64]
            or b.get('actions')!=list(ACTIONS) or b.get('teacher_rule')!=HISTORICAL
            or b.get('path_rule')!=PATH or b.get('convention_status')!='APPROVED'
            or b.get('clients')!=1000 or b.get('technical_client_ids')!=list(range(1000))
            or b.get('technical_round_limit')!=(500 if role=='CAMPAIGN' else 1)
            or b.get('initialization_seed')!=(42 if role=='CAMPAIGN' else 43)
            or b.get('sampling_seed')!=42 or b.get('batch_size')!=64
            or b.get('learning_rate')!=.001 or b.get('memory_slots')!=192
            or b.get('approval')!='USER_APPROVED_HISTORICAL_TIE_2026_12_22'):
        raise ValueError('Approved 36D campaign binding mismatch')


def binding(contract, *, role):
    c=copy.deepcopy(contract);identity=c.pop('fingerprint')
    if fingerprint(c)!=identity:raise ValueError('Scientific fingerprint mismatch')
    if (c.get('version')!=VERSION or c.get('architecture')!=[36,128,64,9]
            or c.get('teacher_rule')!=HISTORICAL or c.get('action_order')!=list(ACTIONS)
            or c.get('path_rule')!=PATH or c.get('selected_positions')!=18
            or c.get('private_network_features')!=[] or c.get('clients')!=1000
            or c.get('rounds')!=500 or c.get('batch_size')!=64
            or c.get('learning_rate')!=.001 or c.get('seed')!=42):
        raise ValueError('Approved scientific contract mismatch')
    b=dict(version=VERSION,role=role,scientific_fingerprint=identity,
        approval=contract['approval'],membership=contract['membership_fingerprint'],
        geometry=contract['geometry_identity'],dimension=36,hidden=[128,64],
        actions=list(ACTIONS),teacher_rule=HISTORICAL,path_rule=PATH,
        convention_status='APPROVED',clients=1000,batch_size=64,learning_rate=.001,
        memory_slots=192,initialization_seed=42 if role=='CAMPAIGN' else 43,sampling_seed=42,
        # Compatibility names consumed by the unchanged, validated update loop.
        # Values are execution-role limits, not a technical approval bypass.
        technical_client_ids=list(range(1000)),technical_round_limit=500 if role=='CAMPAIGN' else 1,
        memory_digest=contract['memory_digest'],source_hashes=contract['execution_source_hashes'])
    validate_binding(b);return b


class CampaignLearner(TwoHopLearner):
    """Same 36D local kernel/ordering/Adam/FedAvg; new approved lifecycle gates."""
    def __init__(self,b):
        validate_binding(b)
        verify_sources(Path(__file__).resolve().parents[2],b['source_hashes'])
        import tensorflow as tf
        self.tf=tf;self.binding=copy.deepcopy(b);self.identity=fingerprint(b)
        seed=b['initialization_seed']
        tf.keras.utils.set_random_seed(seed)
        tf.random.set_global_generator(tf.random.Generator.from_seed(seed))
        tf.config.experimental.enable_op_determinism()
        self.model=tf.keras.Sequential([tf.keras.layers.Input((36,)),
            tf.keras.layers.Dense(128,activation='relu'),tf.keras.layers.Dense(64,activation='relu'),
            tf.keras.layers.Dense(9)])
        self.optimizer=tf.keras.optimizers.Adam(.001);self.optimizer.build(self.model.trainable_variables)
        config=self.optimizer.get_config()
        for key,value in dict(beta_1=.9,beta_2=.999,epsilon=1e-7,amsgrad=False).items():
            if config[key]!=value:raise ValueError('Frozen E7 Adam hyperparameters changed')
        self.zero_optimizer=[v.numpy().copy() for v in self.optimizer.variables]
        self.global_weights=self.model.get_weights();self.optimizers={}
        self.federation_rounds=0;self.optimizer_updates=0
        self.rng=np.random.default_rng(b['sampling_seed']);self.orders=None;self.cursor=0
        if self.model.count_params()!=13577:raise ValueError('36D parameter count')

        @tf.function(input_signature=[tf.TensorSpec((64,36),tf.float32),
            tf.TensorSpec((64,),tf.int32),tf.TensorSpec((64,9),tf.bool)])
        def step(x,y,m):
            with tf.GradientTape() as tape:
                loss,individual=masked_loss(tf,self.model(x,training=True),y,m)
            grads=tape.gradient(loss,self.model.trainable_variables)
            for g in grads:tf.debugging.assert_all_finite(g,'Nonfinite gradient')
            norm=tf.linalg.global_norm(grads)
            self.optimizer.apply_gradients(zip(grads,self.model.trainable_variables))
            return loss,norm,tf.math.unsorted_segment_sum(individual,y,9)
        self.step=step

    def train_round(self,x,y,masks):
        validate_binding(self.binding)
        if x.shape!=(192,1000,36):raise ValueError('Exact full-client chronological memory required')
        # Reuse the tested implementation verbatim, including persistent Adam,
        # E7 full-client permutations and equal-client float64 accumulation.
        r,clients,indices=super().train_round(x,y,masks)
        if r['participants']!=1000 or r['optimizer_updates']!=1000*r['round']:
            raise ValueError('Actual participant/update accounting')
        r.update(campaign_rounds=r['round'] if self.binding['role']=='CAMPAIGN' else 0,
            role=self.binding['role'],local_examples=64,
            maximum_client_ce=max(v['local_ce'] for v in clients),
            maximum_gradient_l2=max(v['gradient_l2'] for v in clients))
        if not all(np.isfinite(v[k]) for v in clients for k in ('local_ce','gradient_l2','local_change_l2')):
            raise ValueError('Nonfinite local scientific metrics')
        return r,clients,indices

    def state(self):
        s=super().state();s['contract']=VERSION;return s

    def restore(self,s):
        validate_state(s,self.binding)
        template=[(v.shape,v.dtype) for v in self.zero_optimizer]
        for values in s['optimizers'].values():
            if [(v.shape,v.dtype) for v in values]!=template:raise ValueError('Adam shape/dtype mismatch')
        if s['tf_rng_algorithm']!=int(self.tf.random.get_global_generator().algorithm):
            raise ValueError('RNG algorithm mismatch')
        for name in ('global_weights','optimizers','federation_rounds','optimizer_updates','orders','cursor'):
            setattr(self,name,copy.deepcopy(s[name]))
        self.rng.bit_generator.state=copy.deepcopy(s['rng'])
        random.setstate(s['python_rng']);np.random.set_state(s['numpy_rng'])
        self.tf.random.get_global_generator().state.assign(s['tf_rng'])
        self.model.set_weights(self.global_weights)


def validate_state(s,b):
    validate_binding(b)
    if s.get('contract')!=VERSION or s.get('binding')!=b or s.get('identity')!=fingerprint(b):
        raise ValueError('Checkpoint scientific/source/role identity mismatch')
    weights=s['global_weights'];n=s['federation_rounds']
    if [w.shape for w in weights]!=SHAPES or any(w.dtype!=np.float32 or not np.isfinite(w).all() for w in weights):
        raise ValueError('Checkpoint architecture/finite weights')
    if type(n) is not int or not 0<=n<=b['technical_round_limit'] or s['optimizer_updates']!=1000*n:
        raise ValueError('Checkpoint round/update count')
    if set(s['optimizers'])!=(set(range(1000)) if n else set()):raise ValueError('Client optimizer population')
    # Adam iteration, LR, first and second moments for six trainable tensors.
    shapes=[(),()]+[shape for shape in SHAPES for _ in range(2)]
    for values in s['optimizers'].values():
        if ([v.shape for v in values]!=shapes or int(values[0])!=n
                or float(values[1])!=float(np.float32(.001))
                or any(not np.isfinite(v).all() for v in values)):
            raise ValueError('Persistent local Adam state/iterations/LR')
    if n:
        orders=s['orders']
        if (orders.shape!=(1000,192) or not np.issubdtype(orders.dtype,np.integer)
                or not np.array_equal(np.sort(orders,axis=1),np.tile(np.arange(192),(1000,1)))
                or s['cursor']!=64*((n-1)%3+1)):
            raise ValueError('Checkpoint memory order/cursor')
    elif s['orders'] is not None or s['cursor']!=0:raise ValueError('Fresh sampling state')
    probe=np.random.default_rng(42);probe.bit_generator.state=copy.deepcopy(s['rng'])


def state_digest(value):
    """Typed content digest, independent of pickle aliases; bounded memory."""
    import hashlib
    h=hashlib.sha256()
    def visit(v):
        if isinstance(v,np.ndarray):
            h.update(b'A');h.update(v.dtype.str.encode());h.update(str(v.shape).encode());h.update(v.tobytes())
        elif isinstance(v,dict):
            h.update(b'D')
            for k in sorted(v,key=lambda k:(type(k).__name__,str(k))):visit(k);visit(v[k])
        elif isinstance(v,(list,tuple)):
            h.update(b'L');h.update(str(len(v)).encode())
            for a in v:visit(a)
        elif isinstance(v,np.generic):visit(v.item())
        else:h.update(json.dumps(v,sort_keys=True,allow_nan=False).encode());h.update(b'\0')
    visit(value);return h.hexdigest()


def commit(directory,learner,evidence):
    d=Path(directory);d.mkdir(parents=True,exist_ok=True,mode=0o700)
    state=learner.state();validate_state(state,learner.binding)
    payload=dict(identity=learner.identity,state=state,evidence=evidence)
    file=d/f'round_{learner.federation_rounds:04d}.pkl.gz'
    if file.exists():
        old=pickle.loads(gzip.decompress(file.read_bytes()));validate_state(old['state'],learner.binding)
        if state_digest(old)!=state_digest(payload):raise ValueError('Conflicting uncommitted checkpoint generation')
    else:atomic(file,gzip.compress(pickle.dumps(payload,5),compresslevel=1,mtime=0))
    receipt=dict(identity=learner.identity,file=file.name,sha256=sha(file),round=learner.federation_rounds,
                 optimizer_updates=learner.optimizer_updates,presentations=64*learner.optimizer_updates)
    atomic(d/'current.json',json.dumps(receipt,sort_keys=True,allow_nan=False).encode())
    for p in d.glob('round_*.pkl.gz'):
        if int(p.name.split('_')[1].split('.')[0])<learner.federation_rounds-1:p.unlink()
    return receipt


def load(directory,b,root):
    verify_sources(root,b['source_hashes']);d=Path(directory);r=json.loads((d/'current.json').read_text())
    if r['identity']!=fingerprint(b) or Path(r['file']).name!=r['file']:raise ValueError('Checkpoint pointer identity')
    p=d/r['file']
    if sha(p)!=r['sha256']:raise ValueError('Checkpoint hash mismatch')
    payload=pickle.loads(gzip.decompress(p.read_bytes()));validate_state(payload['state'],b)
    s=payload['state']
    if (payload['identity']!=r['identity'] or s['federation_rounds']!=r['round']
            or s['optimizer_updates']!=r['optimizer_updates'] or r['presentations']!=64*s['optimizer_updates']):
        raise ValueError('Checkpoint receipt counters')
    return payload,r


class FrozenPolicy:
    def __init__(self,state,b):
        validate_state(state,b)
        if state['federation_rounds']!=b['technical_round_limit']:raise ValueError('Frozen boundary not committed')
        import tensorflow as tf
        self.binding=copy.deepcopy(b);self.identity=fingerprint(b)
        self.model=tf.keras.Sequential([tf.keras.layers.Input((36,)),
            tf.keras.layers.Dense(128,activation='relu',kernel_initializer='zeros'),
            tf.keras.layers.Dense(64,activation='relu',kernel_initializer='zeros'),
            tf.keras.layers.Dense(9,kernel_initializer='zeros')])
        self.model.set_weights(state['global_weights']);self.model.trainable=False
    def logits(self,x):return forward(self.model,x)


def recoverable_exit(returncode,has_failure,has_checkpoint):
    """Only signal interruptions are automatically recoverable, never code errors."""
    return bool(returncode in (-9,-15,-1,-2) and not has_failure and has_checkpoint)
