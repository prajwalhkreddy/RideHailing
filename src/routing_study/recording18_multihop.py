"""36D implementation preflight, isolated from the preserved 18D E7 learner.

Only explicitly bounded technical updates are enabled in this version. Neither
teacher convention is selected for a campaign. E7's sampling and stable CE are
reused; its dimension-specific local-update loop is transcribed below.
"""
import copy
import gzip
import hashlib
import json
import pickle
import random
import resource
import shutil
import sys
import time
from pathlib import Path

import numpy as np

from .checkpoint import atomic, encode
from .core import ACTIONS, fingerprint
from .multihop_contract import FIRST_MAX, PATH, verify_contract, proposed_utility_decision
from .multihop_dimensions import static_teacher
from .recording17 import FixedMemoryLearner, masked_loss

VERSION = 'RECORDING18_36D_EQ19_IMPLEMENTATION_PREFLIGHT_V1'
HISTORICAL = 'HISTORICAL_MAX_U1_SHORTEST_LEXICOGRAPHIC'
RULES = (HISTORICAL, FIRST_MAX)
SHAPES = [(36,128), (128,), (128,64), (64,), (64,9), (9,)]


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def verify_sources(root, hashes):
    for name, expected in hashes.items():
        if sha(Path(root)/name) != expected:
            raise ValueError('Source fingerprint mismatch: '+name)


def decision(context, pmin, *, rule):
    """Explicit alternative teacher, never an implicit scientific choice."""
    if rule not in RULES:
        raise ValueError('Explicit teacher rule required')
    # Existing two verified functions retain their exact float/tie semantics.
    d = proposed_utility_decision(context, pmin)
    if rule == HISTORICAL:
        old = static_teacher(context, pmin, tie_rule=HISTORICAL)
        d.update(selected_position=next(r['position'] for r in d['candidates']
                     if r['grid']==old['target_grid']), target_grid=old['target_grid'],
                 action=old['candidate_label'], next_grid=old['next_grid'],
                 path=old['path'], target_u1=old['target_u1'],
                 immediate_u1=old['executed_first_hop_u1'])
    if not context['utility_evaluable_action_mask'][d['action']]:
        raise ValueError('Teacher outside executable support')
    d.update(tie_rule=rule, manuscript_y=d['action']+1,
             status='EXPLICIT_DIAGNOSTIC_TEACHER_NOT_CAMPAIGN_APPROVAL')
    return d


def memory_fingerprint(x, y, masks):
    arrays = [np.asarray(a) for a in (x,y,masks)]
    x,y,masks = arrays
    if (x.ndim!=3 or x.shape[0]!=192 or x.shape[2]!=36 or x.dtype!=np.float32
            or y.shape!=x.shape[:2] or not np.issubdtype(y.dtype,np.integer)
            or masks.shape!=(*y.shape,9) or masks.dtype!=np.bool_
            or not np.isfinite(x).all() or (y<0).any() or (y>8).any()
            or not np.take_along_axis(masks,y[...,None],2).all()):
        raise ValueError('Invalid chronological 36D memories / teacher masks')
    return fingerprint([dict(shape=a.shape,dtype=a.dtype.str,
        sha256=hashlib.sha256(a.tobytes()).hexdigest()) for a in arrays])


def technical_binding(membership, *, rule, memory_digest, source_hashes,
                      client_ids, round_limit=2):
    verify_contract(membership)
    if rule not in RULES or not 1<=round_limit<=2:
        raise ValueError('Explicit rule and bounded technical pilot required')
    ids=list(client_ids)
    if (not 1<=len(ids)<=1000 or len(set(ids))!=len(ids)
            or any(type(i) is not int or not 0<=i<1000 for i in ids)):
        raise ValueError('Invalid source client identities')
    return dict(version=VERSION,purpose='TECHNICAL_PILOT_ONLY',campaign_authorized=False,
        membership=membership['fingerprint'],geometry=membership['geometry_identity'],
        ordered_offsets=membership['ordered_offsets']['2'],dimension=36,hidden=[128,64],
        actions=list(ACTIONS),parameter_count=13577,teacher_rule=rule,path_rule=PATH,
        convention_status='PROPOSED_NOT_APPROVED',candidate_set='ORDERED_18_OBSERVATIONS',
        normalization=membership['normalization'],source_hashes=copy.deepcopy(source_hashes),
        seed=42,scientific_clients=1000,technical_client_ids=ids,technical_round_limit=round_limit,
        memory_digest=memory_digest,memory_slots=192,batch_size=64,learning_rate=.001,
        optimizer='Adam',persistent_local_optimizer=True,aggregation='EQUAL_CLIENT_FLOAT64_SUM_FLOAT32_BROADCAST',
        scientific_round_limit=500,privacy='NONPRIVATE',charging_Z=False)


def validate_binding(b):
    if (b.get('version')!=VERSION or b.get('purpose')!='TECHNICAL_PILOT_ONLY'
            or b.get('campaign_authorized') is not False or b.get('dimension')!=36
            or b.get('hidden')!=[128,64] or b.get('actions')!=list(ACTIONS)
            or b.get('teacher_rule') not in RULES or b.get('path_rule')!=PATH
            or b.get('learning_rate')!=.001 or b.get('batch_size')!=64
            or b.get('memory_slots')!=192 or b.get('seed')!=42
            or not 1<=b.get('technical_round_limit',0)<=2):
        raise ValueError('Incompatible 36D technical contract; campaign is disabled')


class TwoHopLearner:
    """Fresh 36/128/64/9; E7 local Adam/broadcast/aggregation semantics."""
    batches = FixedMemoryLearner.batches

    def __init__(self, binding):
        validate_binding(binding)
        verify_sources(Path(__file__).resolve().parents[2],binding['source_hashes'])
        import tensorflow as tf
        self.tf=tf; self.binding=copy.deepcopy(binding); self.identity=fingerprint(binding)
        tf.keras.utils.set_random_seed(42)
        tf.random.set_global_generator(tf.random.Generator.from_seed(42))
        tf.config.experimental.enable_op_determinism()
        self.model=tf.keras.Sequential([tf.keras.layers.Input((36,)),
            tf.keras.layers.Dense(128,activation='relu'),tf.keras.layers.Dense(64,activation='relu'),
            tf.keras.layers.Dense(9)])
        self.optimizer=tf.keras.optimizers.Adam(.001)
        self.optimizer.build(self.model.trainable_variables)
        self.zero_optimizer=[v.numpy().copy() for v in self.optimizer.variables]
        self.global_weights=self.model.get_weights();self.optimizers={}
        self.federation_rounds=0;self.optimizer_updates=0
        self.rng=np.random.default_rng(42);self.orders=None;self.cursor=0
        if self.model.count_params()!=13577:raise ValueError('Architecture count')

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
        if self.federation_rounds>=self.binding['technical_round_limit']:
            raise ValueError('TECHNICAL_HARD_STOP; no campaign authorization')
        if (memory_fingerprint(x,y,masks)!=self.binding['memory_digest']
                or x.shape[1]!=len(self.binding['technical_client_ids'])):
            raise ValueError('Changed source/client/teacher memory identity')
        # Keep each original client's exact E7 permutation, including in pilots
        # using a small subset of source identities.
        indices=self.batches(1000,x.shape[0])[self.binding['technical_client_ids']];sums=None;rows=[]
        before=[v.copy() for v in self.global_weights]
        for i,batch in enumerate(indices):
            self.model.set_weights(before)
            for var,val in zip(self.optimizer.variables,self.optimizers.get(i,self.zero_optimizer)):
                var.assign(val)
            loss,norm,class_sums=self.step(x[batch,i],y[batch,i].astype(np.int32),masks[batch,i])
            w=self.model.get_weights()
            if any(not np.isfinite(v).all() for v in w):raise ValueError('Nonfinite parameters')
            if sums is None:sums=[v.astype(np.float64) for v in w]
            else:
                for a,b in zip(sums,w):a+=b
            self.optimizers[i]=[v.numpy().copy() for v in self.optimizer.variables]
            row=dict(client_id=self.binding['technical_client_ids'][i],examples=64,
                local_ce=float(loss),gradient_l2=float(norm),
                local_change_l2=float(np.sqrt(sum(np.square(a.astype(float)-b).sum() for a,b in zip(w,before)))))
            counts=np.bincount(y[batch,i],minlength=9)
            row.update({f'class_{k}_count':int(counts[k]) for k in range(9)})
            row.update({f'class_{k}_ce_sum':float(class_sums[k]) for k in range(9)})
            rows.append(row);self.optimizer_updates+=1
        self.global_weights=[(v/len(rows)).astype(np.float32) for v in sums]
        self.federation_rounds+=1
        return dict(round=self.federation_rounds,participants=len(rows),
            mean_local_ce=float(np.mean([r['local_ce'] for r in rows])),
            std_local_ce=float(np.std([r['local_ce'] for r in rows])),
            optimizer_updates=self.optimizer_updates,presentations=self.optimizer_updates*64,
            campaign_rounds=0),rows,indices

    def state(self):
        return copy.deepcopy(dict(contract=VERSION,identity=self.identity,binding=self.binding,
            global_weights=self.global_weights,optimizers=self.optimizers,
            federation_rounds=self.federation_rounds,optimizer_updates=self.optimizer_updates,
            rng=self.rng.bit_generator.state,orders=self.orders,cursor=self.cursor,
            python_rng=random.getstate(),numpy_rng=np.random.get_state(),
            tf_rng=self.tf.random.get_global_generator().state.numpy(),
            tf_rng_algorithm=int(self.tf.random.get_global_generator().algorithm)))

    def restore(self,s):
        validate_state(s,self.binding)
        # Validate everything before changing live state.
        expected=[(a.shape,a.dtype) for a in self.zero_optimizer]
        for values in s['optimizers'].values():
            if [(v.shape,v.dtype) for v in values]!=expected or any(not np.isfinite(v).all() for v in values):
                raise ValueError('Optimizer tensor compatibility')
            if int(values[0])!=s['federation_rounds']:
                raise ValueError('Persistent Adam iteration mismatch')
        if s['tf_rng_algorithm']!=int(self.tf.random.get_global_generator().algorithm):
            raise ValueError('TensorFlow RNG algorithm mismatch')
        self.global_weights=copy.deepcopy(s['global_weights']);self.optimizers=copy.deepcopy(s['optimizers'])
        self.federation_rounds=s['federation_rounds'];self.optimizer_updates=s['optimizer_updates']
        self.rng.bit_generator.state=copy.deepcopy(s['rng']);self.orders=copy.deepcopy(s['orders']);self.cursor=s['cursor']
        random.setstate(s['python_rng']);np.random.set_state(s['numpy_rng'])
        self.tf.random.get_global_generator().state.assign(s['tf_rng'])
        self.model.set_weights(self.global_weights)

    def logits(self,x):
        self.model.set_weights(self.global_weights)
        return forward(self.model,x)


def validate_state(s,binding):
    validate_binding(binding)
    if (s.get('contract')!=VERSION or s.get('identity')!=fingerprint(binding)
            or s.get('binding')!=binding):raise ValueError('Checkpoint scientific/source/architecture identity')
    weights=s['global_weights'];n=s['federation_rounds'];clients=len(binding['technical_client_ids'])
    if ([w.shape for w in weights]!=SHAPES or any(w.dtype!=np.float32 or not np.isfinite(w).all() for w in weights)):
        raise ValueError('Checkpoint 36D weight shape/finite mismatch')
    if not 0<=n<=binding['technical_round_limit'] or s['optimizer_updates']!=n*clients:
        raise ValueError('Checkpoint round/update accounting')
    if set(s['optimizers'])!=(set(range(clients)) if n else set()):
        raise ValueError('Checkpoint participating clients')
    orders=s['orders']
    if n:
        if (orders.shape!=(1000,192) or not np.issubdtype(orders.dtype,np.integer)
                or not np.array_equal(np.sort(orders,axis=1),np.tile(np.arange(192),(1000,1)))
                or s['cursor']!=64*n):raise ValueError('Checkpoint deterministic memory cursor')
    elif orders is not None or s['cursor']!=0:raise ValueError('Fresh sampling state')


def forward(model,x):
    x=np.asarray(x,np.float32)
    if x.ndim!=2 or x.shape[1]!=36 or not len(x) or not np.isfinite(x).all():
        raise ValueError('Finite nonempty 36D public state required')
    z=np.concatenate([model(x[i:i+4096],training=False).numpy() for i in range(0,len(x),4096)])
    if not np.isfinite(z).all():raise ValueError('Nonfinite frozen logits')
    return z


class FrozenTwoHopPolicy:
    """Evaluation-only recovery: deliberately has no optimizer/update method."""
    def __init__(self,state,binding):
        validate_state(state,binding)
        import tensorflow as tf
        self.identity=fingerprint(binding);self.binding=copy.deepcopy(binding)
        self.model=tf.keras.Sequential([tf.keras.layers.Input((36,)),
            tf.keras.layers.Dense(128,activation='relu',kernel_initializer='zeros'),
            tf.keras.layers.Dense(64,activation='relu',kernel_initializer='zeros'),
            tf.keras.layers.Dense(9,kernel_initializer='zeros')])
        self.model.set_weights(state['global_weights']);self.model.trainable=False

    def logits(self,x):return forward(self.model,x)


def save_checkpoint(directory,learner,evidence):
    """E7 atomic generation + pointer scheme, with immutable-generation recovery."""
    d=Path(directory);d.mkdir(parents=True,exist_ok=True,mode=0o700)
    state=learner.state();validate_state(state,learner.binding)
    payload=dict(identity=learner.identity,state=state,evidence=evidence)
    blob=gzip.compress(pickle.dumps(payload,protocol=5),compresslevel=1,mtime=0)
    file=d/f"round_{learner.federation_rounds:04d}.pkl.gz"
    if file.exists():
        # A crash may leave a complete generation before the pointer commit.
        # Preserve its bytes; Python pickle alias layout is not scientific state.
        existing=pickle.loads(gzip.decompress(file.read_bytes()))
        validate_state(existing['state'],learner.binding)
        if fingerprint(encode(existing))!=fingerprint(encode(payload)):
            raise ValueError('Conflicting checkpoint generation')
    else:
        atomic(file,blob)
    receipt=dict(identity=learner.identity,file=file.name,sha256=sha(file),round=learner.federation_rounds)
    atomic(d/'current.json',json.dumps(receipt,sort_keys=True,allow_nan=False).encode())
    for p in d.glob('round_*.pkl.gz'):
        if int(p.name.split('_')[1].split('.')[0])<learner.federation_rounds-1:p.unlink()
    return receipt


def load_checkpoint(directory,binding,root):
    verify_sources(root,binding['source_hashes'])
    d=Path(directory);r=json.loads((d/'current.json').read_text())
    if r['identity']!=fingerprint(binding) or Path(r['file']).name!=r['file']:
        raise ValueError('Checkpoint pointer identity/path')
    file=d/r['file']
    if sha(file)!=r['sha256']:raise ValueError('Checkpoint hash mismatch')
    # Trusted local artifact only, hash-checked before deserialization, as in E7.
    p=pickle.loads(gzip.decompress(file.read_bytes()))
    validate_state(p['state'],binding)
    if p['identity']!=r['identity'] or p['state']['federation_rounds']!=r['round']:
        raise ValueError('Checkpoint receipt/payload mismatch')
    return p


def recovery_mode(directory,binding,root):
    p=load_checkpoint(directory,binding,root)
    return ('EVALUATION_ONLY' if p['state']['federation_rounds']==binding['technical_round_limit']
            else 'RESUME_COMMITTED_ROUND'),p


def guards(directory,limits,start):
    d=Path(directory)
    free=shutil.disk_usage(d).free
    rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=='darwin' else 1024)
    size=sum(p.stat().st_size for p in d.rglob('*') if p.is_file())
    if free<limits['minimum_free_bytes']:raise RuntimeError('PHYSICAL_DISK_GUARD')
    if rss>limits['maximum_rss_bytes']:raise RuntimeError('RSS_GUARD')
    if size>limits['maximum_output_bytes']:raise RuntimeError('OUTPUT_GUARD')
    if time.monotonic()-start>limits['maximum_worker_seconds']:raise RuntimeError('WALL_CLOCK_GUARD')
    return dict(peak_rss_bytes=rss,output_bytes=size,free_bytes=free)
