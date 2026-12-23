"""54D technical adapter only. No authorization or entrypoint for a campaign.

Reuses confirmed builders, raw U1, E7 batches/CE and the validated 36D
broadcast/Adam/equal-client loop semantics, with a separately bound width.
"""
import copy,gzip,json,pickle,random
from pathlib import Path
import numpy as np
from .core import ACTIONS,fingerprint
from .checkpoint import atomic
from .multihop_contract import verify_contract,PATH
from .recording17 import masked_loss
from .recording18_multihop import TwoHopLearner,HISTORICAL,sha,verify_sources
from .recording18_campaign import state_digest
from .recording18_multihop_evaluation import utility_responses,GROUPS
from .recording17_recovery import utc_strings
from .matched_routing import matched_metrics
from .distribution_validation import masked_log_softmax

VERSION='RECORDING18_54D_TECHNICAL_PREFLIGHT_V1'
SHAPES=[(54,128),(128,),(128,64),(64,),(64,9),(9,)]


def memory_fingerprint(x,y,m):
    if (x.shape!=(192,len(y[0]),54) or x.dtype!=np.float32 or y.shape!=x.shape[:2]
        or m.shape!=(*y.shape,9) or m.dtype!=np.bool_ or not np.issubdtype(y.dtype,np.integer)
        or not np.isfinite(x).all() or (y<0).any() or (y>8).any()
        or not np.take_along_axis(m,y[...,None],2).all()):raise ValueError('Invalid 54D chronological memory')
    return state_digest([x,y,m])


def technical_binding(contract,source_hashes,client_ids,memory_digest):
    verify_contract(contract)
    b=dict(version=VERSION,purpose='TECHNICAL_PILOT_ONLY',campaign_authorized=False,
        convention_status='PROPOSED_54D_CONTINUATION_NOT_APPROVED',teacher_rule=HISTORICAL,path_rule=PATH,
        membership=contract['fingerprint'],geometry=contract['geometry_identity'],
        ordered_offsets=contract['ordered_offsets']['3'],actions=list(ACTIONS),dimension=54,hidden=[128,64],
        parameters=15881,source_hashes=source_hashes,technical_client_ids=list(client_ids),technical_round_limit=2,
        seed=43,sampling_seed=42,memory_digest=memory_digest,learning_rate=.001,batch_size=64,private_features=[],
        normalization=contract['normalization'],privacy='NONPRIVATE',persistent_adam=True)
    validate_binding(b);return b


def validate_binding(b):
    ids=b.get('technical_client_ids',[]);offsets=b.get('ordered_offsets',[])
    if (b.get('version')!=VERSION or b.get('purpose')!='TECHNICAL_PILOT_ONLY' or b.get('campaign_authorized') is not False
        or b.get('convention_status')!='PROPOSED_54D_CONTINUATION_NOT_APPROVED' or b.get('dimension')!=54
        or b.get('hidden')!=[128,64] or b.get('parameters')!=15881 or b.get('actions')!=list(ACTIONS)
        or b.get('teacher_rule')!=HISTORICAL or b.get('path_rule')!=PATH or b.get('technical_round_limit')!=2
        or b.get('seed')!=43 or b.get('sampling_seed')!=42 or b.get('learning_rate')!=.001 or b.get('batch_size')!=64
        or b.get('private_features')!=[] or not 1<=len(ids)<=1000 or len(set(ids))!=len(ids)
        or any(type(i) is not int or not 0<=i<1000 for i in ids)
        or len(offsets)!=27 or len(set(map(tuple,offsets)))!=27 or offsets[-1]!=[-1,3]):
        raise ValueError('54D pilot identity; full campaign disabled')


class ThreeHopLearner(TwoHopLearner):
    def __init__(self,b):
        validate_binding(b);verify_sources(Path(__file__).resolve().parents[2],b['source_hashes'])
        import tensorflow as tf
        self.tf=tf;self.binding=copy.deepcopy(b);self.identity=fingerprint(b)
        tf.keras.utils.set_random_seed(b['seed']);tf.random.set_global_generator(tf.random.Generator.from_seed(b['seed']))
        tf.config.experimental.enable_op_determinism()
        self.model=tf.keras.Sequential([tf.keras.layers.Input((54,)),tf.keras.layers.Dense(128,activation='relu'),
            tf.keras.layers.Dense(64,activation='relu'),tf.keras.layers.Dense(9)])
        if self.model.count_params()!=15881:raise ValueError('54D architecture')
        self.optimizer=tf.keras.optimizers.Adam(.001);self.optimizer.build(self.model.trainable_variables)
        self.zero_optimizer=[v.numpy().copy() for v in self.optimizer.variables]
        self.global_weights=self.model.get_weights();self.optimizers={};self.federation_rounds=0;self.optimizer_updates=0
        self.rng=np.random.default_rng(42);self.orders=None;self.cursor=0
        @tf.function(input_signature=[tf.TensorSpec((64,54),tf.float32),tf.TensorSpec((64,),tf.int32),tf.TensorSpec((64,9),tf.bool)])
        def step(x,y,m):
            with tf.GradientTape() as tape:loss,individual=masked_loss(tf,self.model(x,training=True),y,m)
            grads=tape.gradient(loss,self.model.trainable_variables)
            for v in grads:tf.debugging.assert_all_finite(v,'Nonfinite 54D gradient')
            norm=tf.linalg.global_norm(grads);self.optimizer.apply_gradients(zip(grads,self.model.trainable_variables))
            return loss,norm,tf.math.unsorted_segment_sum(individual,y,9)
        self.step=step

    def train_round(self,x,y,masks):
        validate_binding(self.binding)
        if self.federation_rounds>=2:raise ValueError('TECHNICAL_HARD_STOP; 54D campaign not approved')
        if memory_fingerprint(x,y,masks)!=self.binding['memory_digest'] or x.shape[1]!=len(self.binding['technical_client_ids']):
            raise ValueError('Changed 54D source memory')
        indices=self.batches(1000,192)[self.binding['technical_client_ids']];sums=None;rows=[]
        before=[v.copy() for v in self.global_weights]
        for i,batch in enumerate(indices):
            self.model.set_weights(before)
            for var,val in zip(self.optimizer.variables,self.optimizers.get(i,self.zero_optimizer)):var.assign(val)
            loss,norm,class_sums=self.step(x[batch,i],y[batch,i].astype(np.int32),masks[batch,i])
            w=self.model.get_weights()
            if any(not np.isfinite(v).all() for v in w):raise ValueError('Nonfinite 54D parameters')
            if sums is None:sums=[v.astype(np.float64) for v in w]
            else:
                for a,b in zip(sums,w):a+=b
            self.optimizers[i]=[v.numpy().copy() for v in self.optimizer.variables]
            row=dict(client_id=self.binding['technical_client_ids'][i],examples=64,local_ce=float(loss),gradient_l2=float(norm),
                local_change_l2=float(np.sqrt(sum(np.square(a.astype(float)-b).sum() for a,b in zip(w,before)))))
            counts=np.bincount(y[batch,i],minlength=9)
            row.update({f'class_{k}_count':int(counts[k]) for k in range(9)})
            row.update({f'class_{k}_ce_sum':float(class_sums[k]) for k in range(9)})
            rows.append(row);self.optimizer_updates+=1
        self.global_weights=[(v/len(rows)).astype(np.float32) for v in sums];self.federation_rounds+=1
        return dict(round=self.federation_rounds,participants=len(rows),optimizer_updates=self.optimizer_updates,
            presentations=64*self.optimizer_updates,mean_local_ce=float(np.mean([r['local_ce'] for r in rows])),
            std_local_ce=float(np.std([r['local_ce'] for r in rows])),campaign_rounds=0),rows,indices

    def state(self):
        s=super().state();s['contract']=VERSION;return s

    def restore(self,s):
        validate_state(s,self.binding)
        if s['tf_rng_algorithm']!=int(self.tf.random.get_global_generator().algorithm):raise ValueError('RNG algorithm')
        for k in ('global_weights','optimizers','federation_rounds','optimizer_updates','orders','cursor'):setattr(self,k,copy.deepcopy(s[k]))
        self.rng.bit_generator.state=copy.deepcopy(s['rng']);random.setstate(s['python_rng']);np.random.set_state(s['numpy_rng'])
        self.tf.random.get_global_generator().state.assign(s['tf_rng']);self.model.set_weights(self.global_weights)

    def logits(self,x):
        self.model.set_weights(self.global_weights);return forward(self.model,x)


def validate_state(s,b):
    validate_binding(b)
    if s.get('contract')!=VERSION or s.get('identity')!=fingerprint(b) or s.get('binding')!=b:raise ValueError('54D checkpoint identity')
    w=s['global_weights'];n=s['federation_rounds'];nc=len(b['technical_client_ids'])
    if [v.shape for v in w]!=SHAPES or any(v.dtype!=np.float32 or not np.isfinite(v).all() for v in w):raise ValueError('54D checkpoint shape')
    if type(n) is not int or not 0<=n<=2 or s['optimizer_updates']!=n*nc or set(s['optimizers'])!=(set(range(nc)) if n else set()):
        raise ValueError('54D checkpoint counters')
    shapes=[(),()]+[shape for shape in SHAPES for _ in range(2)]
    for values in s['optimizers'].values():
        if ([v.shape for v in values]!=shapes or int(values[0])!=n or float(values[1])!=float(np.float32(.001))
            or any(not np.isfinite(v).all() for v in values)):raise ValueError('Persistent 54D Adam state')
    if n:
        if (s['orders'].shape!=(1000,192) or s['cursor']!=64*n or
            not np.array_equal(np.sort(s['orders'],axis=1),np.tile(np.arange(192),(1000,1)))):raise ValueError('54D sampling state')
    elif s['orders'] is not None or s['cursor']!=0:raise ValueError('Fresh 54D sampling state')
    rng=np.random.default_rng(42);rng.bit_generator.state=copy.deepcopy(s['rng'])


def save(directory,learner,evidence):
    d=Path(directory);d.mkdir(parents=True,exist_ok=True,mode=0o700);s=learner.state();validate_state(s,learner.binding)
    payload=dict(identity=learner.identity,state=s,evidence=evidence);p=d/f'round_{s["federation_rounds"]:04d}.pkl.gz'
    if p.exists():
        old=pickle.loads(gzip.decompress(p.read_bytes()))
        if state_digest(old)!=state_digest(payload):raise ValueError('Conflicting checkpoint generation')
    else:atomic(p,gzip.compress(pickle.dumps(payload,5),compresslevel=1,mtime=0))
    receipt=dict(identity=learner.identity,file=p.name,sha256=sha(p),round=s['federation_rounds'],optimizer_updates=s['optimizer_updates'])
    atomic(d/'current.json',json.dumps(receipt,sort_keys=True,allow_nan=False).encode())
    for q in d.glob('round_*.pkl.gz'):
        if int(q.name[6:10])<s['federation_rounds']-1:q.unlink()
    return receipt


def load(directory,b,root):
    verify_sources(root,b['source_hashes']);d=Path(directory);r=json.loads((d/'current.json').read_text())
    if r['identity']!=fingerprint(b) or Path(r['file']).name!=r['file'] or sha(d/r['file'])!=r['sha256']:raise ValueError('54D checkpoint receipt/hash')
    p=pickle.loads(gzip.decompress((d/r['file']).read_bytes()));validate_state(p['state'],b)
    if r['round']!=p['state']['federation_rounds'] or r['optimizer_updates']!=p['state']['optimizer_updates']:raise ValueError('Receipt counters')
    return p


def forward(model,x):
    x=np.asarray(x,np.float32)
    if x.ndim!=2 or x.shape[1]!=54 or not len(x) or not np.isfinite(x).all():raise ValueError('Finite public 54D state required')
    z=np.concatenate([model(x[i:i+4096],training=False).numpy() for i in range(0,len(x),4096)])
    if not np.isfinite(z).all():raise ValueError('Nonfinite frozen logits')
    return z


class FrozenThreeHopPolicy:
    def __init__(self,s,b):
        validate_state(s,b)
        if s['federation_rounds']!=2:raise ValueError('Pilot boundary not committed')
        import tensorflow as tf
        self.binding=copy.deepcopy(b);self.identity=fingerprint(b)
        self.model=tf.keras.Sequential([tf.keras.layers.Input((54,)),
            tf.keras.layers.Dense(128,activation='relu',kernel_initializer='zeros'),
            tf.keras.layers.Dense(64,activation='relu',kernel_initializer='zeros'),tf.keras.layers.Dense(9,kernel_initializer='zeros')])
        self.model.set_weights(s['global_weights']);self.model.trainable=False
    def logits(self,x):return forward(self.model,x)


def evaluate_frozen(policy,contexts,ids,times):
    if len(set(ids))!=len(contexts) or len(times)!=len(ids) or not contexts:raise ValueError('54D evaluation population')
    utc_strings(times)
    if any(c['state'].shape!=(54,) or c['membership_contract_fingerprint']!=policy.binding['membership'] for c in contexts):
        raise ValueError('54D evaluation geometry')
    before=state_digest(policy.model.get_weights());z=policy.logits(np.stack([c['state'] for c in contexts]))
    masks=np.stack([c['utility_evaluable_action_mask'] for c in contexts]);responses=[utility_responses(c,rule=HISTORICAL) for c in contexts]
    labels=np.stack([r['labels'] for r in responses]);rows=[];summary=[]
    p=np.exp(masked_log_softmax(z,masks))
    for group,w in GROUPS.items():
        q=np.zeros_like(p)
        for i in range(len(q)):np.add.at(q[i],labels[i],w)
        utilities=np.stack([np.asarray(w)@r['immediate'] for r in responses])
        metrics,cm,precision,recall=matched_metrics(z,q,masks,utilities)
        summary.append(dict(group=group,**metrics,class_precision=precision.tolist(),class_recall=recall.tolist()))
        for i in range(len(q)):
            rows.append(dict(context_id=ids[i],timestamp=str(times[i]),origin=contexts[i]['origin'],group=group,
                **{f'predicted_{a}':float(p[i,a]) for a in range(9)},**{f'empirical_{a}':float(q[i,a]) for a in range(9)}))
    if state_digest(policy.model.get_weights())!=before:raise ValueError('Frozen 54D weights mutated')
    result=dict(status='TECHNICAL_FROZEN_EXPORT_ONLY',contexts=len(contexts),summaries=summary,rows=rows,updates=0)
    json.dumps(result,allow_nan=False);return result
