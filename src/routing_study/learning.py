"""Standalone masked classifier; same 64/32 ReLU, CE and Adam family as routing.
No DQN reward, target network, MD3 states or production learner is modified.
"""
import copy
import numpy as np

class Learner:
 def __init__(self,dimension,seed=42,batch=64,capacity=1000):
  if dimension<=0 or batch!=64 or capacity<batch:raise ValueError('Frozen classifier contract')
  import tensorflow as tf
  self.tf=tf;self.dimension=dimension;self.batch=batch;self.capacity=capacity
  tf.keras.utils.set_random_seed(seed)
  tf.random.set_global_generator(tf.random.Generator.from_seed(seed))
  tf.config.experimental.enable_op_determinism()
  self.model=tf.keras.Sequential([tf.keras.layers.Input((dimension,)),tf.keras.layers.Dense(64,activation='relu'),tf.keras.layers.Dense(32,activation='relu'),tf.keras.layers.Dense(9)])
  self.optimizer=tf.keras.optimizers.Adam(learning_rate=.001)
  self.optimizer.build(self.model.trainable_variables)
  self.zero_optimizer=[v.numpy().copy() for v in self.optimizer.variables]
  self.global_weights=self.model.get_weights();self.memories={};self.optimizers={}
  self.slot_rounds=0;self.federation_rounds=0;self.optimizer_updates=0;self.experiences=0
 def predict(self,x,masks):
  x=np.asarray(x,np.float32);m=np.asarray(masks,bool)
  if x.ndim!=2 or x.shape[1]!=self.dimension or m.shape!=(len(x),9) or not m.any(1).all():raise ValueError('Invalid policy input')
  self.model.set_weights(self.global_weights);z=self.model(x,training=False).numpy();z=np.where(m,z,-np.inf);z-=z.max(1,keepdims=True);p=np.exp(z);return p/p.sum(1,keepdims=True)
 def round(self,observations,evaluation=False):
  if evaluation:raise ValueError('Frozen evaluation may not update or append replay')
  contracts={r.get('support_contract') for r in observations}
  if len(contracts)>1:raise ValueError('Mixed local support contracts')
  if contracts-{None}:
   from .action_support import CONTRACT
   if contracts!={CONTRACT}:raise ValueError('Incompatible local support contract')
  ids=[int(r['vehicle_id']) for r in observations]
  if len(set(ids))!=len(ids):raise ValueError('One experience per reference vehicle per round')
  for r in observations:
   x=np.asarray(r['state'],np.float32);m=np.asarray(r['action_mask'],bool);y=int(r['label'])
   if x.shape!=(self.dimension,) or not np.isfinite(x).all() or (x<0).any() or (x>1).any() or m.shape!=(9,) or not 0<=y<9 or not m[y]:raise ValueError('Invalid local experience')
  sums=None;losses=[];participants=[];tf=self.tf
  for r in sorted(observations,key=lambda r:r['vehicle_id']):
   i=int(r['vehicle_id']);mem=self.memories.setdefault(i,[])
   mem.append((np.asarray(r['state'],np.float32),int(r['label']),np.asarray(r['action_mask'],bool)));self.memories[i]=mem[-self.capacity:];self.experiences+=1
   if len(mem)<self.batch:continue
   b=mem[-self.batch:];x=tf.constant(np.stack([q[0] for q in b]));y=tf.constant([q[1] for q in b]);m=tf.constant(np.stack([q[2] for q in b]))
   self.model.set_weights(self.global_weights)
   for var,value in zip(self.optimizer.variables,self.optimizers.get(i,self.zero_optimizer)):var.assign(value)
   with tf.GradientTape() as tape:
    logits=self.model(x,training=True);masked=tf.where(m,logits,tf.constant(-1e9,logits.dtype));loss=tf.reduce_mean(tf.nn.sparse_softmax_cross_entropy_with_logits(labels=y,logits=masked))
   gradients=tape.gradient(loss,self.model.trainable_variables)
   if not np.isfinite(float(loss)) or any(g is None or not np.isfinite(g.numpy()).all() for g in gradients):raise ValueError('Nonfinite local update')
   self.optimizer.apply_gradients(zip(gradients,self.model.trainable_variables))
   w=self.model.get_weights()
   if any(not np.isfinite(q).all() for q in w):raise ValueError('Nonfinite weights')
   if sums is None:sums=[q.astype(np.float64) for q in w]
   else:
    for a,q in zip(sums,w):a+=q
   self.optimizers[i]=[v.numpy().copy() for v in self.optimizer.variables]
   losses.append(float(loss));participants.append(i);self.optimizer_updates+=1
  self.slot_rounds+=1
  if participants:self.global_weights=[(q/len(participants)).astype(np.float32) for q in sums];self.federation_rounds+=1
  return dict(slot_round=self.slot_rounds,experiences=len(observations),total_experiences=self.experiences,participants=participants,local_optimizer_updates=len(participants),optimizer_updates=self.optimizer_updates,federation_round=self.federation_rounds,mean_local_ce=float(np.mean(losses)) if losses else None,available_from_slot=self.slot_rounds+1,privacy='NONPRIVATE',warmup_per_driver=self.batch)
 def state(self):
  return copy.deepcopy(dict(dimension=self.dimension,global_weights=self.global_weights,memories=self.memories,optimizers=self.optimizers,slot_rounds=self.slot_rounds,federation_rounds=self.federation_rounds,optimizer_updates=self.optimizer_updates,experiences=self.experiences))
 def restore(self,s):
  if s['dimension']!=self.dimension:raise ValueError('Checkpoint state dimension mismatch')
  for k,v in s.items():
   if k!='dimension':setattr(self,k,copy.deepcopy(v))
