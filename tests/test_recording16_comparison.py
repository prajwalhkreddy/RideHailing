import unittest,tempfile,json,gzip
from pathlib import Path
import pandas as pd
from scripts.recording16_comparison import sequential,validate_arm
from src.routing_study.checkpoint import save,encode
from src.routing_study.core import fingerprint
from src.routing_study.action_support import CONTRACT,FINGERPRINT
class ControllerTests(unittest.TestCase):
 def test_sequential_success(self):
  log=[];sequential([1,2,3],lambda x:log.append(('run',x)),lambda x:log.append(('validate',x)));self.assertEqual(log,[('run',1),('validate',1),('run',2),('validate',2),('run',3),('validate',3)])
 def test_failure_never_skips(self):
  for stage in ['run','validate']:
   log=[]
   def run(x):
    log.append(('run',x))
    if x==2 and stage=='run':raise ValueError('failed')
   def check(x):
    log.append(('validate',x))
    if x==2 and stage=='validate':raise ValueError('failed')
   with self.assertRaises(ValueError):sequential([1,2,3],run,check)
   self.assertFalse(any(x==3 for _,x in log))
 def test_real_terminal_validator_and_corruption(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d);(p/'partitions').mkdir();(p/'evaluation').mkdir();times=[str(i) for i in range(192)];c=dict(round_limit=192,fleet_count=1,hop=1,comparison_identity='fixture',training_times=times,evaluation_times=['test'])
   l=dict(slot_rounds=192,experiences=192,optimizer_updates=129,federation_rounds=129);save(p/'checkpoints','fixture',dict(learner=l,action_support_contract=CONTRACT,action_support_fingerprint=FINGERPRINT),{})
   (p/'complete.json').write_text(json.dumps(dict(state='COMPLETE',identity='fixture',evaluation='COMPLETE',privacy='NONPRIVATE',rounds=192,experiences=192,optimizer_updates=129,federation_rounds=129)))
   (p/'evaluation_complete.json').write_text(json.dumps(dict(learner_state_hash=fingerprint(encode(l)),action_support_contract=CONTRACT,action_support_fingerprint=FINGERPRINT,comparison_identity='fixture',hop=1,optimizer_updates=0,slots=1)))
   rows=[]
   for j in range(1,193):
    active=int(j>=64);m=dict(slot_round=j,timestamp=times[j-1],action_support_fingerprint=FINGERPRINT,local_optimizer_updates=active,participants=[0] if active else []);rows.append(m);r=dict(vehicle_id=0,utility_evaluable_action_mask=[True]*9,valid_action_mask=[True]*9,learning_label=0);(p/'partitions'/f'round_{j:04d}.json.gz').write_bytes(gzip.compress(json.dumps(dict(metrics=m,restricted_decisions=[r])).encode()))
   pd.DataFrame(rows).to_csv(p/'training_metrics.csv',index=False)
   row=dict(vehicle_id=0,timestamp='test',action_support_fingerprint=FINGERPRINT,masked_ce=0,accuracy=1,achieved_first_hop_u1=.5,maximum_reachable_u1=.5,one_hop_regret=0,target_opportunity_regret=0);pd.DataFrame([row]).to_csv(p/'evaluation/slot_0000.csv',index=False)
   self.assertEqual(validate_arm(p,c,'fixture')['status'],'VALID')
   row['action_support_fingerprint']='bad';pd.DataFrame([row]).to_csv(p/'evaluation/slot_0000.csv',index=False)
   with self.assertRaisesRegex(ValueError,'population mismatch'):validate_arm(p,c,'fixture')
if __name__=='__main__':unittest.main()
