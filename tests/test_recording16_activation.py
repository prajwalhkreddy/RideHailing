import unittest,json,gzip,tempfile
from pathlib import Path
from unittest.mock import patch
import numpy as np,pandas as pd
from src.routing_study.action_support import CONTRACT,FINGERPRINT,validate_binding
from src.routing_study.core import Topology,Normalizer,instant
from src.routing_study import runner
from src.routing_study.checkpoint import load,save
class ActivationTests(unittest.TestCase):
 def test_binding_rejects_old_and_mixed(self):
  validate_binding(dict(action_support_contract=CONTRACT,action_support_fingerprint=FINGERPRINT))
  for c in [{},dict(action_support_contract='OLD',action_support_fingerprint=FINGERPRINT),dict(action_support_contract=CONTRACT,action_support_fingerprint='bad')]:
   with self.assertRaises(ValueError):validate_binding(c)
 def test_actual_collection_checkpoint_and_recovery(self):
  with tempfile.TemporaryDirectory() as tmp:
   out=Path(tmp)/'run';cfg=Path(tmp)/'config.json';times=list(map(instant,['2026-01-06T05:00Z','2026-01-06T05:30Z']))
   c=dict(action_support_contract=CONTRACT,action_support_fingerprint=FINGERPRINT,hop=2,seed=42,fleet_count=2,Pbase=20,round_limit=2,minimum_free_bytes=0,maximum_run_bytes=10**8,topology='fixture',training_times=list(map(str,times)))
   cfg.write_text(json.dumps(c));edges=pd.DataFrame([(0,1,3),(1,0,7)],columns=['GridID','NeighbourGridID','ActionIndex']);top=Topology(edges,range(2));a=np.array([[[np.nan,np.nan],[20,1]]]*2);norm=Normalizer([500,362.945157],times[0],'fixture')
   with patch.object(runner,'preflight',return_value='fixture'),patch.object(runner,'read_bundle',return_value=(a,times,norm)),patch.object(runner.pd,'read_parquet',return_value=edges),patch.object(runner,'Topology',return_value=top):
    runner.run(cfg,out)
    data=json.loads(gzip.decompress((out/'partitions/round_0001.json.gz').read_bytes()))
    for d in data['restricted_decisions']:
     self.assertEqual(d['valid_action_mask'],d['utility_evaluable_action_mask']);self.assertTrue(d['valid_action_mask'][d['learning_label']]);self.assertIsNotNone(d['achieved_label_u1'])
    state=load(out/'checkpoints','fixture')['state'];self.assertEqual(state['action_support_fingerprint'],FINGERPRINT);self.assertEqual(state['learner']['optimizer_updates'],0)
    (out/'complete.json').unlink();runner.run(cfg,out,True)
    self.assertEqual(load(out/'checkpoints','fixture')['state']['learner']['experiences'],4)
    (out/'complete.json').unlink();c['action_support_fingerprint']='WRONG';cfg.write_text(json.dumps(c))
    with self.assertRaisesRegex(ValueError,'Checkpoint action support mismatch'):runner.run(cfg,out,True)
 def test_mixed_local_experiences_rejected(self):
  from src.routing_study.learning import Learner
  l=Learner(18)
  with self.assertRaisesRegex(ValueError,'Mixed local'):l.round([dict(support_contract=CONTRACT),dict(support_contract='old')])
 def test_actual_masked_ce_with_approved_observations(self):
  from src.routing_study.learning import Learner
  from src.routing_study.action_support import supported_decision
  top=Topology(pd.DataFrame([(0,1,3),(1,0,7)],columns=['GridID','NeighbourGridID','ActionIndex']),range(2))
  norm=Normalizer([500,362.945157],'2026-01-06T05:00Z','fixture')
  d=supported_decision(top,0,1,np.array([[np.nan,np.nan],[20.,1.]]),20,norm);l=Learner(18)
  for i in range(63):l.round([dict(vehicle_id=0,**d)])
  self.assertEqual(l.optimizer_updates,0);r=l.round([dict(vehicle_id=0,**d)]);self.assertEqual(r['local_optimizer_updates'],1)
  p=l.predict([d['state']],[d['action_mask']])[0];self.assertEqual(p[0],0);self.assertEqual(p[3],1);self.assertTrue(np.isfinite(r['mean_local_ce']))
if __name__=='__main__':unittest.main()
