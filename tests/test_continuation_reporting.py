import io,json,tempfile,unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from scripts.continue_md3_training import report_slot,committed,record_failure
from src.simulation.continuation_storage import atomic_json,report_json
class ReportingTests(unittest.TestCase):
 def metrics(self):return {'episode':np.int64(3),'slot':np.int64(1),'reward':np.float64(2.75),'ok':np.bool_(True),'array':np.array([1,2]),'nested':{'counts':(np.int64(4),{'value':np.float32(.5)})}}
 def test_actual_slot_report(self):
  stream=io.StringIO()
  with redirect_stdout(stream):report_slot(self.metrics())
  d=json.loads(stream.getvalue());self.assertEqual(d,{'episode':3,'slot':1,'reward':2.75,'ok':True,'array':[1,2],'nested':{'counts':[4,{'value':.5}]}})
  self.assertIs(type(d['episode']),int);self.assertIs(type(d['reward']),float);self.assertIs(type(d['ok']),bool)
 def test_status_and_failure(self):
  with tempfile.TemporaryDirectory() as t:
   out=Path(t)
   r=SimpleNamespace(continuation_metrics=[],episode_offset=16,slots=np.int64(16),learner=SimpleNamespace(training_steps=np.int64(256),epsilon=np.float64(.875)))
   committed(r,out,out/'checkpoint')
   self.assertEqual(json.loads((out/'live_status.json').read_text())['optimizer_updates'],256)
   try:raise TypeError('original exception')
   except TypeError as e:record_failure(out,e)
   self.assertEqual(json.loads((out/'live_status.json').read_text())['status'],'FAILED')
   self.assertIn('original exception',(out/'failure_traceback.txt').read_text())
   self.assertEqual(json.loads((out/'continuation_failure.json').read_text())['error_type'],'TypeError')
 def test_atomic_nested(self):
  with tempfile.TemporaryDirectory() as t:
   p=Path(t)/'test.json';atomic_json(p,self.metrics());old=p.read_bytes()
   with self.assertRaises(ValueError):atomic_json(p,{'v':np.nan})
   self.assertEqual(p.read_bytes(),old)
 def test_reject_unsupported(self):
  for v in [np.nan,np.inf,-np.inf,np.array([np.nan])]:
   with self.assertRaises(ValueError):report_json({'v':v})
  for v in [complex(1,2),np.array([1],dtype=object),Path('file'),{1,2}]:
   with self.assertRaises(TypeError):report_json({'v':v})

 def test_exact_reporting_checkpoint_compatibility(self):
  from src.simulation.multipass_checkpoint import reporting_source_compatible,REPORTING_SOURCE_HASHES
  from unittest.mock import patch
  checkpoint=Path('models/pricing_dqn/md3_episode03_ep50_seed42/exposure_0032')
  from src.simulation.multipass_checkpoint import REPORTING_SOURCE_MANIFEST
  # The real rolling generation was retired normally; retain exact-hash contract assertions.
  with patch('src.simulation.multipass_checkpoint.sha',return_value=REPORTING_SOURCE_MANIFEST):
   for name,expected in REPORTING_SOURCE_HASHES.items():self.assertTrue(reporting_source_compatible(checkpoint,name,expected))
   self.assertFalse(reporting_source_compatible(checkpoint,'src/pricing/distance_pricing.py','anything'))
   self.assertFalse(reporting_source_compatible(checkpoint,next(iter(REPORTING_SOURCE_HASHES)),'wrong'))
  with patch('src.simulation.multipass_checkpoint.sha',return_value='different-manifest'):
   self.assertFalse(reporting_source_compatible(checkpoint,*next(iter(REPORTING_SOURCE_HASHES.items()))))
