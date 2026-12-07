import copy,json,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from src.simulation import corrected_md3_civil as c
from src.simulation import historical_request_replay as h
from src.simulation import distance_pricing_checkpoint as cp
from tests.test_historical_replay_dst_incident import DSTSourceTests

class CorrectedCivilTests(unittest.TestCase):
 def runtime(self):return SimpleNamespace(demand_state=h.initial_state('2026-03-08T06:30Z',utc_mode=True),demand_audit=[],campaign_identity={'fixture':True})
 def test_activation_repeat_resume_codec(self):
  from src.simulation.v3_checkpoint_codec import encode,decode
  r=self.runtime();c.activate(r);first=copy.deepcopy(vars(r));c.activate(r);self.assertEqual(first,vars(r))
  restored=SimpleNamespace(**decode(json.loads(json.dumps(encode(vars(r))))));self.assertEqual(c.validate(restored,r.civil_time_contract),c.contract())
  restored.demand_state.pop('civil_time_policy')
  with self.assertRaises(ValueError):c.validate(restored)
 def test_missing_mismatched_checkpoint_rejected_before_write(self):
  r=self.runtime()
  with tempfile.TemporaryDirectory() as t:
   with self.assertRaisesRegex(ValueError,'civil policy'):cp.save(r,Path(t)/'checkpoint')
   self.assertFalse(list(Path(t).iterdir()))
  c.activate(r);bad=dict(c.contract(),source_sha256='wrong')
  with self.assertRaisesRegex(ValueError,'provenance'):c.validate(r,bad)
 def test_exclusions_bound_and_reconciled(self):
  r=self.runtime();c.activate(r)
  f=DSTSourceTests().frame(['2026-03-08 02:15'],['2026-03-08 03:30'])
  with patch.object(h,'read_slot',return_value=f):
   rows,report=h.realize(r.demand_state,'2026-03-08T06:30Z',[(46,60)],utc_mode=True)
  r.demand_audit=[report];c.validate(r);self.assertEqual(len(rows),0)
  report['source_rows']+=1
  with self.assertRaisesRegex(ValueError,'reconciliation'):c.validate(r)
 def test_source_and_policy_identity(self):
  expected=c.contract();self.assertEqual(expected['version'],c.VERSION)
  self.assertIn('src/simulation/civil_timestamp_policy.py',cp.SOURCES)
  self.assertIn('src/simulation/historical_request_replay.py',cp.SOURCES)
  with patch.object(c,'_verified_source',return_value='changed'):
   with self.assertRaisesRegex(ValueError,'Changed civil source'):c.contract()
 def test_protected_period_gate_unchanged(self):
  for date in ['2026-03-17T04:00Z','2026-03-31T04:00Z']:
   with self.assertRaises(ValueError):h.initial_state(date,utc_mode=True)
 def test_actual_load_rejects_missing_or_changed_civil_manifest(self):
  r=self.runtime();c.activate(r)
  for binding in (None,dict(c.contract(),policy_sha256='changed')):
   m=dict(version=cp.VERSION,state_dimension=cp.DIM,contract_sha256='fixture',software='fixture',sources={},components={},information_contract={},civil_time_contract=binding)
   def read(path,*args,**kwargs):
    if path.name=='manifest.json':return json.dumps(m)
    if path.name=='methodology_contract.json':return '{"source_hashes":{}}'
    if path.name=='runtime.json':return json.dumps(dict(runtime=vars(r)))
    raise AssertionError(path)
   with patch.object(cp,'require_sensitivity_identity'),patch.object(cp,'software',return_value='fixture'),patch.object(cp,'sha',return_value='fixture'),patch.object(Path,'read_text',read),patch('src.simulation.information_cutoff.validate_manifest'),patch.object(cp,'decode',side_effect=lambda x:x),patch.object(cp,'adapt',side_effect=lambda x,**kw:x),patch.object(c,'contract',return_value=r.civil_time_contract):
    with self.assertRaisesRegex(ValueError,'civil'):cp.load('/unused')
 def test_factory_activates_each_new_episode_and_evaluation(self):
  from src.simulation import corrected_md3_campaign as campaign
  import pandas as pd
  from scripts import run_multi_episode_od_pilot as old
  with tempfile.TemporaryDirectory() as t:
   support=Path(t)/'support.json';support.write_text('{}')
   info={'artifacts':{'od_support':{'path':str(support)},'routing':{'path':'unused'},'sensitivity':{'path':'unused'}}}
   def runtime(**kw):return SimpleNamespace(demand_state=h.initial_state(kw['start'],utc_mode=True),demand_audit=[])
   with patch.object(old,'inputs',return_value={}),patch.object(pd,'read_parquet',return_value=pd.DataFrame()),patch.object(old,'select_weather',return_value=pd.DataFrame()),patch('src.simulation.distance_pricing_runtime.DistancePricingRuntime',side_effect=runtime):
    factory=campaign.runtime_factory(info,fleet_size=20)
    for start,evaluation in [('2026-03-01T05:00Z',False),('2026-03-08T05:00Z',False),('2026-03-13T04:00Z',True)]:
     r=factory(pd.Timestamp(start),None,evaluation_mode=evaluation);c.validate(r)
