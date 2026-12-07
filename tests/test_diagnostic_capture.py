import json, tempfile, unittest
from pathlib import Path
from src.simulation.diagnostic_capture import PartitionStore,packed,file_hash

class AtomicTests(unittest.TestCase):
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name)
  self.s=PartitionStore(self.root/'diag',{'version':'fixture'})
  self.cp=self.root/'checkpoint';self.cp.mkdir();(self.cp/'runtime.json').write_text('{}')
  (self.cp/'manifest.json').write_bytes(packed({'components':{'runtime.json':file_hash(self.cp/'runtime.json')}}))
 def payload(self):
  from src.simulation.research_observability import STATES
  supply=[dict(grid=g,fleet_total=0,**dict.fromkeys(STATES,0)) for g in range(142)]
  return dict(meta={'slot':1,'exposure':1},forecast={},supply_start=supply,supply_end=supply,grid_flows=[],events=[],ewma=[dict(grid=g,equation=q) for g in range(142) for q in range(5,9)],pricing=[],summary={},private_candidates=[{'price_preference':3}])
 def stage(self):self.s.stage('000001',self.payload())
 def bind(self):self.s.bind('000001',self.cp/'manifest.json',self.cp)
 def test_crash_after_staging_and_bind_recovers(self):
  self.stage();self.bind();self.assertFalse((self.s.root/'000001').exists());self.s.recover('000001',self.cp)
  self.s.recover('000001',self.cp);self.assertEqual(len(list(self.s.root.glob('[0-9]*'))),1)
 def test_missing_stage_never_silently_skipped(self):
  with self.assertRaisesRegex(ValueError,'missing diagnostic'):self.s.recover('000001',self.cp)
 def test_unbound_stage_rejected(self):
  self.stage()
  with self.assertRaisesRegex(ValueError,'missing diagnostic'):self.s.recover('000001',self.cp)
 def test_checkpoint_corruption_rejected(self):
  self.stage();self.bind();(self.cp/'runtime.json').write_text('changed')
  with self.assertRaisesRegex(ValueError,'corruption'):self.s.publish('000001',self.cp)
 def test_lineage_and_budget(self):
  with self.assertRaisesRegex(ValueError,'lineage'):PartitionStore(self.s.root,{'version':'other'})
  self.s.budget=self.s.size()+10
  with self.assertRaisesRegex(ValueError,'budget'):self.stage()
  self.assertFalse((self.s.root/'.stage_000001').exists())
 def test_receipt_budget_and_privacy(self):
  self.stage();self.bind();p=self.s.root/'.stage_000001'
  self.assertNotIn('price_preference',(p/'public.json').read_text())
  self.assertEqual((p/'private_candidates.json').stat().st_mode&0o777,0o600)
  self.s.budget=self.s.size()
  with self.assertRaisesRegex(ValueError,'budget'):self.s.publish('000001',self.cp)
  self.assertFalse((self.s.root/'000001').exists())
 def test_duplicate_and_tamper(self):
  self.stage();self.bind();self.s.publish('000001',self.cp)
  with self.assertRaises(ValueError):self.stage()
  (self.s.root/'000001'/'public.json').write_text('{}')
  with self.assertRaisesRegex(ValueError,'Corrupt'):self.s.recover('000001',self.cp)
 def test_gap_rejected(self):
  with self.assertRaisesRegex(ValueError,'Missing committed'):self.s.recover('000002',self.cp)
 def test_quarantine_preserves_interrupted_data(self):
  self.stage();p=self.s.root/'.stage_000001';h=file_hash(p/'public.json');self.s.quarantine(p)
  self.assertEqual(file_hash(self.s.root/'.quarantine_stage_000001'/'public.json'),h)

if __name__=='__main__':unittest.main()

class EventTests(unittest.TestCase):
 def test_actual_queue_promotion_and_energy_capture(self):
  from collections import Counter
  import copy,pickle,random
  import numpy as np
  import pandas as pd
  from src.simulation.diagnostic_capture import DiagnosticCapture,_OBSERVERS
  from src.simulation.final_production import ProductionExperiment
  from src.charging.timed import TimedChargingInfrastructure
  from src.charging.stations import ChargingStation
  from src.charging.energy import EnergyParameters
  from src.fleet.state import VehicleState,VehicleStatus
  from src.fleet.fleet import Fleet
  def make():
   e=object.__new__(ProductionExperiment);e.clock=pd.Timestamp('2026-03-12T04:00Z');e.timestamp=e.clock
   e.energy=EnergyParameters(75,60,7.5,.15,30,.90,75,.5,.05,.5,.7,.2)
   vs=[VehicleState(i,0,VehicleStatus.IDLE,None,0,'idle',6.) for i in range(2)]
   e.fleet=Fleet(vs,frozenset(range(142)),2);e.fleet_size=2;e.passengers={};e.missions={}
   e.charging=TimedChargingInfrastructure([ChargingStation(0,0,30,30)],{0:(0.,0.)})
   for v in vs:e.charging.admit_arrived(v,0,e.energy,v.vehicle_id)
   vs[0].energy_level=74.1
   return e
  e=make();control=copy.deepcopy(e);c=object.__new__(DiagnosticCapture)
  c.active=True;c.flows=Counter();c.events=Counter();c.samples=[];c.ids={0,1};c.ordinal=0;c.energy_added=0.
  c.last={v.vehicle_id:c.vehicle(e,v) for v in e.fleet.vehicles};_OBSERVERS[e]=c
  state=pickle.dumps((random.getstate(),np.random.get_state()))
  end=e.clock+pd.Timedelta(minutes=2)
  control.advance_until(end);e.advance_until(end)
  self.assertEqual(pickle.dumps(vars(control)),pickle.dumps(vars(e)))
  self.assertEqual(state,pickle.dumps((random.getstate(),np.random.get_state())))
  self.assertEqual(c.events[0,'charging_completion'],1)
  self.assertEqual(c.events[0,'queue_exit'],1);self.assertEqual(c.events[0,'charging_start'],1)
  self.assertGreater(c.energy_added,0)
  waits=[r['completed_queue_wait_minutes'] for r in c.samples if 'queue_exit' in r['events']]
  self.assertAlmostEqual(waits[0],2.)
  snap=copy.deepcopy(c.samples);e.fleet.vehicles[0].energy_level=10
  self.assertEqual(c.samples,snap)

class SchemaTests(unittest.TestCase):
 setUp=AtomicTests.setUp
 payload=AtomicTests.payload
 def test_private_leak_rejected(self):
  x=self.payload();x['summary']['price_preference']=1
  with self.assertRaisesRegex(ValueError,'Private'):self.s.stage('000001',x)
 def test_schema_rows_rejected(self):
  x=self.payload();x['ewma'].pop()
  with self.assertRaisesRegex(ValueError,'EWMA'):self.s.stage('000001',x)
 def test_exposure_rejected(self):
  x=self.payload();x['meta']['exposure']=2
  with self.assertRaisesRegex(ValueError,'exposure'):self.s.stage('000001',x)

class RecoveryBoundaryTests(unittest.TestCase):
 setUp=AtomicTests.setUp
 payload=AtomicTests.payload
 stage=AtomicTests.stage
 bind=AtomicTests.bind
 def test_before_stage_restores_previous_commit(self):
  self.stage();self.bind();self.s.publish('000001',self.cp)
  self.s.recover('000001',self.cp)
  self.assertTrue((self.s.root/'000001'/'complete.json').exists())
 def test_after_stage_before_checkpoint_quarantines_future(self):
  self.stage();self.bind();self.s.publish('000001',self.cp)
  x=self.payload();x['meta']['exposure']=2
  self.s.stage('000002',x);self.s.recover('000001',self.cp)
  self.assertFalse((self.s.root/'.stage_000002').exists())
  self.assertTrue((self.s.root/'.quarantine_stage_000002').exists())
  self.s.stage('000002',x)
 def test_disk_allocation_counted(self):
  self.stage();logical=sum(p.stat().st_size for p in self.s.root.rglob('*') if p.is_file())
  self.assertGreaterEqual(self.s.size(),logical)

class SerializationRecoveryTests(unittest.TestCase):
 setUp=AtomicTests.setUp
 payload=AtomicTests.payload
 stage=AtomicTests.stage
 bind=AtomicTests.bind
 def test_aware_weather_metadata(self):
  import pandas as pd
  from src.simulation.diagnostic_capture import native
  self.assertEqual(native(pd.Timestamp('2026-03-12T00:00-04:00')),'2026-03-12T04:00:00+00:00')
  with self.assertRaises(ValueError):native(pd.Timestamp('2026-03-12'))
 def test_recover_receipt_written_before_rename_at_budget(self):
  import os
  self.stage();self.bind();self.s.publish('000001',self.cp)
  os.rename(self.s.root/'000001',self.s.root/'.stage_000001')
  self.s.budget=self.s.size()
  self.s.recover('000001',self.cp)
  self.assertEqual(self.s.size(),self.s.budget)
 def test_receipt_checkpoint_tamper(self):
  self.stage();self.bind();self.s.publish('000001',self.cp)
  p=self.s.root/'000001'/'complete.json';x=json.loads(p.read_text());x['checkpoint_manifest_sha256']='bad';p.write_bytes(packed(x))
  with self.assertRaisesRegex(ValueError,'Receipt checkpoint'):self.s.recover('000001',self.cp)
