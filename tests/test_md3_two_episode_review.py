import json,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch
import numpy as np
import pandas as pd
from src.simulation import md3_two_episode_review as c,md3_review_evidence as ev
from src.simulation.diagnostic_capture import PartitionStore,packed,file_hash
from tests.test_diagnostic_capture import AtomicTests

def fixture(store,seq=1):
    key=f'{seq:06d}';slot=(seq-1)%16+1;offset=(seq-1)//16*16
    ds=PartitionStore(store.root/'diagnostics',{'fixture':True})
    payload=AtomicTests.payload(None);payload['meta'].update(exposure=seq,start_utc='2026-03-01T05:00:00Z',end_utc='2026-03-01T05:30:00Z')
    payload['forecast']['predicted_demand_by_grid']={str(g):0 for g in range(142)}
    ds.stage(key,payload)
    sid=3000000000001
    rows=[dict(source_trip_id=sid,origin_grid=0,od_context=[0,1,0],P_offer=10.,factor=1.,P_base=10.,P_max=12.,accepted=True,dispatch_outcome='ACCEPTED_AND_ASSIGNED',reward_contribution=10.,is_fallback=False)]
    f=pd.DataFrame(dict(tpep_pickup_datetime=pd.to_datetime(['2026-03-01','2026-03-01']),tpep_dropoff_datetime=pd.to_datetime(['2026-03-01 00:10','2026-03-01 00:00']),PUGridID=[0,1],DOGridID=[1,0],trip_distance=[1.,2.],fare_amount=[10.,20.],source_file_month=[3,3],source_prepared_row=[1,2]))
    v=(np.zeros(18,dtype=np.float32),0,10.,np.ones(18,dtype=np.float32),slot==16,np.ones(7,dtype=bool),np.ones(7,dtype=bool))
    r=NS(episode_offset=offset,slots=slot,review_contract=c.contract(),states={(0,1,0):v[0]},provider=NS(contract={'actions':[1.]*7,'P_base':10.}),demand_audit=[{}],learner=NS(replay=[v],training_steps=8),engine=NS(passengers={},missions={},charging=NS(vehicle_station={})))
    data=dict(source=f,transitions=[(('2026-03-01T05:00Z',0,1,0),v)],routing=np.zeros((142,9),dtype=int),epsilon=1.)
    r.review_manifest_sha256=ev.stage(store.root,r,rows,data,[],store.review_identity)
    return r,ds

def writer(store,ds,r,target):
    target.mkdir();(target/'runtime.json').write_text('{}')
    (target/'manifest.json').write_bytes(packed(dict(components={'runtime.json':file_hash(target/'runtime.json')},review_contract=c.CONFIG,review_manifest_sha256=r.review_manifest_sha256)))
    ds.bind(f'{r.episode_offset+r.slots:06d}',target/'manifest.json',target);ds.publish(f'{r.episode_offset+r.slots:06d}',target)

class ReviewTests(unittest.TestCase):
 def test_contract_and_horizon(self):
    for n in [1,3,50]:
        with self.assertRaises(ValueError):c.contract(dict(c.CONFIG,total_episodes=n))
    r=NS(review_contract=c.CONFIG,episode_offset=16,slots=16)
    self.assertEqual(c.check(r),32)
    for call in [lambda:c.check(r,continuing=True),lambda:c.train_slot(r,None),lambda:c.advance(r,None,None),lambda:c.run(r,None,None,enabled=True),lambda:c.run(r,None,None)]:
        with self.assertRaises(ValueError):call()
    with self.assertRaises(ValueError):c.check(NS(review_contract=c.CONFIG,episode_offset=32,slots=0))
 def test_complete_exports_and_tamper(self):
    with tempfile.TemporaryDirectory() as t:
        s=c.Commits(t,'fixture');r,ds=fixture(s)
        p=s.root/'review/.stage_000001';m=ev.validate(p)
        self.assertEqual((m['source_rows'],m['eligible'],m['excluded'],m['contexts']),(2,1,1,1))
        (p/'learning.json').write_text('{}')
        with self.assertRaises(ValueError):ev.validate(p)
 def test_atomic_publication_resume(self):
    for point in ['journal','published','pointer']:
        with self.subTest(point=point),tempfile.TemporaryDirectory() as t:
            s=c.Commits(t,'fixture');r,ds=fixture(s)
            def fail(name):
                if name==point:raise RuntimeError('injected')
            with patch.object(c.base,'guard',return_value=0),patch.object(c.base.checkpoint,'save',side_effect=lambda r,p:writer(s,ds,r,p)):
                with self.assertRaises(RuntimeError):s.commit(r,fault=fail)
                if point=='journal':
                    with self.assertRaises(ValueError):s.recover()
                    self.assertTrue((s.root/'review/aborted_000001').exists());self.assertEqual(s.roles()['sequence'],0)
                else:
                    with patch.object(c.base.checkpoint,'load',return_value=r),patch.object(s,'attach'):restored=s.recover()
                    self.assertEqual(c.check(restored),1);self.assertEqual(s.validate_all(),1)
                    with self.assertRaises(ValueError):s.commit(r)
 def test_final_boundary_and_completeness(self):
    with tempfile.TemporaryDirectory() as t:
        s=c.Commits(t,'terminal-fixture')
        with patch.object(c.base,'guard',return_value=0):
            for seq in range(1,33):
                r,ds=fixture(s,seq)
                with patch.object(c.base.checkpoint,'save',side_effect=lambda r,p:writer(s,ds,r,p)):s.commit(r)
        self.assertTrue(s.complete()['REVIEW_READY'])
        with self.assertRaises(c.ReviewComplete):s.recover()
        with self.assertRaises(ValueError):s.commit(r)
        (s.root/'review/000012/learning.json').write_text('corrupt')
        with self.assertRaises(ValueError):s.complete()
        self.assertFalse(json.loads((s.root/'completion.json').read_text())['REVIEW_READY'])
 def test_budget(self):
    with tempfile.TemporaryDirectory() as t,patch.object(ev,'BUDGET',0):
        (Path(t)/'review').mkdir();(Path(t)/'review/x').write_text('x')
        with self.assertRaises(RuntimeError):ev.budget(t)
 def test_launch_disabled(self):
    with self.assertRaisesRegex(ValueError,'disabled'):c.run(None,None,None)

class BoundaryTests(unittest.TestCase):
 def test_original_apis_cannot_continue_review(self):
    r=NS(review_contract=c.CONFIG,episode_offset=16,slots=16)
    with self.assertRaises(ValueError):c.base.advance(r,None,None)
    with self.assertRaises(ValueError):c.base.train_slot(r,None)
    from src.simulation.distance_pricing_runtime import DistancePricingRuntime
    with self.assertRaises(ValueError):DistancePricingRuntime.run_slot(r)
 def test_last_checkpoint_publication_recovered_without_loading(self):
    with tempfile.TemporaryDirectory() as t:
        s=c.Commits(t,'terminal-crash')
        with patch.object(c.base,'guard',return_value=0):
            for seq in range(1,33):
                r,ds=fixture(s,seq)
                def fail(name):
                    if seq==32 and name=='published':raise RuntimeError('final crash')
                with patch.object(c.base.checkpoint,'save',side_effect=lambda r,p:writer(s,ds,r,p)):
                    if seq==32:
                        with self.assertRaises(RuntimeError):s.commit(r,fault=fail)
                    else:s.commit(r)
            self.assertEqual(s.roles()['sequence'],31)
            with patch.object(c.base.checkpoint,'load',side_effect=AssertionError('must not load terminal model')):
                with self.assertRaises(c.ReviewComplete):s.recover()
            self.assertEqual(s.roles()['sequence'],32)
            self.assertTrue(json.loads((s.root/'completion.json').read_text())['REVIEW_READY'])

class DeterminismTests(unittest.TestCase):
 def test_repeat_export_bytes(self):
    with tempfile.TemporaryDirectory() as a,tempfile.TemporaryDirectory() as b:
        first=c.Commits(a,'same-fixture');second=c.Commits(b,'same-fixture')
        r,_=fixture(first);s,_=fixture(second)
        self.assertEqual(r.review_manifest_sha256,s.review_manifest_sha256)
        for p in (first.root/'review/.stage_000001').iterdir():self.assertEqual(p.read_bytes(),(second.root/'review/.stage_000001'/p.name).read_bytes())
 def test_public_fresh_requires_full_fleet(self):
    def runtime(n):return NS(engine=NS(fleet=NS(vehicles=[NS(is_ev=i<500) for i in range(n)])))
    store=NS(roles=lambda:{'sequence':0},root=Path('/private/tmp/nonexistent-review-fixture'),identity={'experiment_id':'fixture'},attach=lambda r:None)
    with patch.object(c.base,'fresh',return_value=runtime(20)):
        with self.assertRaisesRegex(ValueError,'5000'):c.fresh(None,None,store)
    with patch.object(c.base,'fresh',return_value=runtime(5000)):
        r=c.fresh(None,None,store);self.assertEqual(r.review_contract,c.CONFIG)

class EarlyExportRecoveryTests(unittest.TestCase):
 def test_prejournal_partial_export_preserved_before_retry(self):
    with tempfile.TemporaryDirectory() as t:
        s=c.Commits(t,'early-export');r,ds=fixture(s)
        with patch.object(c.base,'guard',return_value=0),patch.object(c.base.checkpoint,'save',side_effect=lambda r,p:writer(s,ds,r,p)):s.commit(r)
        partial=s.root/'review/.stage_000002';partial.mkdir();(partial/'source.partial').write_text('interrupted evidence')
        with patch.object(c.base.checkpoint,'load',return_value=r),patch.object(s,'attach'):s.recover()
        self.assertFalse(partial.exists())
        self.assertEqual((s.root/'review/aborted_export_000002/source.partial').read_text(),'interrupted evidence')
        self.assertEqual(s.roles()['sequence'],1)

class ContinuationAPITests(unittest.TestCase):
 def test_only_first_episode_reset_is_allowed(self):
    r=NS(review_contract=c.CONFIG,episode_offset=0,slots=16,campaign_identity={'fixture':True})
    new=NS(episode_offset=16,slots=0)
    attached=[];store=NS(roles=lambda:{'sequence':16,'latest':'exposure_0016'},root=Path('/private/tmp/review-reset-fixture'),attach=lambda *a:attached.append(a))
    with patch('src.simulation.multi_episode_rng.advance_with_environment_rng',return_value=new) as reset:
        self.assertIs(c.advance(r,None,store),new);reset.assert_called_once_with(r,None)
    self.assertEqual(new.review_contract,c.CONFIG);self.assertEqual(new.campaign_identity,r.campaign_identity);self.assertEqual(len(attached),1)
 def test_loop_stops_at_32_without_reset(self):
    r=NS(review_contract=c.CONFIG,episode_offset=16,slots=15);roles={'sequence':31}
    store=NS(roles=lambda:roles,complete=lambda:{'REVIEW_READY':True})
    def step(*a):roles['sequence']=32;r.slots=16
    with patch.object(c,'train_slot',side_effect=step) as slot,patch.object(c,'advance',side_effect=AssertionError('Episode 3')):
        self.assertTrue(c.run(r,store,None,enabled=True)['REVIEW_READY']);slot.assert_called_once()
