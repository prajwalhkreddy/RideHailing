"""Opt-in corrected MD3 orchestration; campaign launch remains separately authorized."""
from contextlib import contextmanager
from pathlib import Path
import copy,json,os,resource,shutil,sys,time
import numpy as np
import pandas as pd
from src.simulation.continuation_storage import atomic_json,check_space,size,verify,GIB,lock
from src.simulation.diagnostic_capture import DiagnosticCapture,file_hash,observer,syncdir
from src.simulation import distance_pricing_checkpoint as checkpoint
from src.routing.multipass_exposure import MultipassHierarchy,bounds
from src.routing.online_provenance import OnlineHierarchy
from src.routing.research_hierarchy import DriverHierarchy
from src.pricing.distance_pricing import sensitivity_identity
from src.simulation.v3_checkpoint import rng_bundle,restore_rng
VERSION='CORRECTED_MD3_MULTIPASS_CAMPAIGN_V1'
WINDOWS=['2026-03-13T04:00Z','2026-03-14T12:00Z','2026-03-15T20:00Z']

def guard(path,required=0):
    rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform!='darwin':rss*=1024
    if rss>16*GIB:raise RuntimeError('Campaign RSS exceeds 16 GiB')
    check_space(path,required=required)
    return rss

def fresh_hierarchy(provenance,*,updates_enabled=True):
    h=OnlineHierarchy(provenance,updates_enabled=updates_enabled)
    if h.round or h.global_version or h._memory or h._locals:raise ValueError('Nonfresh routing')
    h.__class__=MultipassHierarchy;h.exposure_episode=1
    h.last_end=h.available_at
    h.validate_episode_start(bounds(1)[0])
    return h

def fresh(factory,provenance,experiment_id):
    if not experiment_id or '/' in experiment_id:raise ValueError('Explicit experiment identity required')
    from scripts.run_full_od_development import initialize_experiment_rng
    initialize_experiment_rng(42)
    r=factory(bounds(1)[0],fresh_hierarchy(provenance))
    from src.simulation.corrected_md3_civil import activate
    activate(r)
    if r.slots or r.learner.training_steps or r.learner.replay or r.engine.passengers or r.engine.missions:raise ValueError('Nonfresh runtime')
    if int(r.learner.online.optimizer.iterations)!=0:raise ValueError('Nonfresh optimizer')
    if not all(np.array_equal(a,b) for a,b in zip(r.learner.online.get_weights(),r.learner.target.get_weights())):raise ValueError('Fresh target mismatch')
    r.campaign_identity=dict(version=VERSION,experiment_id=experiment_id,sensitivity=sensitivity_identity())
    r.episode_offset=0
    return r

class Commits:
    """Run-owned journal; a pointer becomes authoritative only after both receipts."""
    def __init__(self,root,experiment_id):
        self.root=Path(root)
        if self.root.exists() and any(self.root.iterdir()) and not (self.root/'identity.json').exists():raise ValueError('Refuse nonempty unowned campaign namespace')
        self.root.mkdir(parents=True,exist_ok=True)
        from src.simulation.corrected_md3_civil import contract
        self.identity=dict(version=VERSION,experiment_id=experiment_id,sensitivity=sensitivity_identity(),civil_time_contract=contract(),sources={p:file_hash(p) for p in checkpoint.SOURCES})
        p=self.root/'identity.json'
        if p.exists():
            if json.loads(p.read_text())!=self.identity:raise ValueError('Campaign lineage mismatch')
        else:atomic_json(p,self.identity)
        self._lock=lock(self.root/'campaign.lock')
        self.pointer=self.root/'roles.json'
    def roles(self):return json.loads(self.pointer.read_text()) if self.pointer.exists() else dict(sequence=0,latest=None,previous=None,milestone=None,best=None)
    def attach(self,r,cp=None):
        from src.simulation.corrected_md3_civil import validate
        validate(r)
        if r.campaign_identity!=dict(version=VERSION,experiment_id=self.identity['experiment_id'],sensitivity=sensitivity_identity()):raise ValueError('Runtime campaign mismatch')
        return DiagnosticCapture(r,self.root/'diagnostics',run_id=self.identity['experiment_id'],checkpoint=cp)
    def commit(self,r,*,milestone=False,fault=lambda _:None):
        from src.simulation.corrected_md3_evaluation import require_complete
        require_complete(self)
        old=self.roles();seq=r.episode_offset+r.slots
        if seq!=old['sequence']+1:raise ValueError('Duplicate/skipped slot')
        if (self.root/'transaction.json').exists():raise ValueError('Recover pending transaction first')
        cp=self.root/f'exposure_{seq:04d}'
        required=max(12*GIB,int(size(self.root/old['latest'])*1.5)) if old['latest'] else 12*GIB
        rss=guard(self.root,required);start=time.monotonic()
        tx=dict(sequence=seq,checkpoint=cp.name,milestone=bool(milestone),previous_sequence=old['sequence'])
        atomic_json(self.root/'transaction.json',tx);fault('journal')
        checkpoint.save(r,cp);fault('published')
        self._finish(tx,old);fault('pointer')
        measurements=dict(sequence=seq,checkpoint_bytes=size(cp),write_seconds=time.monotonic()-start,peak_RSS_bytes=rss,rolling_bytes=size(self.root),free_bytes=shutil.disk_usage(self.root).free)
        atomic_json(self.root/'resource_latest.json',measurements)
        self._retire();return cp
    def _finish(self,tx,old):
        if tx['checkpoint']!=f"exposure_{tx['sequence']:04d}":raise ValueError('Invalid transaction path')
        cp=self.root/tx['checkpoint']
        if cp.is_symlink():raise ValueError('Symlink checkpoint forbidden')
        verify(cp)
        for item in cp.rglob('*'):
            if item.is_file():
                with item.open('rb') as stream:os.fsync(stream.fileno())
        for folder in sorted((p for p in cp.rglob('*') if p.is_dir()),reverse=True):syncdir(folder)
        syncdir(cp);syncdir(self.root)
        # Complete an interrupted diagnostic receipt using the checkpoint-bound stage.
        from src.simulation.diagnostic_capture import PartitionStore
        lineage=json.loads((self.root/'diagnostics/lineage.json').read_text())
        store=PartitionStore(self.root/'diagnostics',lineage)
        store.publish(f"{tx['sequence']:06d}",cp)
        store.validate_committed(f"{tx['sequence']:06d}",cp)
        guard(self.root)
        new=dict(old,sequence=tx['sequence'],latest=cp.name,previous=old['latest'])
        if tx['milestone']:new['milestone']=cp.name
        atomic_json(self.pointer,new)
        (self.root/'transaction.json').unlink();syncdir(self.root)
    def recover(self):
        old=self.roles();p=self.root/'transaction.json'
        if p.exists():
            tx=json.loads(p.read_text())
            if tx['checkpoint']!=f"exposure_{tx['sequence']:04d}":raise ValueError('Invalid transaction path')
            cp=self.root/tx['checkpoint']
            if tx['sequence']==old['sequence'] and tx['checkpoint']==old['latest']:
                p.unlink() # pointer committed before journal removal
            elif tx['previous_sequence']!=old['sequence'] or tx['sequence']!=old['sequence']+1:raise ValueError('Conflicting transaction')
            elif cp.exists():self._finish(tx,old)
            else:
                # Preserve aborted artifacts for inspection; never merge partial payloads.
                q=self.root/f"aborted_{tx['sequence']:04d}"
                q.mkdir(exist_ok=False)
                for f in self.root.glob('.distance_*'):os.rename(f,q/f.name)
                stage=self.root/'diagnostics'/f".stage_{tx['sequence']:06d}"
                if stage.exists():os.rename(stage,q/stage.name)
                os.rename(p,q/p.name);syncdir(self.root)
        old=self.roles()
        if old['latest'] is None:raise ValueError('No committed slot; explicit fresh restart required')
        cp=self.root/old['latest'];r=checkpoint.load(cp)
        if r.episode_offset+r.slots!=old['sequence']:raise ValueError('Pointer/state mismatch')
        self.attach(r,cp);self._retire();return r
    def select_best(self,score,episode):
        if not np.isfinite(score):raise ValueError('Nonfinite evaluation score')
        roles=self.roles()
        if episode!=roles['sequence']//16 or roles['sequence']%16:raise ValueError('Evaluation must refer to latest episode checkpoint')
        prior=roles.get('selection')
        if prior is None or score>prior['score'] or (score==prior['score'] and episode<prior['episode']):
            roles.update(best=roles['latest'],selection=dict(score=float(score),episode=episode))
            atomic_json(self.pointer,roles)
        self._retire()
    def _retire(self):
        roles=self.roles();keep={roles[k] for k in ['latest','previous','milestone','best'] if roles[k]}
        if (self.root/'transaction.json').exists():raise ValueError('Cannot retire during transaction')
        for p in self.root.glob('exposure_[0-9][0-9][0-9][0-9]'):
            if p.is_symlink():raise ValueError('Symlink checkpoint forbidden')
            if p.name not in keep:shutil.rmtree(p)

class FrozenRouting(DriverHierarchy):
    def record(self,*args,**kwargs):pass
    def finish_slot(self,start,end):
        if end-start!=pd.Timedelta(minutes=30) or start<self.experience_cutoff:raise ValueError('Evaluation temporal boundary')
        self.available_at=end;self.last_end=end
        return dict(participants=0,privacy='NONPRIVATE')

@contextmanager
def evaluation(training,start,factory):
    """Factory(start,hierarchy,evaluation_mode=True); never uses legacy od_states."""
    t=pd.Timestamp(start)
    if t not in [pd.Timestamp(x) for x in WINDOWS]:raise ValueError('Undeclared/protected evaluation window')
    saved=rng_bundle()
    try:
        h=training.engine.driver_hierarchy
        frozen=FrozenRouting(mode='FRESH_UNTRAINED_GLOBAL',seed=42,updates_enabled=False,parameters=h.parameters,aggregation=h.aggregation)
        frozen._global.set_weights(h._global.get_weights());frozen.provenance=copy.deepcopy(h.provenance)
        frozen.experience_cutoff=pd.Timestamp('2026-03-12T21:00Z');frozen.available_at=t;frozen.last_end=t;frozen.global_version=h.global_version
        e=factory(t,frozen,evaluation_mode=True)
        e.learner.online.set_weights(training.learner.online.get_weights());e.learner.target.set_weights(training.learner.target.get_weights())
        def forbidden(*a,**k):raise ValueError('Frozen evaluation forbids optimizer updates')
        e.learner.train_step=forbidden
        e.learner.store=lambda *a,**k:None # evaluation does not populate replay
        def step(**kwargs):
            if e.slots>=16:raise ValueError('Evaluation window finished')
            keys=list(e.states)
            actions=e.learner.select_actions([e.states[k] for k in keys],[e.action_masks[k[2]] for k in keys],explore=False)
            selected=dict(zip(keys,actions))
            return e.run_slot(policy=lambda k,s:selected[k],**kwargs)
        yield e,step
    finally:restore_rng(saved)

def advance(r,factory,commits):
    if hasattr(r,"review_contract"):raise ValueError("Use the separate two-episode review reset API")
    from src.simulation.multi_episode_rng import advance_with_environment_rng
    if commits.roles()['sequence']!=r.episode_offset+r.slots:raise ValueError('Cannot reset an uncommitted episode')
    from src.simulation.corrected_md3_evaluation import require_complete
    require_complete(commits)
    identity=r.campaign_identity
    new=advance_with_environment_rng(r,factory);new.campaign_identity=identity
    commits.attach(new,commits.root/commits.roles()['latest'])
    return new

def runtime_factory(information,*,fleet_size=5000):
    from scripts import run_multi_episode_od_pilot as old
    from src.simulation.distance_pricing_runtime import DistancePricingRuntime
    support=json.loads(Path(information['artifacts']['od_support']['path']).read_text())
    def make(start,h,evaluation_mode=False):
        inputs=old.inputs(information,start)
        targets=pd.date_range(start,periods=17,freq='30min')
        weather=pd.read_parquet(old.old.BASE/'weather_jan_mar_2026.parquet',filters=[('Datetime','>=',start.tz_convert('UTC').tz_localize(None)-pd.Timedelta(days=1)),('Datetime','<',start.tz_convert('UTC').tz_localize(None)+pd.Timedelta(hours=9))])
        selected=old.select_weather(weather,targets,old.contract(120))
        decision={str(t):row for t,row in zip(targets,selected.to_dict('records'))}
        r=DistancePricingRuntime(start=start,routing_checkpoint=information['artifacts']['routing']['path'],research_routing=True,information_contract=information,seed=42,utc_inputs=inputs,od_support=support,sensitivity_contract=information['artifacts']['sensitivity']['path'],fallback_contract=old.old.POLICY,driver_hierarchy=h,ev_share=.1,multi_episode=True,evaluation_mode=evaluation_mode,decision_weather=decision,fleet_size=fleet_size)
        from src.simulation.corrected_md3_civil import activate
        return activate(r)
    return make


def train_slot(r,commits,*,milestone=False):
    """Exactly the inherited eight warm optimizer updates, then one slot commit."""
    if hasattr(r,"review_contract"):raise ValueError("Use the separate two-episode review slot API")
    from src.simulation.corrected_md3_evaluation import require_complete
    require_complete(commits)
    if commits.roles()['sequence']>=800:raise ValueError('Campaign complete')
    guard(commits.root)
    if r.evaluation_mode:raise ValueError('Training disabled in evaluation')
    from src.simulation.corrected_md3_civil import validate
    validate(r)
    rows=r.run_slot()
    losses=[r.learner.train_step() for _ in range(8)]
    if any(x is not None and not np.isfinite(x) for x in losses):raise ValueError('Nonfinite update')
    path=commits.commit(r,milestone=milestone)
    return rows,losses,path
