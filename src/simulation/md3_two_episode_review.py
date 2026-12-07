"""Separately versioned, opt-in 32-slot review controller; no 50-episode scheduler."""
import json,os
from pathlib import Path
import numpy as np
from src.simulation import corrected_md3_campaign as base
from src.simulation import md3_review_evidence as evidence
from src.simulation.diagnostic_capture import file_hash,packed,durable,syncdir,PartitionStore
from src.simulation.continuation_storage import atomic_json,verify
VERSION='CORRECTED_MD3_TWO_EPISODE_REVIEW_V1'
CONFIG=dict(version=VERSION,total_episodes=2,slots_per_episode=16,total_training_slots=32,fleet_size=5000,ev_count=500,seed=42,sensitivity_seed=43,diagnostic_budget_bytes=evidence.BUDGET)

def contract(config=None):
    if config is not None and config!=CONFIG:raise ValueError('Frozen two-episode contract mismatch')
    return dict(CONFIG)

def check(r,*,continuing=False):
    if getattr(r,'review_contract',None)!=CONFIG:raise ValueError('Missing/incompatible two-episode identity')
    seq=r.episode_offset+r.slots
    if r.episode_offset not in (0,16) or not 0<=r.slots<=16 or seq>32:raise ValueError('Episode 3/invalid review cursor')
    if continuing and seq>=32:raise ValueError('Review COMPLETE; continuation prohibited')
    return seq

class ReviewComplete(ValueError):pass

class Commits(base.Commits):
    def __init__(self,root,experiment_id,config=None):
        contract(config)
        super().__init__(root,experiment_id)
        p=self.root/'review_contract.json'
        binding=dict(contract=CONFIG,campaign_identity=self.identity,review_sources={p:file_hash(p) for p in ['src/simulation/md3_two_episode_review.py','src/simulation/md3_review_evidence.py']})
        if p.exists():
            if json.loads(p.read_text())!=binding:raise ValueError('Review lineage mismatch')
        elif self.roles()['sequence']:raise ValueError('Cannot convert historical campaign to review')
        else:atomic_json(p,binding)
        self.review_identity=binding
    def attach(self,r,cp=None):
        check(r,continuing=True)
        return super().attach(r,cp)
    def commit(self,r,*,milestone=False,fault=lambda _:None):
        seq=check(r)
        if self.roles()['sequence']>=32 or seq!=self.roles()['sequence']+1:raise ValueError('Duplicate/skipped/final review slot')
        if not getattr(r,'review_manifest_sha256',None):raise ValueError('Full review evidence required')
        stage=self.root/'review'/f'.stage_{seq:06d}'
        if file_hash(stage/'manifest.json')!=r.review_manifest_sha256:raise ValueError('Unbound review evidence')
        # Inherited writer/retention, with a review-only commit path (no evaluation scheduler).
        old=self.roles();cp=self.root/f'exposure_{seq:04d}'
        if (self.root/'transaction.json').exists():raise ValueError('Recover pending transaction')
        base.guard(self.root,12*base.GIB)
        tx=dict(sequence=seq,checkpoint=cp.name,milestone=bool(milestone or seq==16),previous_sequence=old['sequence'])
        atomic_json(self.root/'transaction.json',tx);fault('journal')
        base.checkpoint.save(r,cp);fault('published')
        self._finish(tx,old);fault('pointer');self._retire()
        if seq==32:self.complete()
        return cp
    def _finish(self,tx,old):
        seq=tx['sequence']
        if not 1<=seq<=32 or tx['checkpoint']!=f'exposure_{seq:04d}':raise ValueError('Review horizon')
        cp=self.root/tx['checkpoint'];verify(cp)
        cm=json.loads((cp/'manifest.json').read_text())
        key=f'{seq:06d}';stage=self.root/'review'/('.stage_'+key);final=self.root/'review'/key
        folder=final if final.exists() else stage
        m=evidence.validate(folder)
        if m['identity']!=self.review_identity or cm.get('review_contract')!=CONFIG or cm.get('review_manifest_sha256')!=file_hash(folder/'manifest.json'):raise ValueError('Checkpoint/review binding mismatch')
        receipt=dict(checkpoint_manifest_sha256=file_hash(cp/'manifest.json'),review_manifest_sha256=file_hash(folder/'manifest.json'),sequence=seq)
        rp=folder/'complete.json'
        if rp.exists():
            if json.loads(rp.read_text())!=receipt:raise ValueError('Conflicting review receipt')
        else:durable(rp,packed(receipt),private=True)
        if folder==stage:os.rename(stage,final);syncdir(final.parent)
        evidence.budget(self.root)
        super()._finish(tx,old) # publishes/validates original diagnostics before pointer advance
    def validate_all(self):
        seq=self.roles()['sequence']
        if not 0<=seq<=32:raise ValueError('Invalid authoritative review horizon')
        present={p.name for p in (self.root/'review').glob('[0-9]'*6)}
        if present!={f'{i:06d}' for i in range(1,seq+1)}:raise ValueError('Missing/ahead review partitions')
        lineage=json.loads((self.root/'diagnostics/lineage.json').read_text());ds=PartitionStore(self.root/'diagnostics',lineage)
        for i in range(1,seq+1):
            key=f'{i:06d}';folder=self.root/'review'/key;m=evidence.validate(folder)
            receipt=json.loads((folder/'complete.json').read_text())
            dp=self.root/'diagnostics'/key
            if m['identity']!=self.review_identity or receipt['review_manifest_sha256']!=file_hash(folder/'manifest.json') or m['diagnostic_public_hash']!=file_hash(dp/'public.json'):raise ValueError('Evidence lineage mismatch')
            ds.validate_committed(key)
            binding=json.loads((dp/'binding.json').read_text())
            if receipt['checkpoint_manifest_sha256']!=binding['checkpoint_manifest_sha256']:raise ValueError('Scientific receipt mismatch')
        evidence.budget(self.root)
        return seq
    def complete(self):
        try:return self._complete()
        except Exception as exc:
            atomic_json(self.root/"completion.json",dict(status="EVIDENCE_INCOMPLETE",TRAINING_COMPLETE=self.roles()["sequence"]==32,REVIEW_EVIDENCE_COMPLETE=False,REVIEW_READY=False,error=str(exc)))
            raise
    def _complete(self):
        seq=self.validate_all()
        if seq!=32:raise ValueError('Incomplete review')
        cp=self.root/self.roles()['latest'];verify(cp)
        m=json.loads((cp/'manifest.json').read_text())
        if m.get('review_contract')!=CONFIG or m.get('review_manifest_sha256')!=file_hash(self.root/'review/000032/manifest.json'):raise ValueError('Final checkpoint mismatch')
        result=dict(status='COMPLETE',TRAINING_COMPLETE=True,REVIEW_EVIDENCE_COMPLETE=True,REVIEW_READY=True,committed_slots=32,completed_episodes=2,continuation_allowed=False,identity=self.review_identity)
        atomic_json(self.root/'completion.json',result);return result
    def recover(self):
        # Finish checkpoint-published transactions first, then refuse terminal restoration.
        p=self.root/'transaction.json';old=self.roles()
        if p.exists():
            tx=json.loads(p.read_text())
            if tx['sequence']==old['sequence'] and tx['checkpoint']==old['latest']:p.unlink()
            elif tx['previous_sequence']==old['sequence'] and tx['sequence']==old['sequence']+1 and (self.root/tx['checkpoint']).exists():self._finish(tx,old)
        if self.roles()['sequence']==32:
            self.complete();raise ReviewComplete('Review COMPLETE; continuation prohibited')
        # Missing-checkpoint attempts are preserved by parent; preserve their review stage too.
        tx=json.loads(p.read_text()) if p.exists() else None
        if tx and not (self.root/tx['checkpoint']).exists():
            stage=self.root/'review'/f".stage_{tx['sequence']:06d}"
            if stage.exists():
                quarantine=self.root/'review'/f"aborted_{tx['sequence']:06d}"
                if quarantine.exists():raise ValueError('Repeated interrupted attempt requires explicit evidence reconciliation')
                os.rename(stage,quarantine)
        r=super().recover();self.validate_all();check(r,continuing=True)
        # A crash during export can precede the transaction journal. Preserve that
        # uncommitted stage before allowing a replay of the authoritative next slot.
        for stage in (self.root/'review').glob('.stage_*'):
            key=stage.name.removeprefix('.stage_')
            if not key.isdigit() or int(key)!=self.roles()['sequence']+1:raise ValueError('Unexpected uncommitted review stage')
            quarantine=stage.with_name('aborted_export_'+key);suffix=0
            while quarantine.exists():
                suffix+=1;quarantine=stage.with_name('aborted_export_'+key+f'_{suffix:03d}')
            os.rename(stage,quarantine);syncdir(stage.parent)
        evidence.budget(self.root)
        return r

def fresh(factory,provenance,store):
    if store.roles()['sequence'] or (store.root/'transaction.json').exists():raise ValueError('Resume existing review; never restart')
    r=base.fresh(factory,provenance,store.identity['experiment_id']);r.review_contract=contract()
    if len(r.engine.fleet.vehicles)!=5000 or sum(v.is_ev for v in r.engine.fleet.vehicles)!=500:raise ValueError('Review requires 5000 vehicles / 500 EVs')
    store.attach(r);return r

def advance(r,factory,store):
    check(r,continuing=True)
    if r.episode_offset!=0 or r.slots!=16 or store.roles()['sequence']!=16:raise ValueError('Only Episode 1 -> 2 reset allowed')
    from src.simulation.multi_episode_rng import advance_with_environment_rng
    new=advance_with_environment_rng(r,factory);new.campaign_identity=r.campaign_identity;new.review_contract=contract()
    check(new,continuing=True);store.attach(new,store.root/store.roles()['latest']);return new

def train_slot(r,store,*,fault=lambda _:None):
    check(r,continuing=True)
    if store.roles()['sequence']!=r.episode_offset+r.slots or store.roles()['sequence']>=32:raise ValueError('Uncommitted/complete review')
    base.guard(store.root)
    from src.simulation.corrected_md3_civil import validate
    validate(r)
    if r.evaluation_mode:raise ValueError('Frozen evaluation cannot train')
    with evidence.capture(r) as data:rows=r.run_slot()
    updates=[]
    for _ in range(8):
        before=r.learner.training_steps;loss=r.learner.train_step()
        if loss is not None and not np.isfinite(loss):raise ValueError('Nonfinite loss')
        updates.append(dict(loss=loss,performed=r.learner.training_steps-before,diagnostics=getattr(r.learner,'last_update_diagnostics',None)))
    r.review_manifest_sha256=evidence.stage(store.root,r,rows,data,updates,store.review_identity)
    return rows,updates,store.commit(r,fault=fault)

def run(r,store,factory,*,enabled=False):
    if not enabled:raise ValueError('Launch disabled by default; explicit authorization required')
    check(r,continuing=True)
    while store.roles()['sequence']<32:
        if r.slots==16:r=advance(r,factory,store)
        train_slot(r,store)
    return store.complete()
