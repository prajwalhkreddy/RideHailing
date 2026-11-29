"""Approved repeated development exposure; strict prospective lineage is unchanged."""
import copy
import pandas as pd
from src.routing.online_provenance import OnlineHierarchy, utc, validate, digest
from src.routing.research_hierarchy import DriverHierarchy
VERSION = 'MULTIPASS_TRAINING_EXPOSURE_V1'
START = pd.Timestamp('2026-03-01T05:00Z')

def bounds(episode):
    if type(episode) is not int or not 1 <= episode <= 50:
        raise ValueError('Exposure outside approved budget')
    window = episode if episode <= 35 else episode-35
    start = START + pd.Timedelta(hours=(window-1)*8)
    return start, start+pd.Timedelta(hours=8)

def slot_bounds(sequence):
    if type(sequence) is not int or not 0 <= sequence < 800:
        raise ValueError('Unobserved/out-of-budget exposure')
    start = bounds(sequence//16+1)[0]+pd.Timedelta(minutes=30*(sequence%16))
    return start, start+pd.Timedelta(minutes=30)

class MultipassHierarchy(OnlineHierarchy):
    exposure_version = VERSION

    @classmethod
    def migrate(cls, old):
        if type(old) is not OnlineHierarchy or old.round != 32:
            raise ValueError('Only authoritative first-pass Episode 2 migration')
        # Validate saved timestamps against their already recorded monotonic slot IDs.
        old.__class__ = cls
        old.exposure_episode = 2
        old.validate_memory()
        return old

    def validate_memory(self):
        if not 0 <= self.round <= 800 or not 0 <= self.global_version <= self.round:
            raise ValueError('Invalid exposure/model counters')
        for driver, memory in self._memory.items():
            times = self._event_times.get(driver, [])
            if len(times) != len(memory):raise ValueError('Missing original memory times')
            for observation, timestamp in zip(memory, times):
                seq = observation.slot_id
                if type(seq) is not int or seq >= self.round:raise ValueError('Unobserved memory exposure')
                a,b = slot_bounds(seq)
                if not a <= utc(timestamp) <= b:raise ValueError('Memory source/exposure mismatch')

    def activate_episode(self, episode):
        if self.round != (episode-1)*16 or episode != self.exposure_episode+1:
            raise ValueError('Nonmonotonic episode activation')
        self.validate_memory()
        previous_end = bounds(self.exposure_episode)[1]
        if self.available_at != previous_end or self.experience_cutoff != previous_end:
            raise ValueError('Incomplete previous exposure')
        self.exposure_episode = episode
        # Actual historical clock, not a fabricated monotonic date.
        self.available_at = bounds(episode)[0]
        self.last_end = self.available_at
        self.experience_cutoff = self.available_at
        return self.available_at

    def validate_episode_start(self, start, evaluation=False):
        if evaluation or self.round != (self.exposure_episode-1)*16 or utc(start) != bounds(self.exposure_episode)[0]:
            raise ValueError('Invalid multi-pass start')
        self.validate_memory()

    def record(self, driver, observation, *, event_time=None):
        a,b = slot_bounds(self.round)
        if not a <= utc(event_time) <= b:raise ValueError('Future source event')
        DriverHierarchy.record(self, driver, observation)
        self._event_times.setdefault(int(driver), []).append(utc(event_time))
        self._event_times[int(driver)] = self._event_times[int(driver)][-self.parameters.local_observation_capacity:]

    def finish_slot(self, start, end):
        a,b = slot_bounds(self.round)
        if utc(start)!=a or utc(end)!=b or self.exposure_episode != self.round//16+1:
            raise ValueError('Exposure clock mismatch')
        for driver,memory in self._memory.items():
            times=self._event_times.get(driver,[])
            if len(times)!=len(memory):raise ValueError('Missing memory provenance')
            for o,t in zip(memory,times):
                if o.slot_id>self.round:raise ValueError('Unobserved future exposure')
                lo,hi=slot_bounds(o.slot_id)
                if not lo<=utc(t)<=hi:raise ValueError('Invalid historical event provenance')
        result=DriverHierarchy.finish_slot(self,start,end)
        self.experience_cutoff=b
        if result['participants']:self.global_version+=1
        return dict(result,global_version=self.global_version,exposure_version=VERSION,exposure_sequence=self.round-1,training_pass=1 if self.exposure_episode<=35 else 2)

    def contract(self):
        return dict(super().contract(),exposure_version=VERSION)

    def snapshot(self):
        return dict(super().snapshot(),exposure_version=VERSION,exposure_episode=self.exposure_episode)

    @classmethod
    def restore(cls,s):
        if s.get('exposure_version')!=VERSION:raise ValueError('Exposure checkpoint mismatch')
        validate(s['online_provenance'])
        x=DriverHierarchy.restore(s);x.__class__=cls
        x.provenance=copy.deepcopy(s['online_provenance']);x._event_times=copy.deepcopy(s['event_times'])
        x.experience_cutoff=s['experience_cutoff'];x.global_version=s['global_version'];x.exposure_episode=s['exposure_episode']
        x.validate_memory()
        completed=(x.exposure_episode-1)*16
        if not completed<=x.round<=completed+16:raise ValueError('Checkpoint episode/round mismatch')
        expected=bounds(x.exposure_episode)[0]+pd.Timedelta(minutes=30*(x.round-completed))
        if x.available_at!=expected or x.experience_cutoff!=expected or x.last_end!=expected:raise ValueError('Checkpoint clock mismatch')
        return x
