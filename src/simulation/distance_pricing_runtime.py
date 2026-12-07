"""Opt-in observed-OD orchestration; unchanged request/dispatch/EV mechanics."""
from dataclasses import replace
from collections import defaultdict
from src.simulation import historical_request_replay as historical
import numpy as np,pandas as pd
from src.simulation.final_production import ProductionExperiment
from src.pricing.slot_v3 import allowed,FittedSensitivity,pmax
from src.pricing.weighted_binned_sampler import load_sensitivity
from src.rl.od_pricing_dqn import ODPricingDQN
from src.pricing.od_contract import VERSION, load_support, pairs_from_support, od_states
from src.pricing.dispatch_reward import REWARD_VERSION, reconcile_dispatch_rewards
from src.dispatch.dispatch import dispatch_requests,DISPATCH_MODEL_LEGACY
from src.dispatch.request import RequestStatus
from src.pricing.slot_v3_request import V3Request
from src.pricing.dqn_contract import passenger_commitment,completed_request_outcomes
from src.simulation.operational_state import charging_grid_observations
from src.fleet.fleet import validate_fleet
from src.pricing.distance_pricing import (VERSION,OUT,DIM,DistanceSensitivity,category,reference_action,FLOORS,masks,boundaries,validate_state,sha)
from src.rl.distance_pricing_dqn import DistancePricingDQN
from src.pricing.distance_request import DistanceRequest
from src.simulation.od_pricing_runtime import ODPricingRuntime,_utc_commitment,_utc_outcomes
import json
from src.simulation.diagnostic_capture import observer

class DistancePricingRuntime(ODPricingRuntime):
 def __init__(self,*,decision_weather,**kwargs):
  super().__init__(**kwargs)
  if not self.utc_mode or not self.master_math:raise ValueError('Revised pricing requires UTC/master mathematics')
  self.decision_weather=decision_weather
  self.revised_contract=json.loads((OUT/'methodology_contract.json').read_text())
  for p,h in self.revised_contract['source_hashes'].items():
   if sha(p)!=h:raise ValueError('Changed revised source')
  self.contexts=pd.read_csv(OUT/'january_contexts.csv')
  pop=pd.read_csv(OUT.parent/'tables/local_destination_popularity.csv')
  self.local_pop={(int(r.origin),int(r.destination)):r.local_probability for r in pop.itertuples()}
  self.provider=DistanceSensitivity(self.seed+1);self.action_masks=masks();self.bounds=boundaries()
  self.learner=DistancePricingDQN(self.seed,master_math=True,utc_mode=True,exploration_contract="MASTER_UPDATE_STAIRCASE_V1")
  self.states=self.build_states()
 def build_states(self):
  base=od_states(self.engine,self.pairs);t=self.engine.timestamp;local=t.tz_convert('America/New_York');weather=self.decision_weather[str(t)]
  if pd.Timestamp(weather['assumed_available_at'])>pd.Timestamp(weather['issued_at']) or pd.Timestamp(weather['issued_at'])>t or pd.Timestamp(weather['observation_time'])+pd.Timedelta(minutes=120)!=pd.Timestamp(weather['assumed_available_at']):raise ValueError('Future decision weather')
  result={}
  for r in self.contexts.itertuples():
   o,d,c=int(r.PUGridID),int(r.DOGridID),int(r.distance_category)
   a=base[(o,d)].copy();a[12]=self.local_pop[(o,d)]
   result[(o,d,c)]=validate_state([*a,r.representative_km,(local.hour+local.minute/60)/24,local.dayofweek/6,weather['Temperature'],weather['WindSpeed']])
  return result
 def run_slot(self,requests=None,*,policy=None,weather_code=None):
  if hasattr(self,"review_contract"):
   from src.simulation.md3_two_episode_review import check
   check(self,continuing=True)
  if self.slots>=16:raise ValueError("Episode finished")
  if self.checkpoint_phase not in {"FRESH_START","OD_POST_SLOT_COMMIT"}:raise ValueError("Incomplete OD slot")
  capture=observer(self)
  if capture is not None:capture.begin(self)
  self.checkpoint_phase="IN_SLOT"
  result=self._run_slot(requests,policy=policy,weather_code=weather_code)
  self.checkpoint_phase="OD_POST_SLOT_COMMIT"
  return result
 def _run_slot(self,requests=None,*,policy=None,weather_code=None):
  e=self.engine;t=historical._time(e.timestamp,self.utc_mode);end=t+pd.Timedelta(minutes=30)
  if self.slots>=16:raise ValueError('Episode finished')
  if e.clock!=t:raise ValueError('Slot clock mismatch')
  # OD support is historical and fixed before current requests are inspected.
  actions={d:int(policy(d,s.copy())) for d,s in self.states.items()} if policy else dict(zip(self.states,self.learner.select_actions(list(self.states.values()),[self.action_masks[d[2]] for d in self.states])))
  if any(a not in range(7) or not self.action_masks[d[2],a] for d,a in actions.items()):raise ValueError('Invalid masked action')
  if requests is None:
   requests,demand_report=historical.realize(self.demand_state,t,self.pairs,utc_mode=self.utc_mode,fallback_contract=self.fallback_contract);demand_mode=historical.PROTOCOL
  else:
   requests=list(requests);demand_report=dict(realized_requests=len(requests));demand_mode='EXPLICIT_REQUEST_FIXTURE'
  requests=[DistanceRequest.adapt(r) for r in requests]
  if len({r.request_id for r in requests})!=len(requests):raise ValueError('Duplicate request IDs')
  for r in requests:
   r.validate(range(142),15)
   if (r.origin_grid,r.destination_grid) not in self.pairs and self.fallback_contract is None:raise ValueError("Unsupported request OD")
  local_t=t.tz_convert("America/New_York").tz_localize(None) if self.utc_mode else t
  if weather_code is None and self.utc_mode:
   weather_code=e.utc_inputs["realized_weather"][str(t)]
  if weather_code is None:
   w=pd.read_parquet(e.base/'demand_master_jan_mar_2026.parquet',columns=['GridID','WeatherCode'],filters=[('TimeSlot','==',t)]).set_index('GridID')
   if len(w)!=142 or w.index.duplicated().any():raise ValueError('Incomplete weather')
  reward={d:0. for d in actions};times={};rows=[]
  for mini in range(15):
   for r in sorted((x for x in requests if x.request_time==mini),key=lambda r:(r.empirical_within_slot_offset_seconds if r.empirical_within_slot_offset_seconds is not None else r.request_time*120,r.request_id)):
    offset=r.empirical_within_slot_offset_seconds if r.empirical_within_slot_offset_seconds is not None else mini*120
    e.advance_until(t+pd.Timedelta(seconds=offset));d=(r.origin_grid,r.destination_grid,category(r.trip_distance_km));fallback=d not in actions
    action=reference_action(d[2]) if fallback else actions[d]
    factor=1. if action is None else self.provider.contract['actions'][action];offer=factor*self.provider.contract['P_base']
    code=weather_code if weather_code is not None else float(w.loc[r.origin_grid,'WeatherCode'])
    draw=self.provider.draw(code,local_t if self.utc_mode else e.clock,r.trip_distance_km)
    raw_ceiling=pmax(r.trip_distance_km,draw['epsilon'],self.provider.contract)
    ceiling=max(raw_ceiling,FLOORS[d[2]]) if d[2]<6 else raw_ceiling;accepted=offer<=ceiling
    diagnostics=dispatch_diagnostics(e,r,offer) if accepted else dict(passenger_price_rejection=True,no_available_idle_vehicle=False,driver_price_ineligible_count=0,ev_constraint_count=0,waiting_time_expiry=False,eligible_candidate_count=0)
    r.base_fare=self.provider.contract['P_base'];r.pricing_factor=factor;r.offered_fare=offer;r.customer_accepted=bool(accepted);r.customer_model=VERSION;r.epsilon_customer=draw['epsilon'];r.p_max=ceiling
    outcome='PASSENGER_REJECTED';contribution=0.
    if accepted:
     contribution=0.
     dispatch_requests([r],e.fleet,e.lookup,2,15,energy_parameters=e.energy,dispatch_model=DISPATCH_MODEL_LEGACY,slot_start_time=(e.clock-pd.Timedelta(minutes=r.request_time*2)).to_pydatetime() if self.utc_mode else t.to_pydatetime(),station_reserve=e.station_reserve,reserve_observer=e.record_reserve_rejection,driver_minimum_prices=e.profiles.price_preference)
     outcome='ACCEPTED_BUT_UNMATCHED'
     if r.status is RequestStatus.ASSIGNED:
      if r.assigned_vehicle_id in e.passengers or r.assigned_vehicle_id in e.missions:raise ValueError('Duplicate assignment')
      c=passenger_commitment(r,t) if not self.utc_mode else _utc_commitment(r,e.clock);e.passengers[r.assigned_vehicle_id]=replace(c,committed_at=e.clock,dropoff_at=e.clock+pd.Timedelta(minutes=r.trip_duration_minutes));times[r.request_id]=e.clock;outcome='ACCEPTED_AND_ASSIGNED';contribution=offer
      if observer(e) is not None:observer(e).tick(e,"dispatch_assignment",[r.assigned_vehicle_id])
      if not fallback:reward[d]+=offer
    else:r.status=RequestStatus.UNSERVED
    # Separate pricing taxonomy preserves the frozen dispatch lifecycle enum.
    r.pricing_outcome=outcome
    rows.append(dict(request_id=r.request_id,slot=str(t),origin_grid=d[0],destination_grid=d[1],od_context=d,is_fallback=fallback,fallback_contract='OBSERVED_OD_DISTANCE_FEASIBLE_REFERENCE_V1' if fallback else None,factor=factor,P_offer=offer,weather_code=code,**draw,**diagnostics,distance_category=d[2],P_raw=raw_ceiling,ceiling_increased=ceiling>raw_ceiling,acceptance_changed_by_floor=(offer<=raw_ceiling)!=accepted,valid_action_mask=self.action_masks[d[2]].tolist() if d[2]<6 else None,selected_action=action,offer_lower=float(self.bounds.iloc[d[2]].P01) if d[2]<6 else None,offer_upper=float(self.bounds.iloc[d[2]].P99) if d[2]<6 else None,original_distance_miles=r.trip_distance_miles,L=r.trip_distance_km,L_base=self.provider.contract['L_base'],P_base=self.provider.contract['P_base'],P_max=ceiling,accepted=bool(accepted),dispatch_outcome=outcome,reward_contribution=contribution,demand_protocol=demand_mode,source_trip_id=r.source_trip_id,source_pickup=str(r.empirical_pickup_datetime),source_dropoff=str(r.empirical_dropoff_datetime),source_file_month=getattr(r,'source_file_month',None),source_prepared_row=getattr(r,'source_prepared_row',None),observed_fare=getattr(r,'observed_fare',None),trip_duration_minutes=r.trip_duration_minutes,reason='offer<=bounded ceiling' if accepted else 'offer>bounded ceiling'))
   e.advance_until(t+pd.Timedelta(minutes=2*(mini+1)))
  outcomes=completed_request_outcomes(requests,t) if not self.utc_mode else _utc_outcomes(requests,t,times);outcomes=[replace(x,assigned_at=times[x.request_id]) if x.assigned else x for x in outcomes];e.ledger.complete_slot(t,end,outcomes)
  e.route_idle();e.operational.complete_slot(slot_start=t,completed_at=end,requests=requests,charging_waits=charging_grid_observations(e.charging));e.timestamp=end;e.slot_index+=1
  terminal=self.slots==15
  # Even terminal states use actual post-slot state; targets never bootstrap there.
  if getattr(e,"driver_hierarchy",None) is not None:e.driver_hierarchy.finish_slot(t,end)
  e.current_states=e._state_sources();next_states=self.build_states()
  contributions,totals=reconcile_dispatch_rewards([dict(row,destination_context=row['od_context']) for row in rows],list(actions)+sorted({row['od_context'] for row in rows if row['is_fallback']}))
  if any(not np.isclose(totals[d],reward[d],rtol=1e-12,atol=1e-9) for d in actions):raise ValueError("OD reward mismatch")
  self.environment_reward=sum(totals[d] for d in actions)
  fallback_rows=[r for r in rows if r['is_fallback']]
  fallback_revenue=sum(totals[d] for d in totals if d not in actions)
  self.system_revenue=sum(totals.values())
  if not np.isclose(self.system_revenue,self.environment_reward+fallback_revenue,rtol=1e-12,atol=1e-9):raise ValueError('System revenue mismatch')
  self.fallback_audit.append(dict(slot=str(t),requests=len(fallback_rows),accepted=sum(r['accepted'] for r in fallback_rows),assigned=sum(r['dispatch_outcome']=='ACCEPTED_AND_ASSIGNED' for r in fallback_rows),fallback_revenue=fallback_revenue,supported_reward=self.environment_reward,total_system_revenue=self.system_revenue))
  for row,contribution in zip(rows,contributions):row.update(reward_contribution=contribution,reward_contract=REWARD_VERSION)
  grouped=defaultdict(list)
  for row in rows:grouped[row['od_context']].append(row)
  for d in actions:
   rr=grouped[d];acc=sum(r['accepted'] for r in rr);assigned=sum(r['dispatch_outcome']=='ACCEPTED_AND_ASSIGNED' for r in rr)
   self.learner.store(self.states[d],actions[d],reward[d],next_states[d],terminal,identity=(t,*d),action_mask=self.action_masks[d[2]],next_mask=self.action_masks[d[2]])
   self.slot_audit.append(dict(slot=str(t),origin_grid=d[0],destination_grid=d[1],od_context=d,distance_category=d[2],action=actions[d],factor=self.provider.contract['actions'][actions[d]],generated=len(rr),accepted=acc,rejected=len(rr)-acc,assigned=assigned,accepted_unmatched=acc-assigned,learning_reward=reward[d],reward_contract=REWARD_VERSION,accepted_revenue=sum(r['P_offer'] for r in rr if r['accepted']),assignment_revenue=sum(r['P_offer'] for r in rr if r['dispatch_outcome']=='ACCEPTED_AND_ASSIGNED'),mean_offer=np.mean([r['P_offer'] for r in rr]) if rr else 0.,transitions=1,terminal=terminal,next_state_timestamp=str(end)))
  historical.commit(self.demand_state,t,len(rows),demand_report,demand_mode,utc_mode=self.utc_mode)
  self.demand_audit.append(dict(slot=str(t),protocol=demand_mode,**demand_report))
  self.states=next_states;self.slots+=1;self.audit.extend(rows);validate_fleet(e.fleet.vehicles,range(142),e.fleet_size)
  if observer(self) is not None:observer(self).finish(self,rows,actions)
  return rows


def dispatch_diagnostics(e,r,offer):
 from src.fleet.state import VehicleStatus
 from src.charging.energy import requires_charging,energy_consumed_kwh
 grids={r.origin_grid,*e.lookup.get(r.origin_grid,())}
 idle=[v for v in e.fleet.vehicles if v.current_grid in grids and v.trip_status is VehicleStatus.IDLE]
 price=energy=eligible=0
 required=energy_consumed_kwh(r.trip_distance_km,e.energy)
 reserve=e.station_reserve(r.destination_grid)
 for v in idle:
  bad_price=offer<float(e.profiles.price_preference[v.vehicle_id])
  bad_energy=getattr(v,'is_ev',True) and (requires_charging(v,e.energy) or v.energy_level<required or v.energy_level-required<reserve)
  price+=bool(bad_price);energy+=bool(bad_energy);eligible+=not(bad_price or bad_energy)
 return dict(passenger_price_rejection=False,no_available_idle_vehicle=not idle,driver_price_ineligible_count=price,ev_constraint_count=energy,waiting_time_expiry=False,eligible_candidate_count=eligible)
