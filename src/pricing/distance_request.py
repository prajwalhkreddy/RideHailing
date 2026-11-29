"""Versioned pricing validator delegating geometry/lifecycle to original request."""
from dataclasses import fields
import math
from src.dispatch.request import RequestState
from src.pricing.slot_v3_request import V3Request
from src.pricing.slot_v3 import load_contract
from src.pricing.distance_pricing import VERSION,category,ceiling,masks
class DistanceRequest(V3Request):
 def validate(self,valid_grid_ids,mini_slots_per_main_slot):
  if self.customer_model!=VERSION:return super().validate(valid_grid_ids,mini_slots_per_main_slot)
  c=load_contract();cat=category(self.trip_distance_km)
  if cat<6:
   if self.pricing_factor not in c['actions'] or not masks()[cat,c['actions'].index(self.pricing_factor)]:raise ValueError('Invalid distance offer')
  elif self.pricing_factor!=1.:raise ValueError('Outside-support reference mismatch')
  raw,bounded=ceiling(self.trip_distance_km,self.epsilon_customer)
  if self.base_fare!=c['P_base'] or self.offered_fare!=self.pricing_factor*self.base_fare or not math.isclose(bounded,self.p_max,rel_tol=1e-12) or self.customer_accepted!=(self.offered_fare<=bounded):raise ValueError('Revised acceptance mismatch')
  values={f.name:getattr(self,f.name) for f in fields(RequestState)}
  for key in ['pricing_factor','offered_fare','customer_accepted','customer_model','weather_code','period','historical_p_base','historical_d_base','epsilon_customer','p_max']:values[key]=None
  RequestState(**values).validate(valid_grid_ids,mini_slots_per_main_slot)

 @classmethod
 def adapt(cls,r):
  result=super().adapt(r)
  result.__dict__.update(vars(r))
  return result
