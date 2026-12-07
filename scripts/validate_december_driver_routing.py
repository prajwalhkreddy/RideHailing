"""Approved two-slot historical-price utility diagnostic; no learning or pricing."""
import os
os.environ.setdefault('MPLCONFIGDIR','/private/tmp/md3-mpl')
import json,hashlib,copy,gc
from pathlib import Path
from types import SimpleNamespace
import numpy as np,pandas as pd,geopandas as gpd,yaml
from src.routing.configuration import configured_interfaces
from src.routing.operational_interface import u1,u2
from src.fleet.research_mixed import configure,decision
from src.fleet.fleet import Fleet,validate_fleet
from src.fleet.state import VehicleStatus
from src.charging.energy import EnergyParameters,initialize_ev_fleet
from src.simulation.master_operational_state import MasterOperationalGridState
from src.dispatch.request import RequestStatus
from src.simulation.master_od_contract import ewma

OUT=Path('results_v2/driver_routing/december_independent_validation')
BASE=Path('data/processed/spatial_3km_jan_mar_2026')
OLD=Path('results_v2/federated_learning/2026-11-17_online_routing_rng_retry_002')
START=pd.Timestamp('2026-03-01T05:00Z')
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def write(n,x): (OUT/n).write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')

def recover():
 """Decode selected checkpoint fields only; never load weights into a model."""
 from src.simulation.v3_checkpoint_codec import decode
 p=OLD/'slot2_checkpoint';manifest=json.loads((p/'manifest.json').read_text())
 assert sha(p/'runtime.json')==manifest['component_hashes']['runtime.json']
 raw=json.loads((p/'runtime.json').read_text());engine=dict(dict(raw['items'])['engine']['items'])
 fleet=decode(engine['fleet']);op=decode(engine['operational']);timestamp=decode(engine['timestamp'])
 assert timestamp==pd.Timestamp('2026-03-12T05:00Z')
 idle=np.bincount([v.current_grid for v in fleet.vehicles if v.trip_status is VehicleStatus.IDLE],minlength=142)
 pd.DataFrame([dict(timestamp=str(timestamp),**{f'grid_{g}':int(idle[g]) for g in range(142)})]).to_csv(OUT/'recovered_slot3_start_supply.csv',index=False)
 op.state_for(timestamp).to_csv(OUT/'recovered_ewma_boundary.csv',index=False)
 del raw,engine,fleet,op;gc.collect()
 metrics=pd.read_csv(OLD/'primary_slot_metrics.csv')
 cols=['slot','participants','new_experiences','trained_sample_presentations','optimizer_updates','mean_loss','global_update_l2','global_version','federation_round','available_at','mean_absolute_probability_change']
 metrics[cols].assign(evidence='historical_joint_run_not_independent_price_control').to_csv(OUT/'routing_learning_summary.csv',index=False)
 metrics[['slot','routing_action_counts','repositioning_vehicles','ev_energy_sum','charging_events']].to_csv(OUT/'historical_movement_summary.csv',index=False)
 return dict(checkpoint_sha256=sha(p/'manifest.json'),runtime_sha256=manifest['component_hashes']['runtime.json'],boundary_idle=int(idle.sum()),boundary_total=5000,local_updates=int(metrics.optimizer_updates.sum()),cross_entropy_start=float(metrics.mean_loss.iloc[0]),cross_entropy_end=float(metrics.mean_loss.iloc[-1]))

def observed(start):
 """Pickups in one elapsed slot, completed by its end; trip proxies, not dispatch logs."""
 lo=start.tz_convert('America/New_York').tz_localize(None);hi=lo+pd.Timedelta(minutes=30)
 cols=['tpep_pickup_datetime','tpep_dropoff_datetime','PUGridID','DOGridID','trip_distance','fare_amount','source_file_month','source_prepared_row']
 f=pd.read_parquet(BASE/'trips_jan_mar_2026.parquet',columns=cols,filters=[('tpep_pickup_datetime','>=',lo),('tpep_pickup_datetime','<',hi)])
 duration=(f.tpep_dropoff_datetime-f.tpep_pickup_datetime).dt.total_seconds()
 valid=np.isfinite(f[['fare_amount','trip_distance']]).all(axis=1)&(f.fare_amount>=0)&(f.trip_distance>=0)&(duration>0)
 complete=f.tpep_dropoff_datetime<=hi
 eligible=f.loc[valid&complete].copy()
 assert eligible.PUGridID.isin(range(142)).all() and not eligible[['source_file_month','source_prepared_row']].duplicated().any()
 req=[SimpleNamespace(origin_grid=int(r.PUGridID),status=RequestStatus.ASSIGNED,assigned_vehicle_id=-1,offered_fare=float(r.fare_amount)) for r in eligible.itertuples()]
 # ASSIGNED is an adapter for the existing recurrence, not an observed simulator assignment.
 return req,dict(start=str(start),available_at=str(start+pd.Timedelta(minutes=30)),source_rows=len(f),invalid=int((~valid).sum()),not_completed_at_cutoff=int((valid&~complete).sum()),eligible=len(eligible),identity_sha256=hashlib.sha256(eligible[['source_file_month','source_prepared_row']].to_numpy().tobytes()).hexdigest())

class PriceOnlyView:
 def __init__(self,producer):self.producer=producer
 def state_for(self,t):
  f=self.producer.state_for(t).copy();f['F_hat']=0.
  return f # Explicit U2-off intervention, NOT an observed zero frequency.

def simulate(arm,grid,neighbours,stations,config,observations,record=True):
 op,routing=configured_interfaces(grid,neighbours,stations,pd.Timestamp('2026-02-28 23:30'))
 op.__class__=MasterOperationalGridState;op.timestamp=START-pd.Timedelta(minutes=30)
 energy=EnergyParameters(**config['energy']);energy.validate()
 fleet=Fleet(initialize_ev_fleet(5000,range(142),42,energy,config['simulation']['initialization_method']),frozenset(range(142)),2)
 configure(fleet,.1,42)
 profiles=pd.read_parquet('data/processed/driver_preferences_seed42.parquet').set_index('vehicle_id')
 trajectories=[];supply=[];actions=[];examples=[];movement=[];balances=[]
 for i in range(3):
  t=START+pd.Timedelta(minutes=30*i);previous=op._state.copy();req=observations[i][0]
  op.complete_slot(slot_start=t-pd.Timedelta(minutes=30),completed_at=t,requests=req,charging_waits={})
  for g in range(142):
   fares=[q.offered_fare for q in req if q.origin_grid==g]
   expected=ewma(previous.loc[g].to_numpy(),fares,None,op.parameters)
   np.testing.assert_allclose(op._state.loc[g],expected,rtol=0,atol=0)
   trajectories.append(dict(arm=arm,timestamp=str(t),grid=g,mu=expected[0],sigma=expected[1],F_hat_proxy_per_minute=expected[2],H_hat_prior_minutes=expected[3],charging_wait_observation=None,successful_trip_proxy_count=len(fares),observed_price_mean=np.mean(fares) if fares else None,MAD_previous_mean=np.mean(np.abs(np.array(fares)-previous.loc[g,'mu'])) if fares else None,U2_enabled=arm=='B'))
  counts=np.bincount([v.current_grid for v in fleet.vehicles if v.trip_status is VehicleStatus.IDLE],minlength=142)
  assert counts.sum()==5000
  supply.append(dict(arm=arm,timestamp=str(t),**{f'grid_{g}':int(counts[g]) for g in range(142)}))
  demand=np.bincount([q.origin_grid for q in req],minlength=142)
  for g in range(142):balances.append(dict(arm=arm,timestamp=str(t),grid=g,idle_supply=int(counts[g]),previous_slot_completed_trip_proxy=int(demand[g]),supply_minus_proxy=int(counts[g]-demand[g])))
  if i==2:break
  engine=SimpleNamespace(profiles=profiles,routing=routing,operational=PriceOnlyView(op) if arm=='A' else op,timestamp=t,energy=energy)
  state=op._state;chosen_counts=np.zeros(9,int);dist=0.;before_energy=sum(v.energy_level for v in fleet.vehicles)
  for v in fleet.vehicles:
   d=decision(engine,v)
   if d.branch!='REPOSITION':raise RuntimeError('Charging branch requires observed wait protocol; no invented wait permitted')
   p=profiles.loc[v.vehicle_id];candidates=[]
   for a,(target,metres) in sorted(routing.candidates(v.current_grid).items()):
    consumption=metres/1000*energy.consumption_rate_kwh_per_km if v.is_ev else 0.
    feasible=not v.is_ev or (consumption<=v.energy_level and routing.preserves_station_reachability(v.energy_level,consumption,target,energy.consumption_rate_kwh_per_km))
    s=state.loc[target];one=u1(p.price_preference,s.mu,s.sigma,sigma_floor=routing.config.sigma_floor);two=u2(s.F_hat,p.wait_preference) if arm=='B' else 0.
    total=one+two-routing.config.cost(metres)
    item=dict(arm=arm,slot=i+1,vehicle_id=v.vehicle_id,is_ev=v.is_ev,origin=v.current_grid,action=a,target=target,price_preference_USD=p.price_preference,wait_preference_minutes=p.wait_preference,mu_USD=s.mu,sigma_USD=s.sigma,frequency_proxy_per_minute=s.F_hat,U1=one,U2=two,U2_enabled=arm=='B',cost=routing.config.cost(metres),total_utility=total,feasible=feasible,chosen=a==d.action_index)
    if v.vehicle_id<20:examples.append(item)
    if feasible:candidates.append((total,a,target))
   best=min(candidates,key=lambda z:(-z[0],z[1]));assert d.action_index==best[1] and np.isclose(d.score,best[0])
   actions.append(dict(arm=arm,slot=i+1,vehicle_id=v.vehicle_id,origin=v.current_grid,next_grid=d.next_grid,action=d.action_index,chosen_utility=d.score,maximum_feasible_utility=best[0],match=True,feasible_candidates=len(candidates)))
   duration=routing.start_next_hop(v,d,speed_kmph=config['routing']['speed_kmph'],energy_per_km=energy.consumption_rate_kwh_per_km if v.is_ev else 0.)
   assert duration<=30;dist+=d.distance_m/1000;chosen_counts[d.action_index]+=1
   if v.is_ev:assert v.energy_level>=routing.minimum_station_energy(d.next_grid,energy.consumption_rate_kwh_per_km)
  fleet.advance_time(30);validate_fleet(fleet.vehicles,range(142),5000)
  movement.append(dict(arm=arm,slot=i+1,STAY=int(chosen_counts[0]),moved=int(chosen_counts[1:].sum()),distance_km=dist,EV_energy_consumed_kWh=before_energy-sum(v.energy_level for v in fleet.vehicles),charging_events=0,action_counts=json.dumps(chosen_counts.tolist())))
 return dict(actions=actions,examples=examples,supply=supply,ewma=trajectories,movement=movement,balances=balances)

def main():
 OUT.mkdir(parents=True,exist_ok=True);os.chmod(OUT,0o700);(OUT/'figures').mkdir(exist_ok=True)
 if (OUT/'validation.json').exists():raise FileExistsError('Preserve completed evidence')
 write('configuration.json',dict(arms={'A':'HISTORICAL_PRICE_ONLY_V1','B':'HISTORICAL_PRICE_FREQUENCY_V1'},decision_times=['2026-03-01T05:00Z','2026-03-01T05:30Z'],end='2026-03-01T06:00Z',fleet=5000,EV=500,seed=42,optimizer_updates=0,price_source='verified pre-Jan25 18:30 bootstrap plus lagged completed historical trips',frequency='delta=.3 EWMA of completed-before-boundary pickup counts/30; proxy not dispatch decisions',wait='Unobserved; H0 prior retained, no observed zero',control='A masks U2 explicitly; canonical frequency remains in evidence',selection='First March development boundary, two slots only; no outcome selection'))
 recovered=recover();config=yaml.safe_load(Path('config/config.yaml').read_text())
 grid=gpd.read_parquet('data/processed/grid_lookup.parquet');neighbours=pd.read_parquet(BASE/'neighbour_map.parquet');stations=pd.read_parquet(BASE/'charging_stations.parquet')
 observations=[observed(START+pd.Timedelta(minutes=30*(i-1))) for i in range(3)]
 pd.DataFrame([x[1] for x in observations]).to_csv(OUT/'historical_observation_reconciliation.csv',index=False)
 result={a:simulate(a,grid,neighbours,stations,config,observations) for a in ['A','B']}
 for a in ['A','B']:
  repeat=simulate(a,grid,neighbours,stations,config,observations)
  assert json.dumps(result[a],sort_keys=True,default=float)==json.dumps(repeat,sort_keys=True,default=float)
 names={'actions':'routing_action_validation.csv','examples':'candidate_utility_examples.csv','supply':'grid_supply_matrix.csv','ewma':'ewma_trajectories.csv','movement':'movement_summary.csv','balances':'supply_balance.csv'}
 for key,name in names.items():pd.DataFrame(result['A'][key]+result['B'][key]).to_csv(OUT/name,index=False)
 os.chmod(OUT/'candidate_utility_examples.csv',0o600)
 actions=pd.read_csv(OUT/'routing_action_validation.csv');actions.groupby(['arm','slot','origin']).chosen_utility.agg(['count','mean']).to_csv(OUT/'mean_utility_by_grid.csv')
 sources=['config/config.yaml','data/processed/driver_preferences_seed42.parquet',str(BASE/'fare_bootstrap_legacy_cutoff.parquet'),str(BASE/'fare_bootstrap_legacy_cutoff.metadata.json'),str(BASE/'neighbour_map.parquet'),str(BASE/'charging_stations.parquet'),__file__,'src/routing/operational_interface.py','src/fleet/research_mixed.py','src/simulation/master_operational_state.py','src/simulation/master_od_contract.py']
 write('evidence_provenance.json',dict(recovered=recovered,sources={p:sha(p) for p in sources},historical_source=str(BASE/'trips_jan_mar_2026.parquet'),filtered_observation_hashes=[x[1] for x in observations],no_protected_access=True,model_loading=False))
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 move=pd.read_csv(OUT/'movement_summary.csv');fig,ax=plt.subplots(figsize=(7,4))
 for a,g in move.groupby('arm'):ax.plot(g.slot,g.moved,marker='o',label='Arm '+a)
 ax.set(xlabel='Routing decision slot',ylabel='Vehicles starting a one-hop move',title='Historical-input routing diagnostic');ax.legend();fig.tight_layout();fig.savefig(OUT/'figures/movement_counts.png',dpi=160);plt.close(fig)
 supply=pd.read_csv(OUT/'grid_supply_matrix.csv');fig,axs=plt.subplots(2,1,figsize=(11,5),sharex=True)
 for ax,a in zip(axs,['A','B']):
  im=ax.imshow(supply[supply.arm==a].filter(regex='^grid_').to_numpy(),aspect='auto',vmin=0,vmax=supply.filter(regex='^grid_').to_numpy().max());ax.set(ylabel='Boundary (0–2)',title='Arm '+a+' — actual idle supply');fig.colorbar(im,ax=ax,label='Vehicles')
 axs[-1].set_xlabel('Valid grid ID');fig.tight_layout();fig.savefig(OUT/'figures/supply_heatmap.png',dpi=160);plt.close(fig)
 write('validation.json',dict(status='PASS',decision_slots_per_arm=2,decisions_checked=len(actions),exact_repeat=True,optimizer_updates=0,charging_events=0,mean_utility_A=float(actions[actions.arm=='A'].chosen_utility.mean()),mean_utility_B=float(actions[actions.arm=='B'].chosen_utility.mean()),historical_checkpoint_unchanged=True,full_historical_supply_trajectory_available=False))
 print(json.dumps(json.loads((OUT/'validation.json').read_text())))

if __name__=='__main__':main()
