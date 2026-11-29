"""Read-only scientific aggregation of committed MD3 training evidence; no inference."""
from pathlib import Path
import ast,hashlib,json
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'results_v2/pricing_dqn/2026-11-26_md3_episode03_ep50_continuation'
OLD=ROOT/'results_v2/publication/meeting_review_03/two_episode_comparison_v3'
OUT=ROOT/'results_v2/publication/md3_fifty_episode_analysis'
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
 return h.hexdigest()
def emit(name,d):d.to_csv(OUT/'tables'/f'{name}.csv',index=False)
def reconcile(s):
 assert len(s)==800 and not s.duplicated(['episode','slot']).any()
 assert list(zip(s.episode,s.slot))==[(e,t) for e in range(1,51) for t in range(1,17)]
 for a,b in [('source_rows',s.eligible+s.excluded),('eligible',s.accepted+s.rejected),('accepted',s.assigned+s.accepted_unmatched)]:assert np.array_equal(s[a],b)
 assert np.allclose(s.gross_revenue,s.supported_reward+s.fallback_revenue,rtol=0,atol=1e-6)
 assert np.array_equal(s.optimizer_updates,np.arange(1,801)*8)
 assert np.array_equal(s.federation_round,np.arange(1,801))
 assert np.array_equal(s.global_version,np.arange(1,801))
def main():
 OUT.mkdir(exist_ok=True);(OUT/'tables').mkdir(exist_ok=True);(OUT/'figures').mkdir(exist_ok=True)
 s0=pd.DataFrame(json.loads((OLD/'slot_metrics.json').read_text())).rename(columns=dict(utc='historical_start',requests='eligible',revenue='gross_revenue',epsilon_after='epsilon',routing_updates='local_updates',replay_size='replay_occupancy',evicted='evictions',minibatch_positive_rewards='positive_reward_batch_counts',rejected_request_contexts='rejected_contexts'))
 s0['exposure_sequence']=np.arange(32);s0['training_pass']=1;s0['slot_optimizer_updates']=8
 s=pd.concat([s0,pd.read_csv(RUN/'slot_metrics.csv')],ignore_index=True)
 audits=[];groups=[];actions=[];drivers=[];diststats=[];partitions=[];ids={};unique=set();civil=[]
 for i,row in s.iterrows():
  e,t=int(row.episode),int(row.slot);p=OLD/f'data/episode{e:02d}_slot{t:02d}.csv' if e<=2 else RUN/f'passengers/episode={e:02d}/slot{t:02d}.parquet'
  d=pd.read_csv(p) if e<=2 else pd.read_parquet(p)
  keys=d.source_trip_id.astype('int64').to_numpy();assert len(keys)==len(set(keys))
  ids[e,t]=keys;unique.update(keys.tolist())
  ts=pd.to_datetime(d.source_pickup,utc=True);start=pd.Timestamp(row.historical_start)
  assert ((ts>=start)&(ts<start+pd.Timedelta(minutes=30))).all() and ts.max()<pd.Timestamp('2026-03-17T00:00:00Z')
  a=d.accepted.astype(bool);assigned=d.dispatch_outcome.eq('ACCEPTED_AND_ASSIGNED');unmatched=a&~assigned
  assert np.array_equal(a,d.P_offer.le(d.P_max))
  assert np.allclose(d.P_offer,d.factor*d.P_base,rtol=0,atol=1e-8)
  assert np.allclose(d.reward_contribution,np.where(assigned,d.P_offer,0),rtol=0,atol=1e-8)
  assert np.allclose(d.L,d.original_distance_miles*1.609344,rtol=0,atol=1e-8)
  assert not d.acceptance_changed_by_floor.any()
  assert len(d)==row.eligible and a.sum()==row.accepted and assigned.sum()==row.assigned
  assert abs(d.reward_contribution.sum()-row.gross_revenue)<1e-6
  d['assigned']=assigned;d['unmatched']=unmatched;d['rejected']=~a
  s.loc[i,'rejected']=len(d)-a.sum();s.loc[i,'accepted_unmatched']=unmatched.sum()
  s.loc[i,'mean_offer']=d.P_offer.mean();s.loc[i,'mean_factor']=d.factor.mean()
  s.loc[i,'floor_increased']=d.ceiling_increased.sum();s.loc[i,'price_ineligible_candidates']=d.driver_price_ineligible_count.sum();s.loc[i,'ev_ineligible_candidates']=d.ev_constraint_count.sum()
  if e>=3:
   ex=RUN/f'exclusions/episode{e:02d}_slot{t:02d}.json'
   if ex.exists():
    x=json.loads(ex.read_text());civil.extend(x['records']);s.loc[i,'civil_excluded']=x['excluded_invalid_civil_timestamp_rows']
   else:s.loc[i,'civil_excluded']=0
  else:s.loc[i,'civil_excluded']=0
  for kind,g in [('all',d),('below_1.5_km',d[d.L<1.5])]+[(str(c),g) for c,g in d.groupby('distance_category')]:
   groups.append(dict(episode=e,slot=t,category=kind,requests=len(g),accepted=int(g.accepted.sum()),assigned=int(g.assigned.sum()),unmatched=int(g.unmatched.sum()),rejected=int(g.rejected.sum()),revenue=g.reward_contribution.sum(),floor_increased=int(g.ceiling_increased.sum()),fallback=int(g.is_fallback.sum()),offer_sum=g.P_offer.sum(),factor_sum=g.factor.sum(),epsilon_sum=g.epsilon.sum(),epsilon_squared_sum=(g.epsilon**2).sum(),epsilon_min=g.epsilon.min(),epsilon_max=g.epsilon.max(),raw_ceiling_sum=g.P_raw.sum(),bounded_ceiling_sum=g.P_max.sum()))
  for (c,act,fallback),g in d.groupby(['distance_category','selected_action','is_fallback'],dropna=False):actions.append(dict(episode=e,slot=t,category=c,action=act,is_fallback=fallback,requests=len(g),accepted=int(g.accepted.sum()),assigned=int(g.assigned.sum()),revenue=g.reward_contribution.sum(),offer=g.P_offer.iloc[0],factor=g.factor.iloc[0]))
  for outcome,g in d.groupby('dispatch_outcome'):
   drivers.append(dict(episode=e,slot=t,outcome=outcome,requests=len(g),no_idle=int(g.no_available_idle_vehicle.sum()),with_price_gate=int(g.driver_price_ineligible_count.gt(0).sum()),price_candidate_failures=int(g.driver_price_ineligible_count.sum()),with_ev_gate=int(g.ev_constraint_count.gt(0).sum()),ev_candidate_failures=int(g.ev_constraint_count.sum()),no_eligible_candidate=int(g.eligible_candidate_count.eq(0).sum()),waiting_expiry=int(g.waiting_time_expiry.sum())))
  partitions.append(dict(episode=e,slot=t,path=str(p.relative_to(ROOT)),sha256=sha(p),rows=len(d),ordered_source_sha256=hashlib.sha256(keys.tobytes()).hexdigest()))
 # Original source counts recovered from the identical repeated windows, explicitly flagged.
 for e in [1,2]:
  for t in range(1,17):
   assert np.array_equal(ids[e,t],ids[e+35,t]);a=(s.episode==e)&(s.slot==t);b=s[(s.episode==e+35)&(s.slot==t)].iloc[0]
   s.loc[a,['source_rows','excluded']]=[b.source_rows,b.excluded]
 s['source_count_provenance']=np.where(s.episode<=2,'identical_window_repeat_36_37_saved_source_counts','original_slot_metrics')
 reconcile(s)
 paired=[]
 fields=['source_rows','eligible','accepted','rejected','assigned','accepted_unmatched','gross_revenue','supported_reward','fallback_revenue','price_ineligible_candidates','ev_ineligible_candidates']
 ep=s.groupby('episode')[fields+['local_updates','slot_optimizer_updates','floor_increased']].sum().reset_index()
 for frame in [s,ep]:
  for name,num,den in [('acceptance_rate','accepted','eligible'),('dispatch_rate','assigned','eligible'),('assignment_among_accepted','assigned','accepted'),('revenue_per_request','gross_revenue','eligible'),('revenue_per_dispatch','gross_revenue','assigned')]:frame[name]=frame[num]/frame[den]
 for e in range(1,16):
  assert all(np.array_equal(ids[e,t],ids[e+35,t]) for t in range(1,17))
  a=ep[ep.episode==e].iloc[0];b=ep[ep.episode==e+35].iloc[0]
  out=dict(first_episode=e,repeat_episode=e+35,ordered_eligible_identity_match=True)
  for f in fields+['revenue_per_request','acceptance_rate','dispatch_rate']:
   out[f+'_first']=a[f];out[f+'_repeat']=b[f];out[f+'_difference']=b[f]-a[f]
  paired.append(out)
 emit('slot_summary',s);emit('episode_summary',ep);emit('matched_windows',pd.DataFrame(paired));emit('passenger_partition_index',pd.DataFrame(partitions))
 g=pd.DataFrame(groups);emit('distance_by_slot',g)
 numeric=[c for c in g.columns if c not in ['episode','slot','category','epsilon_min','epsilon_max']]
 dg=g.groupby('category')[numeric].sum();dg['epsilon_min']=g.groupby('category').epsilon_min.min();dg['epsilon_max']=g.groupby('category').epsilon_max.max();dg['epsilon_mean']=dg.epsilon_sum/dg.requests;dg['epsilon_sd']=np.sqrt(np.maximum(0,dg.epsilon_squared_sum/dg.requests-dg.epsilon_mean**2));dg['acceptance_rate']=dg.accepted/dg.requests;dg['dispatch_rate']=dg.assigned/dg.requests
 emit('distance_summary',dg.reset_index());emit('pricing_actions',pd.DataFrame(actions));emit('driver_diagnostics',pd.DataFrame(drivers))
 emit('training_dynamics',s[['episode','slot','exposure_sequence','loss_mean','gradient_mean','epsilon','optimizer_updates','positive_reward_batch_counts','replay_occupancy','evictions','zero_request_contexts','zero_reward_contexts']])
 emit('federation_routing',s[['episode','slot','local_updates','local_participants','federation_round','global_version','routing_probability_L2_change','movement_action_counts']])
 s['new_charging_event_records']=s.groupby('episode').charging_events.diff().fillna(s.charging_events)
 assert s.new_charging_event_records.ge(0).all()
 emit('ev_charging',s[['episode','slot','new_charging_event_records','charging_active','completed_charging_cycles','reposition_cost','charging_navigation_cost','ev_ineligible_candidates']])
 emit('loss_spikes',s.nlargest(15,'loss_mean')[['episode','slot','loss_mean','gradient_mean','gross_revenue','positive_reward_batch_counts','zero_reward_contexts','historical_start']])
 (OUT/'dst_exclusions.json').write_text(json.dumps(civil,indent=2))
 totals={f:float(s[f].sum()) for f in fields};totals.update(unique_eligible_sources=len(unique),training_request_exposures=int(s.eligible.sum()),local_updates=int(s.local_updates.sum()),civil_exclusions=len(civil),floor_increased=int(s.floor_increased.sum()),charging_event_records=int(s.new_charging_event_records.sum()),completed_charging_cycles_ep03_50=int(s.completed_charging_cycles.sum()),reposition_utility_cost_ep03_50=float(s.reposition_cost.sum()),charging_navigation_utility_cost_ep03_50=float(s.charging_navigation_cost.sum()))
 totals['matched_first_revenue']=float(ep[ep.episode<=15].gross_revenue.sum());totals['matched_repeat_revenue']=float(ep[ep.episode>=36].gross_revenue.sum());totals['matched_revenue_percent_change']=100*(totals['matched_repeat_revenue']/totals['matched_first_revenue']-1)
 totals['loss_summary']=s.loss_mean.describe(percentiles=[.5,.9,.99]).to_dict();totals['gradient_summary']=s.gradient_mean.describe(percentiles=[.5,.9,.99]).to_dict()
 (OUT/'experiment_summary.json').write_text(json.dumps(totals,indent=2))
 (OUT/'aggregation_validation.json').write_text(json.dumps(dict(status='PASS',slots=800,episodes=50,partitions=len(partitions),unique_eligible_sources=len(unique),ordered_matched_slots=240,acceptance_offer_reward_formulas=True,source_count_first_two_episodes='Reconciled identical repeated windows; not an independent raw-source reread',failed_attempts_excluded=True,protected_pickups_excluded=True,duplicate_within_slot=0),indent=2))
 figures(s,ep,dg,pd.DataFrame(paired),pd.DataFrame(actions))
 print(json.dumps(totals,indent=2))
def figures(s,ep,dg,pairs,actions):
 import matplotlib;matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 plt.rcParams.update({'font.size':10,'figure.dpi':160,'axes.spines.top':False,'axes.spines.right':False})
 specs=[('01_episode_revenue',ep,'episode',['gross_revenue'],'Gross dispatch revenue (USD)'),('02_normalized_revenue',ep,'episode',['revenue_per_request'],'Revenue per eligible request (USD)'),('03_loss',s,'exposure_sequence',['loss_mean'],'Mean half-squared Bellman error'),('04_exploration',s,'exposure_sequence',['epsilon'],'Exploration probability'),('05_passenger_rates',ep,'episode',['acceptance_rate','dispatch_rate'],'Fraction of eligible requests'),('06_routing_feedback',s[s.episode>=3],'exposure_sequence',['routing_probability_L2_change'],'Routing probability change (L2)'),('07_replay',s,'exposure_sequence',['zero_request_contexts','zero_reward_contexts'],'Contexts per slot'),('08_matched_revenue',pairs,'first_episode',['gross_revenue_first','gross_revenue_repeat'],'Gross dispatch revenue (USD)')]
 for name,df,x,ys,label in specs:
  emit(name+'_data',df[[x]+ys]);f,ax=plt.subplots(figsize=(8,4))
  for y in ys:ax.plot(df[x],df[y],label=y.replace('_',' '),lw=1.2)
  ax.set(xlabel=x.replace('_',' ').capitalize(),ylabel=label);ax.grid(alpha=.2);ax.legend(fontsize=8);f.tight_layout();f.savefig(OUT/'figures'/f'{name}.png');plt.close(f)
if __name__=='__main__':main()
