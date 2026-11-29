"""Comparative development reporting from recorded evidence only."""
from pathlib import Path
import json,hashlib,re
import pandas as pd,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from src.pricing.distance_pricing import category
O=Path('results_v2/publication/meeting_review_03/two_episode_comparison_v3');P=O.parent
status=json.loads((O/'status.json').read_text());assert status['status']=='COMPLETE'
r=pd.concat([pd.read_csv(p) for p in sorted((O/'data').glob('episode*_slot*.csv'))],ignore_index=True)
b=pd.read_csv('results_v2/publication/tables/two_episode_passenger_acceptance_details.csv')
assert len(r)==len(b)==68845 and r.request_id.is_unique and b.request_id.is_unique
assert np.array_equal(r.request_id,b.request_id),'Request ordering mismatch'
r['rejected']=~r.accepted;r['assigned']=r.dispatch_outcome.eq('ACCEPTED_AND_ASSIGNED');r['accepted_unmatched']=r.accepted & ~r.assigned
assert np.allclose(r.P_offer,r.factor*r.P_base,rtol=1e-12,atol=1e-10)
assert (r.accepted==(r.P_offer<=r.P_bounded)).all()
assert np.allclose(r.reward_contribution,np.where(r.assigned,r.P_offer,0))
assert (r.assigned==(r.accepted & (r.eligible_candidate_count>0))).all(), 'Driver eligibility reconciliation'
r.to_csv(O/'data/two_episode_passenger_acceptance_details.csv',index=False)
s=pd.DataFrame(json.loads((O/'slot_metrics.json').read_text()));s['rejected']=s.requests-s.accepted;s['accepted_unmatched']=s.accepted-s.assigned
s['realized_zero_dispatch_contexts']=s.zero_reward_contexts-s.zero_request_contexts
assert (s.zero_request_contexts+s.realized_zero_dispatch_contexts+s.positive_reward_contexts==s.contexts).all()
s.to_csv(O/'tables/two_episode_slot_summary.csv',index=False)
bs=b.rename(columns={'episode_id':'episode','slot_index':'slot','trip_distance_km':'L','offered_price_usd':'P_offer','maximum_acceptable_price_usd':'P_bounded','sampled_elasticity':'epsilon','successful_dispatch_reward_usd':'reward_contribution'})
bs['distance_category']=bs.L.map(category)
def summary(a):
 return dict(requests=len(a),accepted=int(a.accepted.sum()),rejected=int(a.rejected.sum()),assigned=int(a.assigned.sum()),accepted_unmatched=int(a.accepted_unmatched.sum()),acceptance_rate=float(a.accepted.mean()),successful_dispatch_rate=float(a.assigned.mean()),assignment_rate_among_accepted=float(a.assigned.sum()/a.accepted.sum()) if a.accepted.sum() else 0,revenue=float(a.reward_contribution.sum()),revenue_per_request=float(a.reward_contribution.mean()),revenue_per_assignment=float(a.reward_contribution.sum()/a.assigned.sum()) if a.assigned.sum() else 0,mean_offered_fare=float(a.P_offer.mean()),mean_ceiling=float(a.P_bounded.mean()),mean_elasticity=float(a.epsilon.mean()))
records=[]
for name,a in [('Previous',bs),('Revised',r)]:
 records.append(dict(experiment=name,scope='overall',**summary(a)))
 for ep,x in a.groupby('episode'):records.append(dict(experiment=name,scope=f'episode_{ep}',**summary(x)))
comparison=pd.DataFrame(records);comparison.to_csv(O/'tables/previous_vs_revised_comparison.csv',index=False)
comparison[comparison.experiment.eq('Revised') & comparison.scope.ne('overall')].to_csv(O/'tables/two_episode_summary.csv',index=False)
distance=pd.DataFrame([dict(experiment=name,distance_category=c,**summary(x)) for name,a in [('Previous',bs),('Revised',r)] for c,x in a.groupby('distance_category')]);distance.to_csv(O/'tables/distance_wise_comparison.csv',index=False)
pd.DataFrame([dict(experiment=name,distance_category=c,field=f,N=len(x),mean=float(x[f].mean()),P10=float(x[f].quantile(.1)),median=float(x[f].median()),P90=float(x[f].quantile(.9))) for name,a in [('Previous',bs),('Revised',r)] for c,x in a.groupby('distance_category') for f in ['epsilon','P_offer','P_bounded']]).to_csv(O/'tables/distance_distributions.csv',index=False)
fallback=pd.DataFrame([dict(condition=str(k),**summary(x)) for k,x in r.groupby(['fallback_level','is_fallback'],dropna=False)]);fallback.to_csv(O/'tables/sensitivity_fallback_analysis.csv',index=False)
r['distance_support_stratum']=np.select([r.L<1.5,r.L>75,r.L==75],['below_1.5_km','above_75_km','exact_75_km'],default='within_1.5_to_75_km')
bs['distance_support_stratum']=r.distance_support_stratum.to_numpy()
pd.DataFrame([dict(experiment=name,stratum=k,**summary(x)) for name,a in [('Previous',bs),('Revised',r)] for k,x in a.groupby('distance_support_stratum')]).to_csv(O/'tables/calibration_support_comparison.csv',index=False)
pd.DataFrame([dict(distance_category=k,requests=len(x),floor_increased=int(x.ceiling_increased.sum()),floor_increased_percent=100*float(x.ceiling_increased.mean()),acceptance_changes=int(x.acceptance_changed_by_floor.sum()),pricing_fallback_requests=int(x.is_fallback.sum())) for k,x in r.groupby('distance_category')]).to_csv(O/'tables/floor_invariance.csv',index=False)

r.groupby(['distance_category','dispatch_outcome','no_available_idle_vehicle']).agg(requests=('request_id','size'),price_ineligible_candidates=('driver_price_ineligible_count','sum'),EV_ineligible_candidates=('ev_constraint_count','sum'),revenue=('reward_contribution','sum')).to_csv(O/'tables/driver_rejection_analysis.csv')
s[['episode','slot','contexts','zero_request_contexts','zero_reward_contexts','realized_zero_dispatch_contexts','positive_reward_contexts','rejected_request_contexts','unmatched_contexts','replay_size','evicted','age_quantiles','minibatch_positive_rewards','optimizer_updates','loss_mean','gradient_mean','epsilon_after']].to_csv(O/'tables/replay_efficiency_summary.csv',index=False)
# Comparable slot outcomes and distributions.
slotcomparison=pd.DataFrame([dict(experiment=name,episode=e,slot=t,**summary(x)) for name,a in [('Previous',bs),('Revised',r)] for (e,t),x in a.groupby(['episode','slot'])]);slotcomparison.to_csv(O/'tables/slot_comparison.csv',index=False)
q=pd.DataFrame([dict(experiment=name,field=f,**{f'P{p}':float(x) for p,x in zip([0,1,25,50,75,99,100],a[f].quantile([0,.01,.25,.5,.75,.99,1]))}) for name,a in [('Previous',bs),('Revised',r)] for f in ['P_offer','P_bounded','epsilon']]);q.to_csv(O/'tables/distribution_summary.csv',index=False)
plt.rcParams.update({'font.size':10,'figure.dpi':150})
f,axes=plt.subplots(1,3,figsize=(12,3.5))
for ax,field,title in zip(axes,['loss_mean','epsilon_after','positive_reward_contexts'],['Mean squared-Bellman loss','Exploration probability','Positive-reward contexts']):ax.plot(range(1,33),s[field]);ax.set_title(title);ax.set_xlabel('Completed slot');ax.grid(alpha=.2)
f.suptitle('Two-episode development training — not convergence evidence');f.tight_layout();f.savefig(O/'figures/06_training_progression.png');plt.close(f)
f,axes=plt.subplots(1,2,figsize=(9,3.5))
for name,a in slotcomparison.groupby('experiment'):
 axes[0].plot(range(1,33),a.acceptance_rate,label=name);axes[1].plot(range(1,33),a.revenue,label=name)
axes[0].set_ylabel('Acceptance fraction');axes[1].set_ylabel('Gross dispatch revenue (USD)')
for ax in axes:ax.set_xlabel('Chronological slot');ax.legend();ax.grid(alpha=.2)
f.tight_layout();f.savefig(O/'figures/08_comparison.png');plt.close(f)
f,axes=plt.subplots(1,2,figsize=(9,3.5))
for name,a in distance.groupby('experiment'):
 axes[0].plot(a.distance_category,a.acceptance_rate,marker='o',label=name);axes[1].plot(a.distance_category,a.successful_dispatch_rate,marker='o',label=name)
for ax in axes:
 ax.set_xlabel('Trip distance (km)');ax.set_xticks(range(7),['[0,2)','[2,5)','[5,10)','[10,20)','[20,45)','[45,75]','>75'],rotation=25);ax.legend();ax.grid(alpha=.2)
axes[0].set_ylabel('Acceptance fraction');axes[1].set_ylabel('Successful-dispatch fraction');f.tight_layout();f.savefig(O/'figures/04_distance_comparison.png');plt.close(f)
inv=pd.read_csv(P/'tables/master_document3_inventory.csv');inv['status']='COMPLETE_EXISTING_EVIDENCE'
for i,fig,tab,desc in [(4,'04_distance_comparison.png','distance_wise_comparison.csv','Previous/revised acceptance and dispatch'),(6,'06_training_progression.png','replay_efficiency_summary.csv','Two-episode progression, not convergence'),(8,'08_comparison.png','previous_vs_revised_comparison.csv','Comparative development outcomes')]:
 ix=inv.document_item.eq(i);inv.loc[ix,['figure','table','deliverable','status']]=[fig,tab,desc,'COMPLETE_NEW_RECORDED_RESULTS']
inv.to_csv(O/'tables/master_document3_results_inventory.csv',index=False)
# No copying of original empirical tensors or figures.
figlinks='\n'.join(f'- [{row.deliverable}]({"figures/" if row.status.startswith("COMPLETE_NEW") else "../figures/"}{row.figure})' for row in inv.itertuples())
res=summary(r)
(O/'README.md').write_text(f'''# Revised Master Document 3: two-episode comparison

Completed exactly 32 slots on March 1, 2026, 00:00–16:00 New York (05:00–21:00 UTC), split into consecutive 8-hour episodes. No protected-period access or Episode 3. These are comparative development results, not converged-policy or causal-effect evidence.

## Results

{json.dumps(res,indent=2)}

The previous run had 18,218 accepted, 14,834 assigned and USD 326,987.196945 revenue on the same 68,845 ordered requests. Multiple methodology components changed; differences cannot be attributed solely to DQN learning.

## Contracts and corrections

Fresh 18→64→64→7 pricing, Adam 0.001, gamma 0.99, batch 64, replay 100,000, warm-up 1,000, tau 0.005, eight updates/slot. Epsilon is max(0.1, 1−0.005 floor(updates/10)). Routing is fresh online equal-client NONPRIVATE FedAvg. Fleet: 5,000, including 500 EVs. Cross-episode physical resets retain learners, optimizers, replay, memories and RNG streams.

Version-aware reset uses all 23,818 three-part OD-distance contexts and the existing 18-feature builder. Checkpoint restoration uses OnlineHierarchy.restore for online provenance and rejects incompatible contracts. Replay accounting is cumulative across episodes; terminal transitions have no bootstrap.

Sensitivity, floors, seven offers and P1–P99 masks remain as [approved](../implementation_validation_v1/README.md). Floors are observed empirical minima, not economically validated prices. TLC source distance is an experimental quote-distance proxy. Weather availability remains an assumed 120-minute persistence protocol. Development-informed methodology is not independent final model-selection evidence.

## Evidence

- [Passenger-level CSV](data/two_episode_passenger_acceptance_details.csv)
- [32-slot summary](tables/two_episode_slot_summary.csv)
- [Overall and episode comparison](tables/previous_vs_revised_comparison.csv)
- [Distance comparison](tables/distance_wise_comparison.csv)
- [Fallback outcomes](tables/sensitivity_fallback_analysis.csv)
- [Driver diagnostics](tables/driver_rejection_analysis.csv)
- [Replay diagnostics](tables/replay_efficiency_summary.csv)
- [Recovery validation](recovery_validation.json)
- [Configuration and fingerprints](configuration.json)
- [Focused tests](tests_final.log)
- [Data dictionary](data/README.md)

## Eight review categories

{figlinks}

## Reproduction

Run `python -B scripts/run_distance_two_episode.py` only in a fresh authorized output location; it rejects existing metrics. Reporting: `PYTHONPATH=. python -B scripts/report_distance_two_episode.py`. Original blocked evidence and prior experiments are preserved.

No further training is authorized by this package. Next: review the comparative outcomes and freeze an evaluation protocol before additional training or protected evaluation.
''')
(O/'data/README.md').write_text('''# Recorded passenger evidence

One row per eligible original request, in chronological replay order. `episode`, `slot_index`: one-based. `request_id` and `source_trip_id`: stable source identity. `source_pickup`, `source_dropoff`, `slot`: UTC timestamps. `source_file_month`, `source_prepared_row`: source row coordinates. `origin_grid`, `destination_grid`: true-3-km grid IDs. `L`, `L_base`: km; `original_distance_miles`: TLC miles. `observed_fare`: original USD fare. `P_base`, `P_offer`, `P_raw`, `P_max`/`P_bounded`, `observed_valid_Pmin`, `offer_lower`, `offer_upper`, `reward_contribution`: USD. `epsilon`: sampled dimensionless elasticity; `factor`: dimensionless pricing factor; `selected_action`: zero-based index, null if unsupported above 75 km. `valid_action_mask`: seven booleans. `distance_category`: zero-based approved band, 6 above 75 km. `accepted`: passenger threshold outcome; `dispatch_outcome`: assigned/unmatched/rejected. `is_fallback`: unsupported pricing context. `fallback_level`, `sensitivity_condition`: recorded sampler fallback/group identifiers. `driver_price_ineligible_count`, `ev_constraint_count`, `eligible_candidate_count`: aggregate candidates, not private preference values; failure counts can overlap. `no_available_idle_vehicle`, `waiting_time_expiry`: diagnostic flags, not causal estimates. `ceiling_increased`, `acceptance_changed_by_floor`: floor diagnostics. Other fields retain runtime provenance labels. Source identity and order match the original run slot hashes; no request-level values were resampled for reporting.

Missing unsupported offer bounds/floor/action stay null. Above-75-km offers use the documented reference fallback. Unassigned reward is zero. Raw and bounded ceilings are both retained. Per-slot files are original incremental exports; the consolidated CSV concatenates them without changing sampled values.
''')
write=lambda p,x:(O/p).write_text(json.dumps(x,indent=2)+'\n')
write('report_validation.json',dict(requests=len(r),ordered_identity_match=True,revenue_reconciles=True,acceptance_formula=True,offer_formula=True,training_status=status,files={str(p.relative_to(O)):hashlib.sha256(p.read_bytes()).hexdigest() for p in O.rglob('*') if p.is_file() and p.name!='report_validation.json'}))
print(json.dumps(res))
