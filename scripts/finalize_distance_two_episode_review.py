"""Finalize recorded MD3 comparison; no model loading, inference or simulation."""
from pathlib import Path
import json,mmap,collections,re,hashlib,ast,shutil
import pandas as pd,numpy as np
O=Path('results_v2/publication/meeting_review_03/two_episode_comparison_v3')
M=Path('models/pricing_dqn/md3_distance_two_episode_seed42_v2')
a=pd.read_csv(O/'data/two_episode_passenger_acceptance_details.csv');s=pd.read_csv(O/'tables/two_episode_slot_summary.csv');comp=pd.read_csv(O/'tables/previous_vs_revised_comparison.csv')
status=json.loads((O/'status.json').read_text());assert status['status']=='COMPLETE'
# Extract small recorded JSON values without loading model weights or entire checkpoints.
charging=[]
for ep,role in [(1,'milestone'),(2,'latest')]:
 with (M/role/'runtime.json').open('rb') as f,mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as mm:
  values={}
  for k in ['charging_events','vehicle_station']:
   key=('["'+k+'", ').encode();i=mm.find(key);assert i>=0
   values[k],_=json.JSONDecoder().raw_decode(mm[i+len(key):i+len(key)+1000000].decode())
  counts=dict(collections.Counter(dict(x['items'])['event'] for x in values['charging_events']['items']))
  assert set(counts)<={'charging_travel','charging','charging_queue'}
  admissions=counts.get('charging',0)+counts.get('charging_queue',0);remaining=len(values['vehicle_station']['items'])
  assert admissions>=remaining
  charging.append(dict(episode=ep,travel_events=counts.get('charging_travel',0),admissions=admissions,remaining_active_or_queued=remaining,completed_cycles=admissions-remaining))
(O/'charging_validation.json').write_text(json.dumps(dict(episodes=charging,basis='Empty episode-start infrastructure; every station admission is recorded; stations.py removes vehicle_station entries only on completion; no within-episode reset.'),indent=2)+'\n')
prev=comp[(comp.experiment=='Previous')&(comp.scope=='overall')].iloc[0];new=comp[(comp.experiment=='Revised')&(comp.scope=='overall')].iloc[0]
u=a[a.accepted & a.dispatch_outcome.eq('ACCEPTED_BUT_UNMATCHED')]
positive_batches=[v for row in s.minibatch_positive_rewards for v in ast.literal_eval(row)]
summary=dict(requests=len(a),source_order_identical=True,assigned_change=int(new.assigned-prev.assigned),accepted_change=int(new.accepted-prev.accepted),revenue_change=float(new.revenue-prev.revenue),revenue_change_percent=float(100*(new.revenue/prev.revenue-1)),floor_increased_N=int(a.ceiling_increased.sum()),floor_increased_percent=float(100*a.ceiling_increased.mean()),floor_acceptance_changes=int(a.acceptance_changed_by_floor.sum()),pricing_fallback_N=int(a.is_fallback.sum()),pricing_fallback_revenue=float(a.loc[a.is_fallback,'reward_contribution'].sum()),unmatched_N=len(u),unmatched_no_idle=int(u.no_available_idle_vehicle.sum()),unmatched_price_gate_present=int((u.driver_price_ineligible_count>0).sum()),unmatched_EV_gate_present=int((u.ev_constraint_count>0).sum()),zero_request_transition_percent=float(100*s.zero_request_contexts.sum()/s.contexts.sum()),zero_reward_transition_percent=float(100*s.zero_reward_contexts.sum()/s.contexts.sum()),minibatch_mean_positive_reward=float(np.mean(positive_batches)),empty_reward_minibatches=int(sum(x==0 for x in positive_batches)),total_minibatches=len(positive_batches),generated_transitions=int(s.contexts.sum()),final_replay=int(s.replay_size.iloc[-1]),evicted=int(s.evicted.iloc[-1]),peak_RSS_bytes=int(s.RSS_bytes.max()),free_disk_bytes=shutil.disk_usage('.').free,completed_charging_cycles=sum(x['completed_cycles'] for x in charging),reposition_cost_total=None,reposition_cost_limitation='No standalone total persisted; not inferred from utility labels or revenue.')
(O/'research_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
# Human-readable comparison; preserve all numerical values in supporting CSVs.
table='| Measure | Previous | Revised |\n|---|---:|---:|\n'
for label,key in [('Eligible requests','requests'),('Accepted','accepted'),('Rejected','rejected'),('Assigned','assigned'),('Accepted-unmatched','accepted_unmatched'),('Gross dispatch revenue (USD)','revenue')]:
 table+=f'| {label} | {prev[key]:,.2f}' if key=='revenue' else f'| {label} | {prev[key]:,.0f}'
 table+=f' | {new[key]:,.2f} |\n' if key=='revenue' else f' | {new[key]:,.0f} |\n'
p=O/'README.md';text=p.read_text();start=text.index('## Results');end=text.index('## Contracts')
text=text[:start]+'## Results\n\n'+table+'\n'+text[end:]
marker='## Interpretation and validation details'
text=text.split(marker)[0]+f'''{marker}

Revenue increased {summary['revenue_change_percent']:.2f}% and assignments increased by {summary['assigned_change']:,}; acceptance fell by 46 requests (0.067 percentage points). The result is not a uniform distance-wise improvement: 2–5 km acceptance fell from 16.55% to 6.23%, while below-2-km and 5–10-km acceptance increased. The 45–75-km and above-75-km strata contain only 29 and 3 requests respectively.

Of the 2,447 additional assignments, 2,179 (89.05%) occurred below 1.5 km, where sensitivity uses the existing fallback. Within the supported distance interval, revenue rose by USD 49,334.69, accounting for 77.41% of the total revenue increase. See [matched support strata](tables/calibration_support_comparison.csv); this separates distance support from weather/time pooling. Pricing fallback affected 114 requests and contributed USD 2,895.08. [Fallback analysis](tables/sensitivity_fallback_analysis.csv) retains the distinct sampler conditions.

The observed floors raised 2,634 ceilings (3.825986%) and changed zero acceptance outcomes, including pricing fallbacks. [Floor diagnostics](tables/floor_invariance.csv). Among 891 accepted-unmatched requests, 21 had no available idle candidate; 870 had price-ineligible candidates; none had an EV-constraint candidate failure. Candidate counts are not mutually exclusive causal effects. [Driver diagnostics](tables/driver_rejection_analysis.csv).

Replay generated 762,176 transitions; 100,000 remained and 662,176 were evicted. {summary['zero_request_transition_percent']:.4f}% had no requests and {summary['zero_reward_transition_percent']:.4f}% had zero reward. Actual minibatches averaged {summary['minibatch_mean_positive_reward']:.6f} positive-reward transitions out of 64; {summary['empty_reward_minibatches']} of 256 batches had none. This is strong evidence of sparse useful reward exposure, not authorization to change replay. Final epsilon 0.875 means the run remains highly exploratory; loss curves do not establish convergence.

25 focused and 22 historical regression tests passed. Real cross-episode reset and one next-slot continuation matched exactly, including weights, optimizers, replay, sampler/environment/global RNG, routing memories and physical outcomes. The first dtype-failed attempt is [preserved](../two_episode_comparison_v2/README.md); its failure occurred before a pricing optimizer update. The retry casts masked targets to the float32 Q dtype without changing the half-squared Bellman objective.

Fleet size stayed 5,000, with 500 EVs. Energy, arrival and routing guards remained enabled. Recorded charging comprised five navigation events, one admission, zero completed cycles, and one active/queued vehicle at the final boundary. [Charging accounting](charging_validation.json). Episode 1 reset censored 188 passenger commitments and one charging-navigation mission under the preserved physical-reset protocol. Gross revenue is recognized at assignment, not trip completion. Repositioning mechanics and the 0.25-normalized-distance cost are unchanged, but no standalone cost total was persisted; that numerical comparison is unavailable.

Recorded successful-run orchestration time was {status['seconds']/60:.2f} minutes, including bounded recovery and checkpointing, excluding startup and the failed attempt. Peak recorded RSS was {summary['peak_RSS_bytes']/1024**3:.2f} GiB. The two retained checkpoint generations occupy {status['checkpoint_bytes']/1024**3:.2f} GiB; no permanent per-slot checkpoints accumulated. [Final checkpoint](../../../../../../models/pricing_dqn/md3_distance_two_episode_seed42_v2/latest/manifest.json).

[Restricted action-mask figure](../implementation_validation_v1/action_mask_comparison.png) supplements training progression. [Distance distribution statistics](tables/distance_distributions.csv) and [slot comparisons](tables/slot_comparison.csv) provide the numerical detail. No CNN retraining, distribution refitting, additional episode or protected final evaluation occurred.
'''
# six parent hops would leave repository; use correct five levels from this directory.
text=text.replace('../../../../../../models/','../../../../models/')
p.write_text(text)
# Every exported column receives an explicit type/unit entry.
units={k:'USD' for k in ['P_offer','P_raw','P_max','P_base','P_bounded','observed_valid_Pmin','offer_lower','offer_upper','observed_fare','reward_contribution']}
units.update(L='km',L_base='km',original_distance_miles='miles',trip_duration_minutes='minutes',epsilon='dimensionless',factor='dimensionless')
descriptions={'slot':'UTC slot start','source_pickup':'Original pickup timestamp, UTC','source_dropoff':'Original drop-off timestamp, UTC','request_id':'Stable month/row-derived source identity','source_trip_id':'Same stable source identity','source_file_month':'Original source month','source_prepared_row':'Original prepared source row','od_context':'(origin, destination, distance category)','valid_action_mask':'Seven Boolean entries in configured action order; Python-list CSV representation','selected_action':'Zero-based action index; null for above-support reference offer','T_group':'Recorded T1–T4 local time group','sensitivity_condition':'Recorded conditional empirical sampling pool','fallback_level':'Recorded sampling condition/fallback label','calibration_distance_supported':'Distance belongs to the calibrated interval','is_fallback':'Pricing context absent from January context support','fallback_contract':'Recorded pricing fallback contract, null otherwise','fallback_sampler_version':'Recorded fallback sampler identity, null otherwise','family':'Recorded sampling family','sensitivity_version':'Versioned calibration contract','sensitivity_hash':'Recorded calibration fingerprint','weather_code':'Original weather code used by the simulated passenger sampler','distance_category':'0..5 approved bands; 6 above 75 km','reason':'Recorded passenger threshold decision explanation','reward_contract':'Successful-dispatch reward contract','demand_protocol':'Historical replay protocol','dispatch_outcome':'Passenger rejection, assigned or accepted-unmatched','observed_valid_Pmin':'Observed empirical minimum floor; not an economic minimum','P_raw':'Raw recorded passenger ceiling','P_max':'Alias of bounded passenger ceiling','P_bounded':'Bounded ceiling; max(raw, observed floor) within fare support','P_offer':'Recorded offered fare','P_base':'Common base price','L_base':'Common reference distance','L':'TLC distance converted to kilometres','observed_fare':'Original TLC fare','episode':'One-based episode','slot_index':'One-based slot within episode','ceiling_increased':'Floor raised raw ceiling','acceptance_changed_by_floor':'Bounded versus raw acceptance differs','passenger_price_rejection':'Recorded passenger price-rejection flag','no_available_idle_vehicle':'No idle local dispatch candidate','driver_price_ineligible_count':'Count of price-ineligible candidates; not private preference values','ev_constraint_count':'Count of EV-ineligible candidates; can overlap price failures','eligible_candidate_count':'Count of eligible local candidates','waiting_time_expiry':'Recorded expiry flag; runner has no new wait-expiry branch','accepted':'Passenger threshold accepted','assigned':'Successful assignment indicator','rejected':'Complement of accepted','accepted_unmatched':'Accepted without assignment','origin_grid':'Origin grid ID','destination_grid':'Destination grid ID','epsilon':'Original sampled positive elasticity','factor':'Selected pricing multiplier','reward_contribution':'Offered fare if assigned, zero otherwise','original_distance_miles':'Original TLC trip-distance value','trip_duration_minutes':'Historical elapsed trip duration','offer_lower':'Calibration P1 offer boundary','offer_upper':'Calibration P99 offer boundary'}
assert set(a.columns)<=set(descriptions),set(a.columns)-set(descriptions)
lines=['\n## Column dictionary\n','| Column | Unit/type | Meaning |','|---|---|---|']
for c in a.columns:lines.append(f'| `{c}` | {units.get(c,str(a[c].dtype))} | {descriptions[c]} |')
p=O/'data/README.md';p.write_text(p.read_text().split('## Column dictionary')[0]+'\n'.join(lines)+'\n')
# Update only current status; prior research sections remain.
p=Path('README.md');t=p.read_text();first=t.index('The revised');last=t.index('[Master Document 3 empirical review]',first)
t=t[:first]+'''The revised Master Document 3 two-episode comparison is **complete**: 32 slots, 68,845 matched requests, 18,172 accepted, 17,281 assigned and USD 390,721.18 gross dispatch revenue. This is 2,447 more assignments and 19.49% more revenue than the prior experiment, with 46 fewer acceptances. [Full review package](results_v2/publication/meeting_review_03/two_episode_comparison_v3/README.md) · [Passenger CSV](results_v2/publication/meeting_review_03/two_episode_comparison_v3/data/two_episode_passenger_acceptance_details.csv) · [Comparison table](results_v2/publication/meeting_review_03/two_episode_comparison_v3/tables/previous_vs_revised_comparison.csv) · [Eight-item inventory](results_v2/publication/meeting_review_03/two_episode_comparison_v3/tables/master_document3_results_inventory.csv).

The version-aware reset/restoration corrections passed 25 focused and 22 historical tests plus exact real cross-episode recovery. The dtype-failed first attempt and original blocked preflight are preserved. Final training used 256 pricing updates, 149,338 local routing updates and 32 NONPRIVATE FedAvg rounds; epsilon ended at 0.875. Most additional assignments occurred below 1.5 km under sensitivity fallback, while most revenue gain occurred within distance support. No convergence or causal improvement is claimed. Repositioning-cost totals were not recorded and remain unavailable. No Episode 3 or protected evaluation was run.

![Previous versus revised development outcomes](results_v2/publication/meeting_review_03/two_episode_comparison_v3/figures/08_comparison.png)

![Two-episode training progression](results_v2/publication/meeting_review_03/two_episode_comparison_v3/figures/06_training_progression.png)'''+ '\n\n' + t[last:]
t=t.replace('The separately authorized revised two-episode experiment is now underway; no 35-episode continuation has been launched.','The separately authorized revised two-episode experiment is complete; no 35-episode continuation has been launched.');p.write_text(t)
print(json.dumps(summary,indent=2))
