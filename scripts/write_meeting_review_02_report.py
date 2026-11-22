from pathlib import Path
import json,hashlib
import pandas as pd,numpy as np
from shapely import wkb
R=Path(__file__).resolve().parents[1];O=R/'results_v2/publication/meeting_review_02';T=O/'tables';A=O/'analysis';p=O/'provenance.json';v=json.loads(p.read_text());master=R/'notebooks/plan/masterdocument/MASTER DOCUMENT2.docx';v['meeting_specification']=str(master.relative_to(R));v['master_document2_sha256']=hashlib.sha256(master.read_bytes()).hexdigest();v['source_sha256'][str(master.relative_to(R))]=v['master_document2_sha256']
gpath=R/'data/processed/grid_lookup.parquet';v['source_sha256'][str(gpath.relative_to(R))]=hashlib.sha256(gpath.read_bytes()).hexdigest();g=pd.read_parquet(gpath);g=g[g.ValidMask.astype(bool)];c=pd.read_csv(T/'table_c_grid_supply_demand.csv');c=c.merge(g[['GridID','CentroidX','CentroidY','geometry']],on='GridID',validate='one_to_one');c['geometry_wkt']=c.geometry.map(lambda x:wkb.loads(x).wkt);c['geometry_crs']='EPSG:32118';c.drop(columns='geometry').to_csv(T/'table_c_grid_supply_demand.csv',index=False,na_rep='NA')
f=pd.read_csv(T/'table_f_od_actions.csv');f.insert(0,'episode_id',1);f.insert(1,'slot_index',1);f.insert(2,'slot_start_utc','2026-03-01T05:00:00Z');f.to_csv(T/'table_f_od_actions.csv',index=False,na_rep='NA')
a=pd.read_csv(T/'table_a_first_slot_passengers.csv');b=pd.read_csv(T/'table_b_distance_elasticity.csv');e=pd.read_csv(T/'table_e_destination_popularity.csv');s=json.loads((A/'summary.json').read_text());fac=pd.read_csv(T/'pricing_factor_summary.csv');glob=e.groupby('destination_grid').historical_count.sum().sort_values(ascending=False)
shares=pd.DataFrame({'top_k':[1,10,20,40,100],'global_request_share':[glob.iloc[:k].sum()/glob.sum() for k in [1,10,20,40,100]]});shares.to_csv(T/'destination_concentration.csv',index=False)
metrics={'offer_mean_usd':a.offered_price_usd.mean(),'offer_population_variance_usd2':a.offered_price_usd.var(ddof=0),'sampled_epsilon_mean':a.sampled_elasticity.mean(),'sampled_epsilon_population_sd':a.sampled_elasticity.std(ddof=0),'accepted_percentage':100*a.accepted.mean(),'rejected_percentage':100*a.rejected.mean(),'assigned_percentage_of_eligible':100*a.assigned.mean(),'assigned_percentage_of_accepted':100*a.assigned.sum()/a.accepted.sum(),'unserved':int((~a.assigned).sum()),'driver_price_eligible_count':None,'explicit_driver_acceptance':None,'observed_passenger_wait_minutes':None}
(A/'additional_metrics.json').write_text(json.dumps(metrics,indent=2)+'\n')
questions=[('Distance conditioning','Do calibration-bin trends justify conditioning individual draws on distance?','No monotonic runtime trend; current draws independent of own distance. Bin estimates are aggregate estimands; distant bins sparse.'),('Distance-pricing adjustment','What exact counterfactual equation, if any, should be tested?','Distance currently changes raw RHS, not the selected factor. No scaling value or universal 1.3–1.4 bound approved.'),('Seven actions','Should a bounded alternate action-spacing comparison be approved?','First-slot epsilon is 1.0; high-factor rejection does not establish a learned optimum.'),('Two-hop information','Should first-slot supply snapshots be retained before evaluating two-hop information?','Supply baseline absent; no justified hop-insufficiency conclusion.'),('Destination popularity','Is an empirical conditional distribution preferable to a formally evaluated Zipf approximation?','January probabilities normalize; global rank skew alone does not justify universal Zipf. Top-K experiments remain proposals.'),('Driver model','Does deterministic minimum-price eligibility meet the approved driver formulation, or is explicit utility contention required?','Active path is legacy deterministic selection, not explicit driver acceptance. Keep eligibility, contention and assignment distinct.'),('Before more training','Which bounded diagnostic change should precede continuation?','Review acceptance/action evidence and authorize first-slot supply/candidate/wait logging if needed; no training launched.')]
pd.DataFrame(questions,columns=['topic','review_question','evidence_and_limitation']).to_csv(A/'meeting_decisions.csv',index=False)
readme=f'''# Master Document 2 — first-slot meeting evidence

## 1. Executive summary and priority graphs

Authoritative [MASTER DOCUMENT2 text](analysis/master_document2_text.txt) was extracted from `notebooks/plan/masterdocument/MASTER DOCUMENT2.docx`, SHA256 `{v['master_document2_sha256']}`. This is the new meeting specification; MASTER DOCUMENT1 is not substituted. The [supplied task](analysis/meeting_requirements.txt) adds explicit evidence-preservation constraints.

Episode 1 / slot 1 has **4,493 source rows, 59 excluded and 4,434 eligible requests**. **1,306 accepted ({metrics['accepted_percentage']:.4f}%)**, **3,128 rejected ({metrics['rejected_percentage']:.4f}%)**, **692 assigned**, **614 accepted-unmatched**, and **3,742 unserved**. Revenue is **USD {s['revenue']:.12f}**. All recorded passenger decisions reconcile. This is training-time exploratory evidence, not a policy evaluation.

Priority graphs 1–7:

![01 Recorded offered price versus raw RHS](figures/01_price_offer_vs_rhs.png)

![02 Runtime elasticity by actual trip distance](figures/02_elasticity_by_distance.png)

![03 Runtime versus historical bin elasticity](figures/03_mean_elasticity_by_distance.png)

![04 Historical weather/time pools](figures/04_elasticity_weather_time.png)

![05 Relative distance versus factor](figures/05_distance_adjustment_vs_factor.png)

![06 Distance-band passenger outcomes](figures/06_acceptance_by_distance.png)

**Graph 07 unavailable:** original first-slot idle-supply snapshot was not retained in the inspected authoritative reports/audits. See [Table C](tables/table_c_grid_supply_demand.csv) and [precise missing inputs for graphs 07 and 10](analysis/unavailable_graphs.md). No synthetic balance heatmap is supplied.

## 2. Experiment and source population

Run: `2026-11-20_multi_episode_orchestration`; episode and slot numbering are one-based. Slot: **2026-03-01 05:00–05:30 UTC = 00:00–00:30 America/New_York (EST)**. Fleet: 5,000 vehicles, 500 EVs and 4,500 non-EVs; seed 42. Chronology and counts match the [run report](../../pricing_dqn/2026-11-20_multi_episode_orchestration/README.md), [frozen configuration](../../pricing_dqn/2026-11-20_multi_episode_orchestration/frozen_configuration.json), and [request reconciliation](../../pricing_dqn/2026-11-20_multi_episode_orchestration/episode1_request_reconciliation.json).

The existing 68,845-row exact export is filtered without sorting or resampling. First-slot passenger and OD audits are read directly from the Episode1 terminal checkpoint; its runtime hash matches its original manifest. No checkpoint is loaded into a simulator. [Provenance](provenance.json) lists input hashes. Contracts: `FEASIBLE_OD_PRICING_V1`, `SUCCESSFUL_DISPATCH_REWARD_V1`, `HISTORICAL_REQUEST_REPLAY_V1`, and `JAN_FEB_REQUEST_WEIGHTED_BINNED_SENSITIVITY_V1`. Pricing still uses the causal-assumption January historical-average demand baseline, not the CNN.

## 3. First-slot passenger acceptance

[Table A](tables/table_a_first_slot_passengers.csv) contains all 4,434 eligible requests in original order. Source NYC fare comes from recorded `observed_fare`, joined by the identical ordered request ID—not from offered fare. No source-fare values are missing. Pickup timestamp is the historical request-arrival proxy. Distance is the actual acceptance input: TLC miles converted by 1.609344. The source-distance equivalent is retained; OD-matrix distance did not enter this calculation.

Mean distance is {a.trip_distance_km.mean():.6f} km; median {a.trip_distance_km.median():.6f} km. Mean sampled elasticity is {metrics['sampled_epsilon_mean']:.6f}; population SD {metrics['sampled_epsilon_population_sd']:.6f}. [Distribution summary](tables/first_slot_distribution_summary.csv) gives quantiles; its `std` row uses N−1, whereas Table B explicitly uses population SD.

## 4. Offered price versus RHS

`Poffer = factor × Pbase`. `Pmax = Pbase + (Pbase / epsilon) × ((L − Lbase) / Lbase)`. Acceptance is `Poffer <= Pmax`, with no minimum-price clamp. Pbase = **22.354198442390455 USD**; Lbase = **4.616983790655043 km**. Recorded offers and RHS values reconcile numerically for every passenger. Negative raw ceilings remain recorded and are not clipped.

Mean offered price is **{metrics['offer_mean_usd']:.6f} USD** and population price variance is **{metrics['offer_population_variance_usd2']:.6f} USD²**. Across all requests, mean rejection margin is {a.rejection_margin_usd.mean():.6f} USD and median {a.rejection_margin_usd.median():.6f} USD. Among rejected passengers only, mean margin is **39.340241 USD**, median **42.553697 USD**, P10 **6.270122**, P90 **69.989421**, P99 **91.521730 USD**. [Rejected-margin table](tables/rejected_margin_summary.csv) uses N=3,128.

## 5. Distance-wise elasticity results

[Table B](tables/table_b_distance_elasticity.csv) separates **A: runtime sampled passenger draws** from **B: historical calibration-bin estimates**, with [underlying supported bins](tables/table_b_historical_support_bins.csv). Reporting bands are [0,2), [2,5), [5,10), [10,20), [20,40), [40,75], with exactly 75 included. No runtime request lies outside these bands. The last runtime band has only **two requests**.

Runtime band means, ordered by increasing distance, are **2.2355, 2.1969, 2.1703, 2.1695, 2.0184, 1.3741**. They do not increase monotonically. These are randomly sampled values from the same recorded **weather code 5 / T1 / T1_G1** pool, not independent estimates of distance-dependent passenger sensitivity.

Historical analysis uses only January–February calibration estimates already saved. Each 0.5-km bin is one observation unit; its request count is the empirical support weight. Table B reports total request weight, number of bin estimates, and `(sum weights)^2 / sum(weights^2)` as weight-concentration effective bin support, **not an inferential independent sample size**. Historical quantiles use the weighted empirical inverse CDF. Distance assignment uses the estimator's recorded lower-bin representative, not a passenger-specific draw. Only positive finite estimates matching the persisted sampling support are included; counts reconcile per pool. GLOBAL and conditional/fallback pools overlap and must not be summed. The first [0,2) GLOBAL category represents the single retained [1.5,2) bin, not all short historical trips.

Historical GLOBAL weighted band means are 1.3624, 1.4562, 1.9142, 2.4897, 2.4780 and 2.4205: they rise initially and then decline, rather than increasing monotonically. The matching T1_G1 historical means are 1.3796, 1.1513, 3.8455, 2.9977, 2.6414 and 2.1530. These bin-level patterns support a review question, not automatic passenger-distance conditioning. Weather/time plots show supported historical pools, not invented within-slot weather variation. Sparse long-distance evidence and shared references prevent a causal distance interpretation. No calibration, support boundaries or distribution family was changed.

## 6. Distance-adjustment diagnostics

Distance directly adjusts the **RHS** through `(L−Lbase)/Lbase`; it does **not** directly multiply the DQN factor. DQN factors set offered fare through Pbase. Current offers range from 6.60 to 94.70 USD; the separate fallback uses factor 1.0. The [factor summary](tables/pricing_factor_summary.csv) shows rejection rates of **97.96%, 97.64%, 98.03%** at factors **2.922643, 3.579492, 4.236341**, respectively. These are observed associations under epsilon=1.0, not evidence for an optimal universal bound.

No alternate equation or scaling comparison is implemented: a counterfactual equation and parameter set require review. In particular, 1.3–1.4 is not adopted as a bound.

## 7. Grid supply-demand analysis

[Table C](tables/table_c_grid_supply_demand.csv) contains all 142 valid grids, realized eligible demand, the January local-half-hour forecast for this exact target, persisted neighbours, raster coordinates and polygon WKT in EPSG:32118 metres. **Idle supply, balance and surplus/deficit classification are unavailable**, explicitly NA/NOT_OBSERVED. Pre-repositioning and post-repositioning/pre-dispatch snapshots are not interchangeable; neither is recovered from final-episode positions. Realized slot demand and the advance baseline forecast remain separate quantities.

Without that supply snapshot, surplus-to-deficit hop connectivity and one-hop insufficiency cannot be established. Persisted neighbours denote grid-lattice adjacency, not verified road-network connectivity or battery/time feasibility. Graph 07 is blocked, not completed.

## 8. Driver eligibility and dispatch funnel

[Table D](tables/table_d_dispatch_funnel.csv) distinguishes observed outcomes from unobserved stages. Assignment rate is **{metrics['assigned_percentage_of_eligible']:.4f}% of eligible** or **{metrics['assigned_percentage_of_accepted']:.4f}% of accepted**. Unserved is rejected plus accepted-unmatched, not passenger rejection alone.

The active [dispatch implementation](../../../src/dispatch/dispatch.py) searches idle vehicles in the same grid, then direct neighbours, selecting the lowest vehicle ID after EV energy/reserve and `offered_fare >= driver_minimum_price` gates. The [OD runtime](../../../src/simulation/od_pricing_runtime.py) passes persisted driver minimum prices under `DISPATCH_MODEL_LEGACY`. Explicit utility contention is a separate branch and is not used here. Per-request counts of price-eligible drivers and explicit driver acceptance are **NOT OBSERVED**. Successful assignment proves a passing selected candidate, but does not reveal the number of other eligible vehicles. No private driver preferences are exported.

All **614** accepted-unmatched requests occur at the **6.60 USD** action: 934 offers, 872 passenger acceptances, 258 assignments. This concentration is compatible with price and/or availability/energy constraints, but retained records do not identify the causal rejection gate. No reason-specific attribution is invented. Driver-rule consistency is a review question, not asserted full master compliance.

## 9. Destination popularity

[Table E](tables/table_e_destination_popularity.csv) uses **3,616,239 eligible January trips across 9,572 supported OD pairs**. Conditional probabilities normalize within each origin to floating-point tolerance. Local/global ranks use minimum rank for ties. [Origin-specific top destinations](tables/table_e_top_destinations.csv) retains ties, so an origin may have more than five rows. [Concentration](tables/destination_concentration.csv) summarizes global top-K shares.

![08 January destination rank frequency](figures/08_destination_rank_frequency.png)

The empirical conditional distribution is directly available. Global rank-frequency and three highest-volume origin curves are descriptive; a universal Zipf law cannot be inferred from a visually skewed rank plot. No Zipf fit is claimed. A distributional-fit criterion, tail range and origin treatment would need prespecification before comparing a fitted approximation. Top10/20/40/100 destination restrictions remain proposed scalability experiments; this package does not change feasibility support.

## 10. Pricing-action diagnostics

[Table F](tables/table_f_od_actions.csv) includes **9,572 supported OD actions**, including zero-request contexts, plus the one observed fallback OD row. There are **676 nonempty supported contexts**. [Action frequencies](tables/action_selection_frequency.csv) count contexts; [factor outcomes](tables/pricing_factor_summary.csv) count passengers. Do not conflate these denominators.

The saved pre-slot epsilon is **1.0**. The epsilon-greedy implementation necessarily takes the random-exploration branch for the supported OD choices; action indices are recorded in the OD ledger, not inferred from aggregate reward. The fallback is not a DQN action and has a null action index. No learned pricing effectiveness is inferred.

![09 Action selection and passenger acceptance](figures/09_dqn_actions_acceptance.png)

**Graph 10 unavailable:** no compatible observed passenger waiting-time evidence is retained; `wait_time=0` is set mechanically in dispatch. Price moments are reported above, but a waiting-time graph would misrepresent measurement.

## 11. Scientific interpretation

This is one highly exploratory training slot, with actual first-slot state and request mixture. High factors strongly associate with rejection; high acceptance at low fare does not guarantee dispatch or higher revenue. Runtime sensitivity-versus-distance associations are sampling descriptions, whereas historical binned elasticity reflects a different aggregate estimand. No causal willingness-to-pay, optimal pricing or two-hop benefit is established.

## 12. Open methodological decisions

[Seven review questions](analysis/meeting_decisions.csv) cover distance conditioning, an exact possible adjustment equation, action spacing, supply snapshots/two-hop evidence, empirical versus Zipf popularity, driver eligibility versus explicit acceptance, and which diagnostic change should precede further training. These are questions, not frozen decisions. Training remains paused: only two episodes are complete, episodes3–35 pending. CNN remains below baseline; FedAvg NONPRIVATE; full EV/privacy comparisons pending.

## 13. Supporting evidence and reproducibility

[Graph inventory](analysis/graph_inventory.csv), [source provenance](provenance.json), [summary](analysis/summary.json), [additional moments](analysis/additional_metrics.json), [export builder](../../../scripts/build_meeting_review_02.py). No training, simulation replay, new elasticity draws, protected-period access or checkpoint mutation. Eight requested graphs are produced; two evidence gaps remain explicit. The repository [root README](../../../README.md) remains the authoritative navigation point.
'''
# Relative links from meeting folder depth: ../../../ is repository root; pricing_dqn requires ../../pricing_dqn? meeting -> publication -> results_v2: ../../pricing_dqn correct.
(O/'README.md').write_text(readme)
p.write_text(json.dumps(v,indent=2)+'\n')
root=R/'README.md';text=root.read_text();heading='## Master Document 2 — Next Meeting Findings'
section='''## Master Document 2 — Next Meeting Findings

The [meeting package](results_v2/publication/meeting_review_02/README.md) follows the newly supplied MASTER DOCUMENT2 ([verified text](results_v2/publication/meeting_review_02/analysis/master_document2_text.txt)). Episode1/slot1 is March1 00:00–00:30 New York: **4,493 source rows, 4,434 eligible, 1,306 accepted (29.4542%), 3,128 rejected (70.5458%), 692 assigned, 614 accepted-unmatched; revenue 15,727.604198 USD**. Source fares and original draws were recovered without simulation.

Seven investigations: (1) offer/RHS reconciliation; (2) sampled versus historical binned elasticity; (3) distance adjustment versus selected factor; (4) grid supply-demand snapshots; (5) driver eligibility versus dispatch; (6) conditional destination popularity; (7) exploratory DQN actions. All accepted-unmatched requests used the lowest fare, but candidate-level evidence cannot isolate the reason. Runtime draw means do not monotonically increase with distance. Epsilon=1.0 prevents any learned-pricing-effectiveness claim.

Tables: [A passengers](results_v2/publication/meeting_review_02/tables/table_a_first_slot_passengers.csv), [B elasticity](results_v2/publication/meeting_review_02/tables/table_b_distance_elasticity.csv), [C grids—supply unavailable](results_v2/publication/meeting_review_02/tables/table_c_grid_supply_demand.csv), [D funnel](results_v2/publication/meeting_review_02/tables/table_d_dispatch_funnel.csv), [E January destinations](results_v2/publication/meeting_review_02/tables/table_e_destination_popularity.csv), [F OD actions](results_v2/publication/meeting_review_02/tables/table_f_od_actions.csv).

Graphs: [01 offer/RHS](results_v2/publication/meeting_review_02/figures/01_price_offer_vs_rhs.png), [02 elasticity distributions](results_v2/publication/meeting_review_02/figures/02_elasticity_by_distance.png), [03 means/SD](results_v2/publication/meeting_review_02/figures/03_mean_elasticity_by_distance.png), [04 weather/time](results_v2/publication/meeting_review_02/figures/04_elasticity_weather_time.png), [05 distance/factor](results_v2/publication/meeting_review_02/figures/05_distance_adjustment_vs_factor.png), [06 acceptance/distance](results_v2/publication/meeting_review_02/figures/06_acceptance_by_distance.png), [07 supply balance—unavailable](results_v2/publication/meeting_review_02/analysis/unavailable_graphs.md), [08 destination ranks](results_v2/publication/meeting_review_02/figures/08_destination_rank_frequency.png), [09 action diagnostics](results_v2/publication/meeting_review_02/figures/09_dqn_actions_acceptance.png), [10 waiting—unavailable](results_v2/publication/meeting_review_02/analysis/unavailable_graphs.md).

The original first-slot supply snapshot and compatible observed waiting-time evidence are missing; no substitutes are fabricated. [Review questions](results_v2/publication/meeting_review_02/analysis/meeting_decisions.csv) are not approvals to change formulas, actions, distance conditioning, driver semantics or neighbourhood scope. Training is paused; two episodes complete, episodes3–35 pending. CNN underperforms the historical baseline, FedAvg is NONPRIVATE, and full EV/privacy comparisons remain pending.

'''
start=text.find(heading)
if start>=0:
 end=text.index('## Research Figures and Tables Index',start);text=text[:start]+text[end:]
text=text.replace('## Research Figures and Tables Index',section+'## Research Figures and Tables Index');root.write_text(text)
print(metrics);print(shares.to_string(index=False))
