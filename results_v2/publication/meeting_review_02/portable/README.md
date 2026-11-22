# Master Document 2 — portable meeting package

## Complete Episode 1 / Slot 1 data

- [Download all 4,493 original source requests, including 59 exclusions](data/episode_01_slot_01_all_source_requests.csv).
- [Download all 4,434 recorded eligible passenger diagnostics](data/episode_01_slot_01_passenger_diagnostics.csv).
- [Data dictionary, provenance and validation](data/README.md).


[Word meeting report](Master_Document_2_Meeting_Report.docx) · [Original meeting specification](support/MASTER%20DOCUMENT2.docx)

**Validation status:** Content and relative-file links are checked; DOCX page rendering and visual page QA remain **blocked**, not passed. LibreOffice and the renderer’s pdf2image dependency are unavailable, and two native Microsoft Word PDF-export attempts timed out. See [package validation](package_validation.json).

Extract the entire ZIP before opening Word so relative CSV links resolve. The report contains eight figures and six concise table summaries; complete Tables A–F and supporting CSVs remain in `tables/`. No repository checkout is required. Original provenance identifies repository source locations for traceability; those strings are historical identifiers, not required external dependencies.


## 1. Executive summary and priority graphs

Authoritative [MASTER DOCUMENT2 text](analysis/master_document2_text.txt) was extracted from `notebooks/plan/masterdocument/MASTER DOCUMENT2.docx`, SHA256 `904925bc92d198762b6f43136445bde22e23fc7f1f8e2e6bc8ea6f86a361077d`. This is the new meeting specification; MASTER DOCUMENT1 is not substituted. The [supplied task](analysis/meeting_requirements.txt) adds explicit evidence-preservation constraints.

Episode 1 / slot 1 has **4,493 source rows, 59 excluded and 4,434 eligible requests**. **1,306 accepted (29.4542%)**, **3,128 rejected (70.5458%)**, **692 assigned**, **614 accepted-unmatched**, and **3,742 unserved**. Revenue is **USD 15727.604198442390**. All recorded passenger decisions reconcile. This is training-time exploratory evidence, not a policy evaluation.

Priority graphs 1–7:

![01 Recorded offered price versus raw RHS](figures/01_price_offer_vs_rhs.png)

![02 Runtime elasticity by actual trip distance](figures/02_elasticity_by_distance.png)

![03 Runtime versus historical bin elasticity](figures/03_mean_elasticity_by_distance.png)

![04 Historical weather/time pools](figures/04_elasticity_weather_time.png)

![05 Relative distance versus factor](figures/05_distance_adjustment_vs_factor.png)

![06 Distance-band passenger outcomes](figures/06_acceptance_by_distance.png)

**Graph 07 unavailable:** original first-slot idle-supply snapshot was not retained in the inspected authoritative reports/audits. See [Table C](tables/table_c_grid_supply_demand.csv) and [precise missing inputs for graphs 07 and 10](analysis/unavailable_graphs.md). No synthetic balance heatmap is supplied.

## 2. Experiment and source population

Run: `2026-11-20_multi_episode_orchestration`; episode and slot numbering are one-based. Slot: **2026-03-01 05:00–05:30 UTC = 00:00–00:30 America/New_York (EST)**. Fleet: 5,000 vehicles, 500 EVs and 4,500 non-EVs; seed 42. Chronology and counts match the [run report](support/results_v2/pricing_dqn/2026-11-20_multi_episode_orchestration/README.md), [frozen configuration](support/results_v2/pricing_dqn/2026-11-20_multi_episode_orchestration/frozen_configuration.json), and [request reconciliation](support/results_v2/pricing_dqn/2026-11-20_multi_episode_orchestration/episode1_request_reconciliation.json).

The existing 68,845-row exact export is filtered without sorting or resampling. First-slot passenger and OD audits are read directly from the Episode1 terminal checkpoint; its runtime hash matches its original manifest. No checkpoint is loaded into a simulator. [Provenance](provenance.json) lists input hashes. Contracts: `FEASIBLE_OD_PRICING_V1`, `SUCCESSFUL_DISPATCH_REWARD_V1`, `HISTORICAL_REQUEST_REPLAY_V1`, and `JAN_FEB_REQUEST_WEIGHTED_BINNED_SENSITIVITY_V1`. Pricing still uses the causal-assumption January historical-average demand baseline, not the CNN.

## 3. First-slot passenger acceptance

[Table A](tables/table_a_first_slot_passengers.csv) contains all 4,434 eligible requests in original order. Source NYC fare comes from recorded `observed_fare`, joined by the identical ordered request ID—not from offered fare. No source-fare values are missing. Pickup timestamp is the historical request-arrival proxy. Distance is the actual acceptance input: TLC miles converted by 1.609344. The source-distance equivalent is retained; OD-matrix distance did not enter this calculation.

Mean distance is 5.176048 km; median 3.524463 km. Mean sampled elasticity is 2.193790; population SD 1.510344. [Distribution summary](tables/first_slot_distribution_summary.csv) gives quantiles; its `std` row uses N−1, whereas Table B explicitly uses population SD.

## 4. Offered price versus RHS

`Poffer = factor × Pbase`. `Pmax = Pbase + (Pbase / epsilon) × ((L − Lbase) / Lbase)`. Acceptance is `Poffer <= Pmax`, with no minimum-price clamp. Pbase = **22.354198442390455 USD**; Lbase = **4.616983790655043 km**. Recorded offers and RHS values reconcile numerically for every passenger. Negative raw ceilings remain recorded and are not clipped.

Mean offered price is **46.428038 USD** and population price variance is **872.132217 USD²**. Across all requests, mean rejection margin is 22.166860 USD and median 23.472550 USD. Among rejected passengers only, mean margin is **39.340241 USD**, median **42.553697 USD**, P10 **6.270122**, P90 **69.989421**, P99 **91.521730 USD**. [Rejected-margin table](tables/rejected_margin_summary.csv) uses N=3,128.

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

[Table D](tables/table_d_dispatch_funnel.csv) distinguishes observed outcomes from unobserved stages. Assignment rate is **15.6067% of eligible** or **52.9862% of accepted**. Unserved is rejected plus accepted-unmatched, not passenger rejection alone.

The active [dispatch implementation](support/src/dispatch/dispatch.py) searches idle vehicles in the same grid, then direct neighbours, selecting the lowest vehicle ID after EV energy/reserve and `offered_fare >= driver_minimum_price` gates. The [OD runtime](support/src/simulation/od_pricing_runtime.py) passes persisted driver minimum prices under `DISPATCH_MODEL_LEGACY`. Explicit utility contention is a separate branch and is not used here. Per-request counts of price-eligible drivers and explicit driver acceptance are **NOT OBSERVED**. Successful assignment proves a passing selected candidate, but does not reveal the number of other eligible vehicles. No private driver preferences are exported.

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

[Graph inventory](analysis/graph_inventory.csv), [source provenance](provenance.json), [summary](analysis/summary.json), [additional moments](analysis/additional_metrics.json), [export builder](support/scripts/build_meeting_review_02.py). No training, simulation replay, new elasticity draws, protected-period access or checkpoint mutation. Eight requested graphs are produced; two evidence gaps remain explicit. The repository root README (repository navigation; not required by this portable package) remains the authoritative navigation point.
