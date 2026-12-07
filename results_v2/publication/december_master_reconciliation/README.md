# December master reconciliation — 6 December 2026

**Decision packet only. No training, simulation, scientific-code change, checkpoint modification or protected-period access.** The governing specification is [FINAL_COMBINED_MASTER_DOCUMENT_NO_CONTENT_OMITTED.docx](../../../notebooks/plan/masterdocument/FINAL_COMBINED_MASTER_DOCUMENT_NO_CONTENT_OMITTED.docx), read in full. It retains the November roadmap and adds December meeting guidance. Illustrative choices and conditional experiments are not promoted to requirements. [Source excerpts](master_source_excerpts.json) use reproducible DOCX paragraph indices; [source hashes](source_provenance.csv) identify the evidence consumed.

## Version reconciliation

The task’s two-episode baseline is a completed **historical** experiment, not the latest execution state. The [original passenger export](../tables/two_episode_passenger_acceptance_details.csv) has 68,845 exposures, a 13-feature OD state, request-weighted binned sensitivity and global destination popularity. The [revised two-episode export](../meeting_review_03/two_episode_comparison_v3/data/two_episode_passenger_acceptance_details.csv) has the same 68,845 episode/request identities, but an 18-feature OD-distance state, distance/weather/time trip-empirical sensitivity, local popularity and masks.

The subsequent [MD3 experiment](../md3_fifty_episode_analysis/README.md) completed **50 episodes, 800 slots, 6,400 pricing updates and 800 NONPRIVATE federation rounds**. Its 2,067,097 eligible exposures include repeats, not that many independent passengers. Convergence remains unestablished. The packet uses all-run saved conditional aggregates and the bounded two-episode request exports; it does not reopen full private checkpoints or regenerate passengers. No 35-episode campaign is restarted.

## Requirements and decisions

[Delta matrix](new_master_delta_matrix.csv), [gap matrix](implementation_gap_matrix.csv) and [decision register](methodological_decisions.csv) contain 20 version-aware entries.

December’s substantive additions are conditional empirical/generated sensitivity validation; distance-aware feasible-price evidence; controlled independent routing using historical NYC prices before adding generated waiting information; idealized feasible-grid coverage versus actual fleet coverage; restricted candidate-utility and individual-transition inspection; slot-start idle-supply matrices; full EWMA trajectories; and integrated state/action/reward/next-state examples.

Already implemented, with limitations: source-trip kilometres in acceptance; successful-dispatch gross rewards; pre-request OD contexts; masked actions and next targets in MD3; UTC transitions; previous-mean MAD EWMA; private utility decisions; next-slot routing probabilities; equal-client online FedAvg; deterministic recovery; explicit causal-weather assumptions. Existing tests and aggregate results do not substitute for every newly requested diagnostic.

**Open definitions:** November’s local routing classifier versus December’s “routing DQN”; binned versus trip-level elasticity estimand; positive-support/tail policy; economics of minimum fares; dispatch decisions versus successful-dispatch frequency; empirical distribution adequacy criteria; decision-time weather availability. Reference values and grouping design retain development-selection lineage. No independent model-selection claim is made.

**Optional:** μ±σ truncation, a particular factor increment, clipping 105 km to 75 km, demand floor 2, moving-average window, Double DQN, distance popularity, multi-hop observations or local/global blending. Source language does not establish their universal values. Multi-hop observation expansion is distinct from changing nine immediate movement actions; saved evidence does not establish one-hop inadequacy.

## Sensitivity evidence

[Statistics](sensitivity_evidence_summary.csv) separate historical proxy estimates from saved model-generated draws. [PMFs](sensitivity_pmfs.csv) use common edges within each comparison. Old proxy quantiles use a request-count-weighted inverse empirical CDF; SD is population SD. These are elasticity proxies from completed trips, **not observed individual willingness to pay**.

The exact historical two-episode calibration is **January–February, 5,457,435 source requests**. Its pooled weighted mean/SD is **1.725916 / 0.426314**, not the 1.715299 / 0.416015 obtained from the earlier January–March15 population. Positive finite bins are sampled by represented request count. Nonpositive/undefined bins remain outside sampling support; pool counts reconcile. Conditioning pools overlap and must not be summed as unique populations.

| Selected old pool | Empirical mean / SD | Saved generated mean / SD |
|---|---:|---:|
| T1_G1 | 2.195867 / 1.508900 | 2.204422 / 1.516674 |
| T2_POOLED | 2.450246 / 2.046087 | 2.439958 / 2.027264 |
| T3_POOLED | 1.739987 / 0.444483 | 1.742581 / 0.444697 |

No draw lies outside its full selected pool’s empirical support. Nevertheless, the old weather/time-only sampler does **not** reproduce distance-conditioned bin distributions. Holding T3 fixed, empirical/generated means are **1.379825/1.738159** at 1.5–2 km and **2.339811/1.743057** at 10–20 km. This is the specified sampler’s lack of distance conditioning, not proof of an RNG or weight-normalization defect. Out-of-distance-support fractions must not be mistaken for violations of the full sampling-pool support. A narrow bin’s zero empirical SD is a bin-estimator property, not homogeneous real customers.

![Historical distance comparison](figures/sensitivity_distance.png)

The revised sampler already adds distance conditioning. Broad-distance empirical/generated means are **1.111527/1.082025** at 2–5 km and **3.340688/3.582867** at 10–20 km. These compare different weather/time mixtures and different estimator units from the old experiment; they are not formal conditional adequacy tests. Sparse 45–75 km evidence and heavy tails require caution. Current50-episode aggregates provide counts, means and extrema, but not recoverable SD, PMFs or quantiles. The reused trip-proxy summary lacks P10/P90, so those cells remain blank. Exact matching conditional calibration statistics are not invented from marginal summaries. No T4 generated comparison is claimed from the two-episode export. Outside-distance-support draws are separately identified and excluded from supported-distance comparisons.

## Price feasibility and timing

`P_raw = P_base + (P_base / epsilon) × (L − L_base) / L_base`, with **USD22.354198442390455**, **4.616983790655043 km**, positive dimensionless epsilon. MD3 uses `P_bounded = max(P_raw, observed valid minimum)` and accepts iff `offer <= P_bounded`. For L below Lbase, increasing epsilon raises the ceiling; above Lbase it lowers it. There is no universally decreasing price response in epsilon across distances. The equation supplies a passenger ceiling, not an economically justified fare floor.

[Feasibility CSV](pricing_action_feasibility_analysis.csv) retains observed raw fare support and compares the previously approved January–February P1–P99 ranges. They are candidate empirical ranges for December review and already active in MD3—not newly optimized boundaries.

| km category | P1–P99 USD | Feasible actions / 7 | Old offers in range | Revised offers in range |
|---|---:|---:|---:|---:|
| [0,2) | 3.70–43.00 | 3 | 47.99% | 100% |
| [2,5) | 8.60–44.19 | 2 | 30.42% | 100% |
| [5,10) | 14.90–63.20 | 3 | 45.10% | 100% |
| [10,20) | 21.10–78.19 | 4 | 60.14% | 100% |
| [20,45) | 28.9644–122.00 | 5 | 65.90% | 100% |
| [45,75] | 16.5066–283.00 | 6 | 79.31% | 100% |

The seven actual offers are **6.60, 21.283333, 35.966667, 50.65, 65.333333, 80.016667 and 94.70 USD**. Factors equal these divided by Pbase; they are not the illustrative 0.85–1.15 set. No supported category has an empty mask. Uniform exploratory coverage changes from 1/7 per action to 1/k among its k feasible actions; this does not establish improved learning. P1–P99 has nominal 98% coverage; exact inclusive historical fare mass is unavailable in the reused quantile summary because ties matter. Actual generated-offer coverage is calculated, not assumed.

All supported feasible offers exceed the observed minima (.01 USD for the first five categories;2.90 USD for the last). Floors raise **2,634/68,845 ceilings (3.825986%)** and change **zero** acceptances. The 114 fallback requests were checked separately; outside the modelled distance range no fabricated band is supplied. Price floors remain **OBSERVED_EMPIRICAL_MINIMUM**, not economically validated. No granularity change is justified solely by these results.

The [runtime](../../../src/simulation/distance_pricing_runtime.py) selects all supported OD×distance-context actions **before** realizing current requests. Context categories and representative distances come from January observations, not centroid distance or future passenger elasticity. An arriving request’s original TLC miles are converted to kilometres to select its prequoted context and evaluate acceptance. No counterfactual mask using the sampled passenger’s ceiling was constructed. Unseen-context fallback occurs explicitly at arrival; it is not evidence of a proactive learned quote. Exact75 km is included by runtime category convention while empirical calibration uses L<75; boundary support remains limited.

![Action feasibility](figures/action_feasibility.png)

## Routing, popularity and compatibility

[Routing inventory](routing_evidence_inventory.csv) distinguishes available code/checkpoints/aggregates from missing complete diagnostic exports. Historical standalone routing exists (central CE0.269110 versus old sample-weighted FedAvg0.441746), but has incompatible model-selection lineage and is not the requested controlled historical-price-only experiment. Current equal-client online learning and next-slot coupling are separately validated. Global probabilities estimate responses; private utility still chooses movement. Aggregate FedAvg loss cannot certify candidate-grid utility correctness.

Complete candidate utility tables, idealized per-grid reference coverage, full slot-start idle-supply matrices, grid inflow/outflow and equations5–8 time series are not established in the inspected exports. This is an evidence limitation, not a claim that all state is absent from large private checkpoints. Generated wait/frequency proxies must not be labeled observed TLC wait.

Old popularity is global destination frequency; current popularity is January destination frequency conditional on origin. The saved local table has **9,572 pairs /137 origins**, with **9,312 local/global rank differences** and normalized origin probabilities. Trip-distance popularity is a different statistic; no controlled policy comparison validates replacing the current feature.

[Compatibility assessment](training_compatibility_assessment.md) covers each proposed change, modules, tests and cost. State/action meanings, sampler, targets or forecast semantics require explicit new contracts and generally fresh replay/training. Same tensor width does not make changed semantics compatible. An original13D Episode2 checkpoint cannot resume as current18D or a newly defined December experiment.

## Validation, limitations and next gate

**17 analytical checks and 55 package checks passed; 21 local links and 35 source fingerprints verified.** Both diagnostic figures were visually inspected.

[Analytical checks](analytical_validation.json) reconcile saved identities, populations, weighting, masks, units, passenger ceilings, acceptance, rewards and protected-date boundaries. [Package validation](package_validation.json) checks source fingerprints, evidence paths and local links. No inference or optimizer steps were used. This is not a new runtime test or a proof that every historical information boundary is independently prospective.

**Primary protocol:** preserve current MD3 contracts; validate exact version-matched sensitivity distributions first, confirm empirical price feasibility second, obtain controlled independent routing evidence third, and integrate/retrain only after those gates. Do not select a parametric family, tail rule or extra hop here.

**One next implementation task:** build a bounded, version-aware sensitivity-validation gate for the existing distance/weather/time sampler, using exact selected-pool calibration PMFs and saved draws (including fallback), with an explicitly approved estimator unit and adequacy criterion. Stop if the estimand, tail policy or acceptable discrepancy is unresolved; do not tune it to development outcomes. Stop on count/provenance mismatch, unsupported pools or any future-information dependency. Independent routing and revised integrated training remain later separately authorized tasks.

Reproduce analytical outputs with `scripts/analyze.py`, then documentation matrices with `scripts/build_packet.py` and package checks with `scripts/validate_package.py`, using the existing ridehailing-phd environment. These scripts read saved evidence only. Historical results and scientific source are preserved.
