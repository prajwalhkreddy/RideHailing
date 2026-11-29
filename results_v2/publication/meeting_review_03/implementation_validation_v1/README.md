# Revised distance-conditioned pricing: implementation validation V1

This is a separate experimental implementation, not a replacement for historical V3 or the authoritative two-episode results. The four-slot acceptance result, when available, is recorded in `acceptance_validation.json`; a failure is recorded in `acceptance_blocker.json`. No learned-policy superiority is claimed.

## Frozen decisions

[Methodology contract](methodology_contract.json) · [Decision register](methodology_decision_register.json) · [Action masks](action_masks.csv) · [January contexts](january_contexts.csv)

The approved floors are **OBSERVED_EMPIRICAL_MINIMUM**, not economically validated minimum fares: USD 0.01 for the first five distance categories and USD 2.90 for [45,75] km. This is an explicit experimental assumption. The previous preflight concern is resolved by the user's approval; its JSON remains historical evidence.

$$
P_{raw}=P_{base}+\frac{P_{base}}{\epsilon}\frac{L-L_{base}}{L_{base}},\qquad P_{bounded}=\max(P_{raw},P_{min,observed}).
$$

Pbase = 22.354198442390455 USD; Lbase = 4.616983790655043 km. There is no P99 cap on passenger ceilings. Offered fares, separately, must lie in January–February P1–P99 by distance category. The unchanged seven global factors admit 3, 2, 3, 4, 5, 6 actions. All feasible offers exceed the observed floor, proving supported-offer acceptance invariance. The run checks fallback offers independently and counts increased ceilings.

## Sensitivity and fallback

Original positive finite January–February trip elasticity values are sampled uniformly by observation, preserving repeated-value frequencies. The 5% relative-price denominator filter and 1.5–75 km calibration scope remain unchanged; there is no universal [0.2,8] truncation. Existing cluster, T1 raw weather, time-pooled and distance-pooled pools are considered in that order, each requiring the established 5,000 observations. No parametric model is activated.

Below 1.5 km and above 75 km use the separately labeled validated January–February request-weighted positive binned sampler. They are not claimed directly calibrated by the new distance pools. Exactly 75 km maps to the last category; calibration's original strict upper bound is retained. The previous three development support exceedances remain evidence; no validation-derived tail expansion occurs.

[Pool statistics](empirical_pool_statistics.csv) and [sampling moment checks](sampling_moment_checks.csv) document observed support and deterministic sampling. Each category's 100,000 replacement draws uses only observed values; mean error is checked against six Monte Carlo standard errors. Variance is reported, not forced to match.

## Causal schedule and state

January's 3,616,239 eligible requests and 9,572 OD pairs yield **23,818 supported OD–distance contexts**. January requests above 75 km are accounted outside these contexts. There is no Cartesian expansion and no popularity pruning. Local destination probability is count(OD)/count(origin).

Before replay reads current requests, each context gets an action and fixed offer. TLC actual trip distance is a **simulated quote-distance proxy**, not a verified operational input. Valid unseen contexts use the feasible action nearest factor 1; above 75 km uses the existing factor-1 reference with no invented distance bounds. Unsupported contexts never enter replay; their revenue is separate.

The 18-feature state is: origin forecast demand, dispatch estimate (requests/30 minutes), incoming vehicles, nine routing probabilities, local destination probability, January category median (km), local hour/24, weekday/6, temperature (C), wind (km/h). Weather is selected using the existing assumed 120-minute publication lag. No individual elasticity, driver preference or future request appears in state. Passenger weather remains retrospective environmental conditioning, distinguished from decision-time weather.

The network is 18→64→64→7, initialized fresh. Masks apply to exploration, greedy selection, replay validation and target maximization. Empty decision/nonterminal masks fail closed; terminal bootstrap is zero. Half squared Bellman loss, soft updates, replay capacity and learning settings are preserved; acceptance runs perform no optimizer updates.

## Physical behavior and diagnostics

Existing FCFS matching, private driver thresholds, mixed-EV constraints, routing utility, charging and UTC transitions are reused. Diagnostics count overlapping price/energy gate failures among local idle candidates without publishing individual preferences. The active immediate FCFS branch has no passenger waiting-expiry path; that flag remains false rather than inventing a cause. Successful assignment alone earns gross dispatched fare, not profit.

## Validation and limits

[Focused and regression test log](tests.log). Revised checkpoints have separate schema, dimensions, contract/source fingerprints, action masks, replay identities and RNG state. Historical pricing weights are incompatible. Temporary runtime snapshots are used only for bounded resume verification.

Common references, weather grouping and action design have development-informed lineage. This is an engineering development test, not an independent policy evaluation. Economic validity of observed floors, operational quote/weather availability and continuous-weather sensitivity conditioning remain limitations. No training or March17–31 access is authorized. A fresh two-episode comparison must wait for successful complete integration validation.

## Completed bounded acceptance

Four slots completed: **4,215 source rows, 4,137 eligible, 78 excluded; 1,181 accepted, 2,956 rejected; 1,171 assigned and 10 accepted-unmatched**. Gross dispatch revenue: **USD 26,831.61666667**. Floors increased **188 ceilings (4.544356%)**, with zero acceptance changes, separately checked for supported and fallback offers. Checkpoint/resume matched exactly. No pricing or routing optimizer updates.

[Validation](acceptance_validation.json) · [All eligible passenger evidence](passenger_evidence.csv) · [Excluded original requests](excluded_source_requests.csv) · [Slot metrics](slot_summary.csv) · [Request reconciliation](request_reconciliation.csv) · [Fallback revenue](fallback_accounting.csv) · [Condition frequencies](sampling_fallback_counts.csv) · [Overlapping rejection causes](rejection_causes.csv) · [Boundary tests](boundary_tests.log)

![Distance action masks](action_mask_comparison.png)

![No-training acceptance](acceptance_outcomes.png)

Original source miles/fare/month/row metadata are joined by stable request identity. Distances in km use exactly 1.609344 km/mile. UTC slot and source pickup/dropoff timestamps retain their recorded conventions. Passenger gate failures are distinguished from evaluated driver gates; false driver flags on rejected requests do not claim a driver search occurred. Candidate price and energy counts can overlap. Current source fingerprints and preservation checks are recorded separately.

## Final contract checks and reproducibility scope

**34 distinct focused/legacy tests pass**, with [final regression evidence](final_tests.log) and [final contract checks](final_contract_tests.log). [State schema](state_schema.json), [scalability](context_replay_scalability.json), and [implementation fingerprints](implementation_validation.json) accompany the [execution source fingerprints](execution_source_fingerprints.json).

The primary run used 4,215 source rows: 78 excluded (40 negative fares, 38 invalid/nonpositive durations). Five unseen OD-distance contexts used feasible reference offers, contributing USD 114.50; supported-context reward was USD 26,717.11666667. The 753 sensitivity fallbacks are distinct from those five pricing fallbacks. Two draws used distance-pooled support; remaining supported draws used T1 raw-weather pools. All ten accepted-unmatched requests had idle local supply but no price-eligible candidate; no EV energy failure or waiting expiry was observed in this window. There were zero charging events, so charging mechanics remain preserved rather than newly exercised by this acceptance.

The four slots produce 95,272 transitions (95.272% of the unchanged 100,000 capacity), including 94,642 zero-reward transitions. Runtime and peak process memory are reported, not extrapolated into training performance claims.

After the successful bounded run, reporting corrections retained original source metadata and named the revised fallback contract; boundary checks were tightened for missing weather, float32 overflow and changed checkpoint data. The preserved update-count staircase exploration contract is now explicit. Both exploration schedules equal 1.0 with zero optimizer updates, so this clarification does not change any action in this acceptance. These final boundary/reporting changes have focused-test coverage; the execution fingerprints distinguish the exact simulation revision from the final source revision. No second full simulation or learned-policy validation is claimed.

Next single task: prepare the fresh, explicitly versioned two-episode comparison using these contracts, including a checkpoint preflight of the final source revision. Do not resume incompatible historical weights or the previous 35-episode run. Training is not launched by this package.
