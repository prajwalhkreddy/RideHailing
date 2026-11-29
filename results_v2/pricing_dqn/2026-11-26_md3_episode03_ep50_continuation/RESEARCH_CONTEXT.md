# Research context: revised OD-distance continuation

## Status and authority

This file preserves the run-specific research context; the root README remains the authoritative entry point. **No continuation process has launched.** Multi-pass reuse is approved; implementation, migration/resume tests, bounded checkpoint storage and the independent launcher remain unfinished. Previous blocked-preflight records are historical evidence, not a request to reapprove resolved methodology.

[Master Document 1](../../../notebooks/plan/masterdocument/MASTER%20DOCUMENT1.docx) · [Master Document 3](../../../notebooks/plan/masterdocument/MASTER%20DOCUMENT3.docx) · [Root research entry point](../../../README.md)

Both master-document bodies, tables and mathematical text were inspected through DOCX XML extraction. No visual-layout or original-recording verification is claimed. Document 1 supplies the hierarchy; Document 3 amends sensitivity, price feasibility and destination/state representation, not dispatch reward or private driver autonomy. Document 1 lists section 15 in its contents but the supplied body ends at section 14/final implementation order; no missing section is invented.

## Objective and mathematical traceability

Maximize expected discounted **gross successfully assigned fare revenue**, not acceptance, offered prices, accepted-unmatched fares or net profit. Master 1 §§1,5 equations (3)–(4) define this objective. Private utility determines driver decisions (§7 equations (9)–(13)); local cross-entropy learning and equal-client aggregation (§8 equations (19)–(21)) estimate routing responses for subsequent pricing states. The global network does not override private utility decisions.

Master 1 §3 equation (2), retained in Master 3 §6:

`P_raw = Pbase + (Pbase / epsilon) * ((L - Lbase) / Lbase)`.

Master 3 §7's bounded-preference direction is implemented by the approved experimental rule `P_bounded = max(P_raw, observed_valid_Pmin)`. Passenger acceptance is `factor * Pbase <= P_bounded`. No P99 cap is imposed on the passenger ceiling. P1–P99 constrains offered prices separately (§10). Above 75 km retains the raw ceiling and factor-1 fallback; it is not assigned invented category bounds.

Master 1 §6 equations (5)–(8): price mean and **previous-mean absolute deviation** smooth successful fares, frequency smooths count/30 minutes, and charging wait smooths observed minutes. No dispatch retains mean/deviation; no wait observation retains wait. Coefficients 0.3 are preserved experimental settings, not the illustrative source recommendations. Master §10.3 uses half mean squared Bellman error, collected-action Q, masked target-network maximum, terminal bootstrap zero and soft target updates. Nearby shorthand prose does not replace the displayed Bellman objective.

Document 1's binned population estimator remains the outside-distance fallback. Document 3's approved amendment uses positive finite observed trip-level elasticity within distance/weather/time pools; negative ratios remain analytical evidence, not absolute-value-transformed sampling values. Common references remain provisionally inherited. Illustrative sensitivity bounds, factors, popularity thresholds and margin equations are not substituted for the implemented contract.

## Verified previous development evidence

| Measure | Original | Revised |
|---|---:|---:|
| Eligible requests | 68,845.00 | 68,845.00 |
| Accepted | 18,218.00 | 18,172.00 |
| Rejected | 50,627.00 | 50,673.00 |
| Successful assignments | 14,834.00 | 17,281.00 |
| Accepted-unmatched | 3,384.00 | 891.00 |
| Gross revenue USD | 326,987.20 | 390,721.18 |

[Saved comparison table](../../publication/meeting_review_03/two_episode_comparison_v3/tables/previous_vs_revised_comparison.csv) · [Original experiment](../2026-11-20_multi_episode_orchestration/README.md) · [Revised experiment](../../publication/meeting_review_03/two_episode_comparison_v3/README.md)

The saved source-order reconciliation reports the same 68,845 ordered requests. Revenue difference is USD 63,733.9823165 (19.4912776%); assignments increase 2,447 and acceptance falls 46. These compare development runs under different contracts, not causal learning effects, independent observations, convergence or generalization. Saved recovery evidence reports exact cross-episode and next-slot continuation. The historical test report contains 25 focused plus 22 regression passes; those are not tests of the new continuation.

## Exact active methodology and state

[Implementing state/sampler](../../../src/pricing/distance_pricing.py) · [State construction](../../../src/simulation/distance_pricing_runtime.py) · [Frozen revised contract](../../publication/meeting_review_03/implementation_validation_v1/methodology_contract.json)

| Index | Exact feature name | Units/construction |
|---:|---|---|
| 0 | `origin_forecast_requests` | requests/slot |
| 1 | `origin_dispatch_estimate_requests` | expected dispatches/30 minutes |
| 2 | `incoming_vehicles` | vehicles |
| 3 | `routing_probability_0` | probability |
| 4 | `routing_probability_1` | probability |
| 5 | `routing_probability_2` | probability |
| 6 | `routing_probability_3` | probability |
| 7 | `routing_probability_4` | probability |
| 8 | `routing_probability_5` | probability |
| 9 | `routing_probability_6` | probability |
| 10 | `routing_probability_7` | probability |
| 11 | `routing_probability_8` | probability |
| 12 | `local_destination_probability` | probability conditional on origin |
| 13 | `january_category_median_km` | km |
| 14 | `local_hour_fraction` | (local hour + minute/60)/24 |
| 15 | `local_weekday_fraction` | weekday/6 |
| 16 | `persisted_temperature_celsius` | degrees Celsius |
| 17 | `persisted_wind_kmh` | km/h |

Source/destination/category are context keys, not numerical grid-ID features. There are 23,818 January-supported OD-distance contexts from 9,572 OD pairs; local popularity is January OD count/origin count. No popularity pruning. Offers are selected before current requests are realized. Actual TLC trip distance (miles × 1.609344) is an experimental quote-distance proxy at passenger response, not a future request input to proactive pricing.

Six categories: [0,2), [2,5), [5,10), [10,20), [20,45), [45,75] km. Primary positive trip-level sampling uses Jan–Feb, 1.5 ≤ km < 75 and absolute relative-fare denominator ≥0.05. It preserves duplicate frequencies through replacement draws. Pools follow supported group → T1 raw code → time pooled → distance pooled, requiring 5,000 observations. Outside distance support uses the documented Jan–Feb positive request-weighted binned fallback. T1=00–03, T2=04–05, T3=06–15, T4=16–23. No refitting, parametric tail generation or support widening is authorized.

Pbase = 22.354198442390455 USD; Lbase = 4.616983790655043 km. Floors: USD 0.01 for first five categories, USD 2.90 for last; **OBSERVED_EMPIRICAL_MINIMUM**, economic validity unestablished.

Exact factors, in network-output order:

`0.2952465514256313`, `0.9520955711377049`, `1.6089445908497786`, `2.265793610561852`, `2.922642630273926`, `3.5794916499859992`, `4.236340669698073`.

Offers are approximately USD 6.60, 21.2833333333333, 35.9666666666667, 50.65, 65.3333333333333, 80.0166666666667, 94.70. These are **not** the illustrative 0.85–1.15 actions. Valid zero-based action indices by category: {0,1,2}; {1,2}; {1,2,3}; {1,2,3,4}; {2,3,4,5,6}; {1,2,3,4,5,6}. Exploration, greedy choice and bootstrap all apply masks. Valid unseen contexts take the feasible factor nearest 1 and remain outside supported replay; above 75 km uses separate factor 1.

[Exact masks, fares and bounds](../../publication/meeting_review_03/implementation_validation_v1/action_masks.csv)

## Frozen learning and physical configuration

18→64→64→7 shared pricing network; Adam 0.001; gamma 0.99; batch 64; capacity 100,000; warm-up 1,000; tau 0.005; eight successful pricing updates per eligible slot. `MASTER_UPDATE_STAIRCASE_V1`: epsilon=max(0.1,1−0.005 floor(successful_updates/10)). Saved generic config epsilon_end=0.05 does **not** control this selected staircase. Resume at epsilon 0.875 and 256 updates without reseeding.

Routing: 169→64→32→9; equal participating-client NONPRIVATE FedAvg; persistent local Adam 0.001, latest at most 32 observations per local update, capacity 1,000 per driver. Previous global/local weights, optimizers, memories and RNG streams persist. Fleet 5,000 with 500 EVs. Slots 30 elapsed minutes; mini-slots 120 seconds; 16 slots per episode. UTC internal time, New York calendar features, no synthetic DST slots. Physical resets preserve identities but censor unfinished jobs. EV energy/station guards remain mandatory. H_i_max=10 minutes is project calibration; reposition cost is 0.25×distance_km/(3√2) normalized utility, not established monetary expense.

## Authoritative recovery point

[Episode 2 checkpoint manifest](../../../models/pricing_dqn/md3_distance_two_episode_seed42_v2/latest_episode02_slot16/manifest.json) · [Recovery evidence](../../publication/meeting_review_03/two_episode_comparison_v3/recovery_validation.json)

The source pointer resolves to `latest_episode02_slot16`. All nine component hashes and twelve source fingerprints match at this context check. Saved learner metadata has 256 updates, 100,000 retained identities; saved slot metrics end at episode 2, slot 16, federation round 32, epsilon 0.875. Source manifest identifies 18 dimensions and online equal-client provenance. This is integrity/metadata verification, **not** a fresh runtime restoration or validated multi-pass migration. Original bytes must remain unchanged.

## Approved 50-episode semantics and purpose

[Approved multi-pass decision](approved_multipass_decision.json) · [Complete schedule](episode_schedule.csv)

Episodes 1–2 are complete. Episodes 3–35 continue the original chronological training schedule; episode 35 ends March12 21:00 UTC / 17:00 New York. Episodes 36–50 repeat original windows 1–15 in order. All 50 rows and repeated-window equality were checked. Training exposure slots are monotonic 0–799; historical timestamps remain unchanged and may move backwards only at the authorized pass boundary.

Previously validly encountered private memories, even with later historical timestamps, may be reused during subsequent training exposures. They are prior **training information**, not operational information available at that revisited timestamp. Preserve within-slot isolation and next-slot global feedback. Unencountered future exposure data remain forbidden. Keep unique source request counts separate from total/repeated exposures; duplicate requests within an exposure fail. Existing strict prospective contracts remain unchanged; runtime multi-pass implementation is still pending.

The budget tests exploration decline, revenue trajectory, passenger/driver feasibility, distance-specific actions, sparse reward, hierarchical stability, fleet/charging safety and repeatability. Fifty episodes do not establish convergence. Expected additional counts, conditional on all warm slots succeeding: 768 slots, 6,144 pricing updates, 768 federation rounds. These are projections, not results.

## Boundaries and limitations

January OD/popularity support and historical-average forecasts; Jan–Feb sensitivity values/fare bounds; inherited common references/group definitions have development-informed provenance. Calibration-period restrictions do not establish independent selection provenance. March13–15 reserved for development evaluation, March16 confirmation, March17–31 protected. No evaluation or protected observations may enter training. No automatic milestone evaluation in this task.

Active demand is the historical-average baseline, **not CNN output**. Causal Softplus underperformed baseline; no CNN retraining here. Weather uses assumed observation+120-minute availability, not verified publication times. Temperature/wind sensitivity alignment remains incomplete. NONPRIVATE federation does not establish differential privacy. Only 10% EV composition is active; 20/30% comparisons remain separate.

Saved revised findings: 89.05% of additional assignments below 1.5 km under fallback; 2–5 km acceptance falls 16.55%→6.23%; 2,634 raised ceilings with zero acceptance changes; 98.9454% zero-reward transitions, 97.4646% zero-request transitions; mean 0.671875 positive-reward items per batch of 64. Charging records: five navigation events, one admission, zero completed cycles. Reposition cost totals were not persisted and cannot be inferred as cash expenses. These limitations must survive future reports.

## Required future evidence and non-monitoring policy

The independent runner must commit compressed passenger partitions with exposure and source identities, pricing/sensitivity/floor/mask details, acceptance, eligibility diagnostics, assignment and reward; compact slot/episode metrics must retain separate no-request/rejected/unmatched/positive-reward contexts, actual minibatch reward counts, losses/gradients/epsilon, routing updates/rounds/probability changes, charging cycles/energy, movement costs where exactly available, resource usage and recovery evidence. This instrumentation is a **requirement pending continuation implementation**, not certified by this file.

Reuse existing sensitivity, exponential, Zipf and popularity figures. After completion, a separate user-initiated task produces reward/loss/exploration curves, distance/action/ceiling/fallback/driver charts, charging/repositioning accounting and matched frozen-policy comparisons. No interim graphs or causal/convergence claims from training revenue.

Launch only after runtime migration, interrupted resume, pass-boundary tests, evidence atomicity, fingerprints and resource gates pass. Preserve current/previous/temporary recovery generations and source Episode 2 separately; compact milestones 10/20/30/40/50. The existing JSON capacity projection exceeds the 15-GiB target before other overhead; resource resolution is still pending, not a new scientific decision.

Use one independently persistent macOS process, redirected stdin/stdout/stderr and caffeinate; verify PID/startup once, return manual monitoring/resume commands, then end the agent turn. No polling, completion waits, periodic training commentary or analysis. Automated guards belong to the runner. **No launch command or resume CLI is currently validated.**

[Run requirement traceability](master_requirement_traceability.csv) · [Context verification](research_context_validation.json) · [Resource preflight](storage_capacity_preflight.json)

## Approved source timestamp exclusion policy (2026-11-27)

The user approved `AUDITED_INVALID_CIVIL_TIMESTAMP_EXCLUSION_V1` as an implementation-level source-data quality decision, not a requirement claimed from either master document. Required historical civil timestamps are strictly resolved; unresolved nonexistent, ambiguous or unmappable values exclude the source row before request creation. No timestamp shifting, fabricated duration, or raw-data mutation occurs. Generated simulation timestamps retain fail-closed UTC validation. Legacy ingestion remains strict unless the explicit policy is enabled.

Timestamp-only preflight scanned 1,326,061 unique source rows in the remaining approved window union. Two invalid source records (3000000585682 and 3000000585784) both occur in Episode 19 Slot 6; each appears once in the remaining schedule. Both reasons are NONEXISTENT_DROPOFF_CIVIL_TIME. No protected evaluation records were read. The failing slot reconciles 1,777 raw rows = 1,746 eligible + 29 existing invalid-trip exclusions + 2 civil-time exclusions. Slot 5 remains 2,256 = 2,212 eligible + 44 existing exclusions. Timestamp exclusions take precedence, so overlapping invalid-fare/duration reasons cannot double-count a row. The 1,326,059 timestamp-resolved preflight rows are not claimed to all satisfy the other eligibility filters.

Source identities, original timestamps, affected fields, reasons, dataset SHA256 and policy version are recorded in `civil_time_policy/unique_invalid_sources.json`; `excluded_exposures.json` adds episode/slot/exposure identities. Runtime `exclusions/episodeNN_slotNN.json` records the same fields and denominator counts, with hashes in the full checkpoint evidence ledger. Repeated exposures retain one source identity and distinct exposure identities. Invalid source records never become requests or passenger contributions; proactive zero-request pricing contexts retain their existing replay semantics.

The prior verification of 260 committed partitions / 697,272 requests is reused: all timestamps were resolvable, so the policy preserves those requests. The newly identified March records are outside the frozen January–February sensitivity calibration; calibration artifacts remain unchanged. No model, pricing, reward, utility, FedAvg or resource settings changed.

Recovery remains `exposure_0292`, Episode 19 Slot 4, 2,336 updates, epsilon 0.1, next Slot 5. Its component hashes verify. Archived uncommitted Slot 5 evidence stays outside the active evidence directory. Checkpoint compatibility permits only the exact pre-policy manifest and approved runner/checkpoint-source transition; future checkpoints fingerprint both the policy and ingestion implementation and policy manifest. Existing full-state/RNG restoration is unchanged. Forty-three focused/regression tests passed, including the existing 16 temporal tests. See `civil_time_policy/tests.log`, `actual_ingestion_validation.json` and `recovery.json`. The original blocked incident and raw source evidence are retained.
