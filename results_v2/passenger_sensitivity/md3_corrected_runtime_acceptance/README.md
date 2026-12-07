# Corrected MD3 weather-cluster runtime acceptance

**Completed: PASS.** Both four-slot arms completed; corrected independent repeat and slot-2 checkpoint/resume matched exactly. Thirty focused tests passed, none failed. No optimizer updates occurred. This is an engineering diagnostic, not training or a policy-performance evaluation.

| Measure | Historical control | Corrected V2 |
|---|---:|---:|
| Eligible requests | 4,137 | 4,137 |
| Accepted / rejected | 1,181 / 2,956 | 1,156 / 2,981 |
| Assigned / accepted-unmatched | 1,171 / 10 | 1,143 / 13 |
| Successful-dispatch revenue, USD | 26,831.616667 | 25,472.150000 |
| Mean sampled elasticity | 2.189478 | 2.247519 |
| Sampled elasticity population SD | 2.533448 | 2.500484 |
| Mean bounded passenger ceiling, USD | 23.386623 | 22.844835 |

The identical ordered source population contains 4,215 rows: 4,137 eligible and 78 excluded under existing trip-validity rules. There are no civil-time exclusions in this interval. Two requests use unseen-OD fallback; OD-distance context fallback is separate from sensitivity-distance fallback.

Corrected T1_G1 category 0–4 counts are **349, 1,365, 890, 548, 230** (3,382 total). Two category-5 requests fall back because T1_G1 has only 547 calibration observations. An independent **753** requests use out-of-distance support fallback. Historical selections are RAW_1=2,301 and RAW_3=1,081, with the same two distance-pooled and 753 independent fallback draws. Wrong-pool and out-of-pool draws: zero. Floors changed no acceptance decisions.

All slots passed price/mask, passenger/dispatch feasibility, reward decomposition, fleet, energy, routing-state probability and UTC boundary checks. Final replay size is 95,272 per arm. Fleet composition remains 500 EV / 4,500 non-EV. **No charging events occurred**: charging guards were preserved, but this interval does not establish charging-event coverage.

## Predeclared experiment

March 12, 2026, 00:00–02:00 America/New_York (04:00–06:00 UTC), four consecutive half-hour slots. This reuses the established March12 acceptance window: T1 weather codes 1 and 3 exercise the restored T1_G1 cluster. The interval was selected before generating acceptance or revenue outcomes.

Both arms initialize fresh seed-42 pricing and routing networks, with 5,000 vehicles including 500 EVs. Pricing and routing optimizer updates are disabled. The existing 18-feature MD3 state, seven offered-price actions, distance-specific masks, private driver utilities, dispatch, charging, UTC transitions, historical replay and successful-dispatch rewards are unchanged. The routing lifecycle is equal-client NONPRIVATE with no actual aggregation updates in this diagnostic.

The corrected sampler uses `JAN_FEB_OBSERVED_TRIP_DISTANCE_EMPIRICAL_CLUSTER_V2`: 105 verified pools, 11 restored cluster pools and five T1_G1 distance pools meeting the 5,000-observation threshold. Calibration is restricted to positive January–February trip proxies; January supplies OD support. The independent weighted fallback remains in use outside the 1.5–75 km empirical distance support. Sparse pools retain the existing ordered fallback.

The historical control reconstructs the verified former empty-cluster pool behavior inside this diagnostic only. It removes cluster pools while retaining the identical ordered raw-weather, time and distance pools and original source fingerprint. No historical checkpoint is loaded or relabeled. Corrected checkpoint loading continues to reject historical sensitivity contracts.

## Evidence and interpretation

- [Configuration and source fingerprints](configuration.json)
- [Routing initialization](routing_initialization.json)
- [Inherited input provenance](information_contract.json)
- [Tests](tests.txt)
- [Final validation](validation.json) and [source/population checks](evidence_validation.json)
- [Slot metrics](slot_metrics.csv) and [acceptance/reward reconciliation](acceptance_reward_reconciliation.csv)
- [Corrected pool selection](corrected_pool_selection.csv) / [historical pool selection](historical_pool_selection.csv)
- [Corrected fallback counts and percentages](corrected_fallback_summary.csv) / [historical fallback counts and percentages](historical_fallback_summary.csv)
- [Corrected empirical/generated distributions](corrected_distribution_comparison.csv) / [historical distributions](historical_distribution_comparison.csv)
- [Matched-arm summary](matched_arm_comparison.json)
- [Corrected request reconciliation](corrected_request_reconciliation.csv) / [historical reconciliation](historical_request_reconciliation.csv)
- [Exact repeat/resume hashes](reproducibility.json) and [execution log](execution.log)

The inherited information manifest identifies the independent fallback calibration; the configuration separately binds the corrected primary sampler manifest and source population. Fresh routing has no offline fitting or historical checkpoint lineage. Architecture and methodological choices remain development-informed.

Primary and out-of-distance fallback samplers each own a separate PCG64 generator seeded 43. Global/framework and pricing RNGs use seed 42. Identical seeds and requests do not imply identical sampled elasticities when pool sizes/order differ. Subsequent physical and state trajectories may diverge. This is not an estimate of causal policy benefit.

Decision weather follows the existing **assumed** 120-minute observation-availability protocol. Sensitivity conditioning uses the existing realized-weather classification. This diagnostic does not establish operational forecast availability or resolve that methodological distinction. No March17–31 evaluation is authorized.

## Reproducibility and preservation

The corrected arm is independently repeated from fresh initialization. A temporary checkpoint at slot 2 is restored for slots 3–4; hashes compare learner/target/optimizer state, replay, identities, OD states, passenger and fleet state, charging, missions, hierarchy/private memories, and RNG domains. Temporary checkpoint files are removed after the comparison rather than duplicating model artifacts.

The original failed checker attempt is retained in `attempt01_checker_timestamp_failure/`. Its error was in the new diagnostic's conversion of UTC to the legacy fallback selector's naive New York clock, after slot execution; it was not a production runtime failure. The diagnostic adapter was corrected and covered by a focused test. Scientific runtime code was not changed.

Run entry point: `scripts/validate_md3_corrected_runtime.py`. It refuses to overwrite an existing experiment configuration. No historical 50-episode results, source calibration, pricing masks or trained weights are modified.

## Decision and remaining limits

No runtime acceptance blocker remains. This is four-slot engineering evidence with fresh, untrained networks, not learning, convergence or policy superiority. Sparse fallback, empirical tail limits, development-informed choices and decision-time weather availability remain methodological limitations. One initial slot was executed before the diagnostic timestamp-check failure; the successful experiment consists of two four-slot arms, one required four-slot independent repeat and two required resumed slots. No interval was extended or selected using outcomes.

**Next single task:** freeze a separate fresh corrected-calibration training and evaluation protocol with explicit weather assumptions and protected-period boundaries. Do not resume incompatible historical MD3 checkpoints. No 50-episode campaign was launched.
