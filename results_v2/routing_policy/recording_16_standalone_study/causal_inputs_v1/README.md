# Causal NYC price-statistics preparation, version 1

**NONPRIVATE_ROUTING_READINESS: NO_GO. No training launched.** The full proposed Jan–Feb input period is prepared; methodology choices remain pending. Existing launch configurations remain unchanged and fail closed.

## Population and construction

7,077,623 source rows; 6,927,810 eligible finite nonnegative fares, valid mapped origins and positive trip durations; 149,813 invalid rows. 6,917,294 eligible rows contribute to at least one finite decision window. Pickup window is [t−180 min,t), dropoff ≤t. Counts, USD arithmetic mean and population SD (ddof=0), NaN missingness, and causal grid-prior candidates are saved for 2,832 half-hour boundaries ×142 grids: 402,144 rows. No March labels were read. Jan1 midnight has no earlier available history.

[Manifest](causal_price_statistics_manifest.json), [source fingerprints](source_provenance.json), [Parquet](price_statistics.parquet), [NPZ](statistics.npz). Source hashes fingerprint bytes without interpreting protected rows. January–February civil timestamps are converted explicitly to UTC nanoseconds; no DST transition occurs within this period. Completion-time availability is an assumption, not verified publication latency.

## Support comparison

| Rule | Hop | Supported candidate instances | Empty origin/time contexts |
|---|---:|---:|---:|
| A_MASK | 1 | 65.831% | 61,039 |
| A_MASK | 2 | 67.455% | 35,515 |
| A_MASK | 3 | 68.432% | 20,729 |
| B_CAUSAL_GRID_PRIOR | 1 | 96.071% | 388 |
| B_CAUSAL_GRID_PRIOR | 2 | 96.343% | 233 |
| B_CAUSAL_GRID_PRIOR | 3 | 96.487% | 209 |
| C_CAUSAL_CITY_PRIOR | 1 | 99.965% | 142 |
| C_CAUSAL_CITY_PRIOR | 2 | 99.965% | 142 |
| C_CAUSAL_CITY_PRIOR | 3 | 99.965% | 142 |

[Full support inventory](price_support_inventory.csv), [grid/hop coverage](hop_support_coverage.csv), [time of day](time_of_day_support.csv), [boundary grids](boundary_support.csv), [geographic concentration](geographic_support.csv), [proposed schedule](proposed_schedule_support.csv). Reachable counts are derived from actual topology; invalid geography is excluded from denominators. The earlier 77/426 unsupported contexts reproduce exactly; [284-row reconciliation](bounded_reconciliation.json) also verifies the saved two snapshots.

## Normalization and protocol

Raw mask-only training maxima are mean **500 USD** and SD **362.945157 USD**. Zero minima; positive scales; supported training values lie within [0,1]. Development exceedance counts (mean,SD): **[0, 0]**. No clipping or development refitting. Missing values remain missing. Fallback-specific bounds are not approved/fitted. [Normalization contract](normalization_contract.json).

[Warm-up validation](replay_warmup_validation.json): 64 local valid experiences, not 64 fleet-pooled experiences. Proposed 12×16=192 slots allow at most129 actual aggregation rounds, beginning slot64 (episode4 slot16), assuming full valid support. [Proposed nonprivate protocol](nonprivate_training_protocol.json) records split, seeds, preferences, cadence, resources, evaluation and failure gates.

## Decisions and next step

[Missing-price analysis](missing_price_decision.md) recommends causal same-grid priors over citywide substitution, subject to approval, warm-start and remaining geographic support. Approve the proposed split/window/support rule and schedule; then bind the chosen fallback and training-only normalization into a new launch configuration. Do not relabel the earlier configuration READY or launch from this package.

Public price states cannot determine private-preference-specific optimal labels. Evaluate accuracy, population/group action distributions, achieved U1, one-hop regret and longer-horizon utility gap separately. Proposed Feb16–28 evaluation is previously exposed development data, not independent final research evaluation. Full data preparation does not resolve this limitation.

[Test results](test_results.json). Production MD3 files and historical artifacts remain unchanged. No optimizer updates, simulation, DP experiment or protected evaluation was executed.

In the proposed Jan6–17 training schedule, rule B has **zero empty origin/time candidate sets for all three hops**, versus 5,460 / 3,431 / 2,284 under A. It still leaves unsupported individual destinations. This supports B as the recommended decision, not automatic authorization.
