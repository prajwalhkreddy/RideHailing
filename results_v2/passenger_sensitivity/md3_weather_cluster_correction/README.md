# MD3 weather/time cluster correction — version 2

**Corrected sampler integrated; no training or simulation started.** Historical MD3 50-episode results retain their original defective weather-cluster construction and have not been reproduced with this correction.

## Correction and provenance

`src/pricing/distance_pricing.py` previously iterated `d.T`, the pandas transpose. It now explicitly accesses `d['T']` (and `d['weather_code']`). T is a string-valued column with T1/T2/T3/T4 from the unchanged hour boundaries4,6,16. Cluster definitions still come from the frozen January–February fallback contract's `(raw_weather_code, T_group)` mapping. Pool keys remain `(distance_category, cluster_or_fallback_name)`. Other attribute accesses in this constructor were inspected; no further pandas attribute-name collision was found.

The new identity is **JAN_FEB_OBSERVED_TRIP_DISTANCE_EMPIRICAL_CLUSTER_V2**. [Versioned calibration manifest](../../../data/processed/passenger_sensitivity/md3_weather_clusters_v2/contract.json) references the unchanged4,519,480 January–February positive trip observations by source hash and fingerprints every constructed pool's ordered float64 values and count. This rebuilds the derived pool inventory without duplicating111MB of source observations. Runtime independently reconstructs pools and rejects a mismatch with the manifest. The primary sensitivity fingerprint now identifies this corrected manifest, not merely the unchanged source Parquet.

[Calibration provenance](calibration_provenance.json) · [Independent builder](build_calibration.py) · [Corrected inventory](corrected_cluster_inventory.csv).

No estimator, bin width, common references, cluster definitions, observation weights,5000 support threshold, fallback order, action mask, price ceiling, learner or routing architecture changed. No new distribution was fitted. Supported trip pools remain uniform over observations; repeated epsilon values retain their empirical multiplicity. Distance-support fallback remains the separate original request-weighted binned sampler and RNG stream.

## Constructed clusters and actual behavior

The manifest contains **105 pools, including11 previously absent cluster pools**. Independent membership masks use distance category, raw weather and hour-derived time group, rather than copying the repaired zip expression.

| Distance category km | T1_G1 N | Cluster supported? | T1_G2 N |
|---|---:|---|---:|
| [0,2) |42,302|Yes|123|
| [2,5) |149,932|Yes|526|
| [5,10) |60,739|Yes|212|
| [10,20) |64,397|Yes|292|
| [20,45) |19,679|Yes|85|
| [45,75] |547|No|0|

T1_G2 pools and the last T1_G1 pool remain below existing5000 support and legitimately fall back. Supported T1_G1 now wins over raw-weather/time pools. Tests exercise sparse cluster→raw weather→time pool→distance pool, unknown weather, and independent below1.5/above75 distance fallback. No empty intended cluster hierarchy can pass the real inventory test.

## Historical scope and statistical comparison

[Old/new pool comparison](old_new_pool_comparison.csv) reports exact means, population SD, quantiles and supports for each observed supported key. [Fallback impact](fallback_impact_summary.csv) includes all historical groups, including legitimate distance fallback.

**109,825/2,067,097 historical draws (5.31%;6.92% of supported draws)** across35 conditional groups would select a different pool under corrected membership. **479,562 legitimate outside-distance-support fallback draws remain under their existing selection rule.** These are selection counterfactuals from saved keys, not regenerated passenger draws.

For example, the2–5km weather1/T1 pool changes from raw-weather mean0.918295 to clustered mean0.902290. Small differences in means do not imply equivalence of atoms, tails or random draw sequences. No exact acceptance, revenue or policy improvement is claimed. Original draws were not overwritten or replayed.

## Checkpoints and historical analysis

New full-runtime checkpoint manifests store an explicit `sensitivity_contract` version and artifact fingerprint. Save verifies the provider identity before writing. Load rejects absent, historical or changed sensitivity identities before reading runtime tensors or restoring learners. The actual Episode50 manifest remains readable, unchanged and rejected for corrected training continuation. Historical manifests, saved passenger evidence and model files remain available for analysis; the corrected runtime does not provide a permissive historical training-resume path.

Standalone historical learner weights are not relabelled. A future corrected scientific campaign requires fresh experiment initialization and replay; do not continue Episode51 from the old Episode50 checkpoint. Existing frozen launchers may also reject changed source hashes: that is expected, not permission to update their historical manifests. A future launch needs its own corrected protocol/provenance freeze.

## Tests and limitations

**22 distinct tests passed; zero failed. Seven report links and original calibration/fallback hashes were verified.**

[Test results](test_results.txt) cover the actual source-expression regression, real independent memberships, cluster-first draws, all fallback levels, finite support, seeded RNG restore, future calibration rejection, explicit checkpoint identity and actual historical checkpoint rejection. Bounded existing pricing and boundary tests preserve masks, acceptance formulas, targets, state dimensions and metadata. No optimizer update or full simulation is used.

The primary code correction is limited to column access; the accompanying manifest and checkpoint guards prevent silent scientific relabelling. Distribution adequacy thresholds, empirical proxy interpretation, tail policy, development-informed grouping and assumed weather availability remain unresolved scientific limitations. Historical findings are still valid records of the old implementation, not results from the corrected sampler.

**Next single task:** freeze a bounded corrected-sampler validation/acceptance protocol with explicit lineage and fresh initialization, before separately authorizing any revised training. No new50-episode run is authorized or started here.
