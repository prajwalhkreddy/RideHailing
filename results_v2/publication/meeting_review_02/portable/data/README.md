# Episode 1 / Slot 1: complete source and recorded passenger evidence

[All 4,493 source rows](episode_01_slot_01_all_source_requests.csv) · [4,434 eligible diagnostics](episode_01_slot_01_passenger_diagnostics.csv) · [Validation and SHA-256 hashes](export_validation.json) · [Meeting package](../README.md)

March 1, 2026 00:00–00:30 America/New_York is 05:00–05:30 UTC (EST). The interval is half-open. No simulation, inference, training or random sampling was performed.

## Population and provenance

The authoritative replay reads the already spatial-prepared `data/processed/spatial_3km_jan_mar_2026/trips_jan_mar_2026.parquet`. This export uses that exact source and pickup predicate, not an unrestricted raw TLC timestamp selection. All 13 fields available in that source are retained, including null passenger counts. Raw fields absent from this prepared source are not reconstructed. Stable identities refer to persisted prepared rows.

Eligible diagnostics reuse `results_v2/publication/meeting_review_02/tables/table_a_first_slot_passengers.csv`, recovered from authoritative two-episode checkpoint evidence. No model/checkpoint was loaded anew. Their exact identity sequence matches the saved episode1_request_reconciliation.json order hash.

Eligibility requires finite distance and fare, both ≥0, and finite duration >0. There are 27 negative-fare and 32 nonpositive-duration exclusions (59 total, no overlap). Spatial/identity violations would fail replay; unsupported but valid OD is retained through the existing fallback. The source CSV preserves Parquet scan order. Diagnostics preserve chronological pickup/month/prepared-row replay order, verified by saved hash. Explicit positions connect both orders.

Outcomes: 1,306 accepted, 3,128 rejected, 692 assigned and 614 accepted-unmatched. Source fare is historical fare_amount; offered fare is the simulated recorded offer. They are not interchangeable. No individual driver rejection cause is inferred.

## Columns

### All-source CSV

| Column | Meaning / unit |
|---|---|
| `tpep_pickup_datetime` | Original pickup civil timestamp; America/New_York, timezone-naive in source. |
| `tpep_dropoff_datetime` | Original drop-off civil timestamp; same convention. |
| `PULocationID` | Original TLC pickup taxi-zone ID. |
| `DOLocationID` | Original TLC drop-off taxi-zone ID. |
| `passenger_count` | Original passenger count; 1,861 unavailable values remain empty. |
| `trip_distance` | Original TLC trip distance, miles. |
| `fare_amount` | Original TLC fare_amount, USD; not total_amount. |
| `source_file_month` | Persisted source month identifier. |
| `source_prepared_row` | Persisted prepared-row identifier; not asserted to be raw monthly-file row number. |
| `PUGridID` | Persisted mapped origin grid ID (0–141). |
| `DOGridID` | Persisted mapped destination grid ID (0–141). |
| `pickup_grid_id` | Original persisted pickup-grid alias. |
| `dropoff_grid_id` | Original persisted drop-off-grid alias. |
| `source_request_id` | Stable replay identity: source_file_month × 10^12 + source_prepared_row. |
| `source_export_position` | One-based position in bounded source Parquet scan; no sorting applied to source export. |
| `exclusion_reason` | Failed source eligibility conditions; empty means eligible. |
| `source_eligible` | Replay duration/distance/fare eligibility Boolean. |
| `trip_distance_km` | Source miles × 1.609344; km. |
| `eligible_replay_position` | One-based chronological eligible replay position; empty for excluded rows. |

### Eligible diagnostic CSV

| Column | Meaning / unit |
|---|---|
| `experiment_id` | Authoritative recorded experiment identifier. |
| `episode_id` | Episode number (1). |
| `slot_start_utc` | Recorded slot start, UTC. |
| `slot_start_ny` | Recorded slot start, New York. |
| `slot_index` | Slot number (1). |
| `request_id` | Recorded stable replay request identity. |
| `request_time_utc` | Recorded request arrival timestamp, UTC. |
| `origin_grid` | Recorded origin grid ID. |
| `destination_grid` | Recorded destination grid ID. |
| `trip_distance_km` | Source miles × 1.609344; km. |
| `weather_code` | Recorded weather code; no reclassification. |
| `time_group` | Recorded T1–T4 time condition. |
| `sensitivity_group` | Recorded conditional sampling pool. |
| `sampled_elasticity` | Original recorded dimensionless positive sensitivity draw; not resampled. |
| `p_base_usd` | Recorded common reference fare; USD. |
| `l_base_km` | Recorded common reference distance; km. |
| `selected_pricing_factor` | Recorded dimensionless action multiplier; fallback remains explicitly identified. |
| `offered_price_usd` | Recorded factor × Pbase; USD. |
| `acceptable_price_rhs_usd` | Recorded raw Pbase + (Pbase/elasticity) × ((L−Lbase)/Lbase); USD, no floor clamp. |
| `accepted` | Recorded passenger acceptance Boolean. |
| `fallback_od` | Recorded valid-unseen-OD fallback Boolean. |
| `successful_dispatch_reward_usd` | Recorded assignment-time successful-dispatch fare, otherwise zero; USD. |
| `rejected` | Recorded passenger rejection Boolean. |
| `assigned` | Recorded successful assignment Boolean. |
| `accepted_unmatched` | Accepted but not assigned Boolean. |
| `rejection_reason` | Recorded passenger-outcome reason, not inferred driver-level attribution. |
| `source_trip_distance_km` | Previously exported source distance in km. |
| `source_trip_distance_miles_reconstructed` | Historical export km/1.609344 reconstruction; authoritative original miles are separately supplied. |
| `dispatch_outcome` | Recorded dispatch outcome category. |
| `source_trip_id` | Recorded stable source trip identity. |
| `value_provenance` | Existing recorded-value provenance text. |
| `request_time_ny` | Recorded request arrival timestamp, America/New_York. |
| `relative_distance_difference` | Dimensionless (L−Lbase)/Lbase. |
| `pricing_action` | Recorded action index; empty for the fallback request, not fabricated. |
| `dataset_nyc_fare_usd` | Recorded observed source fare, verified against fare_amount; USD. |
| `rejection_margin_usd` | Offered price minus acceptable-price RHS; USD. |
| `source_provenance` | Existing checkpoint/source provenance text. |
| `pricing_action_source` | Existing action provenance text. |
| `source_export_position` | One-based position in bounded source Parquet scan; no sorting applied to source export. |
| `eligible_replay_position` | One-based chronological eligible replay position; empty for excluded rows. |
| `tlc_trip_distance_miles` | Original source trip_distance joined by stable identity; miles. |
| `source_file_month` | Persisted source month identifier. |
| `source_prepared_row` | Persisted prepared-row identifier; not asserted to be raw monthly-file row number. |

## Reproducibility and limitations

`export_validation.json` records full SHA-256 hashes of the source Parquet, saved passenger evidence, replay code and both outputs, plus formula errors and checks. Source files remain repository provenance references, not bundled large input files. CSV empty cells mean unavailable/not applicable; excluded rows have no fabricated passenger outcomes. This is an engineering training-slot evidence export, not a causal policy-effect estimate. The historical source is already spatial-prepared; it does not establish coverage of all raw TLC trips citywide.
