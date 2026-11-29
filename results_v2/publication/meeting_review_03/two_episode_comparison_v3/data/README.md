# Recorded passenger evidence

One row per eligible original request, in chronological replay order. `episode`, `slot_index`: one-based. `request_id` and `source_trip_id`: stable source identity. `source_pickup`, `source_dropoff`, `slot`: UTC timestamps. `source_file_month`, `source_prepared_row`: source row coordinates. `origin_grid`, `destination_grid`: true-3-km grid IDs. `L`, `L_base`: km; `original_distance_miles`: TLC miles. `observed_fare`: original USD fare. `P_base`, `P_offer`, `P_raw`, `P_max`/`P_bounded`, `observed_valid_Pmin`, `offer_lower`, `offer_upper`, `reward_contribution`: USD. `epsilon`: sampled dimensionless elasticity; `factor`: dimensionless pricing factor; `selected_action`: zero-based index, null if unsupported above 75 km. `valid_action_mask`: seven booleans. `distance_category`: zero-based approved band, 6 above 75 km. `accepted`: passenger threshold outcome; `dispatch_outcome`: assigned/unmatched/rejected. `is_fallback`: unsupported pricing context. `fallback_level`, `sensitivity_condition`: recorded sampler fallback/group identifiers. `driver_price_ineligible_count`, `ev_constraint_count`, `eligible_candidate_count`: aggregate candidates, not private preference values; failure counts can overlap. `no_available_idle_vehicle`, `waiting_time_expiry`: diagnostic flags, not causal estimates. `ceiling_increased`, `acceptance_changed_by_floor`: floor diagnostics. Other fields retain runtime provenance labels. Source identity and order match the original run slot hashes; no request-level values were resampled for reporting.

Missing unsupported offer bounds/floor/action stay null. Above-75-km offers use the documented reference fallback. Unassigned reward is zero. Raw and bounded ceilings are both retained. Per-slot files are original incremental exports; the consolidated CSV concatenates them without changing sampled values.

## Column dictionary

| Column | Unit/type | Meaning |
|---|---|---|
| `request_id` | int64 | Stable month/row-derived source identity |
| `slot` | str | UTC slot start |
| `origin_grid` | int64 | Origin grid ID |
| `destination_grid` | int64 | Destination grid ID |
| `od_context` | str | (origin, destination, distance category) |
| `is_fallback` | bool | Pricing context absent from January context support |
| `fallback_contract` | str | Recorded pricing fallback contract, null otherwise |
| `factor` | dimensionless | Selected pricing multiplier |
| `P_offer` | USD | Recorded offered fare |
| `weather_code` | int64 | Original weather code used by the simulated passenger sampler |
| `epsilon` | dimensionless | Original sampled positive elasticity |
| `sensitivity_condition` | str | Recorded conditional empirical sampling pool |
| `fallback_level` | str | Recorded sampling condition/fallback label |
| `T_group` | str | Recorded T1–T4 local time group |
| `family` | str | Recorded sampling family |
| `sensitivity_version` | str | Versioned calibration contract |
| `sensitivity_hash` | str | Recorded calibration fingerprint |
| `calibration_distance_supported` | bool | Distance belongs to the calibrated interval |
| `passenger_price_rejection` | bool | Recorded passenger price-rejection flag |
| `no_available_idle_vehicle` | bool | No idle local dispatch candidate |
| `driver_price_ineligible_count` | int64 | Count of price-ineligible candidates; not private preference values |
| `ev_constraint_count` | int64 | Count of EV-ineligible candidates; can overlap price failures |
| `waiting_time_expiry` | bool | Recorded expiry flag; runner has no new wait-expiry branch |
| `eligible_candidate_count` | int64 | Count of eligible local candidates |
| `distance_category` | int64 | 0..5 approved bands; 6 above 75 km |
| `P_raw` | USD | Raw recorded passenger ceiling |
| `ceiling_increased` | bool | Floor raised raw ceiling |
| `acceptance_changed_by_floor` | bool | Bounded versus raw acceptance differs |
| `valid_action_mask` | str | Seven Boolean entries in configured action order; Python-list CSV representation |
| `selected_action` | float64 | Zero-based action index; null for above-support reference offer |
| `offer_lower` | USD | Calibration P1 offer boundary |
| `offer_upper` | USD | Calibration P99 offer boundary |
| `original_distance_miles` | miles | Original TLC trip-distance value |
| `L` | km | TLC distance converted to kilometres |
| `L_base` | km | Common reference distance |
| `P_base` | USD | Common base price |
| `P_max` | USD | Alias of bounded passenger ceiling |
| `accepted` | bool | Passenger threshold accepted |
| `dispatch_outcome` | str | Passenger rejection, assigned or accepted-unmatched |
| `reward_contribution` | USD | Offered fare if assigned, zero otherwise |
| `demand_protocol` | str | Historical replay protocol |
| `source_trip_id` | int64 | Same stable source identity |
| `source_pickup` | str | Original pickup timestamp, UTC |
| `source_dropoff` | str | Original drop-off timestamp, UTC |
| `source_file_month` | int64 | Original source month |
| `source_prepared_row` | int64 | Original prepared source row |
| `observed_fare` | USD | Original TLC fare |
| `trip_duration_minutes` | minutes | Historical elapsed trip duration |
| `reason` | str | Recorded passenger threshold decision explanation |
| `reward_contract` | str | Successful-dispatch reward contract |
| `episode` | int64 | One-based episode |
| `slot_index` | int64 | One-based slot within episode |
| `observed_valid_Pmin` | USD | Observed empirical minimum floor; not an economic minimum |
| `P_bounded` | USD | Bounded ceiling; max(raw, observed floor) within fare support |
| `fallback_sampler_version` | str | Recorded fallback sampler identity, null otherwise |
| `rejected` | bool | Complement of accepted |
| `assigned` | bool | Successful assignment indicator |
| `accepted_unmatched` | bool | Accepted without assignment |
