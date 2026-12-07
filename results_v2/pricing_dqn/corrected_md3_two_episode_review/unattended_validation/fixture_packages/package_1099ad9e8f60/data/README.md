# Data dictionary

Source CSVs retain original TLC units (trip_distance: miles; distance_km: km; fare_amount: USD). Naive source civil timestamps use America/New_York; manifest slot intervals and diagnostic event clocks use UTC. Nested cells use JSON. No null is replaced by an invented observation.

Passenger P_* and reward_contribution: USD; epsilon/factor: dimensionless; L/L_base: km. Source IDs and order columns are stable within each slot. The same source IDs may legitimately recur in a different exposure; use (sequence, source_trip_id).

State/next_state: original float32 18D; action: integer 0–6; masks: seven booleans; reward: USD; od: origin/destination/distance category. Terminal marks each episode end. No tensor values are regenerated.

EWMA rows include units and previous/observation/updated values. Supply counts are vehicles, demand is requests, movement is actual decisions/flows; energy is kWh. Utility means are anonymous bounded sample aggregates, not a fleet census.

## data/000001/source.csv

`tpep_pickup_datetime`, `tpep_dropoff_datetime`, `PULocationID`, `DOLocationID`, `passenger_count`, `trip_distance`, `fare_amount`, `source_file_month`, `source_prepared_row`, `PUGridID`, `DOGridID`, `pickup_grid_id`, `dropoff_grid_id`, `source_trip_id`, `source_order`, `eligible_order`, `eligible`, `exclusion_reason`, `distance_km`

## data/000001/passengers.csv

`L`, `L_base`, `P_base`, `P_max`, `P_offer`, `P_raw`, `T_group`, `acceptance_changed_by_floor`, `accepted`, `calibration_distance_supported`, `ceiling_increased`, `demand_protocol`, `destination_grid`, `dispatch_outcome`, `distance_category`, `driver_price_ineligible_count`, `eligible_candidate_count`, `epsilon`, `ev_constraint_count`, `factor`, `fallback_contract`, `fallback_level`, `family`, `is_fallback`, `no_available_idle_vehicle`, `observed_fare`, `od_context`, `offer_lower`, `offer_upper`, `origin_grid`, `original_distance_miles`, `passenger_price_rejection`, `reason`, `request_id`, `reward_contract`, `reward_contribution`, `selected_action`, `sensitivity_condition`, `sensitivity_hash`, `sensitivity_version`, `slot`, `source_dropoff`, `source_file_month`, `source_pickup`, `source_prepared_row`, `source_trip_id`, `trip_duration_minutes`, `valid_action_mask`, `waiting_time_expiry`, `weather_code`, `fallback_sampler_version`

## tables/slots.csv

`sequence`, `episode`, `slot`, `start_utc`, `end_utc`, `source`, `eligible`, `excluded`, `accepted`, `rejected`, `assigned`, `accepted_unmatched`, `revenue_usd`, `replay_reward_usd`, `fallback_revenue_usd`, `contexts`, `replay_size`, `pricing_updates`, `local_updates`, `federation_round`, `global_version`, `epsilon`, `charging_added_kwh`, `energy_consumed_kwh`, `energy_start_kwh`, `energy_end_kwh`, `charging_coverage`

## tables/grids.csv

`sequence`, `grid`, `idle_start`, `idle_end`, `fleet_start`, `fleet_end`, `demand`, `predicted_demand`, `imbalance`, `inflow`, `outflow`, `dispatches`, `action_0`, `action_1`, `action_2`, `action_3`, `action_4`, `action_5`, `action_6`, `action_7`, `action_8`

## tables/ewma.csv

`sequence`, `coefficient`, `equation`, `field`, `grid`, `no_observation_path`, `observation`, `observation_count`, `observation_timestamp`, `observed_zero`, `previous`, `units`, `updated`

## tables/actions.csv

`sequence`, `action`, `contexts`, `feasible_contexts`, `passengers`

## tables/utility.csv

`sequence`, `grid`, `action`, `sample_candidates`, `U1_mean`, `U2_mean`, `cost_mean`, `total_utility_mean`, `chosen_mean`, `feasible_mean`

## tables/losses.csv

`sequence`, `update`, `loss`, `performed`, `batch_size`, `gradient_norm`, `positive_reward_count`, `sampled_indices`

## tables/events.csv

`sequence`, `count`, `event`, `grid`

## tables/sensitivity.csv

`sequence`, `condition`, `accepted`, `lower`, `upper`, `count`

## tables/state_examples.csv

`sequence`, `od`, `state`, `action`, `factor`, `offered_fare`, `reward`, `mask`, `next_state`, `terminal`

## tables/exclusions.csv

`sequence`, `exclusion_reason`, `count`

## tables/episodes.csv

`episode`, `source`, `eligible`, `excluded`, `accepted`, `rejected`, `assigned`, `accepted_unmatched`, `revenue_usd`, `replay_reward_usd`, `fallback_revenue_usd`, `contexts`
