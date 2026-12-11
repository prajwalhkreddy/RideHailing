# Prioritized document and methodology corrections

Verdict: **NOT_APPROVED** as an accurate complete implementation-status account. Recorded aggregate results are supported; this verdict does not invalidate the completed experiment.

Severity counts are unique issue IDs, not repeated appearances across PDF pages.

## C01 — CRITICAL — pages 7,8,29

**Statement:** Aggregate into 0.5-km bins; epsilon_b uses mean bin fare; sampling PMF over bin elasticities

**Evidence:** scripts/analyze_meeting_review_03.py:30; src/pricing/distance_pricing.py:54; src/pricing/distance_pricing.py:81

**Correction:** Replace active MD3 estimator with per-trip signed ratio epsilon_i=((L_i-L0)/L0)/((P_i-P0)/P0), retain positive finite eligible rows; uniform sampling over retained trip observations within pool. Atom multiplicity defines probabilities. The outside-distance fallback is a separate older binned sampler. Preserve binned estimator as historical/master specification, not active MD3.

**Scientific code:** NO; documentation correction

## C02 — CRITICAL — pages 12

**Statement:** eligible_driver = idle × at_origin × price eligibility × additional feasibility

**Evidence:** src/dispatch/dispatch.py:52; same_grid then neighbouring list and lowest vehicle_id; src/simulation/distance_pricing_runtime.py:98

**Correction:** Replace at_origin-only eligibility with prioritized same-grid then direct-neighbour candidate search, applying identical price/EV guards. Distinguish priority from binary eligibility.

**Scientific code:** NO; documentation correction

## H01 — HIGH — pages 4,13,15,27,28

**Statement:** Complete pipeline and beginning-of-slot private routing described without master ordering deviation

**Evidence:** src/simulation/distance_pricing_runtime.py:83; src/simulation/distance_pricing_runtime.py:111; master §9.2 routes idle vehicles BEFORE request realization, implementation routes AFTER processing all slot requests

**Correction:** Expose the ordering deviation explicitly. Prior-slot information is used, but private movement starts at the end boundary. Obtain a versioned sequencing decision before claiming complete master alignment.

**Scientific code:** DECISION_REQUIRED: changing sequence changes scientific behavior; not authorized in this audit

## H02 — HIGH — pages 3,8,27,28

**Statement:** Sensitivity fixed/integrated; pending work omits continuous-weather alignment

**Evidence:** src/pricing/distance_pricing.py:77; src/simulation/distance_pricing_runtime.py:46; master §3.2 requires sensitivity account for CNN continuous weather; current sampler conditions on weather-code/time/distance, not temperature/wind

**Correction:** Add METHODOLOGICAL_DECISION_PENDING for continuous-weather conditioning. Record that the tested extension was not promoted; never invent bins or claim complete weather-feature alignment.

**Scientific code:** DECISION_REQUIRED; no speculative scientific patch

## H03 — HIGH — pages 15,23

**Statement:** H_hat for selected grids is flat at zero; charging waits were unobserved, not zero

**Evidence:** src/simulation/operational_state.py:36; original public.json EWMA records: grids28,36,37,46 have observed zero each slot (128 rows); selected grid46 is observed-zero; other selected grids19,50,75,116 missing

**Correction:** Separate station queue-snapshot means from missing nonstation observations and from completed customer waiting times. Grid46 zero is an observed empty-queue value; no completed charging cycles are demonstrated.

**Scientific code:** NO; documentation correction

## M01 — MEDIUM — pages 4,6,7,28

**Statement:** Actual demand source is left unresolved; causal mean described by comparable weekday/slot

**Evidence:** src/simulation/utc_od_inputs.py:11; scripts/run_multi_episode_od_pilot.py:22; committed forecast protocol JANUARY_HISTORICAL_AVERAGE_DEMAND_V1

**Correction:** State explicitly: corrected run uses January grid/local-half-hour arithmetic mean (not weekday-conditioned CNN historical feature), not a CNN checkpoint. Issue time t-30min; weather availability observation+120min <= issue.

**Scientific code:** NO; documentation correction

## M02 — MEDIUM — pages 8,29

**Statement:** Effective floor rule if present, without exact approved values

**Evidence:** src/pricing/distance_pricing.py:10; src/simulation/distance_pricing_runtime.py:92

**Correction:** Specify max(P_raw,.01 USD) for first five categories, max(P_raw,2.90 USD) for [45,75]; >75 has raw ceiling. Empirical minima are not economically validated. 2604 requests raised; 0 acceptance changes in this run.

**Scientific code:** NO; documentation correction

## M03 — MEDIUM — pages 11,15,27,28

**Statement:** Coefficients .3 and prior DQN settings without explicit master guidance differences

**Evidence:** src/simulation/master_od_contract.py:61; master §10.4 suggests .1–.2; §10.2 approximate warm-up1.5×batch; checkpoint config warm-up1000,batch64 and recorded EWMA .3

**Correction:** Distinguish approved experimental settings from nonbinding master guidance; document .3 and warm-up1000, eight updates/slot, staircase epsilon=max(.1,1-.005 floor(updates/10)). No tuning recommendation.

**Scientific code:** NO; documentation correction

## M04 — MEDIUM — pages 13,15,29

**Statement:** Charging wait minutes without conversion from master slot units

**Evidence:** src/simulation/master_od_contract.py:50; master §6 states charging wait in slots

**Correction:** Document H_slots=H_minutes/30 and Hmax likewise; F_slot=30 F_minute and W_slot=W_minutes/30. Ratios/exponents invariant; no numerical unit defect found.

**Scientific code:** NO; documentation correction

## M05 — MEDIUM — pages 30

**Statement:** OD pricing model source src/rl/od_pricing_dqn.py

**Evidence:** src/rl/distance_pricing_dqn.py:16; src/simulation/distance_pricing_runtime.py:37

**Correction:** Use src/rl/distance_pricing_dqn.py for current 18D masked learner; mark od_pricing_dqn.py as historical13D precursor.

**Scientific code:** NO; documentation correction

## M06 — MEDIUM — pages 2,9,11,29

**Statement:** OD context and reward written only as origin/destination/time

**Evidence:** src/simulation/distance_pricing_runtime.py:46; transitions od shape(N,3)

**Correction:** Name origin/destination/distance-category/time identity. 23818 contexts/slot are not 9572 unique OD pairs. Reward within each triple must filter category; state distance feature is January category median, while passenger ceiling uses individual recorded trip km.

**Scientific code:** NO; documentation correction

## M07 — MEDIUM — pages 4,8,28

**Statement:** Single causal weather narrative obscures distinct passenger-weather source

**Evidence:** src/simulation/distance_pricing_runtime.py:78; scripts/run_multi_episode_od_pilot.py:32

**Correction:** Separate lagged decision weather for DQN from realized slot WeatherCode used by passenger-response sampling. State event-time modeling assumption and do not claim this is one shared persisted-weather input. No demonstrated DQN oracle-weather consumption found.

**Scientific code:** NO; documentation correction

## L01 — LOW — pages 10

**Statement:** Approximate factors 0.9519,1.6091,2.9225,3.5796

**Evidence:** Exact machine ladder is linspace(6.6,94.7,7)/22.354198442390455; rounded factors .2952,.9521,1.6089,2.2658,2.9226,3.5795,4.2363

**Correction:** Round exact factors rather than dividing rounded two-decimal offers. The displayed offered USD amounts are correct to cents.

**Scientific code:** NO; documentation correction

## L02 — LOW — pages 12

**Statement:** S_total = sum_g S_idle

**Evidence:** The equation sums idle supply, not total fleet; the adjacent caution correctly notes this need not equal5000.

**Correction:** Rename aggregate S_idle,total; reserve S_fleet,total for all six status classes.

**Scientific code:** NO; documentation correction

## Important non-findings

Feature1 is NOT a raw-count defect: the basebuilder reads the ledger, but od_contract.od_states explicitly overrides with 30*F_hat before distance context construction. Saved states agree within float32 precision. H_hat is not universally missing: station emptyqueue observations are zero. No model/replay/scientific source was changed. Master §10.3 mixes current-action argmax prose with sampled-action loss notation; do not change the valid sampled-action Bellman implementation to force that ambiguous prose.
