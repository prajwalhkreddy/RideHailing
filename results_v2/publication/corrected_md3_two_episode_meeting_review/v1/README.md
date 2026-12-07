# Corrected MD3 two-episode meeting review — v1

REVIEW_READY. 32 slots; 762,176 OD transitions; 142 valid grids. Per-context exploration branch and Q-values were not recorded. Epsilon is a probability, not an observed exploration rate. Two episodes do not establish convergence or superiority. Charging-cycle coverage remains limited to recorded events. Weather uses assumed 120-minute persistence. Idle supply is supplemental context, not an 18D pricing feature. No full individual vehicle trajectories are reconstructed.

The frozen 169D routing schema contains nine one-hop positions (STAY,N,NE,E,SE,S,SW,W,NW), each with mu, sigma, F_hat (27 values), followed by H_hat for all 142 grids. Infeasible position triples are zero placeholders and a separate nine-action mask is enforced. Source: src/routing/final_state.py; src/simulation/distance_pricing_runtime.py:111; src/simulation/diagnostic_capture.py.

Start supply is captured before slot processing. Requests arrive during the slot; assignments earn revenue at dispatch. Private routing uses operational.state_for(slot_start); route_idle precedes complete_slot. Thus previous EWMA estimates are available to current decisions; updated estimates are committed at slot end for subsequent decisions. In-transit vehicles remain attributed to their last occupied grid. Episode boundaries may reset physical state; supply differences are computed within episodes only.

## Files

- [Word report](Master_Review_DQN_State_Routing_Grid_Supply.docx)
- [Data dictionary](DATA_DICTIONARY.md)
- [Provenance](provenance.json)
- [Validation](validation.json)
- [All OD transitions](tables/all_od_transitions.csv)
- [Representative decisions](tables/representative_decisions.csv)
- [action_counts.csv](tables/action_counts.csv)
- [episode_01_slot_start_idle_supply_matrix.csv](tables/episode_01_slot_start_idle_supply_matrix.csv)
- [episode_02_slot_start_idle_supply_matrix.csv](tables/episode_02_slot_start_idle_supply_matrix.csv)
- [episodes.csv](tables/episodes.csv)
- [events.csv](tables/events.csv)
- [exclusions.csv](tables/exclusions.csv)
- [factor_distance_counts.csv](tables/factor_distance_counts.csv)
- [fleet_reconciliation.csv](tables/fleet_reconciliation.csv)
- [grid_statistics_all.csv](tables/grid_statistics_all.csv)
- [grid_supply_demand_movement.csv](tables/grid_supply_demand_movement.csv)
- [losses.csv](tables/losses.csv)
- [mask_distance_counts.csv](tables/mask_distance_counts.csv)
- [passenger_condition_summary.csv](tables/passenger_condition_summary.csv)
- [reward_composition.csv](tables/reward_composition.csv)
- [selected_grids.csv](tables/selected_grids.csv)
- [slot_start_idle_supply_tidy.csv](tables/slot_start_idle_supply_tidy.csv)
- [slots.csv](tables/slots.csv)
- [supply_changes.csv](tables/supply_changes.csv)
- [utility.csv](tables/utility.csv)
- [Figure 1: Action counts by committed slot (1–16 Episode 1; 17–32 Episode 2)](figures/actions.png)
- [Figure 2: Selected factors by distance category (counts)](figures/factors.png)
- [Figure 3: Fraction of contexts permitting each action](figures/masks.png)
- [Figure 4: Successful-dispatch reward by slot (USD)](figures/reward.png)
- [Figure 5: Recorded pricing optimizer loss; no convergence claim](figures/loss.png)
- [Figure 6: Configured epsilon at slot start; branch outcomes unavailable](figures/epsilon.png)
- [Figure 7: Zero versus nonzero OD-context rewards](figures/reward_composition.png)
- [Figure 8: Routing input mu: previous-slot estimates available to decisions](figures/grid_mu.png)
- [Figure 9: Routing input sigma: previous-slot estimates available to decisions](figures/grid_sigma.png)
- [Figure 10: Routing input F_hat: previous-slot estimates available to decisions](figures/grid_F_hat.png)
- [Figure 11: Routing input H_hat: previous-slot estimates available to decisions](figures/grid_H_hat.png)
- [Figure 12: Episode 1: beginning-of-slot idle vehicle supply](figures/supply_ep1.png)
- [Figure 13: Episode 2: beginning-of-slot idle vehicle supply](figures/supply_ep2.png)
- [Figure 14: Idle supply minus eligible arrivals (descriptive, different times)](figures/imbalance.png)
- [Figure 15: Start idle supply, forecast demand and later eligible arrivals](figures/supply_demand.png)
- [Figure 16: Recorded grid inflows/outflows; not reconstructed trajectories](figures/movement.png)
- [Original passenger partition 000001](evidence/passengers/000001.csv)
- [Original passenger partition 000002](evidence/passengers/000002.csv)
- [Original passenger partition 000003](evidence/passengers/000003.csv)
- [Original passenger partition 000004](evidence/passengers/000004.csv)
- [Original passenger partition 000005](evidence/passengers/000005.csv)
- [Original passenger partition 000006](evidence/passengers/000006.csv)
- [Original passenger partition 000007](evidence/passengers/000007.csv)
- [Original passenger partition 000008](evidence/passengers/000008.csv)
- [Original passenger partition 000009](evidence/passengers/000009.csv)
- [Original passenger partition 000010](evidence/passengers/000010.csv)
- [Original passenger partition 000011](evidence/passengers/000011.csv)
- [Original passenger partition 000012](evidence/passengers/000012.csv)
- [Original passenger partition 000013](evidence/passengers/000013.csv)
- [Original passenger partition 000014](evidence/passengers/000014.csv)
- [Original passenger partition 000015](evidence/passengers/000015.csv)
- [Original passenger partition 000016](evidence/passengers/000016.csv)
- [Original passenger partition 000017](evidence/passengers/000017.csv)
- [Original passenger partition 000018](evidence/passengers/000018.csv)
- [Original passenger partition 000019](evidence/passengers/000019.csv)
- [Original passenger partition 000020](evidence/passengers/000020.csv)
- [Original passenger partition 000021](evidence/passengers/000021.csv)
- [Original passenger partition 000022](evidence/passengers/000022.csv)
- [Original passenger partition 000023](evidence/passengers/000023.csv)
- [Original passenger partition 000024](evidence/passengers/000024.csv)
- [Original passenger partition 000025](evidence/passengers/000025.csv)
- [Original passenger partition 000026](evidence/passengers/000026.csv)
- [Original passenger partition 000027](evidence/passengers/000027.csv)
- [Original passenger partition 000028](evidence/passengers/000028.csv)
- [Original passenger partition 000029](evidence/passengers/000029.csv)
- [Original passenger partition 000030](evidence/passengers/000030.csv)
- [Original passenger partition 000031](evidence/passengers/000031.csv)
- [Original passenger partition 000032](evidence/passengers/000032.csv)

## Meeting decisions

- Is a separately authorized longer campaign justified after this methodology review?
- What independent evaluation/control and convergence criteria should be frozen before performance claims?
- Should future instrumentation record per-context exploration branch and Q-values?
- What observed charging coverage and weather-availability evidence are required for deployment claims?

Word visual QA is incomplete: LibreOffice/soffice is unavailable. Structural and embedded-media validation is performed.

- [Observation availability](tables/observation_availability.csv)

The portable ZIP is in the parent version collection; its hash and CRC validation are recorded in zip_validation.json beside it.
