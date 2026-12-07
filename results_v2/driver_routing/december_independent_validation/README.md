# December independent driver-routing validation

**Bounded diagnostic PASS; not a full training or operational-performance certification.** User-approved arms were executed independently of pricing, with no local/global optimizer updates. Historical scientific artifacts and active MD3 contracts were preserved.

## Controlled experiment

Two one-hop decisions: March 1, 2026, 00:00 and 00:30 New York (05:00 and 05:30 UTC); movement ends at 01:00 local. Each arm starts the same fresh uniform-grid fleet: 5,000 vehicles, 500 EVs, seed 42, persisted driver profiles, 142 valid grids, original costs and energy settings. The first March development boundary was chosen without outcome selection.

- **A — HISTORICAL_PRICE_ONLY_V1:** explicitly disable U2 through a diagnostic state view. Canonical frequency values remain available in evidence; the computational mask is not called an observed zero.
- **B — HISTORICAL_PRICE_FREQUENCY_V1:** enable U2 using historical completed-trip frequency as a proxy, not observed dispatch-decision frequency.

Both use the verified pre-January-25 18:30 fare bootstrap and identical subsequent price EWMAs. No DQN price is read. Historical pickups are taken from the preceding 30-minute interval, and only valid trips completed by the decision boundary supply fares/counts. The 23:30 February 28 interval initializes the first decision's update. Immediate availability on completion is a research assumption, not verified TLC publication latency. Same-slot trips unfinished at the boundary are excluded, not backfilled. This completion censoring biases the proxy toward shorter trips and is a substantive limitation.

Three input intervals contain 13,214 source rows: 190 invalid, 6,238 unfinished at their respective cutoffs, and **6,786 eligible completed trips** (2,364 / 2,256 / 2,166). [Reconciliation](historical_observation_reconciliation.csv) records exact windows and identity hashes. [Fare prior support](fare_prior_support.csv) reports per-grid historical counts/source levels; pooled fallback counts must not be summed as independent samples.

## Results

| Arm | Slot | STAY | Move | Movement km | EV energy consumed kWh |
|---|---:|---:|---:|---:|---:|
| A | 1 | 3,843 | 1,157 | 3,900.953678 | 65.087825 |
| A | 2 | 4,656 | 344 | 1,191.058008 | 17.163961 |
| B | 1 | 2,554 | 2,446 | 8,481.229432 | 130.239610 |
| B | 2 | 4,300 | 700 | 2,534.924240 | 30.869091 |

**20,000/20,000 selected actions match the maximum feasible candidate utility**, including the lowest-action-index tie-break. Mean chosen utility is 0.768544 in A and 1.113008 in B; these are different objectives because B includes U2, so their levels do not measure a performance improvement. Exact independent repeats match both arms.

All moves stay within the original nine-action topology (STAY plus eight feasible one-hop directions), finish within the half-hour, conserve 5,000 vehicles, and preserve EV station-reserve feasibility. Non-EVs consume no battery energy. There were **zero charging branches/events**; no waiting time was fabricated. Existing charging safety tests passed, but this experiment does not validate live charging queue dynamics.

## Utilities and restricted evidence

U1 is the normal-tail probability using the driver's minimum price, grid mean and safeguarded deviation. U2 = 1 − exp(−F_hat × W_max), with frequency in trips/minute and tolerance in minutes. Reposition cost is 0.25 × distance_km/(3√2), dimensionless utility units, not USD. Existing sigma and wait safeguards remain unchanged.

[Candidate examples](candidate_utility_examples.csv) contain private preferences and are **restricted local research evidence**, not platform-facing output. The directory is mode 0700 and this CSV mode 0600. Initially recorded examples cover vehicle IDs 0–19 (non-EVs). Five EVs per arm additionally have slot-1 candidate values recomputed from recorded state and identical seeded initial energy, explicitly labeled separately and checked against the recorded chosen action; all EV decisions are included in [full action validation](routing_action_validation.csv). Candidate rows retain canonical frequency, U2 enabled/disabled, U1/U2/cost/total, feasibility and chosen flags. [Mean utility by grid](mean_utility_by_grid.csv) reports counts and means rather than inventing values for unoccupied grids.

## Actual supply and EWMA evidence

[Supply matrix](grid_supply_matrix.csv) contains directly captured 142-grid idle counts at 00:00, 00:30 and 01:00 for each arm. The final row is an endpoint, not an executed third decision. All rows sum to 5,000. [Supply balance](supply_balance.csv) compares these snapshots to the previous interval's completed-trip proxy. This is descriptive stock-minus-flow arithmetic, **not a service deficit or unmet-demand measurement**: no passenger dispatch occurs in this standalone experiment.

[EWMA trajectories](ewma_trajectories.csv) contain actual diagnostic per-grid states, observation counts and previous-mean MAD, identical across arms. With alpha=beta=delta=kappa=0.3:

- μ_t = 0.3 × mean(fares) + 0.7 × μ_previous.
- σ_t = 0.3 × mean(|fare − μ_previous|) + 0.7 × σ_previous.
- F_t = 0.3 × completed_trip_proxy_count/30 + 0.7 × F_previous (per minute).
- H_t retains its explicit initial prior of zero minutes because **no charging-wait observations exist**. The observed-wait field stays null. When observations exist, the retained implementation uses 0.3 × observed_wait + 0.7 × H_previous.

No fare observation retains μ and σ; zero completed-trip count decays F. The initial bootstrap deviation is the historical stored standard deviation; subsequent updates follow previous-mean absolute deviation. Eq. 8 measurement validity is not established by its unchanged prior. Trip adapters use the existing recurrence's successful-status field strictly as a computational adapter; they are not claimed simulator dispatch assignments.

## Historical evidence recovered without execution

The saved March12 online experiment contributes [learning summaries](routing_learning_summary.csv), [movement aggregates](historical_movement_summary.csv) and [routing probabilities](routing_probability_summary.csv): **19,342 local updates**, four equal-client NONPRIVATE FedAvg rounds, mean local CE 10.425753 → 7.058232. Decreasing training loss and changed probabilities do not establish policy convergence or sensible movement by themselves. Its pricing was joint/generated, so it is not arm A or B.

The verified slot-2 checkpoint gives **one exact slot-3 starting snapshot**, March12 05:00 UTC: 3,533 idle vehicles, total fleet 5,000. See [recovered supply](recovered_slot3_start_supply.csv) and [recovered EWMA boundary](recovered_ewma_boundary.csv). The checkpoint clock is already the next slot's start, with no subsequent advancement; no end-state back-extrapolation was used. Complete earlier supply/vehicle trajectories were not recovered or fabricated. Checkpoint tensors were not loaded into models.

## Figures, tests and provenance

- [Movement counts](figures/movement_counts.png)
- [Actual supply heatmaps](figures/supply_heatmap.png)
- [EWMA component trajectories](figures/ewma_components.png)
- [Configuration](configuration.json), [provenance](evidence_provenance.json), [validation](validation.json), [26 passing focused tests](tests.txt)
- Reproduction entry point: `scripts/validate_december_driver_routing.py` (refuses to overwrite completed validation).

Tests cover U1/U2/U3, costs, tie-breaking, masks, one-hop timing, unreachable stations, EV/non-EV arrival guards, historical behavior, EWMA zero/missing observations and temporal state access. New tests independently check master recurrences and that arm A's U2 mask does not mutate observed/proxy state. No protected-period data, CNN training, pricing learning or routing optimizer updates were used. Historical saved learning remains separate evidence.

## Adequacy and next task

The approved **two-slot utility, movement, supply and historical-price comparison gate passes**. No evidence justifies two/three-hop expansion. The full routing research protocol remains provisional: no observed charging waits, no charging branch exercised, completion-censored frequency, assumed record availability, no dispatch/service evaluation, and no convergence claim. Complete historical supply and per-vehicle paths remain unavailable.

**One next task:** freeze the corrected campaign's routing-observation and logging contract, explicitly resolving the completed-trip frequency estimand/availability assumption and requiring slot-start supply, candidate/energy decisions, per-hop arrival events and per-grid EWMA observations. Do not start a 50-episode campaign as part of this task.

[Grid inflow/outflow](grid_movement_counts.csv) reconciles each next supply snapshot exactly. [Surplus/deficit proxy totals](surplus_deficit_proxy_summary.csv) remain descriptive, not unmet demand.
