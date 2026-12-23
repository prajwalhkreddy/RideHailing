# Recording 18: proposed three-action evaluation specification

**Specification validated; execution NOT authorized.** The exact proposed definitions are in [proposed_evaluation_contract.json](proposed_evaluation_contract.json). Four explicit approvals remain. No rollouts, model inference, teacher-label generation, training or integrated MD3 changes occurred.

**Critical result:** immediate-arrival replanning cannot use exact observations from the saved bundle. Cardinal travel takes **12 minutes**, diagonal travel **16.970563 minutes** at the existing project speed of **15 km/h**. Across **958 directed edges × 52 initial decision times = 49,816 edge/time pairs**, none of these moving arrivals has an exact saved price snapshot. The bundle has 30-minute observations; a timestamp interval is not a physical edge duration.

The proposed alternative keeps physical travel and decision timing distinct: traverse one graph edge at the existing speed, remain stationary for the rest of the documented 30-minute main slot, and replan at the next exact snapshot. **STAY occupies the whole 30-minute interval.** This transfers existing simulator parameters but introduces an explicit standalone travel-plus-hold convention. It is proposed, not already approved by the static routing campaigns.

## Proposed evaluation in one view

| Item | Exact definition |
|---|---|
| Horizon | Maximum three action intervals; report prefixes H=1,2,3 at t₀+30/60/90 elapsed minutes. |
| Physical movement | One existing directed graph edge per action, or STAY. Actual edge travel duration is distance/speed; record arrival and residual stationary hold separately. No jumps. |
| Policy arm A | Each frozen 18D/36D/54D policy uses its current public state and approved masks; execute masked argmax with historical north-first ties. Recompute the state and decision after each complete action interval. |
| Teacher arm B | For each native 9/18/27-position teacher and preference, choose a target/path once using the initial causal snapshot and approved raw-U1/shortest/lexicographic rule. Execute its edges in order; STAY after reaching the target. No retargeting, future-price optimization or learned-policy substitution. |
| Information | Exact snapshot at each decision/evaluation boundary; observation cutoff≤decision. No interpolation, forward filling, nearest-time lookup or intermediate-arrival observation. |
| Outcomes | Terminal T_H=U1(x_H,t_H); step average A_H=(1/H)Σₖ₌₁ᴴU1(x_k,t_k). Exclude initial U1. Report these separately. The average is a modeled score, not a joint or cumulative success probability. |
| Preferences | Pmin=0.5/1/1.5 × $22.354198442390455; mixed weights 500/250/250. Public inputs contain no Pmin. |
| Costs and discount | No monetary/net-cost score and no discount parameter. Report physical distance, elapsed travel and hold time. An unmeasured cost is not zero. |
| Boundary | Preserve February16–28 New York development contexts; timestamps/outcomes must be before 2026-03-01 05:00 UTC. No protected March labels. |

Full details, formula definitions and stop conditions: [scientific specification](scientific_specification.md). Source evidence and limitations: [source-feasibility report](source_feasibility_report.md).

## M1–M7 and approvals

[Machine-readable decision register](decision_register.csv).

| Item | Resolution/status | One explicit decision still needed |
|---|---|---|
| M1 outcomes | Defined by current user design: terminal and equal-step-average raw U1, reported separately. | None for these definitions; proposed primary success rule is M7. |
| M2 timing | **PROPOSED.** Existing 15 km/h physical travel plus residual hold to each 30-minute boundary; STAY lasts 30 minutes. | Approve this combined temporal transfer for the standalone evaluation. If immediate-arrival replanning is required instead, exact intermediate snapshots and an authoritative positive STAY duration are missing. |
| M3 execution | **PROPOSED.** Greedy learned-policy replanning and a separate initial-target-committed historical teacher baseline, with post-target STAY. | Approve these two deterministic execution conventions as separate estimands. |
| M4 costs | Resolved for this raw-U1-only design: costs unestimated, distance/time reported, no net-economic claim. | None; adding economic costs would require a separate contract. |
| M5 discount | Resolved for the requested raw terminal/step-average scores: no discount-factor field is evaluated. | None; no numerical gamma is silently selected. |
| M6 population | **PROPOSED.** One conservative, path-independent support cohort for every arm, preference, estimand and prefix. | Approve the fixed 4,948-start cohort and explicit exclusion of 2,436 original contexts. |
| M7 success | **PROPOSED.** A directional modeled-utility criterion and descriptive temporal uncertainty, without seed robustness or significance claims. | Approve the joint terminal/average criterion stated below; it does not establish practical effect size or real-world benefit. |

**Proposed success:** for learned arm A, compare each expanded policy with 18D on paired H=3 outcomes. Call it a *directional modeled-utility improvement* only if both mixed-population mean differences T₃ and A₃ are positive, neither outcome decreases in any H05/H10/H15 group, and all validity/denominator checks pass. Report all three arm pairs and all prefixes regardless of this gate. Teacher results cannot substitute for learned-policy results.

## Data feasibility and population qualification

All **624 February snapshots** are half-hourly. Exact snapshots exist at t₀, t₀+30, +60 and +90 minutes for all **52** original starting times. All graph edges complete before the next proposed boundary. This supports the proposed boundary-time measurements; it does not supply an arrival-time observation.

Price support is incomplete. The original starts contain **7,196 finite origin-grid price pairs out of 7,384**; missing origin price does not automatically prohibit a supported departure. The proposed common cohort instead requires finite prices at every grid reachable in ≤k edges, including STAY, at each future prefix k=1,2,3. It retains **4,948** starts and excludes **2,436**. This is conservative: some excluded starts might support the actions a particular policy would choose. Selection uses only graph structure and future support availability, not policy outputs, utility values or new teacher decisions. It conditions on future availability and therefore remains a **retrospective, support-complete research cohort**, not a claim that its membership is knowable prospectively.

[All proposed start identities](proposed_common_start_population.csv) · [Daily denominators](proposed_population_by_day.csv) · [Exact snapshot coverage](snapshot_coverage.csv) · [Edge timing checks](edge_timing_feasibility.csv)

## Validation and preservation

[Final validation](final_validation.json) · [Tests](tests.json) · [Source hashes](provenance.json) · [Preservation](preservation_validation.json) · [Machine-readable source feasibility](source_feasibility.json) · [Timing source excerpts](source_timing_evidence.json).

**40 tests passed:** 18 new static timing/support checks and 22 existing static geometry regressions. No campaign validation or simulation was repeated.

The new [static checker](../../../scripts/prepare_recording18_multistep_spec.py) and [focused tests](../../../tests/test_recording18_multistep_spec.py) perform timestamp arithmetic, graph reachability and support checks only. The three final checkpoints are hashed without loading models. Existing campaigns, the prior [comparison/protocol package](../../publication/recording_18_three_hop_comparison_v1/README.md), Equation (19), raw U1, calibration and MD3 code remain unchanged.

**Next action:** approve M2/M3/M6/M7 as a complete versioned specification. Any later execution requires a separate explicit authorization and a frozen evaluator; this package cannot launch an experiment.
