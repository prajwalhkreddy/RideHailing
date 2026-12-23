# Three-action specification — proposed, execution gated

This document defines one candidate evaluation. Source-backed invariants are inherited; new temporal, execution, cohort and decision conventions remain **PROPOSED**. The [JSON contract](proposed_evaluation_contract.json) supplies exact model/source identities and the approval gate. It is not a rollout implementation.

## Inputs and causal boundaries

Use the existing completed seed42 18D/36D/54D models, fixed 128–64 hidden layers, nine logits and one masked softmax. Preserve their exact ordered 9/18/27 positions, mean/population-SD interleaving, normalization bounds, missing-data masks, approved target-and-first-hop support, north-first action indexing and private-preference exclusion. The approved 36D/54D campaign contracts supersede the earlier membership-only document's pending teacher/tie proposals; do not revive its alternative FIRST_MAX rule.

Initial contexts are exactly the saved 7,384 February16–28 UTC/origin identities. A single proposed support subset is determined before policy inference. Every policy and baseline starts from the same retained origin and time. Preserve the private multipliers 0.5,1,1.5, fixed Pbase=$22.354198442390455 and population weights 0.5,0.25,0.25. Since learned inputs are public, learned actions do not become personalized by changing the reported preference group; teacher-target selection is preference-specific.

At each boundary t_k, require a snapshot whose timestamp equals t_k and whose observation cutoff is no later than t_k. The price bundle remains the existing 180-minute completed-trip proxy with raw mean and population SD (ddof=0). Do not replace SD with EWMA deviation or recompute normalization. Completed-trip availability is an explicit historical assumption, not demonstrated operational publication latency. Missing pairs remain unavailable, never zero prices or zero utility.

The source guard requires 2026-02-16 05:00 UTC≤every decision/outcome<2026-03-01 05:00 UTC. The last UTC interval before that upper limit is still February28 in New York. Check this bound before source lookup. The only new data accesses authorized for specification were saved January/February snapshots and graph metadata, not protected trip labels.

## M2: proposed action clock

Let Δ=30 elapsed minutes, copied from `simulation.main_slot_minutes`, and v=15 km/h, copied from `routing.speed_kmph`. These are existing project parameters. The master explicitly says the source files do not provide a numerical speed. Their transfer to this study requires approval.

For a non-STAY edge (x_k,x_{k+1}) with verified `DistanceMeters=d`, physical travel is τ=d/1000/v×60 minutes. Start at t_k, arrive at t_k+τ, and hold at x_{k+1} until t_{k+1}=t_k+Δ. Reject any edge with τ>Δ; do not round travel down, teleport or accelerate it. Cardinal τ=12 minutes and diagonal τ≈16.970562748477143 minutes. Record residual hold Δ−τ. STAY has zero travel distance and a full Δ stationary interval.

The **action** in this proposal is travel-plus-hold, not just travel. Replanning occurs after each complete action interval. No policy decision or U1 measurement occurs at the intermediate physical arrival. No snapshot is invented there. This explicitly resolves the arrival/snapshot mismatch but answers a slot-boundary opportunity question rather than immediate-arrival opportunity. If that question is scientifically unacceptable, M2 remains blocked until a different authoritative timing and exact observation source are supplied.

All three prefixes use t_H=t₀+HΔ. Do not use the 2-minute mini-slot as a 3 km travel interval; it is an existing simulator event clock, not an approved standalone repositioning cadence. UTC elapsed arithmetic is authoritative; local time is retained only for calendar grouping and the February boundary.

## M3: separate execution estimands

**A — learned policy replanning.** At each t_k, reconstruct the selected policy's current state at its actual current grid using the exact snapshot and existing masks. Choose the maximum supported probability, using the first north-first action on exact ties. Execute only that immediate edge or STAY through the full proposed interval. Rebuild state and choose again at the next boundary. No optimizer, replay-memory or FedAvg updates occur. Do not derive a far target from the network's nine-action output.

**B — historical teacher-target path commitment.** At t₀ only, apply each arm's approved native teacher rule to its represented targets and private Pmin: maximum unquantized raw U1, then fewest graph edges, then lexicographic north-first path; preserve the established one-hop equivalent. Require current causal support at target and first hop. Store target, complete graph path, tie identity and input snapshot. Execute the prescribed path one edge per full interval. After target arrival, use STAY for remaining intervals, so every prefix is defined on the same horizon. Do not retarget using future values, reroute around unsupported cells, or replace teacher decisions with learned choices. STAY after target and committed repetition are new proposed execution conventions even though target/path selection is inherited.

B is independently definable from private U1, the initial causal snapshot and graph, without learned outputs or future prices. It is not a future-optimal oracle, a learned-policy result, or an actual trip trajectory. Its future outcomes use the price information available only when the corresponding boundary is reached. No new teacher decisions or labels were produced in this task.

## M1/M4/M5: exact outcomes and diagnostics

For each preference g, define u_g(x,t)=0.5 erfc[(Pmin_g−μ_x,t)/(√2 max(σ_x,t,10⁻⁶))], exactly as the approved raw U1 contract. μ and population σ are in USD. At each prefix H=1,2,3 report separately:

- **Terminal U1:** T_H=u_g(x_H,t_H).
- **Step-averaged U1:** A_H=(u_g(x₁,t₁)+…+u_g(x_H,t_H))/H.

Exclude initial t₀ U1. Do not time-weight the arithmetic mean or duplicate STAY observations within an interval. Each scalar U1 is a modeled tail probability. A_H is an average opportunity score in [0,1], not a joint success probability or a probability derived by adding U1 values. No cumulative-probability result, γ, monetary cost coefficient or revenue estimate is defined. Physical holding time is a measured duration; foregone earnings and monetary waiting costs remain unestimated.

For A and B separately record action and next-grid sequences, STAY/movement counts, traversed distances, actual travel minutes, hold minutes, per-boundary supported/masked actions, missing-price masks, UTC arrival/boundary timestamps, raw price source identity/cutoff, state/normalization identities and any failure reason. Each prefix comprises exactly H choices. Physical movement counts exclude STAY; elapsed time remains 30H minutes. Keep B's initial target/path opportunity separate from its later terminal/average U1.

## M6: fixed common cohort and stop conditions

Proposed cohort C consists of original starting contexts for which every grid in R_k(origin), the set reachable by at most k real directed edges including STAY, has finite nonnegative mean/SD at t₀+kΔ for all k=1,2,3. Retain the original nonempty initial masks; missing origin price at t₀ does not prohibit a valid departure. By requiring support for every possible reachable grid rather than a selected trajectory, C is independent of learned actions, teacher choices and observed utility levels. It also ensures a supported current-cell STAY option at later boundaries; other unsupported observations keep their existing masks.

The computed proposed set is **4,948** starts, excluding **2,436**. It is deliberately conservative and conditions on future support availability. It is not a prospective selection rule known at t₀ and not representative of all original contexts. Do not select a less restrictive cohort after inspecting which policy benefits. Use this same C for all prefixes, policies, preferences and both estimands. Publish original and retained counts and excluded identities. Local-day retained counts vary 376–388; preserve both equal-context and equal-day summaries.

Normal termination is after three complete action intervals. B reaches a target early and then stays; A may revisit cells and may stay repeatedly. A graph/source/support/nonfinite/timestamp mismatch within the retained cohort is a correctness failure: stop and report the exact record; invalidate comparative completion rather than dropping that trajectory. Dataset boundary crossing fails before access. No pairwise deletion, stale-source substitution, utility imputation or automatic extra experiment is permitted.

## M7: predeclared comparison and descriptive uncertainty

For each H, group and estimand, pair outcomes on exact starting UTC/origin identity. Report 36D−18D,54D−18D,54D−36D for T_H and A_H. Also report A−B within each dimension; never use B's success to claim A learned it. Mix preference-specific paired outcomes using 0.5/0.25/0.25; do not pool groups as independent observations.

The proposed primary gate is H=3 for learned A. An expanded policy earns the label **directional modeled-utility improvement** only when both mixed mean paired differences are strictly positive versus 18D and neither endpoint is negative for any homogeneous group. Every temporal, support, denominator and preservation check must pass. Report all other results regardless of gate outcome. This is a proposed directional rule, not a source-calibrated practical-effect threshold, significance test or evidence of real-world benefit.

Compute paired context differences first. Aggregate within New York calendar day, and publish daily counts, mean differences, empirical SD/IQR/range/sign counts, equal-context mean and equal-day mean. The 13 days are temporally dependent descriptive blocks; do not calculate an independent-context confidence interval or treat them as independent training seeds. Existing one-hop replications cannot establish multi-hop seed robustness. No repeated training, new seeds, resampling or tuning is part of this evaluation contract.

## Approval and implementation gates

Approve M2 (timing transfer), M3 (two execution conventions), M6 (common cohort) and M7 (directional criterion) explicitly. A later implementation must bind the approved contract fingerprint, three checkpoints, graph, normalization, source prices, timing configuration and cohort hash; reject mismatches before inference. Its tests must confirm source cutoffs, no unsupported intermediate lookup, actual edge reachability, fixed prefix counts, hard stop, failure accounting and frozen weights. Re-run static feasibility if any bound source changes; do not silently refresh an approved manifest.

**No execution follows from this specification.** A separately authorized frozen evaluator is still required. The current script implements static preflight checks only and fails the execution-approval guard for this proposed contract.
