# Source feasibility and authority reconciliation

## Authoritative sources and their scope

1. The [prior future protocol](../../publication/recording_18_three_hop_comparison_v1/future_multistep_evaluation_protocol.md), source availability inventory and prior +30/+60/+90-minute table are hash-verified and preserved. The old inventory established timestamp availability only; it did not establish physical travel durations.
2. The approved 18D/36D/54D campaign contracts bind models, selected memberships, first-hop output semantics, raw U1, support and historical paths. The 54D approval wrapper approves its retained scientific specification despite historical PROPOSED strings inside that specification. Neither campaign supplies an arrival-time multi-step clock. The earlier membership-only document's proposed alternative tie rule is not adopted here.
3. `config/config.yaml` specifies main slots 30 minutes, mini-slots 2 minutes, routing speed 15 km/h and maximum reposition time 30 minutes. `OperationalRouting.start_next_hop` uses edge distance/speed; STAY sets no positive travel countdown. `ProductionExperiment.run_slot` calls routing once per completed main slot. Fleet idle waits advance with the surrounding clock. These are implementation facts, not proof of an approved Recording 18 multi-step protocol.
4. The combined master, paragraphs 48,580,727–728,813,815–816 (zero-based extracted paragraph indexing), describes slot/mini-slot examples, allows multiple repositioning opportunities, calls for an explicit timing decision, and states that the source files supply no numeric speed. [Exact extracted source evidence](source_timing_evidence.json) preserves these distinctions.
5. The graph is the verified 142-grid,16×16 raster with3 km cells and958 directed one-hop edges. Distances are3000 m for cardinal actions and3000√2 m for diagonal actions. Geometry fingerprint agrees with the approved membership. Historical graph construction has January–March lineage; this is not a newly prospective January-only spatial fit. No underlying March trip labels were opened.
6. `UTC_ELAPSED_NY_CALENDAR_V1` and `OD_AWARE_UTC_ELAPSED_V1` establish aware UTC elapsed arithmetic and separate New York calendar meaning. The standalone specification adopts those principles without modifying or running the OD simulator.

## Exact timing contradiction

At15 km/h, cardinal arrival is12 minutes after departure and diagonal arrival is16.970562748477143 minutes after departure. Saved February snapshots are exactly30 minutes apart, with observation cutoffs equal to their snapshot timestamps. All 49,816 original-start-time/moving-edge combinations lack an exact arrival-time price snapshot. The movement function returns zero travel duration for STAY; a positive standalone STAY decision interval is not established by that return value.

Therefore **immediate-arrival replanning with exact contemporaneous snapshots is blocked**. Nearest-snapshot selection could expose a future observation; carrying the old snapshot would introduce an unstated stale-input/outcome convention. Neither is implemented. A 2-minute mini-slot also cannot stand for a 3 km trip. No interpolated prices, invented speed or fabricated travel observation is introduced.

## Proposed source-supported transfer, pending approval

All existing edges fit inside the documented 30-minute slot at the configured speed. The proposal distinguishes physical arrival from the next decision: travel 12 or 16.970563 minutes, then hold 18 or 13.029437 minutes; STAY holds 30 minutes. Every original start has exact observations at t₀ and the next three boundaries. There are **624** half-hourly snapshots for February16–28 local time. The last UTC timestamp is March1 04:30, still February28 23:30 New York. Original starts plus 90 minutes remain inside this interval.

This convention is **feasible with the saved sources**, but it has not been historically approved for this standalone study. It trades immediate-arrival decisions for slot-boundary decisions. Approval must explicitly cover the temporal transfer; otherwise the original timing blocker remains.

## Support coverage and proposed denominator

At the 52 starting times, 7,196/7,384 origin/time pairs have finite prices. Some original contexts still have supported neighboring actions despite missing current-grid price. Future intermediate support cannot be inferred solely from target/first-hop support at t₀.

The proposed model-independent graph envelope checks all grids reachable within each of the first three edge budgets against the corresponding exact future snapshot. It retains 4,948 starts and excludes 2,436; no network decisions, target utilities or labels are computed. Retained daily counts are 376 for February16–23 and 388 for February24–28. This intentionally over-excludes paths compared with policy-specific feasibility and requires explicit approval. Membership conditions on future availability, not future utility levels; do not claim prospective cohort selection.

Evidence: [all edges and durations](edge_timing_feasibility.csv), [208 start/prefix snapshot checks](snapshot_coverage.csv), [7,384 proposed eligibility records](proposed_common_start_population.csv), [daily reconciliation](proposed_population_by_day.csv), [machine-readable findings](source_feasibility.json).

## Remaining scientific gates

- M2: approve existing speed and slot duration with explicit travel-plus-hold and 30-minute STAY.
- M3: approve greedy replanning for A and an initial causal teacher-target path with post-target STAY for B.
- M6: approve the conservative 4,948-start common cohort and its retrospective selection limitation.
- M7: approve the directional joint T₃/A₃ criterion without a practical-effect or significance claim.

M1 terminal/step-average definitions, M4 raw-U1-only scope and M5 absence of discounting follow the requested design. Monetary/discount parameters remain absent, rather than being assigned zero or one. Future execution still requires a separately authorized frozen evaluator and validated implementation. No trained model, historical contract or original evidence was altered.
