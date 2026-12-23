# Recording 18: static multi-hop geometry candidates

**Status: STATIC_CANDIDATE_VALIDATED. Scientific approval and training remain blocked.**

Implemented separately versioned 25-position/50D and 49-position/98D public-state and private teacher-diagnostic builders. The 9-position/18D historical layout is retained as a reference. All variants keep nine immediate physical actions: STAY, N, NE, E, SE, S, SW, W, NW. These candidates are not the unspecified 36D/54D layouts.

## Implementation and evidence

- [New static builders](../../../src/routing_study/multihop_candidate.py), [tests](../../../tests/test_recording18_multihop_geometry.py), [reproduction script](../../../scripts/validate_recording18_multihop.py).
- [Source reconciliation](source_reconciliation.md) and [candidate geometry contract](candidate_geometry_contract.json): exact ordered offsets, action translation, source identities, path/target tie rules and unresolved approvals.
- [Offset maps](offset_maps.csv): interleaved mean/population-SD feature indices and centre distances.
- [First-hop examples](first_hop_examples.csv): actual Grid 0→1, Grid 0→10, Grid 0→6, and the Grid 0→3→10 alternative. Geometry only; no invented fare or vehicle trajectory.
- [Boundary validation](boundary_validation.csv): 426 origin/hop layouts, covering all 142 grids and all three radii.
- [Action/mask validation](action_mapping_validation.json) and [private teacher utility diagnostics](teacher_utility_validation.json): separate target and immediate U1, immediate regret, target regret and horizon gap.
- [Test results](tests.json), [test log](tests.log), [provenance](provenance.json), [final validation](final_validation.json).

## Findings

**59 tests passed.** Every reachable target maps to STAY or an actual neighbour. No duplicate grids or off-raster physical moves occur. Missing, unused and disconnected positions stay raw NaN; model zeros are structural placeholders accompanied by explicit geometry/observation masks, never fabricated zero fares. Genuine observed zero-valued statistics remain distinct.

The candidate retains the historical fewest-edge, lexicographic path. Grid 0→10 selects SE then S (0→4→10). S then SE (0→3→10) is an equal-length alternative but not silently substituted. Supported targets with unsupported deterministic first-hop prices are ineligible. Empty masks fail closed; no fallback STAY is invented.

36 static comparisons against the existing supported builder match states, candidate actions, destinations and raw utilities. These use only four fixed origins and the three existing preference multipliers from one saved January window; they are not a new teacher dataset, model evaluation or performance experiment. No learned model is loaded. Counts for all-grid causal support are in the action validation JSON; absence of support is reported rather than filled.

Utility uses original unquantized U1 and population SD with the existing 1e-6 safeguard. Public state construction accepts no Pmin. Normalization reuses E1 training-fitted channel scales, retaining finite out-of-range values and counting them. Master Eq6 absolute deviation is not substituted for SD. No U2/U3, cost, charging or DQN pricing is introduced.

## Approval and preservation

The contract freezes the candidate's identity for reproducible static inspection, not scientific adoption. D1/D2 ordered higher-hop geometry, D3 dimensions, D4 indexing/ties, D5 path/target ties and D6 boundary/support rules still require explicit approval. Historical north-first one-hop behavior and the master left-first discrepancy (5,720 tie-sensitive historical labels) are preserved. No random ties, truncation or duplicate-cell filling are introduced.

Existing sources, evidence and E1/E4/E7 final checkpoint hashes are verified unchanged; weights are hashed only, never deserialized. No training, inference, simulation, new seeds, learning-rate experiment, DP, protected labels or integrated MD3 changes. The training gate rejects this candidate contract.

Next single task: obtain explicit D1-D6 approval using these exact arrays and path examples, then bind the approved version to future input/checkpoint compatibility gates. Do not launch a higher-hop experiment before that approval.
