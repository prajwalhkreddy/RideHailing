# Recording 17 geometry source reconciliation

**36D/54D: BLOCKED — exact offset sets are not documented in the available sources.** No new state builder or runtime mapping was implemented. This record does not amend the active 18D scientific contract.

## Source coverage

| Source | Locator | Finding |
|---|---|---|
| [Recording 17 Equation (19) guide](../../../notebooks/plan/masterdocument/Final_Routing_Policy_Implementation_Guidelines_Recordings_17_Equation19.docx) | §2, XML paragraphs 69–89; §4 paragraph 166 | Explicit 9/18/27 positions and 18/36/54 features; interleaved mean/SD. No ordered 18/27 offset sets. |
| [Combined master](../../../notebooks/plan/masterdocument/FINAL_COMBINED_MASTER_DOCUMENT_NO_CONTENT_OMITTED.docx) | XML paragraph 50 | Current position 1; neighbours 2–9 clockwise starting left; fewer neighbours at boundaries. |
| [Master 1](../../../notebooks/plan/masterdocument/MASTER%20DOCUMENT1.docx) | XML paragraph 50 | Same left-first clockwise indexing; no exact 18/27 offset sets located. |
| [Master 2](../../../notebooks/plan/masterdocument/MASTER%20DOCUMENT2.docx) | Document text | No exact 18/27 offset specification located. |
| [Recording 16/16(2) roadmap](../../../notebooks/plan/masterdocument/Recording_16_16_2_Implementation_Roadmap.docx) | §4; XML paragraphs 63–81 | Current plus eight neighbours; approximate expanded-neighbour counts and first-hop execution, not an exact 18/27 geometry. |

XML paragraph indices are zero-based `word/document.xml` paragraphs, not page numbers. The guide-cited original paper and separate Recording 17 transcripts were not located in the bounded available source locations. No claim of independent paper/transcript verification is made. The existing [hop schema](../recording_16_standalone_study/hop_state_schema.json) and [geometry implementation](../../../src/routing_study/core.py) specify **9/25/49** positions (18/50/98 features), not the required 9/18/27. Approximate earlier counts do not establish an exact geometry.

## Documented versus missing

The guide explicitly requires interleaved `[mu1, sigma1, ...]`, nine relative action outputs, and dimensions 18/36/54. It does not identify which 18 or 27 unique cells to observe, their order, whether expanded sets include the origin, or how to preserve those dimensions at boundaries. The historical implementation expands graph-reachable neighbourhoods; it cannot be truncated or reinterpreted as the new contract. No offset subsets, duplicated grids, padding or remapping are proposed here.

The existing one-hop implementation is fully specified below. Rows increase southward and columns eastward; distances are centre-to-centre metres. The final column is a **documentation translation only**, not an active label conversion.

| Active code / active one-based label | Direction | Δrow | Δcolumn | Distance (m) | Master left-first label |
|---|---|---|---|---|---|
| 0 / 1 | STAY | 0 | 0 | 0.000000000 | 1 |
| 1 / 2 | N | -1 | 0 | 3000.000000000 | 4 |
| 2 / 3 | NE | -1 | 1 | 4242.640687119 | 5 |
| 3 / 4 | E | 0 | 1 | 3000.000000000 | 6 |
| 4 / 5 | SE | 1 | 1 | 4242.640687119 | 7 |
| 5 / 6 | S | 1 | 0 | 3000.000000000 | 8 |
| 6 / 7 | SW | 1 | -1 | 4242.640687119 | 9 |
| 7 / 8 | W | 0 | -1 | 3000.000000000 | 2 |
| 8 / 9 | NW | -1 | -1 | 4242.640687119 | 3 |

**Numbering discrepancy:** the combined master and Master 1 start clockwise numbering from the left; the frozen runtime starts north. `action_to_manuscript(code)` currently returns `code+1`, which does not implement the master's directional numbering. Runtime state, labels and movement remain internally consistent, but literal source-numbering compliance is not established. A pure direction-preserving permutation differs from changing tie priority. Applying left-first tie priority to the saved raw utilities would change **5,720/192,000 labels**; the source does not explicitly mandate that tie priority. No labels or code were changed.

## Grid, boundary, support and execution semantics

The true-3-km grid has 142 valid cells on a 16×16 raster (114 unused cells), with 958 directed neighbour links. Source `LatticeID = Row*16 + Column`; compact `GridID` is obtained from the valid-cell lookup, never by adding offsets to GridID. All 958 edge directions/distances and all one-hop lookups were checked against the raster. Missing/outside cells are unavailable; there is no wraparound or substitution with another grid.

Historical larger neighbourhoods use shortest graph paths with lexicographic action tie-breaking. Their actual candidate ranges are 4–9, 7–25 and 12–49. Input offset order is the canonical nine positions followed by extra offsets sorted by Chebyshev radius, row and column. This describes the preserved 18/50/98 implementation only. Straight-line target distance and cumulative path distance are distinct.

Geographic availability, observed price support and utility-evaluable support remain distinct. Under `APPROVED_ACTION_SUPPORT_V1`, both target and executed first-hop must have causal price support. Raw missing statistics remain NaN; the existing 18D transform zero-encodes missing public features and excludes unavailable actions from utility selection. This existing boundary convention is not permission to invent cells for 36D/54D. In one hop, target and executed grid coincide; in expanded observations the target can be farther away but execution remains one hop. Causal fare statistics use the fixed historical window and completed-by-decision assumption; actual TLC publication availability is not independently verified.

## Private preferences and frozen evidence

The exact seed-42 client assignment reproduces 500/250/250 clients with multipliers 0.5/1/1.5 and Pmin **11.177099221195228 / 22.354198442390455 / 33.53129766358568 USD**. All 192,000 original `(slot, vehicle)` identities, origins and action masks match the saved source partitions.

Independent arithmetic verified **1,299,244** eligible raw U1 values and every label, with zero numerical difference and zero label mismatches. The rule is `U1 = 0.5*erfc((Pmin-mu)/(max(sigma,1e-6)*sqrt(2)))`; deterministic ties choose the lowest active action index (STAY, then north-clockwise). Labels differ from the original homogeneous teachers in **26,251** contexts: 16,248 for multiplier 0.5, zero for 1.0, and 10,003 for 1.5. Thus heterogeneous labels are recomputed from each driver's raw utility, not inherited homogeneous labels.

Every saved 18D input exactly equals normalized raw price statistics; Pmin and vehicle ID are absent. The frozen input mode is NORMALIZED_ONLY; utility calculations are unquantized. The original occupancy/context population is reused, not a new heterogeneous-fleet rollout. The saved technical pilot reports 1,000 clients, two independent rounds, exact resumed second-round equivalence and nine teacher classes; it was read only, not rerun.

## Validation and preservation

**50 tests passed, zero failures/errors.** Focused Recording 17 scientific, Recording 16 support/causal-price/interface, metric-grid and spatial-mapping tests were selected; all optimizer/update/model-inference/rollout tests were excluded. No new tests for hypothetical 36D/54D arrays were created. Immutable source/input hashes matched before and after verification for **233 files**. See [validation](geometry_validation.json) for selection, reproduction details and hashes, and [decision](geometry_decision.json) for machine-readable blockers.

No worker process, memory, mutable status, model weights, active checkpoints or active round outputs were inspected or modified. The worker may independently advance; mutable state was deliberately excluded from byte-preservation claims. No training, inference, simulation, protected-label access, MD3 change or DP work occurred. Only these three geometry audit records were added.

## Minimum next action

Obtain one authoritative ordered diagram/list for the **18 and 27 unique offsets**, with origin inclusion, boundaries/holes, missing-price behaviour and target-to-first-hop mapping. Resolve **left-first versus north-first numbering and tie priorities** in the same clarification. Then implement and test a separately versioned geometry; preserve the running 18D contract.
