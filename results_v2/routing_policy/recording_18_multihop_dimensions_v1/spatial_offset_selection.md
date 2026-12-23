# Ordered-offset and path decisions still required

The current user decision resolves dimensions: 9/18/27 represented positions and 18D/36D/54D inputs. It does not identify exact higher-hop positions. The historical geometry decision sheet's dimensional choice is therefore resolved; its remaining spatial/path decisions are not.

## Use the numbered reference

Read the [three-page PDF](numbered_grid_reference.pdf) and [machine-readable reference cells](spatial_reference_cells.csv). R01 denotes origin; R02-R09 denote N, NE, E, SE, S, SW, W, NW. Remaining IDs retain historical radius/row/column reference order. The two-hop region has R01-R25; the three-hop region R01-R49. These complete regions are selection aids, not 50D/98D network alternatives for this task.

Provide an **ordered list** of exactly 18 distinct two-hop pairs and 27 distinct three-hop pairs, or their reference IDs. List order defines `(mean, population SD)` feature order. Do not repeat, pad, round or automatically truncate cells. Specify whether origin and all immediate neighbours must be represented. The builder intentionally does not guess this requirement for higher hops.

No proposed 18/27-position subset is supplied: the local documents provide no scientific rationale for one specific subset. Arbitrary fixtures in the tests validate the parameterized interface only and must not become a research selection.

## Rules needing explicit evidence or approval

| Field | Current state | Required decision |
|---|---|---|
| Dimensions / architecture | SELECTED | 18/36/54 -> 128 -> 64 -> 9; no further dimension approval needed |
| Ordered two-hop set | MISSING | 18 distinct `(dr,dc)` pairs, order and source |
| Ordered three-hop set | MISSING | 27 distinct pairs, order and source |
| Origin / immediate-cell inclusion | UNSPECIFIED | State explicit inclusion or exclusion policy |
| First-hop mapping | CONFIGURABLE, NOT APPROVED | Path objective or explicit origin-target action-path table |
| Equal-path ties | UNRESOLVED | Strict rejection until an approved deterministic rule is supplied |
| Target-utility ties | Historical rule preserved; new contract unbound | Approve exact raw-U1 priority; no random or rounded ties introduced |
| Boundary / price support | Existing utilities reused | Bind masks, missing encoding and target/first-hop support to new contract |
| Normalization | Existing frozen interface reused | Bind training-source scales; no automatic new fit or clipping |

For Grid 0 at raster `(0,9)` and Grid 10 at `(2,10)`, two equal two-edge routes exist: `[SE,S]` via Grid 4 and `[S,SE]` via Grid 3. Historical shortest-edge/lexicographic selection uses `[SE,S]`. The new strict unique-shortest mode raises `AMBIGUOUS_SHORTEST_PATH`; explicit-table mode can accept either physically valid route only when supplied. Neither is adopted as a newly approved path by this package. Target and executed first-hop prices must both be supported; support does not silently reroute a target.

Grid identifiers are lookup keys, not coordinate arithmetic. Rows increase south and columns east. The frozen 16x16 raster has 142 valid cells, 114 unused cells and 958 directed links. Existing cells can still be unreachable within a given graph-hop budget. Graph paths may traverse valid intermediate cells not represented in the selected input; whether such traversal requires additional observation constraints must be stated when approving the rule.

## Source reconciliation

The actual local combined master, Recording 17 Equation (19) guide, final six-decision DOCX and updated Recording 18 meeting guidance remain hash-identical to the preceding source audit. They establish interleaved mean/population-SD inputs, immediate physical actions, the 9/18/27 counts and the unresolved exact offsets. The current user instruction is the authority selecting those dimensions and 128/64 hidden widths.

Public features remain population SD, not master Eq6 EWMA absolute deviation. Source price availability and frozen normalization retain their documented research assumptions. Existing spatial metadata has historical Jan-Mar lineage; this task reads topology only and does not claim a newly fitted prospective January-only geometry.

The active action order stays STAY,N,NE,E,SE,S,SW,W,NW. Master left-first numbering is a separate documented discrepancy. The 5,720 tie-sensitive historical labels are not regenerated, and a reference-ID order is never treated as a replacement action/tie order.

## Next implementation gate

Once ordered offsets and path/tie rules are explicitly approved, create a source-bound complete contract and enforce it at future data/checkpoint boundaries. Keep training blocked until that contract is frozen. No default higher-hop selection or launch configuration is produced here.
