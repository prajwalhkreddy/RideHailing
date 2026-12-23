# Source reconciliation

This task authorizes static candidates; it does not resolve the existing higher-hop scientific approval gate.

| Classification | Verified definition | Implementation treatment |
|---|---|---|
| APPROVED existing scientific definition | Raw U1 uses price mean and population SD, private Pmin, floor 1e-6; target and executed first-hop causal support. | Reuse the utility and support definitions; no U2/U3/cost/charging. |
| HISTORICALLY IMPLEMENTED | Nine north-first actions; cumulative 9/25/49 layouts; BFS fewest edges then lexicographic action paths. | Exact existing `Topology.offsets` and `Topology.paths` reused and checked against the real raster. |
| PROPOSED for new study | 50D/98D layouts, historical higher-hop path/target ties, masked structural zero encoding and E1 channel scaling. | `STATIC_CANDIDATE_VALIDATED` only. Not scientific approval or 36D/54D compliance. |
| UNRESOLVED | Exact 18/27-position lists and scientific D1-D6 selections. | No guessed/truncated/repeated offsets, no training or frozen campaign labels. |

## Direct local source evidence

DOCX locators below are zero-based XML paragraph indices, including table paragraphs. No original-paper verification is claimed.

- `notebooks/plan/masterdocument/FINAL_COMBINED_MASTER_DOCUMENT_NO_CONTENT_OMITTED.docx`: paragraphs 50; SHA256 `c9598f2ed19b0523cc031d523f36cbdc1f40ce9e8393dbf0abcdd538c50a9664`.

- `notebooks/plan/masterdocument/Final_Implementation_Decisions_Six_Pending_Questions.docx`: paragraphs 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33; SHA256 `6a2ddcf4dacf6df7508ba6aafdee45904cbc21910ac39edc030e3884117f3a6e`.

- `notebooks/plan/masterdocument/Three_Recordings_Detailed_Explanation_Updated.docx`: paragraphs 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96; SHA256 `48cac6b0beba4555b2a9ff6db26183349feadeb1c055973a22a7c006bec5922d`.

- `notebooks/plan/masterdocument/Final_Routing_Policy_Implementation_Guidelines_Recordings_17_Equation19.docx`: paragraphs 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 88, 89; SHA256 `259c389b8c228ba6eb9fc0e1e4881236ae47da24f446cc198aa843f10c84180b`.

The guide explicitly lists 9/18/27 positions and 18D/36D/54D. The six-decision document §§3-4 and the latest guidance paragraphs 87-96 leave higher-hop geometry/path/boundary details unresolved while preserving the one-hop teacher rule. The combined master paragraph 50 starts numbering from the left. These facts are not reconciled by silently permuting outputs.

## Topology and path identity

The frozen 16×16 raster has 142 valid cells, 114 unused cells and 958 directed eight-way links. GridID is a compact lookup key; LatticeID = row×16+column. Rows increase south and columns east. Cell width is 3,000 m; diagonal edges are 3,000√2 m. Valid-grid lookup, full raster mapping and every action/distance edge were cross-checked.

The static adapter uses explicit raster coordinates even for disconnected components. A present cell is not automatically reachable. The historical graph, not a square-distance shortcut, decides reachability. Offset arrays remain fixed at 9/25/49 slots; no cells or prices are invented to fill holes.

The reused standalone BFS minimizes **edge count**, then the full north-first action sequence; it does not minimize metres or maximize immediate utility. The separate integrated `OperationalRouting.paths` minimizes metric length and has charging semantics; it is neither reused nor changed here. For Grid 0→10, (SE,S) and (S,SE) are valid equal-length alternatives. The candidate takes (SE,S), first Grid 4. If that first-hop price is unavailable, the target is excluded even when the alternative through Grid 3 is supported. This no-rerouting rule is historical support behaviour, still proposed for the new higher-hop study.

## State, causal support and normalization

Raw inputs remain USD mean and **population SD ddof0**, not master Eq6 EWMA absolute deviation. The separate completed [EWMA validation](../recording_18_ewma_validation_v1/README.md) does not change this channel definition. Pmin is supplied only to the private static utility helper, never to the public-state builder.

One earliest saved window (2026-01-06 05:00 UTC) was read from the existing hash-verified causal price bundle, including its observation cutoff. No TLC data were regenerated. Completed-trip availability is the existing research assumption, not verified publication latency. Metadata checks enforce cutoff≤decision and the existing Jan-Feb boundary; they cannot independently prove upstream collection latency.

E1 normalization channel maxima [145.0, 166.36326585217066] and its Jan6-Jan17 training fit are reused without fitting or clipping. The retained finite exceedance count is explicit. This is training-fitted preprocessing, not a claim of prospective normalization availability on January 6, and not approval of normalization for a future expanded-population experiment.

Frozen spatial metadata itself records Jan-Mar lineage. This task reads only established topology and a January price window; it does not access protected March labels or claim a new prospective January-only spatial fit.

## Separate scientific and implementation gates

Action numbering, one-hop utility ties, higher-hop target ties and equal-path ties are separate fields in the candidate contract. The master left-first discrepancy and 5,720/192,000 previously identified tie-sensitive labels remain documented; the labels are not regenerated.

D1-D6 here refer to the six **geometry** approval fields in the [existing decision sheet](../../publication/recording_18_multihop_decision_v1/scientific_decisions.md), not the separate December six research questions. The negative learning-rate control and completed two-seed conclusion are unchanged.
