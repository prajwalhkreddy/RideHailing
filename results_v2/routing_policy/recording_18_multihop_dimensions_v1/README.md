# Recording 18: selected multi-hop dimensions and strict builders

**Dimensions frozen: 18D / 36D / 54D. Configurable static builders validated. Exact higher-hop offsets and path rules remain pending; training is blocked.**

| Hop | Represented positions | Network |
|---|---:|---|
| 1 | 9 | 18 -> 128 -> 64 -> 9 logits |
| 2 | 18 | 36 -> 128 -> 64 -> 9 logits |
| 3 | 27 | 54 -> 128 -> 64 -> 9 logits |

Hidden activations are ReLU; the contract specifies one masked softmax over nine immediate actions. Parameter counts are 11,273 / 13,577 / 15,881. These are static architecture specifications, not constructed or trained models. Each position has raw price mean and population SD (USD), interleaved in the explicitly supplied order. Private Pmin never enters the network input.

## Implementation

[Configurable builders](../../../src/routing_study/multihop_dimensions.py) reuse the verified raster, graph, state encoding, price/normalization interfaces and raw U1. Callers must provide a complete `OffsetSpecification` and `PathRule`. Missing, duplicate, wrong-count or physically out-of-radius offsets fail; no historical 25/49-position layout is substituted or truncated.

The ordered feature positions are independent of the nine physical action indices. Higher-hop callers can explicitly order represented cells without silently reordering actions. The inclusion of origin/all immediate cells is not assumed; it is an outstanding selection decision. Separate immediate-grid price diagnostics support physical masks and first-hop utility but are never appended to the 36D/54D network state. Missing cells/prices retain raw NaN and masked zero-encoded slots, distinct from observed zero statistics.

Path handling is explicit: unique-shortest mode rejects equal paths, historical shortest/lexicographic mode is named opt-in, and an external full-path table is checked edge by edge. No rule is silently approved. Target-utility ties likewise require an explicit policy. Raw U1 uses the existing 1e-6 population-SD safeguard and unquantized prices; target and first-hop utilities remain separate.

## Validation and spatial selection

**78 tests passed.** Tests include all 142 grid origins for each fixture radius, 18D/36D/54D sizes, arbitrary explicit feature order, independent masks, physical paths, boundary/missing data, raw utility, private-preference exclusion, deterministic identity and historical regressions. Higher-hop test arrays are intentionally arbitrary **test-only fixtures**, not proposed or approved scientific layouts.

- [Numbered spatial reference PDF](numbered_grid_reference.pdf): complete 25/49 candidate regions, offset coordinates, real-grid connectivity and the Grid 0-to-10 path ambiguity.
- [Exact missing decisions and entry instructions](spatial_offset_selection.md).
- [Dimension contract](dimension_contract.json), [builder validation](configurable_builder_validation.json), [tests](tests.json), [test log](tests.log).
- [Reference-cell CSV](spatial_reference_cells.csv) and [actual graph edges](grid_connectivity.csv). Reference IDs are lookup labels, not selected feature indices or output actions.
- [Provenance](provenance.json), [PDF inspection](pdf_validation.json), [final validation](final_validation.json), [reproduction script](../../../scripts/validate_recording18_dimensions.py).

## Preservation and next step

Historical 50D/98D candidates remain unchanged and serve only as verified geometry infrastructure. E1/E4/E7 and seed42/43 checkpoints are hashed, never loaded. No training, inference, simulation, protected-label access, DP, pricing-DQN or integrated MD3 changes occur. Historical north-first ties and the master left-first discrepancy (5,720 previously identified tie-sensitive labels) are retained.

Next: supply and approve the ordered 18/27 offsets together with first-hop/path-tie, utility-tie, boundary and normalization rules. Then bind that complete contract to future input/checkpoint compatibility gates. Selected dimensions alone do not authorize a 500-round experiment.
