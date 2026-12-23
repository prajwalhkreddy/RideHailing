# Recording 18: January-supported offset proposal

**NOT_APPROVED. Static proposal validated; training remains blocked.** Dimensions 9/18/27 and 18D/36D/54D are already selected. The compass-ray observation design, two extra offsets and path/tie rules below are proposals requiring scientific approval.

## Recommendation

| Extra position | (row, column) | Target-supported unique contexts | Target + first hop, historical path | Supported client-slot records |
|---|---|---|---|---|
| R13 | (-2,+1) | 1,145 / 1,754 (65.2794%) | 941 | 104,742 / 192,000 |
| R36 | (-1,+3) | 1,222 / 1,754 (69.6693%) | 1,212 | 61,234 / 192,000 |

The [predeclared selection plan](selection_plan.json) maximizes the number of unique January **(UTC timestamp, origin GridID)** contexts with a valid, graph-reachable, causally price-supported target. Exact support-count ties use ascending numeric reference ID. Neither selected maximum is tied. Counts do not use labels, utility, private preferences, inference or development performance. [All 24 alternatives](candidate_support.csv) retain their actual counts.

**Ordered 18:** R01, R02, R03, R04, R05, R06, R07, R08, R09, R12, R14, R18, R25, R23, R21, R17, R10, R13.

**Ordered 27:** R01, R02, R03, R04, R05, R06, R07, R08, R09, R12, R14, R18, R25, R23, R21, R17, R10, R13, R29, R32, R38, R49, R46, R43, R37, R26, R36.

The second array begins with the entire ordered 18-position array. See the [exact JSON contract](proposal_contract.json), [coordinate/feature-index CSV](ordered_offsets.csv), and [two-page numbered proposal diagram](numbered_offset_proposal.pdf). Each position contributes `(raw mean USD, raw population SD USD, ddof=0)`, interleaved; no private Pmin or vehicle identity is in public inputs. Network specification remains 18/36/54 → 128 → 64 → 9 logits and one masked softmax. No network was instantiated here.

## Evidence population and causal boundary

The original saved population reconciles to **192,000 client-slot records**, 1,000 clients × 192 slots, spanning January 6–17, 2026, 00:00–07:30 New York on each source day (first/last UTC: 2026-01-06T05:00:00+00:00 / 2026-01-17T12:30:00+00:00). There are **1,754 distinct timestamp-origin contexts**, covering 142 origin GridIDs across the period. Context multiplicities range from 1 to 711. These are saved vehicle occupancy contexts, not observed taxi-request counts, independent statistical samples, or new physical trajectories.

The [context index](january_context_population.csv) preserves slot/time/origin and client multiplicity without private client data. [Population reconciliation](population_reconciliation.json) records the input boundaries. Only `origins` and `times` were decoded from the original training-memory archive. Only the leading 192 price/timestamp/cutoff rows were decoded from the 816-row bundle; the remaining 624 rows were not used. The original archive bytes, including labels, were hashed for integrity without decoding label members. No February labels or price rows selected offsets; no protected data was accessed.

Price snapshots reuse the verified 180-minute completed-trip fare bootstrap: pickup in the preceding window, pickup before decision, drop-off no later than decision, raw fare mean and population SD. Availability at trip completion is a research assumption, not verified TLC publication latency. Spatial topology is the unchanged 142-grid/16×16 raster with historical Jan–Mar construction lineage; this task does not establish a prospective January-only spatial fit. Source-level price causality is inherited from the verified bundle, not regenerated from trip data.

## Sensitivity to the final position

- Two-hop runner-up **R16** has 1,112 supported contexts, 33 fewer than R13: **1.8814 percentage points** of candidate coverage, but only **0.1045 points** of all 18-position feature-pair coverage. Switching loses 299 R13-supported contexts and gains 266 different contexts (565 change support).
- Three-hop runner-up **R28** has 1,087 supported contexts, 135 fewer than R36: **7.6967 points** of candidate coverage and **0.2851 points** of all 27-position feature-pair coverage. Switching loses 456 contexts and gains 321 (777 change support).
- Across all remaining alternatives, the worst reductions are 479 contexts / 27.3090 candidate-coverage points for ring 2 and 798 / 45.4960 points for ring 3. Full-layout pair-coverage reductions are at most 1.5172 and 1.6850 points. These are descriptive differences, not a significance or utility threshold.
- All 1,754 contexts retain at least one observed position for every alternative. With the recommendations, only **59** contexts have all 18 positions supported, and only **3** have all 27. Missing masks are essential. Neither selected extra adds a context with its first supported outer-ring cell; the fixed rays already cover those contexts. The score measures an additional supported feature pair, not newly admitted samples.

The [paired alternative comparison](alternative_coverage.csv) separates net counts from changed context identities. Small aggregate feature-coverage changes do not imply interchangeable information. No routing or generalization benefit is established.

**Denominator and execution qualifications:** weighting all client records would instead prefer **R11** (160,528 records) and **R28** (147,126 records). The predeclared unique-context rule does not use that weighting. Under the proposed historical path, R13 has 941 target-plus-first-hop-supported contexts, while R16 has 1,103; R36 retains 1,212. Thus the ring-2 maximum for observable target support is not the maximum for immediately executable target support. This tradeoff must be accepted explicitly; it is not hidden or used to change the selection after counting.

## Direction, paths, masks and normalization

R13 is north/northeast `(−2,+1)` and R36 east/northeast `(−1,+3)`. The eight compass rays in each ring are symmetric, but adding one off-ray point per ring breaks rotational symmetry and introduces directional emphasis. No symmetry, geographic neutrality, or externally validated optimality claim is made.

Proposed path rule: fewest actual directed graph edges within the hop budget; resolve equal-length paths by lexicographic **STAY,N,NE,E,SE,S,SW,W,NW** action order; execute only the first physical hop. Intermediate cells must be valid graph cells and may be outside the selected observation positions. Proposed target tie rule: maximum unquantized raw U1, then shortest path, then lexicographic action sequence. No labels were generated to assess this proposal. Historical north-first indexing and the master left-first discrepancy affecting 5,720 previously identified labels remain unchanged. Input-reference ordering never replaces action/tie ordering.

The existing geographic, causal-price and utility-evaluable nine-action masks remain distinct. Target and executed first-hop prices must both be supported before a target is utility-evaluable; do not reroute solely to obtain price support. Outside-raster, unused, graph-unreachable and missing-price cases remain separate. Unobserved raw pairs remain NaN; model encoding uses zeros with mandatory separate masks, not fabricated cells or observed-zero prices. Proposed normalization reuses January-fitted E1 scales `[145.0, 166.36326585217066]` with no refitting or clipping. Its applicability/range for all future higher-hop training inputs must be bound before training; no normalization treatment is activated here.

## Approval record and verification

See [scientific decisions](approval_decisions.md) and the [machine-readable decision table](approval_decisions.csv). All selections and rules stay NOT_APPROVED. The proposed fingerprint is `53ff979d5579f078d187725131022ca37b405560ba265f8469977d33f696ec1e`; it is an evidence identity, not a training/checkpoint authorization.

The [validation](final_validation.json), [tests](tests.json), [test log](tests.log), [source manifest](provenance.json), and [PDF inspection](pdf_validation.json) document static verification and preservation. No existing implementation, models, source data, experiment results, labels, corrected MD3 or action-support contract was edited. New analysis code only reads data and generates this separate proposal.

Reproduction: run `scripts/propose_recording18_offsets.py` in an identical checkout with a fresh output directory containing this exact selection plan, then `scripts/publish_recording18_offset_proposal.py`. The analysis refuses to overwrite an existing proposal. Numeric tables and the contract are deterministic; wall-clock test timings are not scientific outputs.

Next: obtain explicit approval of the exact arrays/order and the decisions below, then bind a complete versioned geometry/path/support/normalization contract. This task authorizes no training launch.

Column definitions and denominators: [data dictionary](data_dictionary.md).
