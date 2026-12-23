# Recording 18 36D learner and frozen-evaluation preflight — v1

**Implementation validated; campaign NOT READY / not authorized.** Membership is confirmed. Both teacher conventions are implemented and tested; no final teacher, expanded destination, path or tie convention is approved by this implementation task. No 500-round campaign or final development evaluation ran.

## Identity and scientific scope

The [geometry binding](geometry_identity.json) reads the exact ordered 18 positions from the preserved complete contract (`6b50a880cc40ac674bbe16aecb715329163efe4d065dc2c7d5973b7a1c3f456a`). R01–R09, R12, R14, R18, R25, R23, R21, R17, R10, R13 represent interleaved raw USD mean/population-SD pairs. Public inputs exclude private Pmin. The architecture is **36→128 ReLU→64 ReLU→9 logits, 13,577 parameters**, with one masked softmax. No historical 18D weights initialize it. See [adapter configuration](adapter_contract.json).

The observation set, raw candidate utilities, chosen distant target, immediate action and stored Y are distinct. Physical actions stay north-first STAY/N/NE/E/SE/S/SW/W/NW and execute one graph edge only. Boundary, price and utility masks stay separate. Target AND executed first-hop causal support is required. The historical path implementation uses fewest edges then lexicographic action paths, with no price-based rerouting. Its adoption for the new geometry remains proposed. The left-first master discrepancy and 5,720 historical affected labels are not silently repaired. The 54D geometry is bound for comparison only; no 54D learner is introduced.

## Teacher reconciliation

[Teacher comparison](teacher_rule_comparison.csv) rechecks **192,000 original January client-slot rows**, 1,754 unique timestamp-origin contexts and 4,801 actual context/preference pairs per hop. The 129 two-hop and 257 three-hop action differences are exactly reproduced. Target differences are 129 and 282 respectively: 25 three-hop records select another target but the same first hop. Every disagreement has equal computed raw U1; no unequal-utility or same-target path discrepancy occurs.

[Saturation clarification](teacher_rule_saturation.json): every differing target has computed U1 exactly **1.0** under the existing float64 erfc calculation. This is equality of implemented outputs, not proof of identical exact real-valued tail probabilities. No rounding, tolerance, higher-precision utility or sigma-floor change was introduced. The two-hop differences involve seven context/preference pairs; the three-hop target differences involve 17 pairs (12 change the action).

`HISTORICAL_MAX_U1_SHORTEST_LEXICOGRAPHIC` prioritizes shorter paths then lexicographic paths between equally useful targets. `FIRST_MAXIMUM_IN_ORDERED_DESTINATION_LIST_V1` takes the first equal maximum in the explicit destination order. They are not equivalent. Both use unquantized erfc U1 and sigma floor 1e-6. Historical one-hop Y matches all 192,000 records exactly. The first-maximum expanded teacher changes 36,517 two-hop and 46,302 three-hop actions versus saved one-hop Y. Full alternative-rule counts are in the comparison CSV; [restricted disagreement evidence](restricted_teacher_disagreements.csv) records context/preference multiplicities and paths. Historical labels are never overwritten.

## Normalization and source boundaries

[Normalization validation](normalization_validation.json) recomputes the original January 6–17 fit maxima: **145 USD mean, 166.36326585217066 USD SD**. The same two channel scales apply to all 18 positions. There is no refit, clipping or quantization. Missing raw pairs stay unavailable; model-zero encoding is accompanied by separate masks. Finite values above 1 remain: **7** scalar features across 1,754 unique January contexts and **619** across the frozen 7,384 February 16–28 contexts. Counts are scalar features, not requests. The first 18 encoded features and physical masks exactly match saved E7 states. Development access here is only static source/scale validation, not model inference or final evaluation.

## Learner and bounded technical evidence

[Model validation](model_validation.json) covers fresh deterministic initialization and both explicit teacher choices. The adapter preserves E7 Adam 0.001, batch size 64, chronological 192-row local memories, persistent per-client Adam moments, original 1,000-client permutation schedule, equal-client float64 accumulation/float32 broadcasts, stable routing-only Equation (19) CE and nine executable actions. Scientific population remains 1,000 clients with 500/250/250 preferences; the permitted technical pilot uses three actual source identities, one per group. Each alternative executes two technical rounds and replays the second from checkpoint: **18 total technical optimizer steps**, zero campaign rounds. These counts describe the pilots; unit regressions also use bounded synthetic fixtures. A full 1,000-client round was not executed in this task. This is engineering validation, not evidence of learning convergence or a matched scientific comparison.

[Recovery validation](recovery_validation.json) verifies full weight, Adam, sampler cursor/order and Python/NumPy/TensorFlow RNG equality after interruption, identity rejection and atomic generation/current-pointer persistence. Immutable source references plus memory digests bind private chronological memories; historical sources need not be duplicated in checkpoints. Checkpoint generations remain local restricted technical evidence. Frozen recovery constructs no optimizer, repeats no training and exports idempotently from the last committed boundary. E7 disk/RSS/output/time limits are unchanged. The new version enforces a two-round technical cap and has no campaign launcher.

## Frozen-evaluation interface

[Adapter validation](evaluation_adapter_validation.json) exercises eight January contexts per teacher rule using technical weights and synthetic-logit independence checks. It supports all 7,384 frozen development contexts when separately authorized. Outputs include nine probabilities and independent raw-utility response frequencies for H05/H10/H15/MIXED, equal-context primary KL(q||p), stable logit CE, Euclidean distance, per-action MSE, class confusion/recall, and teacher/expected/greedy U1. Immediate U1 is kept separate from action-conditioned target opportunity U1; neither measures observed satisfaction or realized trips. No full development model evaluation occurred.

## Implementation files

- [36D learner, selectable teachers and recovery](../../../src/routing_study/recording18_multihop.py)
- [Frozen-evaluation adapter](../../../src/routing_study/recording18_multihop_evaluation.py)
- [Bounded validation script](../../../scripts/validate_recording18_36d.py)
- [Focused tests](../../../tests/test_recording18_multihop_learner.py)

## Tests, preservation and remaining decisions

[Tests](tests.json) / [test log](tests.log), [source identities](source_identity.json), [provenance](provenance.json), [final validation](final_validation.json), and [population validation](population_validation.json) provide reproducibility. **119 tests passed**, with no failures, errors or skips. **126 source/historical hashes** were rechecked, including five historical checkpoints read only for hashing. E1/E4/E7, seed replications, earlier geometry/support contracts, MD3, DQN and source datasets remain unchanged. No protected March-label access, privacy experiment or extra seed run occurs. Shared raster has historical Jan–Mar construction lineage; causal completed-trip fare availability is an assumption, not verified publication latency.

**Next action:** explicitly approve ONE complete teacher/candidate/path/tie/support/normalization contract. Then freeze a separately authorized campaign version and launch preflight. Neither rule is selected by technical test success; this version cannot launch a campaign.

Reproduce only the bounded checks with the ridehailing-phd environment: `python -m unittest tests.test_recording18_multihop_learner -q`. The evidence script has `static`, `pilot`, `finalize` phases and refuses to overwrite existing static/pilot outputs. No training-launch entry point exists.

This README includes a post-validation saturation clarification derived solely from the saved disagreement CSV.
