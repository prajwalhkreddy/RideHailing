Current status: [APPROVED_ACTION_SUPPORT_V1 ACTIVATED; NONPRIVATE_ROUTING_READINESS GO](action_support_v1/activation_v1/README.md). Earlier PROPOSED/NO_GO text below is preserved as prior evidence. No training launched.

Latest: [approved input policy and matched nonprivate protocol](nonprivate_protocol_v1/README.md) — frozen candidate configuration, bounded validation, remaining unsupported-action evaluation blocker; no training launched.

Latest: [complete causal price inputs and support decision analysis](causal_inputs_v1/README.md). Inputs prepared; NONPRIVATE launch remains NO_GO pending explicit decisions.

# Recording 16 standalone U1 routing study

Version: `RECORDING16_U1_HOP_STUDY_V1`. This is a **bounded implementation and preparation package**, not a completed routing study or training launch authorization. Historical corrected MD3 scientific code, results and checkpoints remain unchanged. No long experiment or protected-label access was performed.

## Source and traceability

The supplied roadmap was read across all 16 sections, including table cells. [Requirement traceability](requirement_traceability.csv) retains 292 nonempty source records (including headings), classifications, implementation references and gates. Its DOCX cached page count is 8; the request describes 10 pages. We do not claim an independently verified ten-page rendering. See [source extraction](source_roadmap_extracted.txt) and [provenance](provenance.json).

## Implemented and bounded validation

Separate modules implement causal fare-window **population standard deviation**, U1 utility, fixed training-max normalization, graph-derived one/two/three-hop information states, deterministic shortest-path first-hop labels, nine-action masks, masked cross-entropy learning, per-driver replay and optimizer state, equal-client NONPRIVATE aggregation, frozen evaluation, checkpoint recovery and a guarded detached scheduler.

State dimensions are **18 / 50 / 98**. Information radius changes; physical actions remain STAY plus eight one-hop neighbours. U2/U3, dispatch and EV constraints are absent in this standalone experiment; no production behavior is changed. U1 is reused from the existing private utility primitive. No repositioning-cost term is silently subtracted from the roadmap's maximum-U1 target.

The bounded historical check uses 3,348 source rows around January 5 and two causal decision windows. Eligible observations are 2,991 and 2,152. Missing statistics remain unavailable: **77 of 426 origin-by-hop contexts** have no observed reachable candidate. They fail closed rather than receive invented prices. The full-period normalization constants remain unprepared. See [price provenance](price_statistics_provenance.json), [price statistics](bounded_price_statistics.csv), [coverage](bounded_hop_coverage.csv) and [candidate examples](bounded_candidate_examples.csv).

## Contracts, limitations and decisions

- [Existing versus new contracts](existing_vs_new_contracts.md): SD is not historical EWMA mean absolute deviation; proposed window and schedule require explicit freezing.
- [Hop schema](hop_state_schema.json) and [normalization](normalization_contract.json): continuous scaling; quantization is not introduced without evidence.
- [FedAvg protocol](fedavg_protocol.json): each driver needs 64 local examples; pooling 1,000 drivers' first-slot observations does not satisfy local warm-up.
- [DP decisions](dp_protocol_decisions.md): accountant algebra tested, but no private training claim or DP execution path. Noise, clipping, delta, total budget and release policy are unresolved.
- [Frozen utility protocol](utility_evaluation_protocol.md): six preference levels and complete heterogeneous fractions are documented. Identical public prices can have different private-preference labels; the shared classifier cannot guarantee personalized argmax decisions without a separate approved observation decision.
- [Experiment matrix](experiment_matrix.csv), [ablation matrix](baseline_ablation_matrix.csv) and [figure/table inventory](figure_table_inventory.csv): distinguish prepared definitions from unavailable experimental results. Fleet-size studies and integrated ablations are not fabricated.

The January–February split is a proposed development split, not an independently untouched final test set. Missing-price handling and evaluation values outside training normalization support remain fail-closed decisions. No protected March 17–31 labels were read; a whole-file SHA-256 fingerprints bytes without interpreting protected records.

## Readiness

| Gate | Verdict |
|---|---|
| PRICE_ONLY_ROUTING_IMPLEMENTATION | GO — bounded component scope |
| THREE_HOP_COMPARISON_READINESS | NO_GO |
| NONPRIVATE_FEDAVG_TRAINING_READINESS | NO_GO |
| DIFFERENTIAL_PRIVACY_READINESS | NO_GO |
| FROZEN_UTILITY_EVALUATION_READINESS | NO_GO |
| NEXT_MEETING_PACKAGE_READINESS | NO_GO — results package; preparation package available |

[Readiness details](readiness.json) give each exact blocker, evidence and minimal remedy. [Tests](test_results.json) distinguish synthetic gradient updates from long experiments.

## Execution and resources

[Unattended launch plan](unattended_launch_plan.md) provides preflight, launch and explicit-resume commands. Current configurations intentionally reject launch. Prepared variants: [one hop](nonprivate_hop1.json), [two hops](nonprivate_hop2.json), [three hops](nonprivate_hop3.json).

Proposed 192 slots × 1,000 drivers produce 192,000 experiences per variant, with 129 aggregation rounds after local warm-up. Parameter counts are 3,593 / 5,641 / 8,713; persistent Adam arrays alone are about 28.7 / 45.1 / 69.7 MB for 1,000 drivers, excluding runtime overhead. No full-run wall-time estimate has been measured. Guarded configuration uses 2 GiB minimum physical free space and 4 GiB evidence budget; these are engineering limits, not measured consumption.

The single next step is to resolve and freeze the causal price-window/missing-support and local-warm-up schedule decisions, then prepare the fingerprinted training-only price bundle. Do not launch long experiments from this preparation package.
