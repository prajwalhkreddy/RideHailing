# Recording 16 NONPRIVATE learning review — meeting edition v1.1

**Decision:** useful federated routing learning has not been demonstrated. Centralized fitting improves action agreement but generalizes poorly in corrected cross-entropy. The completed 1-hop Adam-reset control changes probabilities slightly and leaves action confusion counts unchanged. Parameter averaging itself has not been shown defective. DP training remains pending scientific and privacy-protocol decisions.

## Meeting deliverables

- [Latest meeting PDF — v1.1, 14 pages](Recording_16_Learning_Review_Meeting_Edition_v1_1.pdf)
- [Original academic review PDF — v1, 13 pages](Recording_16_Learning_Review.pdf)
- [Editable Word report — v1, not synchronized with v1.1](Recording_16_Learning_Review.docx)
- [Meeting slide deck — v1, 11 slides, not synchronized with v1.1](Recording_16_Learning_Review_Slides.pptx)
- [Requirement-completion matrix](requirement_completion_matrix.csv)
- [Scientific decisions and pending work](scientific_decisions_and_pending_work.csv)
- [Evidence and source-hash manifest](evidence_provenance_manifest.json)
- [Source validation](source_validation.json)
- [Package validation](package_validation.json)

The original v1 Word report, its rendered PDF and slides were visually inspected. The local v1.1 PDF adds editorial clarifications and Appendix A; Word and PowerPoint remain unchanged v1 artifacts. Historical validation and output-hash manifests describe v1, not the added PDF or this README revision. Figures and tables use saved results only; display rounding is explicit, and original source CSVs retain their published precision.

## Main findings

- Standalone 1/2/3-hop implementation and matched NONPRIVATE experiments are complete. Useful routing convergence and improved physical utility are not demonstrated; the exact federated optimization failure mechanism remains unresolved. No centralized or Adam-reset physical-utility rollout was performed. DP, remaining preference coverage and satisfaction experiments remain pending.
- Each original arm completed 192 collection slots, 129 actual FedAvg rounds and 129,000 local optimizer updates. All three predicted STAY on 623,971 of 624,000 frozen rollout decisions.
- The 192,000 training examples, 624,000 rollout decisions and 7,384 fixed development contexts are different populations. Earlier mixed-development agreement ceilings do not bound homogeneous training accuracy.
- Centralized training accuracy is 83.3198% / 91.5958% / 89.8109%. Its corrected homogeneous-development CE is 12.915660 / 15.832631 / 19.841030 nats, much worse than fresh FedAvg despite better development action agreement.
- `MASKED_LOGIT_SPACE_CE_V1` repairs a reporting underflow defect; it does not change training weights or decisions. Missing centralized/fresh training per-example tails remain unavailable.
- Adam reset preserves exactly the original training and both fixed-development confusion matrices. Its historical README's expansion recommendation is unsupported: strict comparisons treated approximately 1e-17 CSV round-trip residuals as improvement. See the [decision reconciliation](tables/reset_decision_reconciliation.json). The historical file is preserved unchanged.
- Balanced accuracy and non-STAY recall are unchanged apart from CSV round-trip residuals. Small Adam-reset CE improvements are not evidence of improved routing.
- Do not repeat Adam reset without a new scientific hypothesis. The recommended next task is to freeze one bounded NONPRIVATE optimization decision protocol, with useful-learning criteria and an explicit effective-global-update question. No run is authorized by this review.

## Normalization qualification — PARTIAL

Causal price-feature construction is verified under the documented historical-availability assumption. The frozen retrospective normalizer was fitted through February 15; a prospective January-only fit is not established. Accordingly, the combined causal-input/normalization requirement R12 is **PARTIAL**, matching v1.1 page 11. The preserved v1 CSV matrix and Word/slides retain the older COMPLETE label and must be read with this qualification, not as unconditional prospective readiness.

## Three meeting decisions

- **D1:** What constitutes acceptable NONPRIVATE routing learning and utility improvement (action agreement, non-STAY recall, development CE and achieved utility/regret)?
- **D2:** Which one federated optimization mechanism should be investigated next, with a matched budget and retained update evidence? Effective global-update cadence remains a proposed question, not an established cause; repeating Adam reset requires new justification.
- **D3:** Which preference, satisfaction and differential-privacy assumptions must be frozen before DP training, including population coverage, privacy unit, releases, accounting and budgets?

These are meeting summaries; the detailed [D01–D06 scientific decision records](scientific_decisions_and_pending_work.csv) remain authoritative pending decisions, not execution authorization or privacy guarantees.

## Verified numerical tables

- [Original frozen performance and derived selected-target U1](tables/original_frozen_performance.csv)
- [Training fit comparison](tables/training_fit.csv)
- [Corrected development metrics and CE tails](tables/corrected_development.csv)
- [Adam-reset training metrics](tables/adam_reset_training.csv)
- [Adam-reset development metrics](tables/adam_reset_development.csv)
- [Original preference-group performance](sources/original/preference_group_metrics.csv)
- [Original aggregation history](sources/original/aggregation_history.csv)
- [Original movement counts](sources/original/movement_distribution.csv)
- [Population reconciliation](sources/audit/population_reconciliation.csv)
- [Agreement-ceiling reconciliation](sources/audit/agreement_ceiling_reconciliation.csv)
- [Federated mechanism inventory](sources/audit/federated_mechanism_inventory.csv)

## Figures

- [Original three-hop NONPRIVATE curves, unchanged](figures/original_three_hop_fedavg_loss.png)
- [STAY dominance](figures/stay_dominance.png)
- [Utility and distinct regrets](figures/utility_regret.png)
- [Training fit versus development agreement](figures/fit_vs_development.png)
- [Corrected CE and its high-loss tail](figures/corrected_ce.png)
- [Negative Adam-reset action result](figures/adam_reset_negative.png)

## Source identities and preservation

Support: `APPROVED_ACTION_SUPPORT_V1`.

SHA-256: `46ca7d9b6740ea2728d38f924d68e01834b8c53b219d2f87f0e1b0966b385f08`.

Optimizer control: `FEDAVG_ADAM_RESET_PER_BROADCAST_V1`.

Source references S1–S7 in the report map to the original comparison, STAY diagnosis, generalization diagnosis, optimization isolation, result audit, reset/corrected CE evidence, and existing Recording 16 roadmap/privacy notes. Exact repository paths, hashes and package copies appear in the manifest. Seventy-five published artifact hashes were checked; 107 source files were bound and checked again after production.

`source/` references in historical prose are not rewritten. The actual archive here is `sources/`; its copied historical READMEs retain original relative links and obsolete next-step recommendations for audit fidelity, not portable navigation. Use this README and the manifest to navigate. The new package's navigation is validated separately from those archived documents.

No scientific source, historical result or checkpoint was modified. No training, new inference, simulation, protected March-label access, DP experiment or integrated MD3 work occurred. The report distinguishes original numerical completion, the later CE validity failure, its versioned correction, and unresolved learning mechanisms.
