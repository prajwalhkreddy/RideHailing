# Recording 18: completed 18D / 36D / 54D scientific comparison

**Read-only evidence consolidation, 23 December 2026.** All 36 matched policy/teacher/preference comparisons reconcile exactly with the validated source package. All three completed policies retain 500 FedAvg rounds, 500,000 local updates and 32,000,000 example presentations. No training, model inference, simulations, new teacher labels or protected March-label access occurred in this review.

**Main finding:** Expanded destination teachers expose greater static destination opportunity, but their policies achieve lower immediate modeled U1. The 18D policy has the highest immediate expected and greedy U1 in every preference group and on each of 13 development days. The 54D policy's small mixed-preference KL advantage against the three-hop teacher does not establish higher immediate utility or useful convergence.

## Start here

- [Scientific findings and limitations](scientific_findings.md)
- [Future horizon-consistent evaluation: decisions required before execution](future_multistep_evaluation_protocol.md)
- [Calculation and column definitions](table_dictionary.md)
- [Final package validation](final_validation.json), [calculation reconciliation](calculation_validation.json), [tests](tests.json), [source hashes](provenance.json) and [preservation check](preservation_validation.json)
- [Authoritative matched-comparison package](../../routing_policy/recording_18_18d_36d_54d_matched_comparison_v1/README.md)

## Immediate utility by preference

U1 is a dimensionless modeled price-acceptability probability. Each cell shows **expected / greedy** first-hop U1, rounded to six decimals. CSVs retain float64 precision. H05/H10/H15 use Pmin=0.5/1/1.5 times the fixed Pbase=$22.354198442390455; MIXED weights them 0.5/0.25/0.25. Private preferences are excluded from network inputs.

| Preference | 18D | 36D | 54D |
|---|---:|---:|---:|
| H05 |0.899477 / 0.918383|0.892617 / 0.899892|0.891294 / 0.897208|
| H10 |0.748059 / 0.773469|0.734262 / 0.741261|0.731540 / 0.734550|
| H15 |0.552077 / 0.577903|0.534400 / 0.537908|0.531637 / 0.528040|
| MIXED |0.774772 / 0.797035|0.763474 / 0.769738|0.761441 / 0.764252|

[Exact utility table](tables/matched_immediate_utility.csv) · [Paired differences and temporal variation](tables/paired_difference_summary.csv)

![Preference-wise first-hop U1](figures/immediate_utility.png)

## Matched imitation and destination opportunity

For MIXED against the **same three-hop teacher**, KL is1.575167/1.411380/1.408776 for 18D/36D/54D. Accuracy is29.2491%/40.9873%/38.9017%; non-STAY recall is22.0405%/35.3756%/33.8785%. Thus54D has the lowest KL, while36D has better greedy action agreement and non-STAY recall. Each metric answers a distinct question.

Native mixed teacher destination U1 rises0.916595→0.959726→0.977938. The **same teacher decisions' first-hop** U1 falls0.916595→0.860011→0.844917. These are current-snapshot opportunities and immediate moves, not realized multi-step outcomes.

![All 36 fixed-teacher KL comparisons](figures/matched_kl.png)

![Native teacher destination versus first-hop utility](figures/teacher_horizon_gap.png)

## Evidence tables

| File | Content |
|---|---|
| [Matched distribution metrics](tables/matched_distribution_metrics.csv) |36 combinations: KL, CE, entropy, L2, MSE, accuracy, balanced accuracy, non-STAY recall and greedy STAY. |
| [Metric reconciliation](tables/metric_reconciliation.csv) |Exact comparison with source numeric values; maximum absolute discrepancy0. |
| [Matched confusion](tables/matched_confusion.csv) |Nine-by-nine fractional-response confusion for all 36 combinations. |
| [Immediate utility](tables/matched_immediate_utility.csv) |12 preference/policy means on identical7,384 contexts. |
| [Teacher opportunity gap](tables/teacher_opportunity_gap.csv) |12 native-teacher destination/first-hop comparisons and policy target-opportunity summaries. |
| [Paired summary](tables/paired_difference_summary.csv) / [daily differences](tables/paired_daily_differences.csv) |60 paired estimates and780 daily rows; descriptive variation, not model-seed confidence intervals. |
| [Training diagnostics](tables/training_diagnostics.csv) / [raw curves](tables/raw_training_curves.csv) |Actual500-round local CE and client variation; saved gradient diagnostics with explicit scopes. |
| [Experiment identities](tables/experiment_identity.csv) |Scientific/checkpoint identities, budgets and architecture parameter counts. |
| [Future price availability](tables/future_price_availability.csv) / [source limitations](causal_source_availability.json) |Timestamp/support availability only; no selected travel-time model or rollout. |

![Raw local losses and client variation](figures/raw_learning_curves.png)

![Daily paired mixed-preference immediate utility](figures/paired_daily_utility.png)

## Interpretation and next decision

All three final local losses are lower than their starting values. Continuing late-round slopes, substantial client variation, different teacher labels and only final frozen development evaluations prevent a claim of useful convergence. Expanded observations, destination candidates, labels and input-layer parameter counts change together; this is not an observation-only ablation. One seed per multi-hop arm does not establish across-seed superiority. More movement is not itself improvement.

**Next task:** freeze the [multi-step evaluation decisions M1–M7](future_multistep_evaluation_protocol.md) before any rollout: outcome horizon, travel/STAY timing, replanning/execution mode, cost units, discounting, common start/termination rules and a predeclared success criterion. Existing snapshots support a bounded future evaluation in principle; they do not settle those methodological choices.

## Reproduction and preservation

The additive [analysis script](../../../scripts/consolidate_recording18_threehop.py) reads saved CSVs/logits and existing contracts only. Recomputing softmax and distribution metrics from saved logits is arithmetic, not a model forward pass. Run with the established `ridehailing-phd` Python environment and `PYTHONDONTWRITEBYTECODE=1`, `MPLCONFIGDIR=/private/tmp/recording18_review_mpl`.

[Focused tests](../../../tests/test_recording18_threehop_consolidation.py) plus the existing distribution-metric tests passed: 23 tests total. The package records 80 verified source hashes, including three final checkpoint payloads and referenced execution code. Historical files were read only; campaign validation, teacher generation and checkpoint deserialization were not repeated. Final package validation binds the generated tables, documentation and five visually checked figures.
