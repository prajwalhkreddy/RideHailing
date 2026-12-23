# Matched E7 18D / approved 36D routing comparison

Saved outputs only; no retraining, model loading or inference. Both runs completed 500 rounds, 500,000 updates and 32,000,000 presentations. All 7,384 February contexts, UTC timestamps, origins, nine action indices, preference weights and native masks match. All 500 minibatch sequences match.

[Compatibility](estimand_compatibility.json) · [Matched metrics](matched_distribution_metrics.csv) · [Per-action precision/recall](per_action_metrics.csv) · [Confusion](matched_confusion.csv) · [Utility](matched_utility.csv) · [Utility differences](utility_differences.csv) · [Training diagnostics](training_diagnostics.csv) · [Per-round diagnostics](per_round_training_diagnostics.csv) · [Mask reconciliation](mask_reconciliation.csv)

| Group | Teacher q | E7 KL | 36D KL | E7 accuracy | 36D accuracy |
|---|---|---:|---:|---:|---:|
| H05 | one_hop | 1.654509 | 1.811321 | 36.3624% | 34.6560% |
| H05 | two_hop | 1.784250 | 1.630898 | 30.2546% | 41.1024% |
| H10 | one_hop | 1.701769 | 1.900674 | 33.9789% | 31.1349% |
| H10 | two_hop | 1.820666 | 1.679623 | 28.5753% | 38.8137% |
| H15 | one_hop | 1.823217 | 2.056777 | 30.0379% | 26.9637% |
| H15 | two_hop | 1.882318 | 1.747546 | 26.3001% | 36.1457% |
| MIXED | one_hop | 1.416335 | 1.602857 | 34.1854% | 31.8527% |
| MIXED | two_hop | 1.561637 | 1.416007 | 28.8462% | 39.2910% |

KL/CE are nats; U1 is dimensionless. Classification uses fractional teacher mass for MIXED, preserving 500/250/250 weights. Balanced accuracy averages recall over represented teacher classes. Both policies are evaluated against each unchanged teacher q.

| Group | Expected immediate U1 delta, 36D − E7 | Greedy immediate U1 delta |
|---|---:|---:|
| H05 | -0.006859 | -0.018491 |
| H10 | -0.013797 | -0.032208 |
| H15 | -0.017676 | -0.039995 |
| MIXED | -0.011298 | -0.027296 |

Target opportunity, selected teacher first-hop utility and learned-policy immediate utility are separate columns. Expanded teacher destinations can offer higher target opportunity while the first executed hop has lower U1. Both original policies have zero infeasible greedy actions; there is no demonstrated improvement over already valid physical feasibility. These are offline action/path checks, not observed vehicle movements.

The original cross-experiment KL numbers used different q and, for MIXED, different response entropy; they do not establish a matched improvement. The paired table above is authoritative. Immediate utility reductions persist under the same raw U1 and physical support if the corresponding deltas are negative. No closed-loop superiority or satisfaction claim follows.

- E7_18D: final local CE 0.897283; last-50 mean 0.911926, SD 0.008189, slope -0.00054536/round; final client-loss SD 0.385036; late maximum-gradient mean 7.431819.
- APPROVED_36D: final local CE 0.828288; last-50 mean 0.845058, SD 0.008168, slope -0.00054267/round; final client-loss SD 0.394789; late maximum-gradient mean 14.899098.

Loss and gradient changes are descriptive. Local pre-update losses use client-weighted January minibatches; held-out losses use equal February public contexts and distinct teachers. A gap alone is not proof of an optimization defect. There is only one saved final held-out checkpoint evaluation per arm, so useful convergence or a held-out trend is not established. Different input sizes also require different initial weight tensors. Expanded observations and teacher candidates are jointly changed.


## Scientific conclusions

- **Distribution matching:** 36D is better against the same two-hop teacher, but worse against the same one-hop teacher, in all four preference groups. This is task-specific adaptation, not a universal improvement. Compare the full paired metrics in [scientific conclusions](scientific_conclusions.csv).
- **Action classification:** accuracy improves against two-hop responses and decreases against one-hop responses. Balanced accuracy and non-STAY recall remain separately reported; neither is interchangeable with overall accuracy or utility.
- **Immediate modeled utility:** both expected and greedy U1 decrease in every group under identical physical masks and raw utilities. Thus the original utility reduction persists after matching.
- **Target opportunity:** both expected and greedy opportunity improve for 36D when both policies are scored against the same two-hop opportunity map. This does not imply that the selected farther target was reached, or that the immediate move improved utility.
- **Physical feasibility:** both policies already have zero infeasible greedy actions; no improvement in feasibility is demonstrated.
- **Convergence:** not established. Both last-50-round loss slopes remain negative, and maximum-gradient magnitudes increase from early to late training. All saved values remain finite. Increasing gradients deserve diagnostic attention but do not, by themselves, establish divergence. A single final held-out evaluation cannot establish a held-out convergence trajectory.

Mixed-preference teacher utilities preserve each group's own action–utility pairing before aggregation. They are **not** the product of mean response probabilities and mean private utility. All teacher first-hop and target means were reconciled directly against saved authoritative response tables. An initial unfinished reporting draft was corrected before final validation; historical E7 and36D outputs were never changed.

[Tests](tests.json) · [Source hashes](source_preservation.json)
