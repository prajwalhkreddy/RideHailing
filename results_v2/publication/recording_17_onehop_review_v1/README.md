# Recording 17 — One-Hop Interim Results

**Status: verified publication of completed E1/E4/E7 evidence.** This is the one-hop interim review, not completion of the three-hop experiment matrix. Publication performs descriptive postprocessing only: no training, optimizer updates, model loading/inference, simulation or protected-label access.

## Meeting documents

- [Comprehensive PDF — 14 pages](Recording_17_OneHop_Interim_Results.pdf)
- [Editable Word report — 14 pages, 10 tables and 8 figures](Recording_17_OneHop_Interim_Results.docx)
- [Meeting slide deck — 10 slides](Recording_17_OneHop_Interim_Slides.pptx)
- [Scientific conclusions and decision boundary](scientific_conclusions.md)
- [Recording 17 requirement-completion matrix](requirement_completion.csv)

The PDF, Word report and deck describe the same verified experiment set. All report pages and slides were rendered and visually inspected. Full-precision CSV values accompany rounded display values.

## Verified findings

Each arm completed **500 genuine NONPRIVATE FedAvg rounds**, 500,000 local optimizer updates and 32,000,000 example presentations. The same 192,000 saved examples, 1,000 clients, masks, raw-U1 teachers and complete minibatch schedule are preserved. E1 and E4 use 18–64–32–9 networks (3,593 parameters); E7 uses 18–128–64–9 (11,273 parameters). E4 alone quantizes normalized public inputs into ten training-fitted midpoint bins.

| Mixed-development measure | E1 normalized | E4 quantized | E7 larger network |
|---|---:|---:|---:|
| Action accuracy | 20.77% | 17.08% | 34.19% |
| Balanced accuracy | 17.58% | 14.04% | 30.40% |
| Non-STAY recall | 7.71% | 3.31% | 24.10% |
| Greedy STAY fraction | 70.90% | 84.99% | 42.48% |
| Frozen CE (nats) | 1.879179 | 1.996557 | 1.708501 |
| Mean per-state Euclidean distance | 0.747657 | 0.783282 | 0.698989 |
| Distance between aggregate vectors | 0.222157 | 0.267834 | 0.154620 |
| Policy-expected modeled U1 | 0.763389 | 0.763404 | 0.774772 |
| Policy-greedy modeled U1 | 0.761431 | 0.756030 | 0.797035 |

Source: [verified comparison](verified_comparison.csv) and [recomputed differences](verified_differences.csv).

E7 improves training discrimination, development action metrics, probability matching and modeled U1 under this matched one-seed contract. E4 worsens the principal learning/matching measurements, but not every utility measure: mixed expected U1 changes by only +0.0000148258 versus E1, while greedy U1 declines. E7 improves mean CE while its mixed-development p99 and maximum CE worsen. These are metric-specific findings, not uniform superiority.

The raw client-local loss declines from 1.877214 to 1.024568 (E1), 1.877202 to 1.119578 (E4), and 1.882798 to 0.897283 (E7). All final-50-round slopes remain negative. Decreasing loss does not establish stationary or useful convergence, calibrated probabilities, or closed-loop routing improvement.

## Populations, equations and interpretation

- Training memories: January 6–17; 192 chronological records per client. Normalization is fitted only on these training memories. This is not the earlier retrospective February-15 normalization contract.
- Development: 7,384 fixed February 16–28 contexts, comprising 52 timestamps × 142 origins. No March labels are used.
- H05, H10 and H15 each have 1,000 modeled responses at private Pmin multipliers 0.5, 1.0 and 1.5 respectively. MIXED has 500/250/250. Each arm/scenario has 7,384,000 modeled responses. These are preference evaluations of the same mixed-trained model, not separately trained homogeneous policies.
- MIXED classification uses 22,152 grouped rows with weights 0.5/0.25/0.25, totaling 7,384 context-equivalents. Response frequencies come from saved raw-utility teacher choices, never from model predictions.
- Local Equation (19) is routing-only Y cross-entropy, with natural logarithms and one masked softmax. Its plotted value is the mean of 1,000 pre-update client-local losses per round. It differs from final frozen-global-model CE and from Equation (21) equal-client parameter averaging. Charging Z and the Y-or-Z term are not implemented here.
- Mean per-state distance is `mean_j ||p_j − q_j||₂`; aggregate distance is `||mean_j p_j − mean_j q_j||₂`. They have different interpretations and are not interchangeable.
- Teacher U1 uses the maximum supported raw price utility; policy-expected U1 weights candidate utilities by softmax probabilities; greedy U1 uses the model argmax. Modeled U1 is not observed human satisfaction or realized physical movement.
- The public 18D state has mean/SD price pairs, no private Pmin. Raw utility and teacher labels precede normalization/quantization. Zero-encoded unavailable inputs remain masked and do not imply observed zero fares.
- E1/E7 retain finite development exceedances (348 normalized values above one); E4 uses frozen training-derived quantization with documented saturation. Causal completed-trip price availability remains an assumption-based research protocol.

## Evidence and figures

| File | Contents |
|---|---|
| [Verified comparison](verified_comparison.csv) | Training plus H05/H10/H15/MIXED metrics for each arm; original precision |
| [Verified differences](verified_differences.csv) | E4/E7 minus E1 from saved numerical results |
| [Client-loss variation](client_loss_variation.csv) | All 1,500 round means, SDs and client quantiles |
| [Late-round diagnostics](late_round_diagnostics.csv) | Raw final-50 statistics and descriptive slopes |
| [Memory examples](memory_examples.csv) | 20 genuine saved rows, raw statistics/U1, private Pmin, masks, teachers, gaps, ties and model inputs |
| [Response examples](response_distribution_examples.csv) | All nine probabilities, counts and frequencies for three unchanged contexts × four scenarios × three arms |
| [Fixed context examples](fixed_context_examples.csv) | Matching raw 18D context, grid identities, timestamps and masks |
| [Requirements](requirement_completion.csv) | Exact guide excerpts and source text-node references; COMPLETE/PARTIAL/PENDING/BLOCKED scope |
| [Evidence validation](evidence_validation.json) | Numerical, count, probability, mask, schedule and identity checks |
| [Source provenance](evidence_provenance_manifest.json) | 1,829 distinct source SHA256 fingerprints, contracts and checkpoint identities |
| [Package validation](package_validation.json) | Final source-preservation, links, document structure, visual checks and output hashes |

Source CSVs are copied unchanged under [E1](sources/E1/), [E4](sources/E4/) and [E7](sources/E7/). Full response tables and committed client records remain at their hashed original repository paths; large tensors/checkpoints are not duplicated.

The memory CSV distinguishes `legacy_illustrative_quantized_state` from actual `E4_model_state`: the former was already present in the original illustrative CSV; the latter is extracted directly from E4's saved quantized archive. Neither teacher utilities nor quantization were regenerated. `source_partition` denotes the original saved source/occupancy partition, not a newly generated FedAvg round. The selected first-hop action in these examples is the utility teacher, not an inferred model action.

Figures:

1. [E1 versus E4 raw Equation (19) loss](figures/loss_E1_E4.png)
2. [E1 versus E7 raw Equation (19) loss](figures/loss_E1_E7.png)
3. [Client variation and late rounds](figures/variation_and_late_rounds.png)
4. [Training versus development action metrics](figures/action_metrics.png)
5. [Response context 0](figures/response_context_0.png)
6. [Response context 3692](figures/response_context_3692.png)
7. [Response context 7383](figures/response_context_7383.png)
8. [Preference-group distance and expected utility](figures/distance_and_utility.png)

Contexts 0, 3692 and 7383 were already exported by the experiments. They illustrate different outcomes; they are not a representative random sample or performance-selected proof. All curves remain raw and unsmoothed. Across-client spread is not an independent-seed confidence interval.

## Remaining scientific decisions

One-hop outputs are complete. Robustness across seeds, stationary/useful convergence, probability calibration and closed-loop physical utility are not demonstrated. North-first order `STAY,N,NE,E,SE,S,SW,W,NW` remains active; the master's left-first tie priority would alter 5,720 historical labels. No labels were changed. Authoritative 18/27-position offsets and ordering for 36D/54D remain unresolved; no geometry is invented. Z, DP and integrated DQN/MD3 work remain pending.

**Recommended next single action:** freeze acceptable NONPRIVATE probability-matching and modeled-utility criteria for a proposed independent-seed E1/E7 replication. No experiment is authorized or launched by this publication.

## Reproducibility boundary

The output-local builders read saved evidence only: [evidence/figure builder](build_evidence.py), [Word builder](build_report.py), and [slide builder](build_slides.mjs) with [slide data](slide_data.json). The Word/PDF design record is [document_design.json](document_design.json). Source hashes were checked again after publication. No original E1/E4/E7 or earlier research artifact was rewritten.
