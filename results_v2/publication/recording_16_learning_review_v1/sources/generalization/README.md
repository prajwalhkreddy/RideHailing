# Recording 16 frozen generalization diagnosis — v1

## Main finding

**The dominant observed failure is global-policy training underfit with majority-STAY behavior, already present on the original training states.** All three final networks rank STAY strictly above every available movement whenever STAY is supported. Development shift worsens agreement; private-preference ambiguity is real but substantially smaller than the observed error. No argmax tie, checkpoint-restoration, feature-order or action-mask defect is demonstrated.

No optimizer was constructed or updated. No retraining, simulation, new vehicle trajectory, protected March-label access or scientific-code change occurred. Original checkpoints and completed results remain unchanged.

## Verified checkpoints and inputs

Each final checkpoint is the original committed slot 192 global policy after 129 NONPRIVATE FedAvg rounds. Exact architectures are 18/50/98 → 64 ReLU → 32 ReLU → nine linear logits; output order is STAY,N,NE,E,SE,S,SW,W,NW. Source files match their frozen scientific hashes. Checkpoint configuration identity and complete compressed payload SHA256 were checked, and payload hashes checked again after inference.

Only the bounded global-weight prefix was decoded; optimizer/replay/private-memory payloads were neither restored nor modified. An inference-only Keras model with identical layers and deterministic zero initializers received those exact weights. No training API was invoked. Masked normalized exponentials match the scientific predict path. Training accuracy reproduces the previously published final-checkpoint metric exactly; CE agrees within 1e-6, consistent with floating-point reduction differences.

Support is `APPROVED_ACTION_SUPPORT_V1`, fingerprint `46ca7d9b6740ea2728d38f924d68e01834b8c53b219d2f87f0e1b0966b385f08`. The immutable causal price bundle, its manifest and geometry hash match. Underlying full-quarter raw data were not reopened; historical-source provenance is inherited from the verified bundle manifest and previous audit. No claim is made that TLC publication latency was observed: completed-trip availability remains the approved research assumption.

## Original training-state evaluation

All 192,000 original rows per arm were read from the 192 immutable saved partitions and checked against the recovery hash inventory. No training labels were regenerated. Exact state/mask/label duplicates were inferred once with original multiplicities retained; the following metrics cover the full original population, not an unweighted unique-state sample.

| Hop | Original rows / unique inputs | Teacher STAY | Predicted STAY | Accuracy | Balanced accuracy | Masked CE |
|---|---|---|---|---|---|---|
| 1 | 192,000 / 802 | 64.5177% | 99.9599% | 64.5349% | 11.1473% | 1.224228 |
| 2 | 192,000 / 767 | 66.9896% | 99.9599% | 67.0089% | 11.1534% | 1.193312 |
| 3 | 192,000 / 896 | 66.6677% | 99.9599% | 66.6781% | 11.1287% | 1.144067 |

STAY is chosen on all 191,923 STAY-supported training rows per arm. Only the 77 unsupported-STAY rows produce movement. Non-STAY teacher examples predicted STAY number 68,049 / 63,303 / 63,921. Training label imbalance is substantial but movement still accounts for roughly one-third of teacher labels. Exact saved public training states have no conflicting labels in the prior diagnosis; ambiguity is not a necessary explanation for this fitting failure.

Training mean probability assigned to the teacher is 0.446052 / 0.424859 / 0.439931, and predictive entropy is 1.250625 / 1.477498 / 1.451874 nats. Mean top-two probability margins are 0.520424 / 0.460110 / 0.458919. These are descriptive softmax scores, not calibrated confidence. Per-action precision/recall, masked CE, entropy, confidence and all nine probabilities are exported.

## Matched fixed development contexts

The diagnostic set was fixed before prediction: all 142 valid origin grids at 00:00, 06:00, 12:00 and 18:00 New York time on each February 16–28 day. This is 7,384 identical grid/time contexts per arm, independent of policy predictions and vehicle rollout. Every context has nonempty approved action support; none was omitted. These are **new reconstructed diagnostic inputs**, not saved historical policy observations.

Each context is evaluated at 0.5×, 1× and 1.5× Pbase, using the existing private utility rule to produce diagnostic labels. Public state and mask are exactly equal across those preferences; predictions therefore do not change. The mixture weights are 0.50/0.25/0.25 on every context, not a newly simulated fleet. Mixture N=7,384 weighted context-equivalents; input_rows=22,152 preference comparisons. Fractional confusion counts in mixture tables are weighted counts, not fabricated passenger/vehicle records.

| Hop | 0.5× accuracy | 1× accuracy | 1.5× accuracy | 50/25/25 accuracy | Predicted STAY |
|---|---|---|---|---|---|
| 1 | 16.2514% | 14.2335% | 13.4345% | 15.0427% | 97.4540% |
| 2 | 11.3624% | 9.8321% | 8.4101% | 10.2417% | 97.4540% |
| 3 | 11.7822% | 9.8998% | 8.3017% | 10.4415% | 97.4540% |

There are 7,196 STAY-supported contexts and 188 STAY-unsupported contexts in each arm. Every supported one predicts STAY with strictly positive logit advantage; every unsupported one predicts an available movement. Thus the 97.4540% fixed-context STAY share differs from the earlier 99.9954% trajectory-weighted share because the sampled occupancy/support population differs, not because the checkpoint changed.

The common STAY-supported subset and the training-origin/local-clock overlap subset are separately reported. The latter contains 3,692 contexts at 00:00/06:00 on origins seen during training; 1× accuracies are 14.5179%, 9.5883%, 9.9404%. Restricting spatial and clock support does not remove the failure. Dates and price values remain different, so this is not an isolated causal test of time shift.

Training was January 6–17, 00:00–08:00 local, at homogeneous 1× Pbase. Normalization remains the approved offline fit through February 15 local, with USD 500 mean and USD 362.945157 SD bounds. It is not a prospective January-6-only fitted preprocessing contract. No parameters were refit from development, and all input price observation cutoffs precede or equal issuance. Normalized feature summaries and zero-padding fractions are in the shift CSV; the prior diagnosis retains visited-origin USD distributions. More support and changed feature distributions coexist with poor discrimination and do not prove a causal optimizer mechanism.

## Logit and support evidence

| Hop | Population | Mean P(STAY) when selected | Minimum STAY logit advantage | Median advantage |
|---|---|---|---|---|
| 1 | TRAIN | 0.635096 | 1.118705 | 1.712439 |
| 1 | DEVELOPMENT | 0.594784 | 1.032750 | 1.554747 |
| 2 | TRAIN | 0.554643 | 0.979717 | 1.738975 |
| 2 | DEVELOPMENT | 0.510645 | 0.919404 | 1.656220 |
| 3 | TRAIN | 0.560930 | 0.729164 | 1.643827 |
| 3 | DEVELOPMENT | 0.508286 | 0.808364 | 1.521676 |

No exact argmax tie explains STAY. Probabilities vary with state and mask, but their ranking remains STAY-first whenever permitted. Mean per-action scores, conditional mask-cardinality diagnostics and explicit non-STAY-teacher examples are included. Higher mask cardinality is not a controlled intervention, so its association with probability or accuracy is descriptive.

## Identifiability ceiling

| Hop | Exact state+mask groups | Conflicting groups | Empirical agreement ceiling | Frozen mixture agreement | Gap (percentage points) |
|---|---|---|---|---|---|
| 1 | 6736 | 3067 | 83.3830% | 15.0427% | 68.3403 |
| 2 | 7101 | 2771 | 85.6413% | 10.2417% | 75.3995 |
| 3 | 7285 | 2634 | 86.5791% | 10.4415% | 76.1376 |

Groups are exact normalized float32 public-state bytes plus the exact action mask, not approximate spatial similarity. Label masses use the approved 50/25/25 preference mixture and repeated-context multiplicity. Each group's largest label mass gives the best deterministic public-only agreement **on this finite diagnostic population**. This is not a general population Bayes bound or an actually trained classifier. Conditional distributions are saved in preference_conflict_groups.csv.

The 68.34–76.14 percentage-point gap between this ceiling and frozen agreement is compatible with large learnable prediction error; it cannot be attributed to irreducible private-preference ambiguity alone. Introducing private preferences into the public network was neither necessary for this test nor performed.

## Explanation classification

| Explanation | Classification | Evidence |
|---|---|---|
| Training underfit | SUPPORTED | Final global classifier does not discriminate movement labels even on its training states; balanced accuracy ≈11.15%. This diagnoses observed fitting failure, not a specific optimizer cause. |
| Majority-STAY behavior | SUPPORTED | STAY is strictly highest-logit whenever evaluable in both populations; training accuracy closely tracks STAY prevalence. |
| Distribution shift | PARTIALLY_SUPPORTED | Teacher prevalence, price features, occupancy and time coverage shift; agreement falls on fixed development contexts even at 1× Pbase. Shift magnifies an already present training failure. |
| Preference ambiguity | SUPPORTED | Identical public inputs/masks have different optimal labels. Empirical ceilings remain 83–87%, far above achieved 10–15%; not the dominant limitation. |
| Support-mask effects | PARTIALLY_SUPPORTED | Explain the non-STAY predictions when STAY is unsupported, not universal STAY among supported alternatives. |
| Implementation defects | NOT_SUPPORTED | No defect demonstrated in restoration, feature ordering, masking or deterministic inference; this does not rule out every uninspected training mechanism. |

The experiment does not isolate why FedAvg produced these weights. Optimizer dynamics, client aggregation and representational capacity have not been counterfactually separated. Decreasing local CE must not be described as convergence to a useful global decision rule.

**One recommended scientific next action:** separately authorize one bounded matched centralized-versus-FedAvg fitting control using the same saved homogeneous training population, architecture, labels and masks, with a frozen evaluation plan and no hyperparameter search. Its purpose is to distinguish federated optimization failure from a shared fitting limitation. Do not start a larger campaign or DP comparison based on the present results. No such training was executed here.

## Validation and reproducibility

Three bounded analytical tests passed (masking, weighted metrics, mixture ceiling). Whole-population assertions verify original identities/counts and label validity; 192 feature-order reconstructions per arm verify saved normalization/order without replacing labels. Repeated inference is bit-identical; restored weights are exactly equal before/after. Python, NumPy and TensorFlow generator states are unchanged across model construction and inference. No optimizer object exists in the diagnostic model. Matched origin/time/mask identities are equal across arms. The figure was visually inspected.

![Frozen generalization and action probabilities](figures/generalization.png)

## Files

- [Training metrics](training_state_metrics.csv), [matched development metrics](matched_development_metrics.csv).
- [9×9 confusions](action_confusion_matrices.csv), [per-action probabilities and precision/recall](action_probability_summary.csv).
- [Mask cardinality diagnostics](mask_cardinality_diagnostics.csv), [logit margins](logit_margin_diagnostics.csv), [examples](nonstay_teacher_examples.csv).
- [Preference ceiling](preference_conflict_analysis.csv), [exact-group label distributions](preference_conflict_groups.csv), [feature shift](train_development_shift.csv).
- [Classification](explanation_classification.csv), [configuration](diagnostic_configuration.json), [provenance](provenance.json), [validation](validation.json), [tests](tests.txt).
- [Inference analysis](analyze.py), [saved-output postprocessing](summarize_outputs.py).

`training_unique_outputs_hop1/2/3.csv` retain original multiplicities, labels, state hashes, masks, logits and probabilities. `development_outputs_hop1/2/3.csv` retain new diagnostic context identities, three private labels, state hashes, masks, logits and probabilities. Masks are nine-character strings, not integers. Unknown precision for never-predicted actions is represented as zero; teacher/predicted counts allow identifying those cases. Balanced accuracy averages recall over present teacher classes. Probability/entropy averages use original population weights. Pbase=22.354198442390455 USD; entropy and CE use natural logarithms. The empty exclusion table means zero omitted contexts, not missing processing.

Reproduce from repository root using the established ridehailing-phd Python environment, setting `MPLCONFIGDIR` to a writable temporary directory: run `analyze.py`, then `summarize_outputs.py`. These scripts perform bounded inference and reporting only. Existing scientific evidence is read-only; outputs are confined to this versioned diagnostic directory.
