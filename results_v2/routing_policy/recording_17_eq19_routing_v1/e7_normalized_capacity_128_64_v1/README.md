# Recording17 E7 normalized18D capacity comparison — v1

One NONPRIVATE arm:18→128 ReLU→64 ReLU→9 logits, followed by one masked softmax;11273 parameters versus E1 3593. Only hidden widths change. Exact E1 normalized unquantized inputs,192000 chronological examples,1000 clients with500/250/250 private preferences,raw unquantized U1 teachers,all nine masks,north-first ties,seed42,batch64,Adam0.001,persistent local moments,equal-client FedAvg and500 actual rounds are frozen. Architecture-specific initialization is deterministic, not byte-identical to E1.

Training-only normalization uses Jan6–17; development uses the same7384 February16–28 contexts, including finite out-of-range inputs without clipping. Completed-trip availability is a research assumption. Modeled U1 is not observed satisfaction. Master left-first discrepancy affects5720 historical tie labels; unchanged here.36D/54D geometry remains blocked. Assess fitting, loss stability, frozen probability matching, action behavior and modeled utility independently; falling loss alone is not convergence.

[Contract](frozen_experiment_contract.json) · [Controls](control_validation.json) · [Sources](source_identity.json) · [Provenance](provenance.json)

## Validated launch preflight

E1 and E4 each completed 500 genuine rounds, 500,000 local updates and 32,000,000 presentations. Their checkpoint, source, sampling and output identities were verified without new control inference.

81 tests passed. The separate full-client technical pilot performed two rounds plus a restored second-round branch (3,000 technical local updates); weights, optimizer values and batch choices matched exactly. All 192,000 training examples and 7,384 fixed development contexts completed frozen export validation, with no evaluation updates. The pilot is not campaign evidence.

The worker starts fresh and stops at exactly 500 rounds. It writes immutable checkpoint generations with an atomic pointer and retains the current and previous generations. Explicit recovery restores the validated full state; it never silently restarts from scratch. Exceptions leave a FAILED status and traceback. Guards remain unchanged: 5 GiB minimum free disk, 6 GiB peak RSS, 4 GiB run output, 24 hours maximum worker time.

[Tests](test_validation.json) · [Pilot](pilot_validation.json) · [Pilot export validation](pilot/evaluation/final_validation.json) · [Preflight](launch_preflight_validation.json)

Automatic outputs include raw E1/E7 Equation (19) curves, client loss variation, all classwise action metrics and confusion matrices, per-state nine-probability comparisons, Euclidean distance distributions, homogeneous and mixed modeled U1, E1/E4/E7 tables, resource observations and source hashes.

## Completed comparison

500 actual E7 rounds. E1 remains unchanged. Local fitting, probability matching and modeled utility must be assessed separately; no convergence claim follows from loss alone.

- [training_history.csv](training_history.csv)
- [frozen_evaluation.csv](frozen_evaluation.csv)
- [response_distributions.csv](response_distributions.csv)
- [preference_utility.csv](preference_utility.csv)
- [comparison_e1_e4_e7.csv](comparison_e1_e4_e7.csv)
- [per_state_distance_comparison.csv](per_state_distance_comparison.csv)
- [classwise_metrics.csv](classwise_metrics.csv)
- [stay_move_comparison.csv](stay_move_comparison.csv)
- [final_validation.json](final_validation.json)

![client_loss_variation](figures/client_loss_variation.png)

![distance_distributions](figures/distance_distributions.png)

![e1_e7_raw_equation19](figures/e1_e7_raw_equation19.png)

![euclidean_distance](figures/euclidean_distance.png)

![nine_action_distributions](figures/nine_action_distributions.png)

![policy_expected_u1](figures/policy_expected_u1.png)

![policy_greedy_u1](figures/policy_greedy_u1.png)
