# Recording 17 E4 normalized-plus-quantized 18D — v1

One matched NONPRIVATE arm. E1 is complete and preserved. Only normalized public input features change: ten midpoint bins fitted on supported training values; float64 edges and arithmetic, float32 inputs. Labels, raw U1, masks, preferences, seed42,64–32–9,Adam0.001,persistent moments,batch64,1000clients and500rounds match E1.

Missing observations stay masked/zero-encoded; ranges exclude them. Under/overflow saturates to edge-bin midpoint and is counted separately from normalization values above one. Exact maximum uses last bin; constants stay constant. No development refit.

North-first actions/ties retained. Master left-first discrepancy and5720 affected labels remain documented;36D/54D blocked. No DP,capacity,DQN or MD3 arms. Completed-trip information availability remains a research assumption. U1 is modeled price utility, not observed satisfaction. Falling loss alone is not convergence.

[Contract](frozen_experiment_contract.json) · [Bounds](quantization_bounds.json) · [Quantization diagnostics](quantization_diagnostics.csv) · [Sources](source_identity.json) · [Provenance](provenance.json)

## Launch validation

72 tests passed. Full1000-client technical pilot: two independent rounds plus a resumed second-round fork,3000 technical local updates total; exact restored weights and optimizer states. These are pilot checks, not campaign rounds. Full frozen evaluation/export passed for all7384 contexts and four preference scenarios. Fresh campaign starts again from the identical E1 initial weight hash.

Training saturation entries:0. Development saturation entries:901; normalization-above-one entries:348. Counts are supported feature entries, not distinct contexts.

[Launch preflight](launch_preflight_validation.json) · [Tests](test_validation.json) · [Pilot](pilot_validation.json) · [Pilot export validation](pilot/evaluation/final_validation.json) · [Representative raw/model inputs](representative_model_inputs.csv)

Campaign hard limits:500actual rounds,500000local updates,32million presentations; minimum5GiBfree,maximum6GiBpeakRSS,4GiBstudy outputs,24hours. Current/previous atomic checkpoints retained. A failure stops with traceback; no automatic restart or second arm. Explicit checkpoint recovery at round500 skips all training and retries frozen evaluation only.

Expected final files:training_history.csv,per_client_losses/(round evidence),training_metrics.csv,frozen_evaluation.csv,response_distributions.csv,preference_utility.csv,quantization_diagnostics.csv,comparison_e1_e4.csv,per_state_distance_comparison.csv,classwise_metrics.csv,stay_move_comparison.csv,figures/,final_validation.json.

## Completed comparison

500 actual E4 rounds. E1 remains unchanged. Local fitting, probability matching and modeled utility must be assessed separately; no convergence claim follows from loss alone.

- [training_history.csv](training_history.csv)
- [frozen_evaluation.csv](frozen_evaluation.csv)
- [response_distributions.csv](response_distributions.csv)
- [preference_utility.csv](preference_utility.csv)
- [comparison_e1_e4.csv](comparison_e1_e4.csv)
- [per_state_distance_comparison.csv](per_state_distance_comparison.csv)
- [classwise_metrics.csv](classwise_metrics.csv)
- [stay_move_comparison.csv](stay_move_comparison.csv)
- [final_validation.json](final_validation.json)

![e1_e4_raw_equation19](figures/e1_e4_raw_equation19.png)

![euclidean_distance](figures/euclidean_distance.png)

![nine_action_distributions](figures/nine_action_distributions.png)

![policy_expected_u1](figures/policy_expected_u1.png)

![policy_greedy_u1](figures/policy_greedy_u1.png)
