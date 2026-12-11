# Recording 16 optimization isolation — completed bounded controls

Six new fitting controls completed; no simulation, protected labels, DP or MD3 changes. Primary comparison matches both exact mini-batch example sequence and gradient-update count. It does not equate optimizer state ownership or synchronization.

|Hop|Arm|Training accuracy|Non-STAY recall|STAY fraction|CE|
|---|---|---|---|---|---|
|1|ORIGINAL|0.645349|0.000484|0.999599|1.2242284137064428|
|1|MAJORITY_STAY|0.645177|0.000000|1.000000|undefined|
|2|ORIGINAL|0.670089|0.000584|0.999599|1.1933118525286828|
|2|MAJORITY_STAY|0.669896|0.000000|1.000000|undefined|
|3|ORIGINAL|0.666781|0.000313|0.999599|1.1440673361639058|
|3|MAJORITY_STAY|0.666677|0.000000|1.000000|undefined|
|1|CENTRAL|0.833198|0.628468|0.656870|2.173910795650728|
|1|FRESH_FEDAVG|0.645349|0.000484|0.999599|1.2242284154090255|
|2|CENTRAL|0.915958|0.786037|0.666766|0.8736468287974012|
|2|FRESH_FEDAVG|0.670089|0.000584|0.999599|1.193311853971022|
|3|CENTRAL|0.898109|0.764243|0.650224|1.4472372862275855|
|3|FRESH_FEDAVG|0.666781|0.000313|0.999599|1.144067333945539|

## Interpretation

Hop 1: centralized minus fresh FedAvg training accuracy = +0.187849; non-STAY recall difference = +0.627983; CE difference = +0.949682. These observed differences isolate the protocol bundle, not Adam state ownership versus aggregation individually.

Hop 2: centralized minus fresh FedAvg training accuracy = +0.245870; non-STAY recall difference = +0.785453; CE difference = -0.319665. These observed differences isolate the protocol bundle, not Adam state ownership versus aggregation individually.

Hop 3: centralized minus fresh FedAvg training accuracy = +0.231328; non-STAY recall difference = +0.763930; CE difference = +0.303170. These observed differences isolate the protocol bundle, not Adam state ownership versus aggregation individually.

Local/global parameter-change norms and class-conditioned gradients are descriptive; loss decline alone is not proof of convergence or aggregation-induced suppression. Major training differences favor a protocol explanation; similar failure in both controls leaves the shared fitting problem unresolved. Single seed and inherited offline normalization limit generalization. No independent training holdout was removed because all original multiplicities were retained. The fixed probe is resubstitution. Development contexts remain diagnostic rather than a new independent temporal test.

One recommended next action: independently review the paired classwise/gradient evidence and freeze the interpretation before authorizing any additional experiment. No automatic follow-up is scheduled.

Majority-STAY is a zero-training label reference; it is invalid where STAY is unsupported. Its invalid-action fraction is exported, and CE is undefined rather than replaced by an artificial finite score.

- [frozen_experiment_contract.json](frozen_experiment_contract.json)
- [source_identity.json](source_identity.json)
- [training_comparison.csv](training_comparison.csv)
- [classwise_metrics.csv](classwise_metrics.csv)
- [confusion_matrices.csv](confusion_matrices.csv)
- [budget_accounting.csv](budget_accounting.csv)
- [optimization_diagnostics.csv](optimization_diagnostics.csv)
- [classwise_gradients.csv](classwise_gradients.csv)
- [tests.json](tests.json)
- [provenance.json](provenance.json)
- [Figure](figures/loss_vs_optimizer_updates.png)
- [Figure](figures/loss_vs_example_presentations.png)
