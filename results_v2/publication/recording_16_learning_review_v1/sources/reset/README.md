# FedAvg Adam-state isolation — completed

One new NONPRIVATE 18D arm completed:129 rounds,129,000 updates,8,256,000 presentations,192,000 original rows. No reference was retrained.

|Arm|Accuracy|Balanced accuracy|Non-STAY recall|STAY fraction|CE nats|
|---|---:|---:|---:|---:|---:|
|CENTRAL|0.83319792|0.64845257|0.62846784|0.65686979|2.17391080|
|FRESH_FEDAVG|0.64534896|0.11147296|0.00048440|0.99959896|1.22422842|
|ORIGINAL|0.64534896|0.11147296|0.00048440|0.99959896|1.22422841|
|FEDAVG_ADAM_RESET_PER_BROADCAST_V1|0.64534896|0.11147296|0.00048440|0.99959896|1.22048074|

Reset minus original: non-STAY recall +0.00000000; balanced accuracy +0.00000000; CE -0.00374767. STAY remains 99.9599% of predictions. Training teacher-probability underflow fraction (float64): 0.00000000; fraction rounding to zero in float32: 0.00000000. CE is computed from logits even if probability underflows.

DEV_PMIN_1: reset accuracy 0.14233478, balanced accuracy 0.11608053, CE 2.44260728; changes versus original +0.00000000, +0.00000000, -0.02792947.

DEV_MIXTURE: reset accuracy 0.15042660, balanced accuracy 0.11640512, CE 2.42381531; changes versus original +0.00000000, +0.00000000, -0.02826570.

Mean global delta norm: persistent 0.03313528, reset 0.03492890. Mean local delta norm: persistent 0.04392057, reset 0.04579556. Scalar norms do not identify class-gradient cancellation.

Expansion decision: This one-seed result provides a reason to consider a separately authorized 2/3-hop replication; it is insufficient for general adoption.

Limitations: one seed; no independent fitting holdout; inherited offline Feb15 normalization; chronological overlapping memory; public/private preference ambiguity on mixed development. Training CE for central/fresh references remains the original finite aggregate; their missing per-example training tails are not fabricated. Different update behavior does not identify averaging alone as causal. No action/reward or model architecture changes. No DP/MD3/protected labels.

- [training_comparison.csv](training_comparison.csv)
- [frozen_evaluation_comparison.csv](frozen_evaluation_comparison.csv)
- [classwise_metrics.csv](classwise_metrics.csv)
- [confusion_matrices.csv](confusion_matrices.csv)
- [slot_metrics.csv](slot_metrics.csv)
- [ce_correction_validation.json](ce_correction_validation.json)
- [original_evaluation_reconciliation.csv](original_evaluation_reconciliation.csv)
- [optimizer_reset_validation.json](optimizer_reset_validation.json)
- [frozen_experiment_contract.json](frozen_experiment_contract.json)
- [provenance.json](provenance.json)
- [final_validation.json](final_validation.json)

![Loss and probabilities](loss_and_probability_figures/loss_and_probability.png)
