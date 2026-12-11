# Recording 16 NONPRIVATE routing review — v1

**Finding:** all arms complete 129 FedAvg rounds, but frozen policies choose STAY in 623,971 / 624,000 decisions each. Loss reduction is not evidence of useful policy convergence. Hop 3 has marginally highest achieved U1; no material superiority is established.

- [Word report](Recording_16_NONPRIVATE_Review.docx)
- [PDF report](Recording_16_NONPRIVATE_Review.pdf)
- [Source validation](source_validation.json)
- [Provenance](provenance.json)
- [Decision matrix](tables/decision_matrix.csv)

Original CSVs preserve published numeric precision. Report tables and figures use labeled display rounding. Preference performance exists at only three levels; six-level static support checks are not six-level policy evaluation. U1 is a modeled price-tail utility, not observed satisfaction. No training, inference, simulation, resampling, DP or protected-label access occurred.

The PDF was generated from the same content model as the Word report. LibreOffice is unavailable on this host, so DOCX page rendering is unavailable; PDF pages receive independent visual inspection. Do not interpret PDF QA as rendered Word QA.

## Sources

- [README.md](sources/README.md)
- [Recording_16_16_2_Implementation_Roadmap.docx](sources/Recording_16_16_2_Implementation_Roadmap.docx)
- [aggregation_history.csv](sources/aggregation_history.csv)
- [comparison_summary.csv](sources/comparison_summary.csv)
- [fedavg_loss_by_aggregation.png](sources/fedavg_loss_by_aggregation.png)
- [final_validation.json](sources/final_validation.json)
- [movement_distribution.csv](sources/movement_distribution.csv)
- [preference_group_metrics.csv](sources/preference_group_metrics.csv)
- [roadmap_text.txt](sources/roadmap_text.txt)
- [six_level_support_summary.csv](sources/six_level_support_summary.csv)
- [source_support_diagnostics.json](sources/source_support_diagnostics.json)
## Tables

- [coverage.csv](tables/coverage.csv)
- [decision_matrix.csv](tables/decision_matrix.csv)
- [loss_diagnostics.csv](tables/loss_diagnostics.csv)
- [movement_percentages.csv](tables/movement_percentages.csv)
- [movement_reconciliation.json](tables/movement_reconciliation.json)
- [participation.csv](tables/participation.csv)
- [preference_performance.csv](tables/preference_performance.csv)
- [six_level_evidence_matrix.csv](tables/six_level_evidence_matrix.csv)
## Figures

- [action_accuracy.png](figures/action_accuracy.png)
- [architecture.png](figures/architecture.png)
- [fedavg_loss_by_aggregation.png](figures/fedavg_loss_by_aggregation.png)
- [movement.png](figures/movement.png)
- [preference_utility.png](figures/preference_utility.png)
- [utility_regret.png](figures/utility_regret.png)
## Provenance

- [hop1_arm_validation.json](provenance/hop1_arm_validation.json)
- [hop1_complete.json](provenance/hop1_complete.json)
- [hop1_evaluation_complete.json](provenance/hop1_evaluation_complete.json)
- [hop1_frozen_configuration.json](provenance/hop1_frozen_configuration.json)
- [hop2_arm_validation.json](provenance/hop2_arm_validation.json)
- [hop2_complete.json](provenance/hop2_complete.json)
- [hop2_evaluation_complete.json](provenance/hop2_evaluation_complete.json)
- [hop2_frozen_configuration.json](provenance/hop2_frozen_configuration.json)
- [hop3_arm_validation.json](provenance/hop3_arm_validation.json)
- [hop3_complete.json](provenance/hop3_complete.json)
- [hop3_evaluation_complete.json](provenance/hop3_evaluation_complete.json)
- [hop3_frozen_configuration.json](provenance/hop3_frozen_configuration.json)
- [input_bundle_manifest.json](provenance/input_bundle_manifest.json)
- [recovery_checkpoint_integrity_validation.json](provenance/recovery_checkpoint_integrity_validation.json)
- [recovery_correction_manifest.json](provenance/recovery_correction_manifest.json)
- [recovery_final_validation.json](provenance/recovery_final_validation.json)
- [recovery_recovery_status.json](provenance/recovery_recovery_status.json)
- [recovery_root_cause_analysis.md](provenance/recovery_root_cause_analysis.md)
- [recovery_scientific_compatibility_validation.json](provenance/recovery_scientific_compatibility_validation.json)

Recommended next task: audit saved teacher-action frequencies and per-action frozen confusion by grid/time/preference to explain STAY dominance before any new training decision.

[Package validation and rendering limitation](package_validation.json)
