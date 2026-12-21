# Recording 18 — E7 inverse-round learning-rate experiment v1

One NONPRIVATE arm tests the suggested Adam rate **0.1/r**, r=1..500 actual FedAvg rounds, against unchanged E7 Adam0.001. It is not an optimized rate. Fresh seed42 18D→128→64→9 initialization, raw U1 teachers, north-first masks/ties, 1000 clients (500/250/250), batch64, persistent local Adam and equal-client averaging are frozen. Historical E7 weights are never used to initialize training.

The primary metric is now **frozen mean equal-context KL(q||p), nats**, over the identical7384 February contexts, separately for H05/H10/H15/MIXED. Secondary metrics: mean context L2, MSE/9, stable masked CE and modeled U1. Legacy simulated occupancy is supplementary and policy dependent, not observed human frequency. No smoothing/clipping. KL=CE−entropy; homogeneous one-hot KL=CE.

The full-client technical pilot is separate from the campaign. Predeclared catastrophic stops: local CE>1e6, gradient norm>1e6, absolute weight>1e4, global change norm>1e4, or any nonfinite scientific value. These engineering limits do not define convergence. No gradient clipping or automatic tuning is permitted. Existing guards remain:5GiB free disk,6GiB RSS,4GiB output,24h worker limit; current and previous atomic checkpoints retained.

[Metric decision](evaluation_metric_decision.json) · [Scientific contract](scientific_contract.json) · [Source identity](source_identity.json) · [Preflight](preflight_validation.json) · [Provenance](provenance.json)

Execution ends at500 actual aggregations,500000 local updates,32000000 presentations; automatic frozen evaluation and reference comparison follow. Recover only explicitly from a validated checkpoint, never silently restart. Scientific fit, probability matching, utility and loss stability are separate findings. Homogeneous groups are evaluations of the mixed-trained network. Teacher responses are modeled utility choices, not human observations.

North-first action order and the known left-first discrepancy (5720 historical tie labels), higher-hop geometry blockers, historical population SD versus master EWMA absolute deviation, and unapproved smoothing changes remain unchanged. No DP, Z, protected March labels or integrated MD3 changes.

## Preflight and single technical pilot

44 regression tests pass. Two full-client rounds plus one resumed duplicate round validated exact recovery; no campaign rounds have yet run. The initial reporting-only failure was repaired using saved outputs, without new inference or training. [Pilot](pilot_validation.json), [tests](test_validation.json), [report repair](failure_report.md). Round1/2 mean CE:1.8827975/3.6006505; finite numerical gates passed, but this increase is not evidence of convergence or improvement.

## Completed outputs

- [training_history.csv](training_history.csv)
- [frozen_evaluation.csv](frozen_evaluation.csv)
- [kl_comparison.csv](kl_comparison.csv)
- [preference_utility_comparison.csv](preference_utility_comparison.csv)
- [action_metric_comparison.csv](action_metric_comparison.csv)
- [late_round_stability.csv](late_round_stability.csv)
- [scientific_comparison.md](scientific_comparison.md)
- [final_validation.json](final_validation.json)
