# Recording 18 — Saved distribution validation v1

Bounded postprocessing of completed Recording 17 E1/E4/E7 (500 NONPRIVATE FedAvg rounds each). **Directed KL is a proposed research metric, not a finalized meeting decision.** No new training, inference, simulation or protected-label access.

## Primary results: equal context weighting

| Preference | Arm | KL (nats) | Mean L2 | MSE / action | Aggregate L2 |
| --- | --- | --- | --- | --- | --- |
| H05 | E1 | 1.836383 | 0.860248 | 0.089527 | 0.209673 |
| H05 | E4 | 1.969342 | 0.898228 | 0.096214 | 0.255399 |
| H05 | E7 | 1.654509 | 0.813458 | 0.081922 | 0.141059 |
| H10 | E1 | 1.882062 | 0.874242 | 0.091945 | 0.229545 |
| H10 | E4 | 1.998464 | 0.906784 | 0.097741 | 0.275372 |
| H10 | E7 | 1.701769 | 0.826278 | 0.084148 | 0.162238 |
| H15 | E1 | 1.961889 | 0.894145 | 0.095403 | 0.242150 |
| H15 | E4 | 2.049078 | 0.918047 | 0.099755 | 0.287214 |
| H15 | E7 | 1.823217 | 0.852713 | 0.088825 | 0.177062 |
| MIXED | E1 | 1.587013 | 0.747657 | 0.069590 | 0.222157 |
| MIXED | E4 | 1.704390 | 0.783282 | 0.075471 | 0.267834 |
| MIXED | E7 | 1.416335 | 0.698989 | 0.062193 | 0.154620 |


All three arms use the same 7,384 February contexts, nine-action masks and raw-U1 teachers. Units: KL in nats, L2 dimensionless, MSE squared probability. MSE uses exactly N×9; aggregate L2 is not mean context L2. Full conclusions, individual exceptions and qualified occupancy results are in [scientific findings](scientific_findings.md).

## Read the evidence

- [Scientific scope and master boundaries](scientific_scope.md)
- [Metric definitions and zero/infinity policy](metric_definitions.json)
- [Experiment/source/checkpoint identities](source_identity.json)
- [Per-context metrics](per_context_metrics.csv)
- [Preference comparison: equal and occupancy-weighted](preference_group_comparison.csv)
- [Metric rankings and differences](metric_comparison.csv)
- [Original Euclidean reconciliation](euclidean_reconciliation.csv)
- [Paired E4/E7 context differences versus E1](paired_context_comparison.csv)
- [Occupancy evidence and limitations](context_weighting_evidence.json)
- [Exact historical vehicle-context weights](vehicle_context_weights.csv)
- [All nine probabilities, teacher counts, masks and raw states for three examples](representative_response_examples.csv)
- [Requirement traceability](requirement_traceability.csv)
- [Source hashes and implementation provenance](provenance.json)
- [Calculation validation](calculation_validation.json)
- [Tests](test_results.json)
- [Final validation and artifact hashes](final_validation.json)

## Figures

1. [Directed KL by preference](figures/kl_by_preference.png): equal contexts primary; separately labeled historical-policy occupancy secondary.
2. [KL versus Euclidean on every identical context](figures/kl_vs_euclidean.png): all points retained, no tail clipping.
3. [Context KL distributions](figures/context_kl_distribution.png): complete ECDFs, not selected examples.
4. [Frozen context 0](figures/response_context_0.png)
5. [Frozen context 3692](figures/response_context_3692.png)
6. [Frozen context 7383](figures/response_context_7383.png)

Gray bars are saved utility-teacher frequencies; colored student curves are saved model probabilities. Every scenario has 1,000 responses per context. Zero bars mean zero selections or masked actions, never missing decisions. Each of the three example figures includes H05/H10/H15/MIXED. Examples are not representative sampling evidence; E7 can improve aggregate metrics while worsening individual contexts.

## Reproduction and limitations

From the repository root, the publication calculation is `python scripts/recording18_distribution_validation.py`; it performs only deterministic saved-array/CSV reductions and verifies source hashes before and after calculation. The analytical implementation is `src/routing_study/distribution_validation.py`; focused tests are `tests/test_recording18_distribution_validation.py`. The test runner deliberately excludes model/inference/update tests. Existing evidence is never overwritten.

The original population uses January-only training normalization; development is fixed February data, one seed. Historical features are population SD, not the master's EWMA absolute deviation. North-first deterministic ties, the master left-first discrepancy (5,720 historical labels), and unresolved 36D/54D geometry remain unchanged. Z, DP, higher learning rates and integrated MD3 are outside scope. Modeled raw-U1 responses are not human observations or proof of calibration/convergence.

**Next action:** freeze a versioned primary metric and weighting decision using this evidence before any further routing campaign.
