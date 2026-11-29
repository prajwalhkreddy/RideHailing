# Revised Master Document 3: two-episode comparison

Completed exactly 32 slots on March 1, 2026, 00:00–16:00 New York (05:00–21:00 UTC), split into consecutive 8-hour episodes. No protected-period access or Episode 3. These are comparative development results, not converged-policy or causal-effect evidence.

## Results

| Measure | Previous | Revised |
|---|---:|---:|
| Eligible requests | 68,845 | 68,845 |
| Accepted | 18,218 | 18,172 |
| Rejected | 50,627 | 50,673 |
| Assigned | 14,834 | 17,281 |
| Accepted-unmatched | 3,384 | 891 |
| Gross dispatch revenue (USD) | 326,987.20 | 390,721.18 |

## Contracts and corrections

Fresh 18→64→64→7 pricing, Adam 0.001, gamma 0.99, batch 64, replay 100,000, warm-up 1,000, tau 0.005, eight updates/slot. Epsilon is max(0.1, 1−0.005 floor(updates/10)). Routing is fresh online equal-client NONPRIVATE FedAvg. Fleet: 5,000, including 500 EVs. Cross-episode physical resets retain learners, optimizers, replay, memories and RNG streams.

Version-aware reset uses all 23,818 three-part OD-distance contexts and the existing 18-feature builder. Checkpoint restoration uses OnlineHierarchy.restore for online provenance and rejects incompatible contracts. Replay accounting is cumulative across episodes; terminal transitions have no bootstrap.

Sensitivity, floors, seven offers and P1–P99 masks remain as [approved](../implementation_validation_v1/README.md). Floors are observed empirical minima, not economically validated prices. TLC source distance is an experimental quote-distance proxy. Weather availability remains an assumed 120-minute persistence protocol. Development-informed methodology is not independent final model-selection evidence.

## Evidence

- [Passenger-level CSV](data/two_episode_passenger_acceptance_details.csv)
- [32-slot summary](tables/two_episode_slot_summary.csv)
- [Overall and episode comparison](tables/previous_vs_revised_comparison.csv)
- [Distance comparison](tables/distance_wise_comparison.csv)
- [Fallback outcomes](tables/sensitivity_fallback_analysis.csv)
- [Driver diagnostics](tables/driver_rejection_analysis.csv)
- [Replay diagnostics](tables/replay_efficiency_summary.csv)
- [Recovery validation](recovery_validation.json)
- [Configuration and fingerprints](configuration.json)
- [Focused tests](tests_final.log)
- [Data dictionary](data/README.md)

## Eight review categories

- [Passenger sensitivity distribution](../figures/01_elasticity_counts.png)
- [Empirical versus exponential](../figures/02_exponential_fit.png)
- [Zipf bin/rank comparison](../figures/03_zipf_fit.png)
- [Previous/revised acceptance and dispatch](figures/04_distance_comparison.png)
- [Distance fare boundaries](../figures/05_fare_boundaries.png)
- [Two-episode progression, not convergence](figures/06_training_progression.png)
- [Global/local popularity](../figures/07_destination_popularity.png)
- [Comparative development outcomes](figures/08_comparison.png)

## Reproduction

Run `python -B scripts/run_distance_two_episode.py` only in a fresh authorized output location; it rejects existing metrics. Reporting: `PYTHONPATH=. python -B scripts/report_distance_two_episode.py`, then `PYTHONPATH=. python -B scripts/finalize_distance_two_episode_review.py`. These read saved outputs only; the training command must not be rerun to reproduce tables. Original blocked evidence and prior experiments are preserved.

No further training is authorized by this package. Next: review the comparative outcomes and freeze an evaluation protocol before additional training or protected evaluation.
## Interpretation and validation details

Revenue increased 19.49% and assignments increased by 2,447; acceptance fell by 46 requests (0.067 percentage points). The result is not a uniform distance-wise improvement: 2–5 km acceptance fell from 16.55% to 6.23%, while below-2-km and 5–10-km acceptance increased. The 45–75-km and above-75-km strata contain only 29 and 3 requests respectively.

Of the 2,447 additional assignments, 2,179 (89.05%) occurred below 1.5 km, where sensitivity uses the existing fallback. Within the supported distance interval, revenue rose by USD 49,334.69, accounting for 77.41% of the total revenue increase. See [matched support strata](tables/calibration_support_comparison.csv); this separates distance support from weather/time pooling. Pricing fallback affected 114 requests and contributed USD 2,895.08. [Fallback analysis](tables/sensitivity_fallback_analysis.csv) retains the distinct sampler conditions.

The observed floors raised 2,634 ceilings (3.825986%) and changed zero acceptance outcomes, including pricing fallbacks. [Floor diagnostics](tables/floor_invariance.csv). Among 891 accepted-unmatched requests, 21 had no available idle candidate; 870 had price-ineligible candidates; none had an EV-constraint candidate failure. Candidate counts are not mutually exclusive causal effects. [Driver diagnostics](tables/driver_rejection_analysis.csv).

Replay generated 762,176 transitions; 100,000 remained and 662,176 were evicted. 97.4646% had no requests and 98.9454% had zero reward. Actual minibatches averaged 0.671875 positive-reward transitions out of 64; 137 of 256 batches had none. This is strong evidence of sparse useful reward exposure, not authorization to change replay. Final epsilon 0.875 means the run remains highly exploratory; loss curves do not establish convergence.

25 focused and 22 historical regression tests passed. Real cross-episode reset and one next-slot continuation matched exactly, including weights, optimizers, replay, sampler/environment/global RNG, routing memories and physical outcomes. The first dtype-failed attempt is [preserved](../two_episode_comparison_v2/README.md); its failure occurred before a pricing optimizer update. The retry casts masked targets to the float32 Q dtype without changing the half-squared Bellman objective.

Fleet size stayed 5,000, with 500 EVs. Energy, arrival and routing guards remained enabled. Recorded charging comprised five navigation events, one admission, zero completed cycles, and one active/queued vehicle at the final boundary. [Charging accounting](charging_validation.json). Episode 1 reset censored 188 passenger commitments and one charging-navigation mission under the preserved physical-reset protocol. Gross revenue is recognized at assignment, not trip completion. Repositioning mechanics and the 0.25-normalized-distance cost are unchanged, but no standalone cost total was persisted; that numerical comparison is unavailable.

Recorded successful-run orchestration time was 76.54 minutes, including bounded recovery and checkpointing, excluding startup and the failed attempt. Peak recorded RSS was 5.63 GiB. The two retained checkpoint generations occupy 3.22 GiB; no permanent per-slot checkpoints accumulated. [Final checkpoint](../../../../models/pricing_dqn/md3_distance_two_episode_seed42_v2/latest/manifest.json).

[Restricted action-mask figure](../implementation_validation_v1/action_mask_comparison.png) supplements training progression. [Distance distribution statistics](tables/distance_distributions.csv) and [slot comparisons](tables/slot_comparison.csv) provide the numerical detail. No CNN retraining, distribution refitting, additional episode or protected final evaluation occurred.
