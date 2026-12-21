# Recording18 — one paired seed43 capacity replication

Exactly two sequential NONPRIVATE arms: R1 18–64–32–9, then R2 18–128–64–9. Constant Adam0.001, batch64,1000 clients, persistent Adam states and equal-client FedAvg. Each arm stops at500 actual rounds/500000 updates/32000000 presentations. Combined campaign ceiling:1000 rounds/1000000 updates. No seed42 checkpoint initializes training.

Seed43 changes architecture-specific fresh weights and matched local minibatch ordering. Original192000 examples, raw-U1 teachers, masks, normalization and500/250/250 private preference assignments remain unchanged. The original7384 February contexts and four preference scenarios are frozen. Homogeneous scenarios evaluate mixed-trained models; they are not additional training arms.

The prior0.1/r treatment worsened development KL and caused near-universal STAY (97.43% development). It is preserved and will not be repeated. No learning-rate search, E4 repeat, higher-hop geometry, DP, charging Z or integrated MD3 changes.

Primary: equal-context mean KL(q||p), nats. Secondary: mean context L2, MSE/9, stable masked CE, actions and modeled teacher/expected/greedy U1. The uniform reference assigns equal probability to each feasible action and zero elsewhere; it has no fitted parameters. Existing response frequencies are copied, never generated from learned choices. Raw U1 scores are evaluated only to value probabilities, without regenerating teacher labels.

Compare E7−E1 within seed42 and within seed43, then report their variation descriptively. Two seeds do not support significance claims or repeated-context independence confidence intervals. Final round500 is evaluated without checkpoint selection from February outcomes. Training fit, distribution matching and modeled U1 are separate findings; falling loss alone is not useful convergence. Modeled utility is not observed human satisfaction.

Historical population SD is not master EWMA absolute deviation. North-first ties, the5720-label left-first discrepancy, higher-hop blockers and all historical scientific settings remain unchanged.

[Contract](scientific_contract.json) · [References](reference_identities.json) · [Provenance](provenance.json) · [Preflight](preflight_validation.json)

## Validated launch preflight

42 focused and bounded regression tests pass. Each architecture completed a separate full1000-client technical pilot: two rounds plus one resumed duplicate round, exact full-state recovery, finite updates, and all7384 frozen evaluation contexts. Total6000 technical optimizer updates are excluded from the campaign budget. The uniform feasible reference is complete without fitting.

[Tests](test_validation.json) · [Pilot](pilot_validation.json) · [Uniform reference](uniform_reference.csv) · [Timestamp preflight note](preflight_notes.md)

The detached supervisor executes R1 then R2 in one persistent process, with exclusive ownership and caffeinate. R2 cannot begin before R1 terminal evidence validates. Status: status.json; per-arm status: R1/status.json and R2/status.json; execution/error logs: execution.log and error.log; per-arm round logs: R1/training.log and R2/training.log. Recovery requires explicit `python scripts/recording18_seed_replication.py supervisor --resume` after the prior process is confirmed stopped; it validates committed checkpoints and never silently repeats a completed arm. No additional experiment follows completion.

## Completed paired comparison

- [development_metrics.csv](development_metrics.csv)
- [seed_pair_comparison.csv](seed_pair_comparison.csv)
- [uniform_reference.csv](uniform_reference.csv)
- [preference_utility_comparison.csv](preference_utility_comparison.csv)
- [per_arm_training_history.csv](per_arm_training_history.csv)
- [late_round_trends.csv](late_round_trends.csv)
- [scientific_report.md](scientific_report.md)
- [final_validation.json](final_validation.json)
