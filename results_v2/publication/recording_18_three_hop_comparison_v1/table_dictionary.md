# Calculation and table dictionary

CSV numbers retain float64 precision. Markdown/figure values are rounded for readability. No empirical observation was rewritten. The calculation tolerance is2e−12 absolute, zero relative, for decimal round-trips and float64 summation; actual reconciled distribution discrepancy is 0.

## Common identifiers and units

- `policy`, `teacher`:18D(one-hop),36D(two-hop),54D(three-hop). The teacher denotes a fixed response population, not a new label set.
- `group`:H05/H10/H15 are homogeneous preference multipliers0.5/1/1.5; MIXED is 0.5/0.25/0.25 population weighting. Pmin is multiplier×$22.354198442390455. All model inputs remain public.
- Actions0–8:STAY,N,NE,E,SE,S,SW,W,NW. Offsets, paths and feasibility are inherited unchanged.
- Every distribution/immediate-utility row uses7,384 common public contexts. The13 New York dates each contain four timestamps×142 origins. Contexts are equally weighted; no duplication by 1,000 modeled responses.
- U1 columns are dimensionless modeled tail probabilities. Price input units are USD; U1 is neither USD nor physical satisfaction.

## Distribution and confusion

`matched_distribution_metrics.csv`: `kl_q_p`=mean Σq log(q/p); `cross_entropy`=mean−Σq logp; `response_entropy`=mean−Σq logq, in nats. `euclidean`=mean context||p−q||2; `mse_per_action`=mean contextΣ(p−q)^2/9; `aggregate_euclidean`=||mean p−mean q||2. These last two L2 quantities differ. Stable existing logit-space code handles q=0 without epsilon clipping. `contexts`, `positive_weight_contexts`, `total_weight`, `infinite_kl_contexts` describe the denominator and finiteness.

For greedy action a*=argmax p, `accuracy`=mean q[a*]. Define confusion C_ab=Σ_context q[a]1(a*=b). `balanced_accuracy` averages C_aa/Σ_b C_ab over represented classes; `nonstay_recall`=Σ_a>0 C_aa / Σ_a>0,b C_ab; `greedy_stay_fraction`=mean1(a*=0). `matched_confusion.csv` stores each `actual_action`, `predicted_action`, `context_mass`; fractional masses are intentional. `metric_reconciliation.csv` stores count of checked metrics and maximum discrepancy versus the original table.

## Utility

`matched_immediate_utility.csv`: `expected_immediate_u1` is mean Σ_a p[a]U1(firsthop_a); `greedy_immediate_u1` is mean U1(firsthop_a*). Group mixtures combine already preference-specific utilities; they do not mix prices or Pmin first.

`teacher_opportunity_gap.csv`: `teacher_target_u1` and `teacher_firsthop_u1` retain each private teacher's paired target/first-hop utilities before population averaging. `target_minus_firsthop_u1` is their paired difference; `negative_gap_contexts` reports any genuinely negative gap below numerical tolerance rather than clipping it. `policy_expected_target_opportunity_u1` and `policy_greedy_target_opportunity_u1` are saved native action-conditioned destination opportunities, not observed arrivals. For18D destination=firsthop by contract, so the corresponding columns coincide.

## Paired temporal descriptions

`paired_daily_differences.csv` is keyed by `group`, `before`, `after`, `metric`, `teacher`, `local_day`. Every `delta` means **after minus before**. `teacher=NONE` identifies utility, which has no teacher benchmark. `contexts` counts paired UTC/origin contexts on that day.

`paired_difference_summary.csv` contains60 combinations: four groups×three policy pairs×(two immediate-utility metrics plus KL against three fixed teachers). `equal_context_delta` averages all paired contexts; `day_balanced_delta` equally averages daily means. `day_sd` is sample SD of daily means(ddof1); `day_min/q25/median/q75/max` summarize their empirical distribution; sign counts are exact daily signs. These are descriptive temporal spreads, not confidence intervals or seed-level uncertainty. Higher U1 is favorable; lower KL is favorable. There are780 daily rows. No resampling was used.

## Training, source availability and identities

`raw_training_curves.csv`: actual `round`, raw `mean_local_ce`, across-client `std_local_ce`, `policy`. `training_diagnostics.csv` adds first/final CE, late 50 mean/population SD(ddof0), ordinary descriptive linear slope per round, final/late client SD and saved maximum-client gradient summaries. `maximum_gradient_scope` prevents treating54D's last 50 maximum as an all 500-round maximum. No convergence threshold is inferred.

`experiment_identity.csv` records scientific identity, final checkpoint SHA256, parameter count, seed, clients, rounds, optimizer updates, presentations, privacy, batch size and learning rate.

`future_price_availability.csv` checks existing timestamps at0/30/60/90 elapsed minutes after52 unique development decision times. `available_grid_pairs` counts finite mean/SD pairs across142 grids at available timestamps; it is not a selected-path success count. `total_grid_pairs` is the142-grid denominator for available times. No travel duration or future policy is selected by this diagnostic. The JSON source inventory records exact UTC/local endpoints and observation assumptions.

## Reproducible source chain

See [provenance](provenance.json) for all consumed artifact and code SHA256 hashes, [calculation validation](calculation_validation.json) for arithmetic reconciliation and [final validation](final_validation.json) for package integrity. Original CSVs and checkpoints stay in their authoritative locations. This publication writes only additive review files, its new analysis script and focused tests.
