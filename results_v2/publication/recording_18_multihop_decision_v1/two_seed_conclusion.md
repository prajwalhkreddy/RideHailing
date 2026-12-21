# Two-seed one-hop capacity conclusion

**Current tested one-hop reference: normalized 18D, 128-64-9, constant Adam 0.001, NONPRIVATE FedAvg.** This publication recommendation freezes the comparison conclusion, not a replacement runtime or a claim of optimal architecture. Historical E1/E4/E7, seed43 R1/R2 and the negative 0.1/r arm are unchanged.

On the same 7,384 February development contexts, E7 improves primary equal-context KL(q||p), mean per-context Euclidean distance, action accuracy, balanced accuracy, non-STAY recall and modeled expected/greedy U1 relative to E1 for both seeds 42 and 43 in H05, H10, H15 and MIXED. STAY fractions decrease. The direction replicates across two training seeds; these are the same contexts/preferences, not independent new populations. No significance, stationary convergence, individual personalization or real-world routing superiority is established. Per-context dominance is not asserted.

## Matched experiment and denominators

Each arm completed 500 genuine rounds, 1,000 participating clients per round, 500,000 local optimizer updates and 32,000,000 presentations of the same 192,000 unique January 6-17 examples. R1/R2 mean E1/E7 architectures at seed43. Seed43 changes architecture-specific initialization and matched local permutations, not the seed42-frozen 500/250/250 private preference assignment, masks, teachers or evaluation contexts. Batch size64; persistent client Adam states; equal-client parameter aggregation. Final round500 is evaluated, not development-selected.

H05/H10/H15 use Pmin = 0.5/1/1.5 times Pbase 22.354198442390455 USD; MIXED uses 50%/25%/25%. Public states omit private Pmin. Raw, unquantized U1 teachers are retained. One action probability vector per context is compared with each homogeneous response or the mixed response. Mixed classification uses weighted preference rows (22,152 physical rows but total weight7,384); distribution metrics use7,384 contexts. Uniform feasible probabilities are a zero-training reference, not a new experiment.

## MIXED summaries (six-decimal display)

| seed | arm | kl_q_p | euclidean | accuracy | balanced_accuracy | nonstay_recall | stay_fraction | masked_ce | teacher_mean_u1 | policy_expected_u1 | policy_greedy_u1 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 42 | E1 | 1.587013 | 0.747657 | 0.207679 | 0.175777 | 0.077115 | 0.708965 | 1.879179 | 0.916595 | 0.763389 | 0.761431 |
| 42 | E7 | 1.416335 | 0.698989 | 0.341854 | 0.304004 | 0.240964 | 0.424837 | 1.708501 | 0.916595 | 0.774772 | 0.797035 |
| 43 | E1 | 1.579676 | 0.740962 | 0.246445 | 0.212170 | 0.125134 | 0.598321 | 1.871843 | 0.916595 | 0.763826 | 0.769003 |
| 43 | E7 | 1.442080 | 0.704089 | 0.331358 | 0.290875 | 0.228851 | 0.433234 | 1.734246 | 0.916595 | 0.773712 | 0.790950 |

## Preference-wise paired differences, E7 minus E1

| group | 42 kl_q_p | 42 euclidean | 42 policy_expected_u1 | 42 policy_greedy_u1 | 43 kl_q_p | 43 euclidean | 43 policy_expected_u1 | 43 policy_greedy_u1 |
|---|---|---|---|---|---|---|---|---|
| H05 | -0.181874 | -0.046789 | +0.008069 | +0.024649 | -0.142317 | -0.034285 | +0.006855 | +0.014207 |
| H10 | -0.180292 | -0.047964 | +0.013502 | +0.042178 | -0.152016 | -0.037066 | +0.011754 | +0.025223 |
| H15 | -0.138672 | -0.041432 | +0.015895 | +0.050937 | -0.113735 | -0.032926 | +0.014080 | +0.034154 |
| MIXED | -0.170678 | -0.048667 | +0.011384 | +0.035603 | -0.137596 | -0.036873 | +0.009886 | +0.021948 |

U1 remains lower at higher Pmin in every arm. E7's improvement does not eliminate the H15 utility gap. Teacher means are H05 0.974771, H10 0.915767, H15 0.801071 and MIXED 0.916595. Teacher is a modeled utility optimum, not observed satisfaction. Expected U1 is the main utility measure; greedy U1 is a separate secondary audit measure.

## Uniform feasible reference

Uniform p(a|s)=1/K(s) over the supported actions and zero otherwise. Both architectures/seeds beat its mean KL, mean Euclidean distance and expected U1 in every group. MIXED uniform KL=1.703256 nats, Euclidean=0.797752, expected U1=0.748522. Homogeneous uniform KL=1.995422, Euclidean=0.925547; expected U1 is 0.879341/0.717464/0.517940 for H05/H10/H15.

Important: uniform's stored greedy STAY fraction is97.453954%, caused by deterministic first-index argmax ties, not97.45% probability mass on STAY and not a simulated movement rate. Its probabilities are uniform. The learned STAY fractions are also greedy classification summaries, not newly executed physical movements.

## Learning and metric limits

| seed | arm | first_ce | last_ce | late100_mean | late100_sd | late100_slope |
|---|---|---|---|---|---|---|
| 42 | E1 | 1.877214 | 1.024568 | 1.057009 | 0.019384 | -0.000665 |
| 42 | E7 | 1.882798 | 0.897283 | 0.925888 | 0.016312 | -0.000558 |
| 43 | E1 | 1.906268 | 1.0206 | 1.044462 | 0.014634 | -0.000496 |
| 43 | E7 | 1.916652 | 0.913106 | 0.938735 | 0.014552 | -0.000494 |

Late100-round slopes remain negative in every run; falling loss and endpoint differences do not establish stationary convergence. Local pre-update loss, development discrimination, probability matching and utility are distinct quantities. The 0.1/r treatment was negative: all four KL values worsened and greedy development STAY was97.426869%. It remains historical negative evidence, with no new schedule or seed requested.

Primary metric is mean_s sum_a q(a|s) log(q(a|s)/p(a|s)), in nats; q=utility-response frequency and p=policy. Zero q contributes zero, and stable logit-derived probabilities avoid artificial clipping. All reported KLs are finite. Mean-context Euclidean is not distance between aggregate distributions, and MSE/9 is different again. MIXED KL=CE-H(q), not weighted homogeneous KL. Legacy occupancy weighting remains supplementary and is not real human observation frequency.

These findings are conditional on the historical completed-trip availability assumption, training-only normalization, saved context selection and modeled U1. Population SD used here is not the master's smoothed absolute deviation; no EWMA recalibration or research-protocol change is made. Recordings' learning-rate and smoothing suggestions do not override the frozen experiment.

## Full verified development table

| seed | arm | scenario | kl_q_p | euclidean | accuracy | balanced_accuracy | nonstay_recall | stay_fraction | masked_ce | teacher_mean_u1 | policy_expected_u1 | policy_greedy_u1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 42 | E1 | H05 | 1.836383 | 0.860248 | 0.224540 | 0.180350 | 0.080803 | 0.708965 | 1.836383 | 0.974771 | 0.891408 | 0.893734 |
| 42 | E1 | H10 | 1.882062 | 0.874242 | 0.201381 | 0.175925 | 0.076899 | 0.708965 | 1.882062 | 0.915767 | 0.734558 | 0.731292 |
| 42 | E1 | H15 | 1.961889 | 0.894145 | 0.180255 | 0.166517 | 0.070197 | 0.708965 | 1.961889 | 0.801071 | 0.536182 | 0.526966 |
| 42 | E1 | MIXED | 1.587013 | 0.747657 | 0.207679 | 0.175777 | 0.077115 | 0.708965 | 1.879179 | 0.916595 | 0.763389 | 0.761431 |
| 42 | E7 | H05 | 1.654509 | 0.813458 | 0.363624 | 0.308990 | 0.250924 | 0.424837 | 1.654509 | 0.974771 | 0.899477 | 0.918383 |
| 42 | E7 | H10 | 1.701769 | 0.826278 | 0.339789 | 0.308929 | 0.243252 | 0.424837 | 1.701769 | 0.915767 | 0.748059 | 0.773469 |
| 42 | E7 | H15 | 1.823217 | 0.852713 | 0.300379 | 0.285341 | 0.219444 | 0.424837 | 1.823217 | 0.801071 | 0.552077 | 0.577903 |
| 42 | E7 | MIXED | 1.416335 | 0.698989 | 0.341854 | 0.304004 | 0.240964 | 0.424837 | 1.708501 | 0.916595 | 0.774772 | 0.797035 |
| 43 | E1 | H05 | 1.819695 | 0.851991 | 0.263543 | 0.214354 | 0.128353 | 0.598321 | 1.819695 | 0.974771 | 0.892284 | 0.900103 |
| 43 | E1 | H10 | 1.873162 | 0.866757 | 0.243229 | 0.216324 | 0.128217 | 0.598321 | 1.873162 | 0.915767 | 0.734982 | 0.740439 |
| 43 | E1 | H15 | 1.974819 | 0.890325 | 0.215466 | 0.200775 | 0.115856 | 0.598321 | 1.974819 | 0.801071 | 0.535752 | 0.535367 |
| 43 | E1 | MIXED | 1.579676 | 0.740962 | 0.246445 | 0.212170 | 0.125134 | 0.598321 | 1.871843 | 0.916595 | 0.763826 | 0.769003 |
| 43 | E7 | H05 | 1.677378 | 0.817706 | 0.353467 | 0.297236 | 0.239518 | 0.433234 | 1.677378 | 0.974771 | 0.899139 | 0.914310 |
| 43 | E7 | H10 | 1.721146 | 0.829691 | 0.328413 | 0.294459 | 0.230697 | 0.433234 | 1.721146 | 0.915767 | 0.746736 | 0.765662 |
| 43 | E7 | H15 | 1.861084 | 0.857399 | 0.290087 | 0.271026 | 0.206399 | 0.433234 | 1.861084 | 0.801071 | 0.549833 | 0.569521 |
| 43 | E7 | MIXED | 1.442080 | 0.704089 | 0.331358 | 0.290875 | 0.228851 | 0.433234 | 1.734246 | 0.916595 | 0.773712 | 0.790950 |

## Exact saved sources

- [Scientific report](../../routing_policy/recording_18_seed_replication_v1/scientific_report.md)
- [Development metrics, full precision](../../routing_policy/recording_18_seed_replication_v1/development_metrics.csv)
- [Paired differences](../../routing_policy/recording_18_seed_replication_v1/seed_pair_comparison.csv)
- [Preference utility](../../routing_policy/recording_18_seed_replication_v1/preference_utility_comparison.csv)
- [Uniform reference](../../routing_policy/recording_18_seed_replication_v1/uniform_reference.csv)
- [Final validation](../../routing_policy/recording_18_seed_replication_v1/final_validation.json)

Next research decision is higher-hop geometry and label/path semantics. Additional observation extent is a testable utility hypothesis, especially for H15, not an assumed improvement.
