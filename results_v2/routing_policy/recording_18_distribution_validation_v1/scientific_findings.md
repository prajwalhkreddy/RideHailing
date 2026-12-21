# Recording 18 distribution-validation findings

The teacher is the saved raw-historical-price/private-Pmin utility maximizer; the student is the shared neural policy. All calculations reuse completed checkpoints' **saved numerical outputs**, with no model loading, inference, response regeneration or training. KL(q || p) is a proposed research metric; the meeting did not finalize it.

## Equal-context results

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

- **H05:** KL ranks E7 < E1 < E4; E7−E1 = -0.181874 nats. Other ascending rankings: euclidean: E7 < E1 < E4; mse_per_action: E7 < E1 < E4; aggregate_euclidean: E7 < E1 < E4.
- **H10:** KL ranks E7 < E1 < E4; E7−E1 = -0.180292 nats. Other ascending rankings: euclidean: E7 < E1 < E4; mse_per_action: E7 < E1 < E4; aggregate_euclidean: E7 < E1 < E4.
- **H15:** KL ranks E7 < E1 < E4; E7−E1 = -0.138672 nats. Other ascending rankings: euclidean: E7 < E1 < E4; mse_per_action: E7 < E1 < E4; aggregate_euclidean: E7 < E1 < E4.
- **MIXED:** KL ranks E7 < E1 < E4; E7−E1 = -0.170678 nats. Other ascending rankings: euclidean: E7 < E1 < E4; mse_per_action: E7 < E1 < E4; aggregate_euclidean: E7 < E1 < E4.

Each mean uses exactly 7,384 February development contexts. MSE divides squared discrepancy by 9 actions, including masked positions, not by feasible-action count. Mean L2 and the L2 distance between averaged distributions are separately reconciled against the original tables. CE and directed KL use natural logarithms (nats).

For homogeneous one-hot responses, KL equals cross-entropy. For MIXED, cross-entropy is the 0.50/0.25/0.25 average of homogeneous CE, but **KL(MIXED) = CE(MIXED) − entropy(q_MIXED)**. Averaging homogeneous KL would answer a different question and overstate the mixture's distribution discrepancy.

## Variation across contexts

| Scenario | E7 better | Equal ±1e−12 | E7 worse | Worse % | Minimum ΔKL | Maximum ΔKL |
| --- | --- | --- | --- | --- | --- | --- |
| H05 | 5832 | 0 | 1552 | 21.02% | -2.486738 | 4.142873 |
| H10 | 5845 | 0 | 1539 | 20.84% | -2.486738 | 4.142873 |
| H15 | 5503 | 0 | 1881 | 25.47% | -2.486738 | 5.222110 |
| MIXED | 5862 | 0 | 1522 | 20.61% | -2.486738 | 4.412682 |


These are paired descriptive differences over fixed states, not independent-seed significance tests. Across all states the KL ECDF and full-tail scatter retain every observation; no high-loss examples were clipped or removed. Mean improvement does not imply per-context dominance or calibrated probabilities. The scenario-specific tail quantiles, SD and maxima are in preference_group_comparison.csv; quantiles use the empirical inverse CDF.

## Weighting evidence

| Scenario | E1 weighted KL | E4 weighted KL | E7 weighted KL |
| --- | --- | --- | --- |
| H05 | 1.863546 | 1.999685 | 1.682846 |
| H10 | 1.905033 | 2.026091 | 1.726240 |
| H15 | 1.981148 | 2.073748 | 1.844381 |
| MIXED | 1.608336 | 1.729820 | 1.439096 |


A legitimate **saved simulated-vehicle occupancy** comparison exists for the historical Recording 16 one-hop evaluation. Exact UTC-time/grid joins recover 52,000 vehicle observations across the same 7,384 contexts: 7180 have positive counts and 204 have recorded zero occupancy. Missing contexts: zero. Counts range 0–19. They were reconciled with 52 original 1,000-vehicle rosters and the existing occupancy export; no trajectory was regenerated.

This is a separately labeled, retrospective **policy-dependent** weighting sensitivity check, not independent real-world NYC occupancy. The historical policy was STAY-dominated; its distribution does not measure how E1/E4/E7 would physically move vehicles. The same fixed spatial weights are used across arms and scenarios; these are not preference-specific occupancy estimates. Equal-context weighting remains primary. No passenger counts or 1,000-response constants are treated as occupancy. January training origins cannot weight February states. Real-world vehicle-frequency weighting remains unavailable.

## Three previously frozen examples

| Context | Positive teacher counts (MIXED) | Feasible actions | E1 KL | E4 KL | E7 KL |
| --- | --- | --- | --- | --- | --- |
| 0 | STAY=250, E=750 | STAY, E, SE, S | 1.101580 | 1.388784 | 1.022157 |
| 3692 | STAY=750, SE=250 | STAY, E, SE, S | 0.374458 | 0.308255 | 0.444074 |
| 7383 | STAY=1000 | STAY, N, NE, W, NW | 0.001549 | 0.018980 | 0.000011 |


Each teacher distribution contains 1,000 responses. Zero-height bars mean zero teacher selections for that action, or an explicitly infeasible action; they never mean that no vehicles made decisions. Full nine-action counts, masks, probabilities, stable log probabilities and the unchanged raw state are in representative_response_examples.csv. Student curves are distinguished from gray teacher-frequency bars.

These three pre-existing examples are illustrative, not randomly sampled summaries of 7,384 contexts. Their rankings can differ from population averages. Use full per-context distributions and paired differences when judging fit; a few selected examples cannot establish representative probability matching.

## Numerical and scientific limitations

Finite supported saved logits permit stable log-softmax. A masked action has exact probability zero and log probability −infinity; its zero response mass contributes zero. A supported true zero with positive q would give mathematical +infinity, preserved by the analytical implementation. A finite log probability whose exponent underflows is a numerical representation issue and keeps finite KL. No epsilon smoothing, probability clipping or refitting is used. Actual nonfinite results stop publication; the validated dataset's finite/nonfinite counts are explicit in calculation_validation.json.

This one-seed, fixed-February evaluation measures fit to modeled utility responses, not observed human behavior, probability calibration, stationary convergence, personalized optimality or physical routing superiority. Homogeneous H05/H10/H15 scenarios evaluate the same mixed-trained model; no homogeneous training arms were created. The public state excludes private Pmin.

## Roadmap boundary and next action

Historical mean/population SD (ddof=0) price features differ from the master's EWMA mean/mean-absolute-deviation estimates. Master Equation (5) uses alpha for the mean; Equation (6) uses beta for deviation from the previous mean. Suggested alpha/beta values are not approved replacements. No historical feature or utility is changed.

North-first STAY,N,NE,E,SE,S,SW,W,NW actions and deterministic first-maximum teachers remain frozen. The master left-first discrepancy affects 5,720 historical tie labels under alternative priority; random-tie discussion does not replace them. Higher-hop 36D/54D offsets remain unresolved. Routing-only Equation (19), Equation (21) FedAvg, Z/charging, DP, learning rate, and integrated MD3/CNN/DQN behavior are unchanged.

**One next executable research action:** freeze the primary distribution discrepancy and weighting estimand in a versioned evaluation decision, using these directed-KL and weighting results. Keep equal-context KL proposed until that decision; do not start a new learning-rate, multi-hop or DP campaign.
