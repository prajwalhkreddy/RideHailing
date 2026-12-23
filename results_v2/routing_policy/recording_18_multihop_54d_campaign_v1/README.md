# Approved Recording18 three-hop54D campaign — v1

One user-authorized seed42 NONPRIVATE campaign: exactly500 committed FedAvg rounds,500,000 local optimizer updates and32,000,000 presentations. The scientific specification is unchanged from the approved preflight, fingerprint `65857d8bb003dc069ba1566bd6668fdf1c3e854c67b6b559941887f5d34dec10`. Its historical PROPOSED status is preserved inside the specification; this new wrapper records explicit approval and has a distinct execution fingerprint `b0c532b2f64636b01af9990debe99ded9a8bba2a06228879d533a4ac4de5bece`.

[Approved contract](approved_contract.json) · [Fingerprint](scientific_fingerprint.json) · [Preflight](preflight_validation.json) · [Tests](tests.json) · [Source preservation](source_preservation.json) · [Training status](training_status.json)

Exactly27 confirmed ordered positions (including R36) provide54 interleaved price-mean/population-SD features, normalized with frozen January E7 scales without clipping or refit. The network is54→128 ReLU→64 ReLU→9 logits (15,881 parameters). Private Pmin/identity are excluded from public inputs. North-first output actions execute only the first physical graph edge. Raw unquantized U1, historical cross-target ties, fewest-edge lexicographic paths and causal target AND first-hop support are unchanged.

The preserved full-client pilot and150 tests were verified; no full-client execution was repeated. Pilot initialization seed43 and all pilot/replay updates are excluded. This campaign starts independently with seed42 and the original E7 minibatch schedule,1,000 clients,500/250/250 preferences, Adam0.001,batch64,persistent local moments and equal-client aggregation.

Atomic checkpoints retain current/previous generations and full Adam/RNG/cursor state. A detached local supervisor permits at most3 validated signal-interruption recoveries. Resource or scientific-integrity exceptions stop; no silent restart or duplicate campaign. CPU threads1, minimum free disk5GiB, peak RSS6GiB, output4GiB and total wall time86,400s remain unchanged.

Automatic final evaluation uses the original7,384 February16–28 public contexts and H05/H10/H15/MIXED responses. Primary equal-context KL(q||p) uses independent raw-utility teacher q and one masked-softmax p. Target opportunity, teacher first-hop utility and policy immediate utility remain distinct. The optional three-way comparison is independently versioned and cannot erase validated54D results if export fails. No March protected labels, DP, charging/Z, pricing-DQN or integrated MD3 changes.

North-first/master-left-first indexing discrepancy and5,720 historical affected labels remain disclosed. Geometry retains historical raster lineage. Expanded observations and teacher destinations change together; no observation-only causal or convergence claim follows. The completed matched36D comparison showed lower immediate modeled U1 than E7 in every preference group.

Files for future stages appear only when genuinely produced. Manual monitoring after launch: `training_status.json`, `supervisor_status.json`, `execution.log`, `error.log`, `checkpoints/current.json`. COMPLETE_VALIDATED requires all500 committed rounds, frozen evaluation, finite metrics, artifact verification and source preservation.

## Completed campaign

All500 committed rounds,500,000 local updates and32,000,000 presentations reconcile. Pilot work and replayed uncommitted work are excluded. Frozen February evaluation has zero optimizer updates. These are offline routing-policy results, not fleet simulation or measured satisfaction.

[Training history](training_history.csv) · [Evaluation](evaluation_summary.json) · [Preference metrics](preference_metrics.csv) · [Action metrics](action_diagnostics.csv) · [Confusion](action_confusion.csv) · [Predictions and utility responses](response_distributions.csv) · [Teacher changes](teacher_response_changes.csv) · [Movement/path checks](movement_paths.csv) · [Support checks](support_diagnostics.csv) · [Late stability](late_round_stability.json) · [Preservation](source_preservation_final.json)

![Unsmoothed losses](figures/raw_three_arm_loss.png)
![Client loss variation](figures/client_loss_variation.png)

The three loss curves have different teacher contracts and input dimensions. They are not matched held-out utility comparisons. The independently versioned three-way comparison reports fixed-teacher metrics and raw immediate U1. No improvement or convergence claim follows from declining local CE alone.
