# Recording 16: STAY-dominance diagnosis, version 1

## Verdict

**Confirmed behavioral collapse to STAY whenever STAY is evaluable; no confirmed scientific-code defect in the inspected paths.** Teacher imbalance, tie-breaking, teacher-driven training occupancy and strong development distribution shift are observed. Their individual causal contributions to the trained network cannot be separated from saved decisions alone. Public/private ambiguity is visible in development contexts, but does not explain the scale of failure or the homogeneous training labels.

This is post-processing only: no training, inference, simulation, regenerated labels, changed scientific code, protected March access or modification of prior results. Analysis uses original saved labels and predictions. Evaluation masks are independently joined from immutable price/topology inputs, not claimed to have been persisted.

## Verified population

All three arms have terminal success, 192 collection slots, 192,000 teacher observations, 129 actual FedAvg rounds and 129,000 local optimizer updates per arm. Each frozen development evaluation contains 624 slots × 1,000 vehicles = 624,000 decisions. Seven published artifact hashes, source/configuration fingerprints, terminal checkpoint payloads, recovery learner identities and all 576 original training-partition hashes reconcile. All 1,872 evaluation files are fingerprinted. Utility, regret and action agreement reconcile with the authoritative comparison.

Support: `APPROVED_ACTION_SUPPORT_V1`, fingerprint `46ca7d9b6740ea2728d38f924d68e01834b8c53b219d2f87f0e1b0966b385f08`. See [validation](validation.json) and [provenance](provenance.json).

## Teacher and policy distributions

| Hop | Training STAY | Training entropy (bits) | Development teacher STAY | Frozen accuracy | Balanced accuracy |
|---|---|---|---|---|---|
| 1 | 64.517708% | 1.991230 | 14.784295% | 14.785096% | 11.111906% |
| 2 | 66.989583% | 1.891293 | 9.196795% | 9.197596% | 11.111594% |
| 3 | 66.667708% | 1.883641 | 8.509615% | 8.512019% | 11.112437% |

Training has 35.48%, 33.01% and 33.33% non-STAY selected labels: movement is not absent from supervision. Exact saved candidate utilities show 45,295 / 98,551 / 118,345 training rows whose selected STAY label ties an equally optimal non-STAY action. The approved shortest-path tie-break favors STAY in these cases; a different action may have equal utility despite failing exact label agreement. No ties or labels were altered. These are selected-label frequencies, not a count of all equally optimal actions.

Frozen policies predict STAY 623,971 times (99.9953526%) per arm. STAY recall is 100%; STAY precision is 14.784982%, 9.197222%, 8.510011%. Full 9×9 counts are in [confusion](action_confusion_by_hop.csv), with [per-action precision/recall](per_action_metrics.csv). Macro F1 is 0.028639, 0.018727, 0.017455; balanced recall is essentially 1/9. Undefined precision for unpredicted classes is flagged and contributes zero to reported macro precision/F1.

An unconditional STAY rule has label agreement 14.784295%, 9.196795%, 8.509615%, but is infeasible for 29 initial contexts. On the 623,971 contexts where STAY is evaluable, policy and STAY agreement are exactly identical. The empirical development majority label is SE for hops 1/2 and NE for hop 3 (15.342949%, 18.426122%, 20.415705% agreement); this is descriptive, not a fitted, feasible baseline policy.

![Training/development labels](figures/teacher_shift.png)
![Confusion matrices](figures/confusion.png)

## Temporal and masking evidence

The only 29 moves occur in slot 1, all where current-grid prices are missing and STAY is not evaluable. Hops 1/2/3 agree with the teacher on 5/5/15 of these forced departures. Actions are E=29; NE=24, SE=5; and N=5, NE=9, SE=15 respectively. Slots 2–624 contain zero moves in every arm.

All 623,000 later contexts per arm have at least one evaluable non-STAY action. Teachers choose non-STAY in 530,858 / 565,684 / 569,970 of them. No empty mask or invalid selected/teacher action is found. Mean evaluable actions increase from 6.767/7.347/7.430 in training to 7.695/7.711/7.710 in development. Mask scarcity therefore does not explain later immobility.

Vehicle positions and grid populations reconcile exactly between consecutive saved slots. The first movement changes 8/8/7 grid counts, then occupancy remains fixed. At occupied origins, mean or SD changes in 47,631 of 85,974 comparable grid/time pairs; frozen vehicle positions do not imply frozen prices. These counts are grid/time comparisons, not vehicle counts. [Occupancy](evaluation_grid_occupancy.csv) is saved decision-time population, not newly simulated supply.

![Temporal teacher actions](figures/temporal_teacher.png)

## Identifiability

Exact byte-equal saved float32 training states form 802/767/896 groups. None has conflicting labels or masks; empirical conditional entropy and majority error are zero. All training preferences equal Pbase. This does not prove universal identifiability outside this sample.

Development normalized tensors were not saved. Origin/time grouping is therefore explicitly a **context match**, not an empirical exact-tensor test or approximate-state clustering. The deterministic constructor uses origin/time prices and excludes private Pmin. Context groups have conflicting labels in 37.7224%/34.1853%/31.2427%; row-weighted conditional entropy is 0.352338/0.317920/0.285537 bits. Observed context-majority error is 13.2045%/11.7962%/10.6479%, not a population Bayes bound. This observed ambiguity is far smaller than the policy's 85–91% disagreement. See [group evidence](public_private_label_conflicts.csv) and [summary](public_private_summary.csv).

## Distribution shift and preferences

Training: January 6–17, 16 half-hour decisions/day (00:00–08:00 New York). Development: February 16–28, 48/day. Normalization fit ends February 15 local time (February 16 04:30 UTC), with fixed bounds USD 500 and USD 362.945157 for price mean and SD. This is the approved offline normalization contract, not independent prospective January-6 preprocessing. No normalization correction was made.

Training uses Pmin=1×Pbase; development uses 50% at 0.5×, 25% at 1× and 25% at 1.5×. Training positions follow private teacher choices, whereas development follows frozen network choices. Spatial total-variation distances between observed vehicle-slot origin distributions are 0.6423/0.7244/0.7083. This occupancy comparison is descriptive and policy-dependent.

Visited-origin mean prices fall from USD 46.99/40.34/40.19 to USD 39.84/39.16/39.60; average price SD rises from USD 10.15/5.17/5.47 to USD 18.63/18.75/18.88. Finite-row denominators and quantiles are in [shift table](train_eval_shift.csv). Saved training tensors are finite and within [0,1]. Development origin statistics remain within frozen bounds, but cover wider mean ranges. These origin summaries are not a substitute for full saved development tensors, which are unavailable.

| Hop | Pmin/Pbase | Rows | Agreement | Achieved U1 | Immediate regret | Target regret |
|---|---|---|---|---|---|---|
| 1 | 0.5 | 312000 | 15.773718% | 0.881628483 | 0.091884227 | 0.091884227 |
| 1 | 1.0 | 156000 | 14.512821% | 0.733594880 | 0.192020886 | 0.192020886 |
| 1 | 1.5 | 156000 | 13.080128% | 0.506506840 | 0.295561400 | 0.295561400 |
| 2 | 0.5 | 312000 | 10.057372% | 0.880998095 | 0.091794356 | 0.113511674 |
| 2 | 1.0 | 156000 | 8.976923% | 0.730898731 | 0.192573437 | 0.249471115 |
| 2 | 1.5 | 156000 | 7.698718% | 0.507058405 | 0.294263721 | 0.408154233 |
| 3 | 0.5 | 312000 | 9.581410% | 0.881732698 | 0.091854037 | 0.117134455 |
| 3 | 1.0 | 156000 | 8.114744% | 0.732971140 | 0.192644626 | 0.262425842 |
| 3 | 1.5 | 156000 | 6.770513% | 0.509776088 | 0.294805556 | 0.458511231 |

Even the unchanged 1× preference group has only 14.51%/8.98%/8.11% agreement. Preference mixture alone is not an adequate explanation. Lower achieved U1 and larger regrets at higher Pmin reflect the utility definition and observed choices, not subjective satisfaction.

## Interpretation and next task

See [utility definitions and baseline limits](utility_interpretation.md) and [source-level findings](scientific_code_findings.md). Evidence establishes a near-constant policy with weak development discrimination; it does not establish an optimizer, gradient, stale-weight or argmax-tie defect. Missing logits and saved development input tensors prevent attribution to those mechanisms. Decreasing training loss is not proof of useful convergence.

**One recommended next task:** a separately authorized, bounded frozen-checkpoint generalization audit on sampled original training states and matched development contexts, logging inputs, masks and full probabilities, with a 1×Pbase development stratum. Compare predictions with saved teachers and feasible STAY on the same contexts. This distinguishes training underfit from distribution-shift failure without retraining. A full greedy/STAY trajectory comparison would require a separately authorized frozen rollout and an explicit supported fallback for the 29 STAY-ineligible starts; it was not executed here.

## Evidence index and reproduction

- [Teacher counts](teacher_action_distribution.csv), [by grid](teacher_labels_by_grid.csv), [by price support](teacher_labels_by_price_support.csv).
- [Slot diagnostics](per_slot_action_diagnostics.csv), [preference diagnostics](preference_group_diagnostics.csv), [mask availability](mask_availability_summary.csv).
- [Numeric summary](diagnostic_summary.json), [analysis source](analyze.py), [analytical tests](analytical_tests.txt).

All rows use vehicle-slot denominators unless named otherwise. Relative actions 0–8 are STAY,N,NE,E,SE,S,SW,W,NW. U1 and regrets are dimensionless; prices and Pmin are USD; timestamps retain saved UTC conventions. Blank training prediction fields are unavailable, not zeros. Preference summary values repeat across action rows; do not sum them. Exact hashes and source paths are in provenance. Small analytical tests cover entropy, confusion and exact-state grouping; whole-population assertions cover identities, masks, continuity and accounting. Three figures were visually inspected. Prior evidence remains authoritative and unchanged.
