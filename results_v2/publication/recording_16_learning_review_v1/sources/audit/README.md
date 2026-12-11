# Recording 16 optimization-result audit — v1

**The agreement-ceiling discrepancy is resolved. The CE audit found a reporting defect and missing per-example evidence.** All exact training ceilings are 100%; the previously published 83.38–86.58% ceilings concern a different, mixed-preference development population. All centralized development CE summaries are infinite and must not be treated as valid finite logit-space loss estimates.

This audit reads saved observations, arrays, probabilities, metrics and checkpoint receipts only. It performs no model inference, optimizer updates, simulation, relabeling, mask changes or protected-label access. Scientific sources and prior artifacts remain unchanged. Outputs are confined to this new directory.

## Verified populations and identities

- Directly compared all **576,000 original observations** across three hops with cached arrays, including slot/client ordering, private preference, teacher label and approved support mask. Each hop retains all 192,000 original rows.
- Verified 576 partition hashes, original final checkpoint hashes, six new final checkpoint receipts/hashes, all 18 cached-array hashes and all eight published comparison-artifact hashes. Exact evidence identities are in [provenance.json](provenance.json).
- Original duplicate multiplicities reconcile exactly: 802 / 767 / 896 unique training input-label groups, with no conflicting labels within any exact state/mask group.
- Recomputed every ceiling from exact float32 state bytes plus masks. Training and homogeneous development ceilings are 100%. Mixed development ceilings reproduce 83.382990%, 85.641251%, 86.579090% within 1e-12.
- The mixed development population is 7,384 contexts × three preferences, or 22,152 comparisons with total weight 7,384. Weights are 0.50/0.25/0.25 at Pmin/Pbase=0.5/1/1.5. The earlier ceiling cannot be applied to homogeneous January training accuracy.
- The 500-row fixed training probe is resubstitution, not holdout; it contains 125 distinct vehicle IDs. Original training is January 6–17, 00:00–08:00 New York time. Diagnostic development is February 16–28, four fixed local clocks/day across 142 origins. It is a subset of the original 624-slot development schedule, not a repeated rollout.
- Frozen normalization bounds are [500, 362.945157] USD for mean/deviation, fit through `2026-02-16T04:30Z` (February 15 local). No prospective January 6-only normalization claim is supported.

Support: `APPROVED_ACTION_SUPPORT_V1`, fingerprint `46ca7d9b6740ea2728d38f924d68e01834b8c53b219d2f87f0e1b0966b385f08`.

Study identity: `a013d86226a56600918052e22f1633adf4d75902a6c12b6b3fc31c8bc43bc399`.

## Verified full training-population comparison

All percentage columns below use the full original 192,000-row population. Non-STAY recall is conditional on a non-STAY teacher. Balanced accuracy averages present-class recalls.

|Hop|Arm|Accuracy %|Balanced accuracy %|Non-STAY recall %|Predicted STAY %|Mean CE, nats|
|---|---|---:|---:|---:|---:|---:|
|1|CENTRAL|83.3198|64.8453|62.8468|65.6870|2.173911|
|1|FRESH_FEDAVG|64.5349|11.1473|0.0484|99.9599|1.224228|
|2|CENTRAL|91.5958|80.6442|78.6037|66.6766|0.873647|
|2|FRESH_FEDAVG|67.0089|11.1534|0.0584|99.9599|1.193312|
|3|CENTRAL|89.8109|78.2870|76.4243|65.0224|1.447237|
|3|FRESH_FEDAVG|66.6781|11.1287|0.0313|99.9599|1.144067|

Original and fresh FedAvg have identical accuracy, class confusion and STAY proportions in every evaluated population; maximum mean-CE difference is 2.22e-9. This establishes aggregate reproduction, not proof of bit-identical weights or per-example probabilities.

## Cross-entropy findings

Central Hop1/Hop3 classify more examples correctly but assign much smaller teacher probabilities to remaining errors. From saved CE and entropy, errors contribute at least **97.61% / 97.65%** of total training CE, and their mean CE is at least **12.72 / 13.87 nats**. These rigorous aggregate bounds explain why accuracy can improve while CE worsens; they are not measured tail quantiles.

Original FedAvg training median CE is 0.5162 / 0.6903 / 0.6606; P99 is 3.7404 / 3.0477 / 3.0945. Original per-class CE, tail distributions and wrong-prediction confidence are recoverable from saved probabilities. **The new centralized/fresh-FedAvg runs saved only summaries and confusions**, so their medians, tails, class-population CE and exact wrong-prediction confidence cannot be recovered under the no-inference restriction. Empty diagnostic cells explicitly mean unavailable, not zero. First-32-per-class gradient probes are exported separately and never substituted for full-class metrics.

Centralized development accuracy at homogeneous Pmin/Pbase=1 is 47.8467% / 31.9204% / 27.4783%; mixed-preference accuracy is 46.6041% / 31.6123% / 27.8237%, below its correct ceilings. Both development CE rows per centralized hop are `inf`.

The actual reporting function floors float32 probabilities using float64 `tiny`, which becomes zero in the float32 result. Zero teacher probabilities therefore produce infinite CE. The audit reproduces this using the exact function extracted without scientific imports. Saved completion checks omitted a finite-metric gate. The minimal reporting remedy is stable masked **logit-space** CE, with finite checks; no reporting or scientific source was changed here. Lost logit information cannot be recovered by replacing infinity or imposing an arbitrary probability floor.

## Federated mechanisms and comparability

Each new arm used **129,000 optimizer updates and 8,256,000 presentations**, with identical chronological minibatches and matched initial weights within each hop. Slots 1–63 collect memory; slots 64–192 each update all 1,000 clients on their latest 64 observations. Across overlapping windows, each original example is presented 1–64 times; evaluation weights each saved row once.

FedAvg resets local weights to the round-global weights but restores **persistent per-client Adam moments and step counters**. It then averages local parameters equally, yielding 129 global updates. Central optimization carries one Adam state through 129,000 sequential weight changes. Thus update-count matching does not equate synchronization or optimizer history. Source-level timing exposes each federated result to the subsequent slot; this fitting control runs no vehicle or pricing feedback.

FedAvg median global-delta / mean-local-delta norm is 0.765 / 0.542 / 0.598. The stored gradients are nonzero. These facts support heterogeneous local update directions and ongoing optimization, but do not establish harmful averaging or identify its causal share. Per-round update vectors, moment alignment and class-gradient cancellation are not recorded. Central's norm ratio spans 1,000 sequential updates and is not comparable on that basis. Low terminal online loss and high early-example class-probe loss suggest uneven temporal fitting; they do not prove forgetting.

## Verdict and next decision

**Population, ceiling, identity, budget and confusion reconciliation pass. Centralized development CE numerical validity fails. Detailed new-arm CE-tail comparison is unavailable.** No unqualified numerical-validation PASS is issued. Centralized training clearly improves movement-label fitting, but this single-seed comparison isolates the whole synchronization/optimizer-state protocol, not averaging alone; it does not establish generalization or convergence.

One minimal next controlled experiment, after fixing CE reporting and retaining per-example loss evidence: **a 1-hop FedAvg control that resets local Adam state at every broadcast**, against the existing persistent-state baseline, with all other settings and the 129-round budget fixed. This would test moment persistence under global rebasing. It has not been run or scheduled.

## Evidence and reproduction

- [Population reconciliation](population_reconciliation.csv)
- [Exact-population agreement ceilings](agreement_ceiling_reconciliation.csv)
- [Cross-entropy diagnostics and availability](cross_entropy_diagnostics.csv)
- [Verified comparison](verified_comparison.csv)
- [All 9×9 class confusions](verified_confusion_matrices.csv)
- [Federated mechanism inventory](federated_mechanism_inventory.csv)
- [Update norms](update_norm_summary.csv)
- [Initial/final class gradient probes](class_gradient_probe_evidence.csv)
- [Scientific interpretation and bounds](scientific_interpretation.md)
- [Source/configuration identities](provenance.json)
- [Validation, including the numerical failure](validation.json)
- [Reproducible read-only analysis](audit.py)

`audit.py` contains no model imports. It verifies hashes, directly reconciles saved records and recomputes analytical summaries. Four bounded numerical checks cover the actual CE reporting path, float32 floor, weighted ceiling and weighted quantile; a scalar logit-space check demonstrates a finite 120-nat loss for a probability-underflow example. The numerous remaining assertions check hashes, rows, labels, budgets and confusion identities. No scientific regression tests that perform optimization were run. All 774 active-slot records have finite online batch losses, gradient norms and fixed-probe CE; the nonfinite losses are in the final centralized development summaries. Central probe CE rises from first active slot to final checkpoint in all hops (0.963→2.571, 0.665→0.926, 1.148→1.474), so the small terminal online-batch losses do not demonstrate whole-population convergence.
