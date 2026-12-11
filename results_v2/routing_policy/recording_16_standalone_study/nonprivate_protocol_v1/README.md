Current status: [APPROVED_ACTION_SUPPORT_V1 ACTIVATED; NONPRIVATE_ROUTING_READINESS GO](../action_support_v1/activation_v1/README.md). Earlier PROPOSED/NO_GO text below is preserved as prior evidence. No training launched.

Latest: [action-support proposal and exhaustive coverage](../action_support_v1/README.md). **NONPRIVATE_ROUTING_READINESS remains NO_GO pending explicit approval of the changed masks/targets.**

# Recording 16 NONPRIVATE protocol v1

**NONPRIVATE_ROUTING_READINESS: NO_GO. No run launched.** The approved input policy and three matched candidate configurations are prepared. A remaining price-support/evaluation incompatibility is explicit below. This package does not change integrated MD3 behavior, historical results or model checkpoints.

## Frozen input policy

[Approved policy](approved_input_policy.json): arithmetic USD mean and population SD from pickups in [t−180 minutes,t), with dropoff ≤t and positive duration. This retains the prior implementation's completion-at-boundary availability convention. Immediate completed-record availability is a research assumption, not verified TLC publication latency. Minimum empirical support is one record; singleton SD is zero.

When a rolling window is unavailable, use all eligible **same-grid** completed records from January 1 up to that decision. No later trips, citywide substitution or fabricated zero fares. The stored price bundle retains NaN for grids lacking both sources. Missing candidates are excluded from U1 maximization; their geographic validity remains separate. Each label is a deterministic one-hop first action toward the maximum-U1 supported reachable destination.

## Coverage and remaining blocker

[Complete schedule validation](missing_support_validation.csv) finds **zero empty candidate sets** for each hop throughout 192 training and 624 development slots. However, current-grid/STAY prices remain unsupported in **1,911 training** and **2,249 development grid-time contexts** (the same grid-time counts for each hop, not distinct requests).

The preserved geometric nine-action mask can still permit an unsupported-price STAY or neighbour. A classifier can select such an action even though unsupported destinations never receive artificial U1 target utilities. The frozen evaluator now **fails closed** on that outcome. Thus complete numeric achieved-U1/regret evaluation is not guaranteed. No extra action mask, synthetic utility or exclusion denominator has been silently introduced.

**Minimal next decision:** resolve how geometrically valid but price-unsupported executed first hops should be treated in frozen evaluation, while retaining the required action/state contract. The configurations remain fail-closed NO_GO until that decision is implemented and validated. Do not merely edit their readiness flags.

## Normalization

[Validation](normalized_input_validation.json) binds exactly `mean/500` and `SD/362.945157`, without quantization, clipping or evaluation refitting. The source training maximum SD is 362.94515722841044. One full-fit-period row (February 5 22:30 UTC, grid112) normalizes to approximately1.000000000629 and is explicitly retained in [exceedance evidence](normalization_exceedances.csv). It lies outside the actual training and development decision schedules. All consumed finite values pass the fixed bounds. Any future schedule consuming an above-bound value must fail closed; the denominator is not silently enlarged.

## Time, warm-up and matched runs

[Frozen candidate split](frozen_temporal_split.json): January1–5 historical price warm-up; optimizer collection January6–17, 00:00–08:00 New York,16 slots/day; fixed-normalization provenance January1–February15; development February16–28, all48 slots/day. January18–February15 supplies no optimizer experiences. This is an offline historical development experiment: fit-period normalization is not a claim of prospective January6 availability. These previously exposed dates are not an independent final test. March17–31 remains protected.

[Budget](fedavg_round_budget.json): 192 collection slots,12 episodes,64 valid examples in **each** local memory before an update, at most129 FedAvg aggregations and129,000 local optimizer steps. An episode, slot, experience, local update and aggregation are distinct. No automatic extension. Participation, replay occupancy, cumulative experiences/updates/rounds and mean local CE are recorded.

[Matched matrix](three_hop_experiment_matrix.csv): 1,000 non-EVs, seed42, homogeneous Pbase training preferences, identical initial-location sampling, sources, times, normalization and optimizer rules. Only information radius/input dimension changes:18/50/98→64→32→9. Different input dimensions preclude identical parameter tensors; seed and initialization rule are shared. U1 only; no dispatch, U2/U3, charging or pricing changes.

## Frozen evaluation and unattended behavior

[Evaluation protocol](frozen_evaluation_protocol.json): fresh seeded locations; frozen policy; no local updates, aggregation, replay insertion or normalization fitting. Profiles are the previously documented50/25/25 mix at0.5/1/1.5Pbase. Outputs include group CE/accuracy, action/movement distribution, achieved first-hop U1, reachable-optimal U1, one-hop regret, horizon utility gap and support counts. A larger information horizon's utility gap is not mislabeled pure classification regret. Public states cannot guarantee private-preference personalized optimality.

The opt-in standalone worker has exclusive ownership, detached launcher/caffeinate, fingerprints, atomic checkpoints and explicit recovery. Resource guards enforce2GiB free disk,4GiB high-water RSS and4GiB evidence budget. Final evaluation precedes COMPLETE. After all three matching evaluation outputs exist, the finalizer produces a three-curve local-CE plot; no result curves are fabricated now. A failure retains the scientific terminal checkpoint for recovery.

Prepared configs: [1-hop](unattended_launch_configs/hop1.json), [2-hop](unattended_launch_configs/hop2.json), [3-hop](unattended_launch_configs/hop3.json).

From repository root:

```sh
python -m scripts.recording16_routing_study preflight --config results_v2/routing_policy/recording_16_standalone_study/nonprivate_protocol_v1/unattended_launch_configs/hop1.json
```

It must currently reject NO_GO. After separate resolution and execution authorization, the existing `launch` command uses `--output .../runs/hop1` (and hop2/hop3 siblings), with `--resume` only for recovery. No launch is authorized or executed by this task.

[Tests](test_results.json) and [source bindings](source_provenance.json). Historical standalone configuration files are preserved; their old implementation fingerprints will reject changed source rather than silently accept it. This namespace is the new opt-in configuration.
