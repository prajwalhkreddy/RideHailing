# Master Document 3: fifty-episode training analysis

Completed development training, not independent policy evaluation. No new training, simulation or inference was used for the aggregation. Full checkpoint restoration is separately recorded in [restoration validation](restoration_validation.json).

## Experiment and validation

50 episodes × 16 slots = **800 slots**, **6,400 pricing optimizer updates**, **800 equal-client NONPRIVATE FedAvg rounds**, final epsilon **0.1**. Seed 42; 5,000 vehicles including 500 EVs. The final checkpoint is [exposure_0800](../../../models/pricing_dqn/md3_episode03_ep50_seed42/exposure_0800/manifest.json). [Completion marker](../../pricing_dqn/2026-11-26_md3_episode03_ep50_continuation/completion.json), [aggregation checks](aggregation_validation.json), [formula checks](formula_validation.json), [test log](tests.log), and [reproducibility manifest](reproducibility_manifest.json) distinguish live completion from retained historical failures.

Episodes 1–35 contain the first chronological pass; Episodes 36–50 repeat windows 1–15. The first pass covers March 1 00:00 through March 12 17:00 New York time using continuous UTC elapsed time across DST. Repeated windows retain learned weights, replay and private memories, including later first-pass observations. They are not prospectively independent reruns. No March17–31 evaluation data were accessed.

## Cumulative results

|Measure|Value|
|---|---:|
|Source request exposures|2,106,749|
|Eligible exposures|2,067,097|
|Excluded exposures|39,652|
|Unique eligible historical sources|1,443,603|
|Accepted / rejected|700,490 / 1,366,607|
|Assigned / accepted-unmatched|556,115 / 144,375|
|Acceptance / dispatch rate|33.8876% / 26.9032%|
|Assigned among accepted|79.3894%|
|Gross successful-dispatch revenue (USD)|12,526,438.39|
|Supported learning reward (USD)|12,447,158.90|
|Fallback revenue (USD)|79,279.49|
|Revenue per eligible request / assignment (USD)|6.0599 / 22.5249|

Source = eligible + excluded; eligible = accepted + rejected; accepted = assigned + unmatched; gross revenue = supported reward + fallback revenue. There are **39,650 combined existing invalid-trip exclusions and two audited invalid civil-time exclusions**. The former saved counter combines nonfinite/negative fare or distance and invalid/nonpositive duration; a finer mutually exclusive breakdown is unavailable without reprocessing raw records. [Two original civil-time exclusions](dst_exclusions.json) remain distinct from eligible passengers. No invalid instant was shifted.

The original Episodes 1–2 reports omit raw-source denominators. Those 32 slot counts are reconciled from identical repeated windows 36–37, after exact ordered eligible-identity equality checks, and explicitly marked in the slot table. This is not a new independent raw-source audit. Unique counts refer to **eligible sources**, not all excluded raw identities.

All 800 request partitions are indexed with hashes; duplicate sources within a slot are rejected. Archived failed-attempt partitions are excluded by an explicit active-path allowlist. [Slot summaries](tables/slot_summary.csv), [episode summaries](tables/episode_summary.csv), [partition index](tables/passenger_partition_index.csv).

## Matched training windows

All **240 paired slots** have identical ordered eligible source identities and zero denominator differences. First-exposure revenue is **USD 3,290,918.38**, repeated-exposure revenue **USD 4,059,192.28**, a descriptive **23.35%** increase. [Paired results](tables/matched_windows.csv) and [aggregate comparison](tables/matched_aggregate.csv) include assignments, acceptance, unmatched, supported/fallback reward and overlapping driver/EV candidate gates. Distance/offer/action distributions are joinable by episode in the accompanying tables.

Differences combine pricing learning, lower exploration, routing-response learning, retained memories and stochastic sensitivity/physical trajectories. No causal DQN-only attribution or statistical independence claim is justified.

## Learning and replay

The median slot-mean Bellman loss is **21.2040**, maximum **1377.5949** (Episode 9 Slot 12). Episode 50 Slot 13 still reaches 1,196.2458. The highest spike has gradient norm 2,336.0383 and eight sampled positive-reward counts [0,1,0,3,1,2,1,1]. These are observed associations; sampled TD targets and per-update losses were not persisted, so a specific causal explanation for each spike is unavailable.

**98.6483%** of proactive context transitions have zero reward and **97.4256%** have no request. Of 6,400 minibatches, **2,987 (46.6719%)** have no positive reward; the mean is **0.82734 positive items per batch of 64**. Replay saturates at 100,000 with continued eviction. Sparse reward and nonstationary training complicate interpretation. Recorded loss/gradient values remain finite, but the trajectory does **not establish convergence**. [Dynamics](tables/training_dynamics.csv), [largest spikes](tables/loss_spikes.csv).

## Passenger and driver compatibility

The 2–5 km category has **764,286 requests**, **63,624 accepted (8.3246%)**, and **700,662 passenger-price rejections**. **711,958** distances are below common Lbase (4.616983790655043 km). In the retained equation, positive elasticity and L<Lbase subtract from Pbase, making low ceilings structurally plausible. This is evidence of the current calibrated model and action support, not proof of observed real-world rejection. [Boundary diagnostics](tables/distance_boundary_diagnostics.csv) distinguish actual offer rejection from ceilings below the empirical P1 boundary.

Across all requests, the observed-minimum floor raises **68,355 ceilings (3.3068%)** but changes **zero acceptance outcomes**, including separately checked fallback offers. Floors remain observed empirical minima, not economically validated minimum fares. Raw and bounded ceilings remain in original evidence.

Among **144,375 accepted-unmatched** requests, mutually exclusive recorded gate combinations are: **6,165 no idle vehicle**, **137,985 price gate only**, **207 both price and EV gates**, and **18 EV gate only**. Every unmatched request has zero eligible candidates. These are request-level gate-presence combinations, not unique drivers or individual candidate attribution. Candidate failures can overlap and repeat across requests. Price-gate presence alone does not mean every candidate failed price alone. Waiting-expiry diagnostics are always false by implementation; no independent waiting-time attribution is claimed. Short-distance [0,2) accounts for **108,650 unmatched**. [Gate combinations](tables/unmatched_gate_combinations.csv), [driver diagnostics](tables/driver_diagnostics.csv), [distance summary](tables/distance_summary.csv), [below-1.5 km subset](tables/distance_by_slot.csv).

The empirical draw summaries report realized sampled support, not a new fitted support estimate. Frozen Jan–Feb calibration and weather/time fallbacks remain unchanged. [Conditional draws](tables/conditional_sensitivity_draws.csv), [existing empirical/exponential/Zipf evidence](../meeting_review_03/README.md). OD fallback and sensitivity fallback are different fields.

## Hierarchy, movement and charging

**3,540,842 local routing optimizer updates** and 800 global rounds are recorded. All recorded global versions match slot progression. Every one of the 768 measured continuation routing-response changes is nonzero (L2 range 0.13558–1.23385). Source fingerprints and final state rebuilding verify the existing path: private utility experiences → local Adam → equal-client aggregation → next-slot origin routing probabilities → 18-feature OD-distance state. The global response model does not replace private driver utility decisions. January origin-specific destination popularity remains fixed; no per-slot full probability or popularity snapshots are available for retrospective distribution analysis.

There are **133 charging event records** after differencing within-episode cumulative counters. They combine navigation and admission event types; aggregates cannot split these or identify unique vehicles. **Zero completed charging cycles** were recorded in Episodes 3–50; earlier cycle counts were not measured. Full-run charging duration/wait distributions are unavailable. Episodes 3–50 executed reposition and charging-navigation costs total **79397.458185** and **16.722718 normalized utility units**, respectively, not USD. EV candidate failures total **9,251**, not unique vehicles. Fleet/energy/reward guards executed at each continuation slot; final restoration independently checks the terminal state. [Routing](tables/federation_routing.csv), [EV and charging](tables/ev_charging.csv).

## Master alignment and limitations

[Requirement traceability](tables/master_requirement_traceability.csv) preserves original preflight assertions as historical columns and adds post-training evidence/status. Master1's objective, EWMA/Bellman implementation, private utility, FedAvg response loop and Master3's distance-conditioned sampling, bounded preferences, feasible actions and local destination state are exercised. This experiment does **not** fully validate either master document.

Remaining limitations: historical-average rather than CNN demand; NONPRIVATE rather than differentially private FedAvg; below-1.5 km/out-of-support sensitivity fallback; sparse replay reward; unvalidated economic floors; historical trip/January representative distance proxy; assumed 120-minute weather persistence and unresolved feature alignment; only seed42 and 10% EV; no independent benchmark evaluation. No net-profit, commission, compensation, DP guarantee or CNN-superiority claims are made.

## Next single experiment — proposed, not executed

Freeze Episode50's pricing and routing weights and run the pre-approved development selection windows: March13 00:00–08:00, March14 08:00–16:00, March15 16:00–24:00 New York. Disable exploration and both optimizers, use identical source requests/initial fleets, and compare mask-valid lowest/reference/highest offer policies. The existing `DistancePricingRuntime.run_slot(policy=...)` and `reference_action(category)` support deterministic mask-valid comparators. A constant Pbase reference from the older benchmark matrix is separately labelled and may violate revised distance masks; it must not be silently treated as a feasible DQN action. Confirm this comparator protocol before execution. March16 is approved development confirmation, not untouched independent final testing; March17–31 remains protected. [Approved windows](../../pricing_dqn/2026-11-20_training_protocol_decision/evaluation_windows.csv), [prior benchmark matrix](../../pricing_dqn/2026-11-20_training_protocol_decision/benchmark_matrix.csv).

## Validation status and evidence gaps

Ten new aggregation tests pass. The combined bounded batch reports **31 passed and one error**: the existing `test_exact_checkpoint_migration` requires retired `exposure_0292/manifest.json`. Rolling retention removed that old generation during successful training. The test and historical evidence are unchanged; this is reported, not bypassed. The final `exposure_0800` restoration, source/component hashes and all 1,276 committed evidence entries pass. The current CSV projection agrees with the checkpoint's 768 committed continuation metrics, and the active evidence file set equals its ledger exactly. [Focused tests](focused_tests.log), [combined tests](tests.log), [package checks](reproducibility_manifest.json), [link checks](documentation_validation.json).

Original raw-source exclusion subreasons, intermediate complete model snapshots, individual TD residuals, full-run charging wait/duration and unique charging vehicles cannot be recovered from available aggregates. Blank fields retain missingness. [Matched distance results](tables/matched_distance_by_slot.csv), [matched action distributions](tables/matched_pricing_actions.csv), [matched operational coverage](tables/matched_operational.csv), and [pass totals](tables/pass_summary.csv) supplement the paired revenue table.

## Figures and reproducibility

![Gross successful-dispatch revenue; episodes differ in historical demand.](figures/01_episode_revenue.png)

Gross successful-dispatch revenue; episodes differ in historical demand. [Plotted data](tables/01_episode_revenue_data.csv).
![Gross revenue divided by eligible request exposures.](figures/02_normalized_revenue.png)

Gross revenue divided by eligible request exposures. [Plotted data](tables/02_normalized_revenue_data.csv).
![Slot means of eight half-squared Bellman losses; individual update losses were not retained. Linear scale preserves spikes.](figures/03_loss.png)

Slot means of eight half-squared Bellman losses; individual update losses were not retained. Linear scale preserves spikes. [Plotted data](tables/03_loss_data.csv).
![Recorded exploration probability after slot updates.](figures/04_exploration.png)

Recorded exploration probability after slot updates. [Plotted data](tables/04_exploration_data.csv).
![Accepted and assigned requests divided by eligible requests.](figures/05_passenger_rates.png)

Accepted and assigned requests divided by eligible requests. [Plotted data](tables/05_passenger_rates_data.csv).
![Origin-grid routing response L2 change; Episodes 3–50 only.](figures/06_routing_feedback.png)

Origin-grid routing response L2 change; Episodes 3–50 only. [Plotted data](tables/06_routing_feedback_data.csv).
![Proactive OD-distance contexts with zero requests or zero reward; 23,818 contexts per slot.](figures/07_replay.png)

Proactive OD-distance contexts with zero requests or zero reward; 23,818 contexts per slot. [Plotted data](tables/07_replay_data.csv).
![Same ordered source populations, first versus repeated exposure; descriptive training comparison.](figures/08_matched_revenue.png)

Same ordered source populations, first versus repeated exposure; descriptive training comparison. [Plotted data](tables/08_matched_revenue_data.csv).
![Distance-specific acceptance and assignment; >75 km uses a separate fallback.](figures/09_distance_rates.png)

Distance-specific acceptance and assignment; >75 km uses a separate fallback. [Plotted data](tables/09_distance_rates_data.csv).
![Request-weighted selected actions; not all proactive zero-request decisions.](figures/10_requested_actions.png)

Request-weighted selected actions; not all proactive zero-request decisions. [Plotted data](tables/10_requested_actions_data.csv).

[Data dictionary](DATA_DICTIONARY.md). Reproduce aggregation from repository root with `python -B scripts/analyze_md3_fifty_episodes.py` and `python -B scripts/supplement_md3_analysis.py`; documentation uses `scripts/document_md3_analysis.py`. The partition index is the bounded export mechanism: read only the listed files for desired episode/slot, preserving source identity and exposure identity. No full passenger duplicate is created.
