# Approved Recording 18 two-hop 36D campaign — v1

One authorized, fresh seed-42 NONPRIVATE campaign. The immutable scientific fingerprint is `236d1d09ac01a3eede38ea7a17fb596969c2c796201a7af71a75f3207bd320e0`.

[Approved contract](approved_contract.json) · [Fingerprint](scientific_fingerprint.json) · [Current status](training_status.json) · [Preflight](preflight_validation.json) · [Full-client pilot](full_client_pilot_validation.json) · [Tests](tests.json) · [Source preservation](source_preservation.json)

## Frozen scientific conditions

- Exact ordered 18-position membership, including R13; 36 → 128 ReLU → 64 ReLU → 9 logits; 13,577 parameters.
- Nine north-first actions: STAY, N, NE, E, SE, S, SW, W, NW. Execute at most one physical graph edge.
- Raw private U1 labels over represented targets; approved historical maximum-U1, shortest-path, lexicographic cross-target tie rule. Target and first-hop causal price support are both required.
- Frozen January-fitted E7 mean/SD channel scales; no refit, clipping or quantization. Missing observations retain separate masks.
- Original 192,000 January client-slot records; 1,000 clients with the unchanged 500/250/250 preference assignment.
- Persistent per-client Adam at 0.001; batches of 64; one local update per client per round; equal-client FedAvg; original seed-42 sampling schedule.
- Hard stop at 500 actual rounds, with 500,000 local updates and 32,000,000 presentations reconciled from committed evidence.

## Passed execution gates

All 130 focused and applicable regression tests passed. The separate seed-43 pilot completed one logical full-client round and an exact recovery replay: 1,000 unique committed client updates, 2,000 executed updates including replay. Pilot weights are never used for the campaign. Sampling remained seed 42 and matched saved E7 batch indices exactly. Full optimizer/RNG/cursor restoration and aggregation were verified. Frozen evaluation and exports processed all 7,384 original February development contexts. All 160 historical source/artifact hashes matched.

Pilot peak RSS: 1,588,969,472 bytes. Unchanged resource guards: 5 GiB minimum physical disk free, 6 GiB peak RSS, 4 GiB campaign output, and 24 hours total worker elapsed time including recovery.

## Execution and recovery

The durable supervisor starts one fresh campaign and handles only validated signal-interruption recovery, at most three times. Scientific, identity, numerical and resource failures stop execution. Checkpoints contain global weights, all local Adam states, sampling orders/cursor, RNG states and actual counters. Atomic `checkpoints/current.json` is the commit boundary; current and previous generations are retained. Uncommitted work is reproduced from the last valid checkpoint, never counted twice.

After launch, inspect `training_status.json`, `supervisor_status.json`, `execution.log`, `error.log`, `resource_status.json`, and `checkpoints/current.json`. Run `python scripts/recording18_36d_campaign.py launch` only for the authorized initial launch in the frozen numerical environment; the launcher refuses an existing campaign. Recovery belongs to the supervisor and must not be replaced by a second independent run.

Status distinctions: `PREFLIGHT_FAILED`, `CAMPAIGN_RUNNING`, `CAMPAIGN_RECOVERABLE`, `CAMPAIGN_FAILED`, `TRAINING_COMPLETE_EVALUATION_PENDING`, `COMPLETE_VALIDATED`. Pilot outputs remain under `pilot_seed43/`; they are technical validation, not campaign performance.

## Automatic frozen evaluation

At the committed 500-round boundary, the worker automatically exports per-state probabilities, independent private-utility response frequencies, equal-context KL(q || p), stable CE, Euclidean distance, nine-action MSE, classification/confusion, preference-specific modeled U1, target versus first-hop utility, paths, support and normalization diagnostics. It retains E7 reference results without retraining or altering them. Raw loss curves, client variability, late-round stability and comparison figures are generated locally. `COMPLETE_VALIDATED` requires actual counters, finite evaluation, source preservation, artifact hashes and valid links.

## Interpretation and preservation

Expanded observations also expand teacher destinations; a difference from E7 cannot be attributed solely to added neural-network information. Preference-specific evidence is required for group claims. Offline modeled utility is neither observed satisfaction nor a demonstrated closed-loop gain. Falling loss alone does not establish useful convergence. North-first indexing and the documented master left-first discrepancy remain unchanged. Raster lineage includes historical January–March construction; no protected March labels are accessed and no prospective January-only raster fit is claimed. No 54D, DP, pricing-DQN or integrated MD3 experiment is launched.

Historical pending-convention documents remain unchanged; this new user-approved campaign contract is the authoritative execution identity.

## Completed campaign

All500 rounds,500,000 local updates and32,000,000 presentations are reconciled from committed evidence. These are routing-only offline updates, not physical fleet simulation.

[Raw training history](training_history.csv) · [Frozen evaluation](evaluation_summary.json) · [Preference metrics](preference_metrics.csv) · [Action confusion](action_diagnostics.csv) · [Per-state probabilities and utility responses](response_distributions.csv) · [Teacher response changes](teacher_response_changes.csv) · [E7 comparison](comparison_with_E7.csv) · [Movement/path diagnostics](movement_paths.csv) · [Support diagnostics](support_diagnostics.csv) · [Late-round stability](late_round_stability.json)

![Raw loss curves](figures/raw_loss_E7_36D.png)
![Client loss variability](figures/client_loss_variation.png)
![Frozen comparison](figures/frozen_comparison.png)

Read the preference-specific results before claiming any group improvement. Additional observations also change admissible teacher destinations and hence the response distribution; these comparisons do not isolate information alone. Modeled first-hop utility is distinct from target opportunity and observed satisfaction. No causal superiority or operational convergence is implied.
