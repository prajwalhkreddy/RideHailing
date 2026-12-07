# Corrected MD3 two-episode methodology-review controller

## Dedicated unattended review delivery — validated, not launched

The dedicated launcher, autonomous worker and offline academic exporter are documented in [unattended validation](unattended_validation/README.md). They reuse the unchanged scientific controller, enforce exactly 32 commits, and separate scientific completion from portable-package readiness. No real two-episode experiment was launched. The prior [blocked preflight](unattended_launch_preflight_001/final_report.md) is preserved.

See [launcher validation](launcher_validation.json), [worker lifecycle](worker_lifecycle_validation.json), [exporter validation](exporter_validation.json), [package integrity](package_integrity_validation.json), and the [frozen unattended contract](unattended_contract.json). These supersede the unattended-delivery blocker only; they do not authorize a 50-episode campaign. LibreOffice is unavailable, so fixture Word visual QA remains explicitly incomplete.


**TWO_EPISODE_REVIEW_READINESS = GO_IMPLEMENTATION_VALIDATED_NOT_LAUNCHED.**

The separate controller is implemented and bounded validation passed. The actual two-episode experiment has **not** started. Consequently its `TRAINING_COMPLETE`, `REVIEW_EVIDENCE_COMPLETE` and `REVIEW_READY` values are all false. A synthetic 32-partition fixture tests the completion gate; it is not scientific training evidence.

**FULL_50_EPISODE_CAMPAIGN_READINESS = NOT_ASSESSED_NOT_AUTHORIZED.** The existing 50-episode configuration and evaluation scheduler were not changed. They are inactive in this controller. This work does not authorize either launch.

## Frozen experiment and stop boundary

[Configuration](frozen_two_episode_config.json) freezes `CORRECTED_MD3_TWO_EPISODE_REVIEW_V1`: two episodes, 16 half-hour slots each, 32 total, 5,000 vehicles including 500 EVs, seed 42 and sensitivity seed 43. The inherited first two windows are March 1, 2026, 00:00–08:00 and 08:00–16:00 America/New_York (05:00–13:00 and 13:00–21:00 UTC). The current corrected V2 105-pool calibration, 18D state, seven actions and distance masks, successful-dispatch reward, eight warm pricing updates per slot, persistent local routing and equal-client NONPRIVATE FedAvg remain unchanged. Exact inherited prices, masks, calibration, source/configuration hashes and DST identity are in [provenance](provenance.json).

The controller rejects a different horizon, slot 33, Episode 3, a second final commit, and continuation from a terminal checkpoint. The original campaign advance/train APIs reject review runtimes; the review controller alone handles Episode 1 → Episode 2. Direct runtime slot calls and checkpoint loading also enforce the terminal boundary. No evaluation scheduler is invoked. See [hard-stop validation](hard_stop_validation.json).

## Complete evidence, without reconstruction

Every committed slot has a `review/NNNNNN/` partition and the matching existing `diagnostics/NNNNNN/` partition. [Evidence schema and units](review_evidence_schema.json) describe the files.

- `source.parquet` preserves all available original TLC columns and source order, including excluded observations, with explicit eligibility/order/reasons and a separate kilometres conversion. Original distance remains miles; original source timestamps remain New York civil timestamps.
- `passengers.jsonl.gz` preserves every eligible recorded runtime row, including the actual sampled sensitivity/pool, raw and bounded ceiling, price/action, acceptance, assignment, reward and source identity. Values are not resampled or recovered from a later RNG state.
- `transitions.npz` preserves every original OD-distance transition: state and next state, masks, action, factor, offered fare, reward, terminal flag and context. The slot manifest supplies episode, local/global slot, UTC interval, epsilon-greedy mode and provenance. The random-versus-argmax branch is not recorded and is not inferred.
- `grids.json.gz` contains all 142 grids: forecast, original pickup population, eligible realized arrivals, start/end supply by status, actual flows, dispatch/completion counts, imbalance and all-grid routing-action counts. Actual demand means eligible replay arrivals; source pickup counts separately include exclusions.
- `learning.json` records all eight pricing update results and gradient summaries, replay composition, actual EV energy balance, reset evidence and terminal censoring counts. Existing diagnostics preserve all 568 Eq. 5–8 rows, frequency units, missing/zero flags, local updates/CE, federation versions, charging events and energy additions.

Private candidate utilities and individual event traces retain the existing bounded sampling policy and restricted permissions. Review files are restricted too; publication must not expose raw driver preferences. Aggregate grid evidence is complete, but full individual vehicle trajectories are not claimed. Zero charging events do not establish full charging-cycle coverage.

## Recoverable commit and completeness gate

The complete review partition is staged and checked before checkpoint writing. Its manifest digest is stored in the scientific checkpoint. The review receipt binds that checkpoint manifest; the original diagnostics independently bind the same checkpoint. The authoritative slot pointer advances only after both evidence families validate. Existing role-aware rolling retention is reused, including an Episode 1 boundary checkpoint.

Recovery completes a checkpoint-published interrupted transaction or preserves an aborted attempt without merging partial evidence. Partial review exports written before the journal are quarantined before retrying the last authoritative next slot. Duplicate/skipped identities, changed source/calibration contracts, missing partitions and corrupt hashes fail closed. Retired checkpoints remain represented by their original immutable evidence receipts.

At slot 32, all 32 review partitions and diagnostic receipts must reconcile with the final scientific checkpoint before `COMPLETE` / `REVIEW_READY` is written. A failed completeness recheck clears a stale ready marker. Terminal recovery finishes publication without loading a continuable learner. See [final-boundary recovery](final_boundary_recovery.json) and [completeness gate](completeness_gate_validation.json).

## Bounded validation and measured resources

[Export and restoration validation](export_validation.json) records the final `bounded_restore_003` fixture: 20 vehicles, two EVs, one real March 1 slot. It preserved 4,493 source observations, 4,434 eligible passengers, 59 exclusions, all 23,818 transitions, 142 grids and 568 EWMA rows. Every exported transition array exactly matches the saved replay array. All-grid routing counts reconcile with the original routing summary.

The fixture performed eight pricing updates and nine local routing updates solely to test genuine learner/optimizer/private-memory recovery. Full restored scientific-state and RNG digests match exactly under the current `AUDITED_INVALID_CIVIL_TIMESTAMP_EXCLUSION_V1` and final source fingerprints. Earlier one-slot fixtures `bounded_restore_001` and `bounded_restore_002` are preserved; their scientific digests match the final fixture. There were **three independent reduced-fleet one-slot validation executions**, not a two-episode campaign. Earlier fixture checkpoints retain their earlier source identities and are not relabelled for current continuation.

The public fresh-launch path enforces 5,000/500 composition. Prior [full-fleet adapter evidence](../corrected_md3_campaign_adapter/full_fleet_resource_validation.json) remains relevant to shared initialization/resources; this task did not run a new full-fleet episode. The current full-state restoration measurement is explicitly a reduced-fleet fixture.

[Resource budget](resource_budget.json): 70,106 original source observations in the two-episode window; a conservative uncompressed estimate of **885,313,536 bytes (0.825 GiB)** for review plus diagnostics, below the unchanged **2 GiB** limit. The final fixture allocated **1,150,976 bytes** for those evidence families. Its checkpoint was **160,944,142 bytes**, peak RSS **2,323,857,408 bytes (2.16 GiB)**, slot/commit approximately **39.34 s**, restoration **18.43 s**. These are fixture measurements, not full-fleet campaign runtime estimates. Conservative pre-write admission and actual allocated-byte checks include staged/quarantined evidence. Existing checkpoint disk headroom and 16 GiB RSS guards remain in force. No budget increase is authorized.

[Tests and source fingerprints](test_results.json) distinguish synthetic boundary/atomic-export tests from the real-data restore. Existing campaign, evaluation, civil-time and diagnostic tests remain unchanged. No protected evaluation labels were read. The named `december_master_final_compliance` audit directory was unavailable; this implementation used the actual adapter, prior DST/full-fleet evidence and new bounded tests rather than inventing an audit citation.

## Prepared command — disabled by default

Run from the repository root. **The following command does not initialize or train anything:**

```sh
PYTHONPATH=. /Users/prajwalhk/miniconda3/envs/ridehailing-phd/bin/python -B scripts/run_md3_two_episode_review.py \
  --root results_v2/pricing_dqn/corrected_md3_two_episode_review/run_001 \
  --config results_v2/pricing_dqn/corrected_md3_two_episode_review/frozen_two_episode_config.json \
  --resource-budget results_v2/pricing_dqn/corrected_md3_two_episode_review/resource_budget.json \
  --information results_v2/pricing_dqn/corrected_md3_two_episode_review/launch_inputs/information_contract.json \
  --routing results_v2/pricing_dqn/corrected_md3_two_episode_review/launch_inputs/routing_initialization.json
```

Execution requires a separately authorized `--execute`; recovery additionally requires `--resume` and the original run namespace. A completed run cannot resume. Input manifests and strict source fingerprints must still validate at launch. Do not edit source during execution or substitute historical corrected/uncorrected checkpoints.

**Next single action:** separately authorize the fresh, hard-stopped two-episode methodology-review run using these frozen inputs. Do not launch the 50-episode campaign. Scientific policy quality, mature full-fleet memory/runtime, and completed 32-slot review results remain unmeasured by this bounded implementation task.
