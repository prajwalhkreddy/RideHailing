# Corrected MD3 civil-timestamp policy integration

**DST integration resolved; 60 tests passed. No training or simulation was launched.** This follow-up supersedes the DST blocker in the preceding scheduler verdict, preserving that verdict and all prior experiment artifacts.

## Exact approved policy

Reuses `AUDITED_INVALID_CIVIL_TIMESTAMP_EXCLUSION_V1` and the historical continuation's `activate_civil_policy`. Naive TLC pickup/drop-off timestamps are interpreted in America/New_York. Nonexistent or ambiguous civil timestamps are excluded with their original source identities and reasons; no shift-forward, guessed DST fold or repaired instant is introduced. Already timezone-aware timestamps retain their absolute instant and convert to UTC. Missing/unresolvable values retain the existing UNRESOLVED exclusion behavior. Invalid civil timestamps are excluded first; existing numeric/fare/duration rules apply afterward. Durations and slot increments use UTC elapsed time.

The original approval manifest, source Parquet SHA256 and unchanged policy implementation SHA256 are bound in the new configuration and checkpoints. The source hash is verified once per unchanged file-stat identity in each process; metadata changes cause revalidation.

## Integration

The fresh runtime factory activates the policy for initial training environments, episode resets and frozen evaluations. `fresh` also requires activation. Diagnostic attachment/recovery and training entry validate the policy before proceeding. Existing historical replay consumes the established `civil_time_policy` state field without changes to its implementation.

The campaign identity now includes the full civil provenance. New campaign checkpoints validate and explicitly record it in their manifest; loading requires the same runtime policy and source binding. Full per-slot exclusion records already reside in `demand_audit` within the hash-verified runtime payload; no separate unbound exclusion sidecar is needed. Counts, distinct excluded identities, policy labels and reasons are checked before saving. Other historical runtime modes are not automatically opted into this contract.

## Real-source reconciliation

| Local start | Source rows | Eligible | Existing exclusions | Civil exclusions |
|---|---:|---:|---:|---:|
| 2026-03-01 00:00:00-05:00 | 4,493 | 4,434 | 59 | 0 |
| 2026-03-07 02:30:00-05:00 | 1,777 | 1,746 | 29 | 2 |
| 2026-03-08 01:30:00-05:00 | 3,243 | 3,191 | 52 | 0 |
| 2026-03-08 03:00:00-04:00 | 3,095 | 3,057 | 38 | 0 |

For every window, historical activation and fresh activation produce exactly identical request attributes, stable identities, order hashes and exclusion records. All valid grid pairs were supplied only to prevent OD-support policy from obscuring the timestamp comparison; no pricing, movement or simulation was executed.

The two actual invalid drop-offs occur in the March7 02:30 pickup window and refer to nonexistent March8 civil times. Across the spring transition, UTC 06:30→07:00→07:30 maps to New York 01:30→03:00→03:30. No nonexistent local half-hour is generated. Synthetic fixtures cover ambiguous autumn timestamps without reading autumn or protected source observations.

## Validation and compatibility

[Validation and fingerprints](validation.json), [population reconciliation and exact exclusion records](population_reconciliation.json), [test log](tests.log), [corrected configuration](adapter_configuration.json).

The 60 tests include fresh/reset/evaluation activation, source mismatch rejection, invalid and adjacent valid timestamps, unchanged historical fail-closed behavior, protected-period gates, replay-state encode/decode equivalence, actual checkpoint save/load rejection paths, scheduler gates and atomic diagnostic recovery. No full scientific runtime checkpoint was created/restored in this task; previous full-fleet restore evidence retains its original source identity. Existing checkpoints are preserved, not migrated or relabeled to bypass changed-source checks.

## Remaining readiness limits

**Two-episode:** no remaining DST integration blocker identified within this bounded scope. Any separately authorized run must initialize fresh with the updated configuration and fingerprints; it cannot resume the historical corrected-adapter fixtures as though their source contracts were unchanged.

**Full campaign:** DST is no longer the blocker. Mature replay/private-memory resource growth and four distinct large retained-role generations remain unmeasured, and all three complete real evaluation windows have not been executed as one scheduled evaluation. Prior small-fixture scheduler and first-slot full-fleet resource results do not prove those longer-horizon properties. This report does not authorize campaign launch.

Recommended next task: a separately authorized bounded fresh-run preflight using the updated source identity, including current-contract scientific checkpoint recovery and the remaining resource/evaluation qualification gates. No scientific hyperparameters, corrected sensitivity, 18D state, action masks, routing, FedAvg, rewards or historical data were changed.
