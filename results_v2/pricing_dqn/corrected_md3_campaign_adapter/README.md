**Current follow-up:** [DST-policy integration resolved; 60 bounded tests passed](dst_resolution/README.md). No training launched. The earlier NO-GO below is preserved as dated evidence; see the follow-up for remaining readiness limits.

# Corrected MD3 multipass campaign adapter

**The evaluation cadence is approved and the persistent scheduler is implemented. Launch readiness is recorded in [the follow-up verdict](final_launch_readiness.json). No 50-episode campaign was launched.**

The opt-in adapter creates fresh seed42 pricing/target and routing networks, optimizer/replay/private-memory state, fleet and RNG. It never migrates historical weights. The corrected checkpoint loader now dispatches explicitly to the existing MultipassHierarchy restoration when its contract is present; other lineage checks remain mandatory. Historical continuation files and model payloads are untouched.

## Evidence

- [Configuration](adapter_configuration.json), [scientific fingerprints](scientific_contract_manifest.json)
- [Full-state restoration](state_restore_validation.json)
- [Atomic recovery](slot_commit_recovery_validation.json)
- [Retention](retention_validation.json)
- [Masked frozen evaluation](masked_evaluation_validation.json)
- [Prior evaluation decision record (superseded by approval)](evaluation_schedule_decision.md)
- [Measured resources](resource_measurements.json)
- [Test results](test_results.json), [regression log](regressions.txt), [26 preservation tests](preservation_tests.txt)
- [Provenance](provenance.json)

The real-data fixture uses 20 vehicles (2 EVs), all eligible March1 requests over one 16-slot episode, the existing calibration/masks and eight pricing updates per slot. It independently repeats the following slot across the episode boundary and checks exact scientific digests, including private routing optimizers, replay ordering and RNG. One March13 frozen-evaluation slot uses true 18D states and the current distance masks; training state/RNG stay exact and evaluation replay remains empty. This is engineering evidence, not a policy-performance or 5000-vehicle capacity claim. No March17–31 labels are read.

The commit journal is created before checkpoint writing. Scientific and diagnostic payloads are verified and made durable before updating the authoritative role pointer. Recovery can finish a fully published pending transaction; incomplete staging is preserved in an aborted directory and never treated as committed. A missing first checkpoint requires an explicit fresh restart. Complete checkpoints with conflicting lineage fail closed. Latest, previous, milestone and best roles are protected; directory ownership and a process lock protect historical namespaces and concurrent writers. The gated scheduler now supplies the best-role API only after all three complete windows pass revenue and no-learning validation.

Crash fixtures cover journal, checkpoint staging, scientific publication, diagnostic publication and pointer boundaries. Existing diagnostic tests cover torn receipts, corruption, missing/gapped partitions and privacy permissions. Durability checks use fsync; these are process-fault tests, not physical power-loss testing.

The first development attempt in `fixture/` stopped on the source-fingerprint guard after ownership safeguards were added. Its failure and partial evidence are preserved. `fixture_002/` is the successful final-source fixture. No historical checkpoint was rewritten to bypass provenance.

## Approved gated evaluation

[Approved protocol](approved_evaluation_protocol.json): evaluate after fully committed episodes **7, 14, 21, 28, 35, 42, 49 and 50**. There is no plateau early stop. Each milestone uses the same seed42 physical initialization, seed43 sensitivity initialization, and three 16-slot windows: March13 00–08, March14 08–16, March15 16–24 America/New_York (UTC starts 04:00, 12:00 and 20:00 respectively). March16 is confirmation-only; March17–31 is protected.

`corrected_md3_evaluation.evaluate(store, runtime, factory)` executes the required boundary evaluation. `train_slot`, `advance`, and checkpoint `commit` reject advancement while any required evaluation lacks a valid COMPLETE receipt. The caller must run the gate before advancing; there is no automatic campaign launch. Training stops at the 800-slot cap.

Each window creates an independent physical environment with frozen copied routing/pricing weights, greedy masked 18D actions, original private driver utilities and EV safety. Evaluation replay insertion is disabled, optimizer calls are forbidden, and full training digests/RNG are compared before and after. The score is the arithmetic mean of successful-assignment system revenue across three windows, including separately reported fallback revenue. Exact ties retain the earlier checkpoint. No accuracy or training-loss selection is used.

Evaluation statuses are NOT_STARTED, RUNNING, COMPLETE and FAILED. Identity binds the checkpoint manifest, campaign/source identity and protocol hash. Incomplete attempts are retained and rerun in full. COMPLETE results are hash-checked and returned without duplicate execution. Missing/nonfinite metrics, shortened windows, replay insertion or optimizer updates fail closed. After a fault following best-role publication, the already complete, validated result is replayed idempotently on retry; training remains blocked until COMPLETE. This is process-interruption recovery, not physical power-loss testing.

- [Scheduler tests and fingerprints](scheduler_validation.json)
- [Selection validation](checkpoint_selection_validation.json)
- [Evaluation recovery](evaluation_recovery_validation.json)
- [Full-fleet measurements](full_fleet_resource_validation.json)
- [Scheduler test log](scheduler_tests.log), [bounded regression log](scheduler_regressions.log)

All 80 tests passed (18 scheduler/adapter tests and 62 bounded preservation regressions). Scheduler tests use small synthetic accounting fixtures, not fabricated scientific evaluation results. Full-fleet evidence is separately measured from real requests. Prior 20-vehicle evidence and source identities remain historical; their checkpoints must not be relabeled to match the new scheduler source fingerprint.

## Previous launch condition (resolved by DST follow-up)

The fresh adapter's factory does not activate the approved civil-timestamp exclusion policy. The historical continuation explicitly invokes `activate_civil_policy`, while historical replay defaults to no exclusion policy. Therefore this fresh path has not inherited the correction for unresolved March8 civil timestamps. A March1 resource fixture cannot establish safe passage through that boundary. No replay eligibility policy was changed in this scheduler task.

Recommended next task: integrate the existing approved civil-timestamp policy and its exclusion-evidence binding into the fresh factory/reset/recovery paths, then run a bounded DST preflight before requesting campaign launch. Preserve the 50 GiB physical reserve, 16 GiB RSS guard and rolling role retention. Boundary RSS guards cannot prevent every transient allocation peak. Full-fleet first-slot measurements do not establish saturated replay/private-memory size.

## Full-fleet resource result and final verdict

The single March1 slot used **5,000 vehicles / 500 EVs**, processed **4,434 requests**, and made **8 pricing / 4,431 local routing updates**. Its complete checkpoint was **1,113,871,909 bytes**; writing took **20.08 s**, restoring **126.71 s**, and restoration was exact. Peak process RSS reached **4,308,451,328 bytes (4.01 GiB)**. Diagnostics occupied **333,463 bytes**. Free disk was **152,619,606,016 bytes before / 151,487,913,984 after**.

The sampled staging peak was **1,113,864,699 bytes** (0.5-second sampling; a lower bound). Measured retained-role footprint was **1,114,207,564 bytes** with aliases; the temporary resource-test best/previous aliases were removed afterward. No scientific best checkpoint was selected from this fixture. Four distinct mature full-fleet generations were not created. One frozen March13 evaluation slot processed **2,177 requests**, with exact training-state/RNG preservation and no evaluation optimizer updates or replay insertion.

**Final verdict: NO-GO for the full campaign**, due to the unintegrated approved civil-timestamp policy described above. Scheduler and bounded full-fleet resource validation passed. The original preflight NO-GO remains intact; see its separate [scheduler follow-up](../corrected_md3_50_episode_preflight/scheduler_followup.json). No historical checkpoints, scientific equations, pricing/routing actions, sensitivity distributions or protected-period labels were changed.
