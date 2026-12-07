# Opt-in observability integration

**Bounded runtime integration PASS. Opt-in campaign logging is ready with per-slot scientific checkpoint commits; no campaign was launched.**

## Capture boundary and isolation

`DiagnosticCapture(runtime, directory, run_id=...)` registers an external weak-key observer. Logging is absent by default; no observer or diagnostic arrays enter scientific checkpoints. Hooks copy decision data and never invoke a model or simulation RNG. Driver utility recomputation for sampled candidates uses pure shortest paths, avoiding the routing reserve-cache mutation. Private traces are separate mode-0600 files inside mode-0700 partitions.

Slot-start supply is captured before prices or current requests. Successful assignments are recorded after canonical passenger commitments are installed. Arrivals are captured after completion processing, before further charging navigation. Queue/charging changes are captured after the existing elapsed-time update. Routing candidates are sampled before movement starts; aggregate operational timestamp and actual decision clock remain separate. Eq5–8 validation compares actual producer outputs with the independent scalar reference. Pricing transitions copy original decision states and actual next states, never reconstructed forecasts.

## Transaction protocol

Each slot stages payloads under `.stage_<exposure>`; it cannot advance another logged slot until checkpoint publication completes. The existing checkpoint writer builds its unchanged scientific checkpoint, binds diagnostic staging to its manifest/component hashes, renames the checkpoint into place, then atomically renames the diagnostic directory. There is no claim of a cross-directory atomic transaction.

Recovery requires the authoritative checkpoint and matching run/source/calibration lineage. If the checkpoint exists and a bound staging directory survives, validate hashes and finish publication. If a matching partition is already complete, recovery is idempotent. Missing committed evidence, conflicting lineage, corrupted payloads, sequence gaps and diagnostics ahead of the restored checkpoint are errors. Other interrupted staging is quarantined. Evidence from an uncommitted slot is not reclassified as committed; the scientific slot must be replayed from its prior checkpoint. A campaign must checkpoint every logged slot, rather than silently omit intermediate evidence.

## Boundedness and interpretation

Eight supported pricing contexts are chosen before requests. Candidate samples are at most eight initial eligible IDs plus four EV IDs; nine one-hop labels each, and at most16 station candidates on the charging branch. Linked event traces are capped at256 per slot; full fleet event counts and state/grid transition counters remain aggregate and exact. No charging events means no charging-cycle validation. Last-minibatch local CE summaries are labeled explicitly and are not an all-minibatch mean. No local learning is enabled in this validation.

A fresh opt-in runtime is required. Historical checkpoint source-hash checks are not relaxed and historical evidence is not rewritten. Per-checkpoint binary archive hashes and canonical scientific-state equality are distinct measurements: Keras archive timestamps are not scientific state.

## Activation and recovery API

```python
from src.simulation.diagnostic_capture import DiagnosticCapture
from src.simulation.distance_pricing_checkpoint import save, load

capture = DiagnosticCapture(runtime, evidence_directory, run_id=run_id)
runtime.run_slot()                   # unchanged scientific decisions; stages evidence
save(runtime, new_checkpoint_path)  # binds, saves, then publishes diagnostic partition

restored = load(new_checkpoint_path)
capture = DiagnosticCapture(restored, evidence_directory, run_id=run_id,
                            checkpoint=new_checkpoint_path)
```

Enable once on each newly created episode runtime, using the same run identity and evidence root, and provide the preceding authoritative checkpoint at episode continuation. Exposure keys include the existing episode offset, not just repeated civil timestamps. The source/configuration/calibration lineage must remain identical. No diagnostic payload is attached to the runtime or model checkpoint. The historical launcher remains disabled by default; activation and per-slot checkpoint cadence must be explicit in the next campaign launch configuration.

Raw Keras ZIP hashes are preserved in checkpoint manifests. Exact scientific comparison uses the unchanged runtime/replay/config component hashes plus all stored HDF5 tensor datasets, including optimizer tensors. This excludes archive timestamps and serialization metadata, not numerical model state. Existing digest comparisons additionally cover global/local routing state, replay identities, requests, prices, dispatch, fleet, charging and every existing RNG bundle.

## Evidence scope

The matched real-data fixture uses two consecutive March12 slots, corrected weather-cluster V2, 5,000 vehicles/500 EVs, seed42 and no pricing/routing optimizer updates. A separate resumed branch executes only its second slot. Earlier failed preflight/comparison attempts remain in their versioned directories. Representative checkpoint manifests are retained, but large temporary test checkpoints are removed; these are validation artifacts, not resumable training checkpoints.

The charging unit fixture exercises actual `advance_until` and timed queue promotion with two EVs. Real-data charging-cycle coverage is reported independently and must not be inferred from this synthetic fixture. Completed passenger pickup wait remains unavailable where the simulator has no physical pickup timestamp; no substitute is fabricated.

## Final validation results

Two-slot logging-off/on scientific state and canonical checkpoint tensors match exactly. Restoring slot1 and repeating slot2 reproduces both scientific state and public/private diagnostic payload bytes exactly. 59 distinct focused/regression tests passed. The final fixture processed 2870 eligible requests per arm, with zero optimizer updates. Every start/end fleet snapshot reconciled5,000 vehicles, including500 EVs. Real-data charging-cycle coverage is NOT DEMONSTRATED; the separate timed charging fixture passed.

Primary allocated diagnostic files: 696320 bytes. Conservative two-slot-based800-slot projection: 285089792 bytes versus2,147,483,648 budget. This is an estimate, not a guarantee for a long run. No observer payload enters scientific checkpoints.

After the paired fixture, three non-scientific edge cases were hardened: aware weather datetime serialization, already-written receipt recovery at the exact storage cap, and receipt/binding hash consistency. Focused tests passed and existing committed payloads were revalidated with byte-exact JSON roundtrip. The separate validated/current fingerprints are retained; no claim is made that the earlier source hash equals the amended source hash.

Event-grid assignment counters refer to the vehicle’s physical departure grid; Eq7 observations refer to passenger origin grid. Neighbor dispatch can make these differ. Arrival/completion counts are distinct labels, not two movements. Current queue waits are simulator observations, not historical TLC observed waits.

Next single task: prepare the corrected campaign launch preflight with explicit opt-in logging, per-slot checkpoint commits and rolling checkpoint retention. Do not infer authorization for training from this report.
