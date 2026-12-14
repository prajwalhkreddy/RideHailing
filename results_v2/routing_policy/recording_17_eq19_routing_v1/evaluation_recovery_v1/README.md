# Recording 17 frozen evaluation recovery v1

Recovery only from the original round-500 checkpoint. No optimizer is constructed by the inference-only policy. Original inputs, training code, checkpoints and failed-run evidence are preserved. The versioned safe development archive uses explicit Unicode UTC ISO-8601 timestamps and auxiliary int64 UTC nanoseconds; all other arrays are byte-identical.

North-first actions and tie priority remain unchanged. Master left-first indexing differs; changing tie priority affected 5,720 saved labels in the prior static audit. No 36D/54D offsets are authorized.

Completed-trip availability is a research assumption. U1 is modeled utility, not realized trips or observed satisfaction. Homogeneous evaluation scenarios use the same mixed-trained model and common states, not separately trained homogeneous models.

See [preflight](preflight_validation.json), [migration](timestamp_migration.json) and [client variation](client_loss_variation.csv).

## Validated completion

500 original rounds verified; zero new updates. All 7,384 contexts retained. All saved scientific arrays and original weights preserved. Original partial training logits reproduced exactly.

[Evaluation tables and figures](attempt_001/README.md) · [Final validation](final_validation.json) · [Tests](regression_validation.json)

Raw mean client-local Eq. (19) loss: 1.8772136583924293 → 1.0245684234402141. This does not alone establish convergence.

## Root cause and serialization repair

The original writer calls `f.timestamp.values.astype(str)`. Under pandas 3.0.5 this remains an `ArrowStringArray`; NumPy serializes its object-backed representation as `|O`. The evaluation reader correctly uses `allow_pickle=False`, so loading `times` failed after training predictions had been written.

The versioned recovery serializer creates an explicit fixed-width Unicode NumPy array (`<U25`) of UTC ISO-8601 values and a redundant int64 UTC nanosecond array. The source has whole-second precision; nanosecond storage adds no invented precision. The original archive is preserved. One-time access to its timestamp member requires its exact SHA-256 and a restricted unpickler allowing only the three NumPy array constructors actually present; non-string elements and unexpected globals are rejected. The final evaluator still uses `allow_pickle=False` for every array.

Times derive from the original UTC schedule, February 16–28 at 00:00/06:00/12:00/18:00 America/New_York, across all 142 origins. Every timestamp, grid and row order matches the original source CSV and causal price bundle. All six original scientific arrays (`raw`, `x`, `masks`, `grids`, `y`, `origins`) are byte-identical. Synthetic DST tests verify elapsed-time boundaries; no March labels were opened.

## Checkpoint and failure preservation

The verified round-500 checkpoint remains authoritative. Its digest is `34f4e103a38a18fbc33d08f547147a979603c721b9af53e9ae6255733cd27787`; experiment identity remains `69199cb364932dbf2f3be52d0d851f9d73213aff31c4f2d975f1ce1381f4e0f1`. All 500 committed round payloads reconcile with the checkpoint history, 500,000 client records, individual Adam iteration counts, exact seed-42 batch ordering and 32 million presentations. The original per-client loss records remain accessible via [round evidence](rounds/); [variation summaries](client_loss_variation.csv) expose min/quartiles/max/mean/SD without duplicating those records.

[Original failure](original_failure.json), [original status](original_status.json), original logs, inputs, partial training predictions and checkpoint files are preserved. The historical root `failure.json` remains as failed-run evidence; current status is COMPLETE following validated recovery. An initial migration-only preflight rejected NumPy string scalars in pandas Timestamp; explicit string conversion after strict type validation fixed it, and that preflight attempt was retained separately. It performed no model inference or updates.

## Recovery implementation and validation

New files only: `scripts/recover_recording17_evaluation.py`, `src/routing_study/recording17_recovery.py`, `tests/test_recording17_recovery.py`. The original hash-bound training runner and scientific modules are unchanged. The new runner reuses its original evaluation function with isolated output paths and a completion gate. Every attempt is versioned; a failure retains its traceback and FAILED status. It cannot resume or rerun training.

The inference-only network has the identical 18→64 ReLU→32 ReLU→9 linear architecture, loads the exact global weights, and constructs no optimizer. All original training logits/labels/masks reproduce exactly; a repeated probe is bitwise identical. Checkpoint state and model weights remain unchanged. All 60 tests passed, including nonobject loading, timestamp round-trips, all-row equivalence, source identity, frozen inference, stable CE and failure gating. No training/update tests were run.

Independent checks validate all nine masked probabilities, four scenarios × 7,384 contexts × 1,000 utility-derived responses, exact response counts, Euclidean distances, groupwise raw U1 and confusion denominators. [Aggregate comparisons](attempt_001/aggregate_response_comparison.csv) distinguish mean per-context distance from distance between averaged distributions. [Classwise metrics](attempt_001/classwise_metrics.csv) accompany the full confusion matrices. Final validation was published atomically only after these checks and source/checkpoint preservation passed.

## Scientific result and next decision

Training action accuracy is 64.2703%, balanced accuracy 23.9099%, STAY 87.2661%, and frozen CE 1.025359 nats. Mixed development accuracy is 20.7679%, balanced accuracy 17.5777%, non-STAY recall 7.7115%, STAY 70.8965%, and corrected masked CE 1.879179 nats. Mixed mean context distance is 0.747657; policy expected U1 is 0.763389 versus teacher maximum 0.916595. The raw pre-update client-local loss falls from 1.877214 to 1.024568; this differs from final frozen training CE and does not establish convergence.

Next: validate the separately authorized matched 18D ten-bin quantization preflight against this completed baseline. No quantization, capacity, higher-hop, DP, pricing-DQN or MD3 experiment was launched during recovery.
