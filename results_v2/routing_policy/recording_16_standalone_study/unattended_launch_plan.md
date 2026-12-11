# Unattended execution plan — currently fail-closed NO-GO

No training process was launched. The commands below prepare/run only after explicit resolution of the configuration gates and a separate execution authorization.

From the repository root, with the existing `ridehailing-phd` environment:

```sh
python -m scripts.recording16_routing_study preflight --config results_v2/routing_policy/recording_16_standalone_study/nonprivate_hop1.json
```

This currently exits NO-GO. It must not be bypassed by merely editing `approval_status`: provide the full statistics bundle, its manifest/source hashes, frozen normalization evidence, and resolved protocol choices. The prepared manifest requires population SD, 180-minute window, protected-label exclusion and exact source identity. The NPZ contains `statistics[N,142,2]`, UTC `times[N]` and `observation_cutoffs[N]` as non-object arrays. All cutoffs <= decision; test data never fit normalization. Normalization exceedance fails rather than clipping.

Only after approval and successful preflight:

```sh
python -m scripts.recording16_routing_study launch --config results_v2/routing_policy/recording_16_standalone_study/nonprivate_hop1.json --output results_v2/routing_policy/recording_16_standalone_study/runs/nonprivate_hop1_seed42
```

For explicit recovery use the same command with `--resume`. Use hop2/hop3 configurations for separately authorized matched runs. Launch sequentially; this task does not authorize concurrent resource consumption.

Launcher uses independent sessions, exclusive launcher/worker OS locks, a PID/identity record and macOS caffeinate bound to the worker PID. `execution.log`, `status.json`, `failure.json`, `complete.json` are local markers. No automatic retries, duplicate launches or interactive monitoring. Stale JSON is not process liveness. A live PID is conservatively rejected even if reused; investigate rather than killing it.

Each round writes restricted compressed decision/metric evidence, then an immutable complete learner/RNG/position checkpoint, fsyncs, and atomically replaces the authoritative pointer. Recovery archives uncommitted partitions; committed rounds are not replayed. Current and previous checkpoint generations are retained. A crash after the terminal checkpoint finalizes evidence without additional training. Final validation reconciles round and per-driver experience counts and exports `training_metrics.csv` plus terminal JSON. Scientific plots/DP results are not invented if their experiment has not run.

The worker stops at exactly 192 slot rounds or any correctness guard. Physical free-disk minimum: 2 GiB; run evidence hard budget: 4 GiB. These are proposed standalone limits, unrelated to historical campaign warning targets. Resource failure preserves the last valid checkpoint and traceback. Checkpoints and raw candidate preferences are trusted restricted local data (not DP releases).

Resource arithmetic for 1,000 drivers and 192 rounds: parameters = 64D+2441, i.e. 3,593 / 5,641 / 8,713 by hop. Two float32 Adam moment arrays alone require roughly 28.7 / 45.1 / 69.7 MB across clients. Replay payload at 192 retained observations per driver is roughly 16 / 41 / 78 MB before Python/container/JSON overhead. Candidate JSON and two recoverable checkpoint copies can dominate storage; use the guards, not these lower bounds as a capacity guarantee. No wall-clock estimate is asserted from tiny fixtures.
