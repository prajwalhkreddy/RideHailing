# Unattended two-episode implementation validation

This is engineering validation only. No real two-episode training, full campaign, simulation, inference or new calibration is launched by this task. Existing committed one-slot evidence and explicitly synthetic fixtures validate export and lifecycle behavior.

## Entry points

- `scripts/launch_md3_two_episode_unattended.py`: explicit experiment identity; frozen preflight; inherited exclusive experiment lock; detached session; PID/token/command/session metadata; caffeinate on macOS; one startup check.
- `scripts/md3_two_episode_worker.py`: existing scientific controller only; fresh initialization or explicit full-state recovery; exactly 32 commits; the only episode reset is 1 to 2; no scheduler or Episode 3 invocation.
- `scripts/export_md3_two_episode_review.py`: export-only recovery; requires all 32 original committed partitions and correct production identity. Does not restore mutable runtime/model state.
- `src/review/md3_unattended.py` and `src/review/md3_package.py`: reporting/orchestration implementations. Scientific source files are unchanged.

The launcher and worker independently repeat preflight. Current source, frozen input, corrected calibration, DST, routing initialization and configuration fingerprints must agree. The isolated reporting dependencies and new implementation are frozen in `../unattended_contract.json`. No prompt is required after launch preflight. The launcher exits after one one-second liveness check; it does not wait for initialization or a slot to complete. The detached child retains the exclusive inherited lock until exit.

## Gates and recovery

`TRAINING_COMPLETE`: the existing controller validates 32 atomic scientific/evidence commits and the final checkpoint. `REVIEW_EVIDENCE_COMPLETE`: original source/passenger/transition and diagnostic receipts reconcile. `REVIEW_READY`: the offline package additionally passes CSV, figure-source, Word structure/media/relationships, relative links, hashes and ZIP tests.

The controller's historical `completion.json` uses REVIEW_READY for evidence completeness. The new authoritative **run-level** status and `final_validation.json` deliberately use REVIEW_READY only for the meeting package. These meanings must not be conflated.

Status phases: PREFLIGHT → RUNNING (or RECOVERING) → TRAINING_COMPLETE → REVIEW_VALIDATING → REVIEW_READY. Preflight errors are BLOCKED; scientific exceptions are FAILED; exporter errors are REVIEW_INCOMPLETE and preserve TRAINING_COMPLETE. Status counts come only from `scientific/roles.json`, never from an in-memory slot attempt. Logs preserve tracebacks. A process killed before it can write a marker may leave stale status; PID identity and the authoritative commit pointer determine recovery, not a stale RUNNING string.

Recovery uses the unchanged controller's journal reconciliation, complete runtime checkpoint, private memories and RNG restoration. No unclassified scientific exception is retried automatically. An explicitly resumed worker performs the already validated journal/checkpoint recovery, preserving interrupted evidence. An initial checkpoint published before the first pointer advance is admitted only after component hashes validate; the unchanged controller then reconciles its receipts. No published or committed checkpoint means fail closed and explicit reconciliation. If 32 slots are already complete, use the exporter, not the training launcher. Recovery history is retained. Export interruptions retain staging files; retries create distinct attempts without deleting previous evidence or executing training.

## Portable evidence

The exporter reads only committed evidence and checkpoint manifests/components for hash validation. It never creates a runtime, reloads model objects, samples elasticity or generates missing scientific rows. All source and passenger columns are exported, with original order and source units; every original NPZ transition file is copied losslessly. CSV tables include outcomes, exclusions, action feasibility, sampled utility aggregates, supply snapshots, movement, per-grid Equations 5–8, losses, replay and energy. Fifteen source-bound figures and a Word report use these CSVs.

The public ZIP includes complete source/passenger CSVs, original transitions, learning/reset/censoring files, public diagnostic partitions, a data dictionary and provenance. Original private utility samples and diagnostic receipts have a separate lossless **restricted** archive; its name and hash are in `restricted_companion.json`. It is intentionally not embedded in the public ZIP or Word report. It must be distributed only to authorized researchers.

No empirical-versus-sampled distribution comparison, exploration-branch indicator, matched policy comparison or charging-cycle demonstration is invented when unavailable. Sampled driver utilities are not a fleet census. Figure source hashes, row counts and report table values are checked. Synthetic package tests cannot set research TRAINING_COMPLETE or REVIEW_READY.

## Resources and visual QA

The existing combined scientific review/diagnostic limit stays **2 GiB**. Package output has a separate **2 GiB** engineering ceiling, including uncompressed package directories, public ZIPs, restricted archives and failed export stages. Export attempts count toward that limit; no authoritative evidence is automatically deleted. Existing 50 GiB physical reserve (75 GiB initial admission), 12 GiB checkpoint staging allowance and 16 GiB RSS guards remain. Package storage is measured separately, not hidden in the scientific budget.

`python-docx 1.2.0`, `lxml 6.2.1` and `typing_extensions 4.16.0` are installed under the repository's ignored `.runtime_dependencies/md3_review`; the scientific environment is unchanged. Exact file fingerprints are frozen. Word uses the standard-business-brief preset, Letter/1-inch margins, fixed-width tables and source-bound captions. LibreOffice is not installed here. Consequently **visual QA is incomplete**; Word ZIP/media/relationship/table checks still run. If LibreOffice is available at export time, a PDF is rendered and human visual inspection remains explicitly pending. Missing rendering never invalidates completed scientific training.

## Commands — prepared, not executed

From `/Users/prajwalhk/Keerthi/Implementation`:

```sh
PYTHONPATH=. /Users/prajwalhk/miniconda3/envs/ridehailing-phd/bin/python -B scripts/launch_md3_two_episode_unattended.py --launch CORRECTED_MD3_TWO_EPISODE_REVIEW_SEED42
```

Default output: `results_v2/pricing_dqn/corrected_md3_two_episode_review/unattended_run_001/`. Scientific checkpoints live in `scientific/`; status/logs and final validation/report live at run root; package attempts and ZIPs live in `packages/`. `run.pid`, `process_identity.json` and `startup_validation.json` preserve process identity. A later explicitly authorized scientific recovery uses the same command with `--resume`; it never restarts Episodes 1–2.

After scientific completion, retry reporting only:

```sh
PYTHONPATH=. /Users/prajwalhk/miniconda3/envs/ridehailing-phd/bin/python -B scripts/export_md3_two_episode_review.py --run results_v2/pricing_dqn/corrected_md3_two_episode_review/unattended_run_001
```

Do not run the older historical 50-episode launcher. Actual production readiness is reported separately from the synthetic/one-slot fixture packages. Full-campaign authorization is unchanged: **not authorized**.
