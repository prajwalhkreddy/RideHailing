# Unattended two-episode launch preflight — BLOCKED

No process was launched. Existing controller implementation readiness does not certify the newly requested autonomous academic-package pipeline. The frozen source/input fingerprints match.

## AUTOMATIC_REVIEW_EXPORT_NOT_IMPLEMENTED

Sections 3, 15–17: detached process must itself generate and validate complete CSV/figures/Word/ZIP package and final reports

Evidence: scripts/run_md3_two_episode_review.py:25 calls review.run and exits; src/simulation/md3_two_episode_review.py:160–166 returns store.complete with no post-run export

Training could finish without the required academic package; Codex later returning would be required, contrary to unattended execution.

## UNATTENDED_LIFECYCLE_NOT_INTEGRATED

Sections 3, 4, 6: independently persistent single process, PID, committed-only run_status, error/final reporting and finite validated recovery policy

Evidence: Current launcher is a foreground CLI with explicit manual --resume. It does not write run.pid, run_status.json, training.log, error.log, final_validation.json or final_report.md, or handle unattended recovery/error classification.

The requested unattended lifecycle is not validated for this controller.

## EXISTING_DETACHED_LAUNCHER_WRONG_EXPERIMENT

Use validated detached mechanism without launching historical/full training

Evidence: scripts/launch_md3_continuation.py:7,27,34 hard-code the historical Episode3–50 continuation directory, continue_md3_training.py --resume and target_episode=50

Must not execute that launcher for the two-episode run.

## PACKAGE_READINESS_GATE_MISSING

Sections 14–17: independently validated academic package before final REVIEW_READY

Evidence: src/simulation/md3_two_episode_review.py:99 sets REVIEW_READY after checkpoint/partition validation; no DOCX/CSV/figure/ZIP/media/link validation is included. Historical report scripts inspected are hard-coded to earlier datasets and comparison paths.

Existing review readiness means evidence readiness, not the expanded unattended academic-package readiness.

The mandatory fail-closed preflight instruction applies. No scientific source, model, calibration, checkpoint or prior evidence was changed. No training, inference, simulation or protected evaluation access occurred. No PID exists.

[Status](run_status.json) · [Detailed preflight](final_validation.json) · [Error log](error.log)
