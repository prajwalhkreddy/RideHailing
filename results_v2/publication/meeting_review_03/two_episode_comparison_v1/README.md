# Revised two-episode comparison — blocked final-source preflight

Status: **BLOCKED_FINAL_SOURCE_PREFLIGHT**. No training, optimizer updates, model inference, or simulation was performed. No new model checkpoint was created. Prior results remain unchanged.

## Confirmed correctness blockers

1. `src/simulation/multi_episode_od.py::advance_episode` unconditionally calls legacy `od_states`. A bounded fixture exercising this actual helper replaces an existing 18-feature `(origin, destination, category)` state with a 13-feature `(origin, destination)` state. The revised state validator rejects it. It cannot safely start revised Episode 2.
2. `src/simulation/distance_pricing_checkpoint.py::load` unconditionally invokes `DriverHierarchy.restore`. That base restorer ignores the online extension fields. A bounded snapshot fixture confirms loss of provenance, event timestamps, experience cutoff and global version. The existing historical OD loader correctly dispatches online snapshots to `OnlineHierarchy.restore`; the revised loader does not. Thus utility-only restoration evidence does not establish online-routing recovery compatibility.

The second fixture tests field handling using a utility snapshot carrying online extension fields; it does not claim a full learned checkpoint round-trip. The revised loader call site and the provenance-aware restoration implementation establish why this is material for the requested online run.

## Evidence and reproduction

- [Machine-readable findings and source fingerprints](manifest.json)
- [Bounded reproduction script](check_preflight.py)

From repository root:

```sh
MPLCONFIGDIR=/tmp/review03_mpl PYTHONPATH=. /Users/prajwalhk/miniconda3/envs/ridehailing-phd/bin/python -B results_v2/publication/meeting_review_03/two_episode_comparison_v1/check_preflight.py
```

Both blocker-reproduction assertions passed. This is evidence of incompatibility, not a passing training-readiness test. Remaining scientific preflight, request identity reconciliation and training regressions were not executed after these failures. No March17–31 data were accessed. Empty tables, figures and data directories reserve the requested package structure; no comparative measurements are fabricated.

## Next bounded task

Adapt the revised runtime's cross-episode reset to rebuild its 18-feature distance contexts, preserve online routing through the existing provenance-aware checkpoint restorer, and validate cross-episode replay accounting and exact restored continuation before retrying this same two-episode experiment. Preserve historical reset/checkpoint behavior. No methodology change is indicated by these findings.

The four-slot utility acceptance remains valid for its tested scope. It did not exercise an episode boundary or online hierarchy restoration. No new evidence changes the observed minimum-floor assumption, action masks, sensitivity calibration, or previously reported acceptance results.
