# Read-only scientific code findings

No confirmed implementation defect explaining universal STAY was found in these bounded paths. This is not an exhaustive repository correctness claim. Original source fingerprints match frozen configuration; no code was patched.

| Boundary | Source | Evidence |
|---|---|---|
| Global prediction and mask | src/routing_study/learning.py:21–24 | Loads global weights, inference mode, masks logits with negative infinity before normalized exponential; rejects empty masks. No unconditional STAY override. |
| Private target and tie-break | src/routing_study/action_support.py:7–21; core.py:104–121 | Target and first-hop support checked; maximize utility, then shortest path and lexicographic path. STAY wins equal-utility ties by shortest path. Saved labels attain saved eligible maxima. |
| First-hop geometry | src/routing_study/core.py:62–81 | Deterministic shortest paths; relative action is first path action. All saved transitions reconcile with immutable topology. |
| Training collection | src/routing_study/runner.py:100–105 | Collects teacher action and advances vehicle to teacher next grid, then learns; not a learned-policy training rollout. This changes sampled state distribution. |
| Frozen action and movement | src/routing_study/frozen_protocol.py:25–38 | Argmax masked probabilities; new positions are current grid for STAY or corresponding neighbour otherwise; learner hash checked unchanged. All saved next-slot positions reconcile. |
| Frozen initialization | src/routing_study/frozen_protocol.py:40–55 | Fresh seeded locations and 50/25/25 preferences, no optimizer calls. Explicitly differs from homogeneous training preferences. |
| Recovery evaluation | scripts/recording16_recovery.py:62–88 | Restores checkpoint global weights, delegates predict and frozen_rows; existing partial evidence checked; original checkpoint and learner identity preserved. |

Argmax would choose the first index on an exact probability tie, but logits/probabilities were not saved, so this mechanism is unconfirmed. No inference was run. Zero padding for unavailable public price observations is visible in core.py:108–115; that is an existing representation limitation, not a newly demonstrated cause. Neither private preference injection nor alternate masking was introduced.

The state ambiguity result must be qualified: exact training tensor groups have no conflicts; development evidence groups are origin/time contexts, with tensors unavailable. Their empirical majority error is descriptive only.
