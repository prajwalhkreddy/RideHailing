# Cumulative MD3 Episodes 3–50 continuation

## Final post-training record — 29 November 2026

**COMPLETE:** 50 cumulative episodes / 800 slots / 6,400 pricing optimizer updates / 800 federation rounds; epsilon 0.1. Final checkpoint: `models/pricing_dqn/md3_episode03_ep50_seed42/exposure_0800`. The final committed ledger and previous scientific analysis supersede historical stopped/RUNNING records below.

[Consolidated methodology and review PDF](../../publication/research_progress_review_2026_11_29/research_progress_review.pdf) · [Review README](../../publication/research_progress_review_2026_11_29/README.md) · [800-slot evidence](../../publication/md3_fifty_episode_analysis/tables/slot_summary.csv) · [Matched 15 episode pairs](../../publication/md3_fifty_episode_analysis/tables/matched_windows.csv).

### Objective, schema and frozen settings

MD1 hierarchical successful-dispatch reward and private utility remain; MD3 adds distance contexts, empirical fare masks and local popularity. State ordering: origin forecast; expected dispatch count; incoming vehicles; routing probabilities0–8; local destination probability; January category-median km; local hour fraction; weekday fraction; persisted temperature Celsius; persisted wind km/h. Network18–64–64–7. Seven offer prices:6.60,21.283333,35.966667,50.65,65.333333,80.016667,94.70USD; category masks3/2/3/4/5/6. Common Pbase22.354198442390455USD and Lbase4.616983790655043km.

Adam0.001; gamma0.99; half-squared Bellman error; soft target tau0.005; batch64; warm-up1000; replay100,000; eight updates/slot. Epsilon=max(0.1,1−0.005 floor(updates/10)). Fleet5000, EV500. Routing169–64–32–9, private utility labels, equal-client NONPRIVATE FedAvg. No differential-privacy claim. January support and Jan–Feb calibration are preserved. Thirty-minute slots use120-second mini-slots and UTC elapsed time. Demand input is the historical-average baseline, not CNN.

### Final reconciliation and evidence scope

Source exposures2,106,749 = eligible2,067,097 + excluded39,652. Unique eligible sources1,443,603. Accepted700,490 = assigned556,115 + unmatched144,375; rejected1,366,607. Gross simulated assigned fareUSD12,526,438.39 = supported reward12,447,158.90 + fallback79,279.49. Local updates3,540,842. Matched first/repeated windows have identical ordered eligible identities and23.35% higher descriptive revenue. This is repeated training, not independent evaluation or realized business profit.

CONVERGENCE_NOT_ESTABLISHED: late spikes and sparse rewards remain; fixed384-state milestone inference gives61.72% greedy agreement40→50 with unchanged weight hashes. Floors increased68,355 ceilings with zero acceptance changes.2–5km acceptance remains8.32%. Driver price compatibility dominates accepted-unmatched outcomes. Missing legacy operational counters are not imputed.

### Recorded runtime and chronology

Summed recorded slot execution time: 104,986.65 seconds across 800 slots; this is not total wall-clock time and does not include all interruptions/checkpoint overhead. Maximum sampled RSS8.495GiB; minimum sampled free disk172.876GiB. Exact total interruption and wall-clock durations are unavailable. Directory dates are evidence-version dates, not fabricated execution timestamps. [Machine-readable measurements](../../publication/research_progress_review_2026_11_29/tables/runtime_measurements.json).

JSON failure and DST incident/recovery are retained below with their original incident context. The approved exclusion policy is dated2026-11-27. Final integrity/restoration evidence is in the scientific-analysis validation JSONs; no new simulator restoration was required for this review. Only current0800, previous0796 and compact milestones are needed for current recovery, while historical source artifacts remain preserved.

### All 50 cumulative episodes

| episode | eligible | accepted | assigned | gross_revenue | supported_reward |
| --- | --- | --- | --- | --- | --- |
| 1 | 30359 | 7554 | 6783 | 163,717.48 | 162,598.88 |
| 2 | 38486 | 10618 | 10498 | 227,003.70 | 225,227.22 |
| 3 | 40396 | 10956 | 9806 | 231,890.42 | 230,795.00 |
| 4 | 12221 | 3596 | 3595 | 98,187.25 | 97,386.17 |
| 5 | 46722 | 11938 | 11322 | 253,593.59 | 250,902.52 |
| 6 | 51577 | 15557 | 12756 | 261,773.05 | 260,434.77 |
| 7 | 11040 | 3109 | 3018 | 78,857.70 | 78,078.97 |
| 8 | 53560 | 15339 | 13134 | 272,037.47 | 269,891.92 |
| 9 | 67373 | 20723 | 15601 | 289,373.66 | 288,245.65 |
| 10 | 11752 | 3191 | 3182 | 79,078.07 | 78,030.08 |
| 11 | 49423 | 15220 | 11195 | 252,578.12 | 249,739.80 |
| 12 | 61632 | 19176 | 13864 | 322,531.04 | 321,473.07 |
| 13 | 13848 | 4881 | 4842 | 116,004.60 | 115,232.47 |
| 14 | 54957 | 18504 | 13273 | 320,248.82 | 317,772.55 |
| 15 | 80148 | 29509 | 15619 | 324,043.41 | 322,785.15 |
| 16 | 16219 | 7043 | 6671 | 136,053.33 | 135,199.87 |
| 17 | 48639 | 16069 | 12379 | 296,181.92 | 293,457.10 |
| 18 | 65960 | 25134 | 15197 | 276,458.29 | 274,651.37 |
| 19 | 24456 | 7976 | 6069 | 119,683.12 | 118,704.75 |
| 20 | 40638 | 16464 | 13936 | 223,367.28 | 221,561.43 |
| 21 | 63697 | 31118 | 22933 | 439,916.81 | 438,113.52 |
| 22 | 31812 | 12195 | 9793 | 221,762.29 | 220,459.57 |
| 23 | 44922 | 14906 | 14144 | 351,283.19 | 349,048.05 |
| 24 | 36812 | 10406 | 8543 | 211,235.30 | 210,164.13 |
| 25 | 17007 | 7071 | 7071 | 157,030.68 | 155,449.78 |
| 26 | 45077 | 17671 | 13385 | 303,102.65 | 300,162.18 |
| 27 | 43143 | 14943 | 12038 | 266,239.63 | 265,187.18 |
| 28 | 16834 | 8105 | 7060 | 134,594.29 | 133,055.55 |
| 29 | 49994 | 22548 | 14834 | 322,589.84 | 320,383.23 |
| 30 | 59331 | 25284 | 16304 | 367,296.90 | 365,995.25 |
| 31 | 17658 | 6754 | 6657 | 149,691.99 | 148,152.35 |
| 32 | 51354 | 17677 | 13276 | 322,529.85 | 320,038.23 |
| 33 | 60874 | 22541 | 15323 | 349,121.83 | 348,210.70 |
| 34 | 21278 | 7398 | 6752 | 172,648.06 | 170,993.75 |
| 35 | 64404 | 17643 | 14756 | 355,540.50 | 352,595.58 |
| 36 | 30359 | 12115 | 8333 | 193,740.62 | 192,622.02 |
| 37 | 38486 | 12681 | 12315 | 300,181.35 | 298,390.18 |
| 38 | 40396 | 15756 | 11931 | 295,398.25 | 294,302.83 |
| 39 | 12221 | 4718 | 4709 | 128,049.20 | 127,205.55 |
| 40 | 46722 | 14047 | 12920 | 323,358.28 | 320,731.05 |
| 41 | 51577 | 15101 | 13018 | 305,100.13 | 303,804.42 |
| 42 | 11040 | 4411 | 4346 | 105,359.97 | 104,617.20 |
| 43 | 53560 | 14425 | 12696 | 303,916.80 | 301,749.97 |
| 44 | 67373 | 19455 | 16661 | 382,428.68 | 381,343.23 |
| 45 | 11752 | 4714 | 4598 | 113,957.98 | 112,910.00 |
| 46 | 49423 | 18834 | 14743 | 327,283.80 | 324,430.80 |
| 47 | 61632 | 22136 | 16623 | 386,390.92 | 385,332.95 |
| 48 | 13848 | 5774 | 5638 | 132,226.65 | 131,511.77 |
| 49 | 54957 | 15212 | 13516 | 336,022.03 | 333,503.20 |
| 50 | 80148 | 22294 | 18459 | 425,777.61 | 424,525.95 |

### Reproduce saved-evidence analysis and review

```sh
MPLCONFIGDIR=/private/tmp/md3-mpl /Users/prajwalhk/miniconda3/envs/ridehailing-phd/bin/python -B results_v2/publication/research_progress_review_2026_11_29/scripts/build_review.py
```

This rebuilds the report from saved aggregates without training, simulation or protected-data access. Existing analysis provenance and scripts remain authoritative for the earlier ledger aggregation. Do not relaunch the completed training command below as part of reporting.

## Historical execution and incident record

This run implements `MULTIPASS_TRAINING_EXPOSURE_V1`. The [accepted research context](RESEARCH_CONTEXT.md) and [50-window schedule](episode_schedule.csv) remain authoritative. Earlier `blocker.json`, `status.json` and resource-planning records are preserved historical preflight evidence, not live status.

## Execution and recovery

The authoritative source is `models/pricing_dqn/md3_distance_two_episode_seed42_v2/latest_episode02_slot16`: Episode 2 / slot 16, 256 pricing updates, epsilon 0.875, 32 federation rounds. Migration is restricted to its exact manifest hash and documented orchestration-source change. Historical checkpoints are not relabeled or overwritten.

Use `launch.json` for the detached PID/session/log, `pid.json` for runner restoration status, and `live_status.json` for the last committed cursor. `completion.json` is emitted only after Episode 50; `continuation_failure.json` records exceptions. `execution.log` contains per-slot output. No external monitoring loop is used. A process lock rejects duplicate execution.

From the repository root, using the existing environment:

```sh
MPLCONFIGDIR=/private/tmp/md3-mpl /Users/prajwalhk/miniconda3/envs/ridehailing-phd/bin/python -B scripts/launch_md3_continuation.py
```

The launcher uses `nohup`, a new process session, null stdin, file-backed stdout/stderr and `caffeinate -i -w PID`. It checks startup once and exits. The same command resumes a stopped process after inspection: it passes `--resume` to the runner, which loads only the published `models/pricing_dqn/md3_episode03_ep50_seed42/recovery.json` generation. It refuses a live recorded PID or held lock. Interrupted staging or corrupt evidence require inspection; never remove those guards to force a resume.

## Preserved scientific contract

The 18-feature network, 23,818 contexts, seven empirical fare-derived masked actions, sensitivity distributions/fallbacks, common references, local popularity and successful-dispatch objective are unchanged. Fleet composition remains 5,000/500 EV. Adam, replay capacity 100,000, eight pricing updates per slot, epsilon schedule and equal-client NONPRIVATE FedAvg are retained. No CNN training or protected evaluation is performed.

Source timestamps remain genuine UTC historical timestamps. Exposure sequence 0–799 is monotonic and separate. Episodes 36–50 revisit source windows 1–15; already observed private memories remain eligible, including later source dates encountered in the first pass. Future/unobserved exposure identities and out-of-window source events are rejected. This is repeated development training, not prospective evaluation of those revisited dates. The original strict prospective hierarchy is unchanged.

## Recovery and evidence

Full runtime checkpoints include local/global models and optimizer states, private memories, replay, exposure identities, RNGs, physical state, metrics and a ledger of passenger-file hashes. Passenger Parquets are written by atomic replacement; the checkpoint's ledger identifies committed files. Files beyond that cursor are uncommitted and deterministically replaced on resume. Every four slots a verified checkpoint is published atomically. Recovery retains current plus previous generation; the previous generation is removed only after successful publication. Episode 10/20/30/40/50 artifacts contain compact model weights only. The source Episode 2 remains untouched.

Initial free-space minimum is 75 GiB. Running reserve is 50 GiB, with additional capacity for the next atomic checkpoint (at least 12 GiB, or 1.5 times the current generation). Allocation above 30 GiB warns only. Capacity planning estimates at least 16.3 GiB for three capacity-sized private-memory generations alone, plus weights, optimizers, replay, runtime and passenger evidence; 30 GiB is not a guaranteed upper bound. A preserved 16 GiB process-memory safety limit remains active.

`slot_metrics.csv` and `episode_metrics.csv` are projections of the committed checkpoint ledger, covering this continuation only. Original Episodes 1–2 remain in the source experiment. Passenger files distinguish repeated exposure from unique historical identity and retain original scientific diagnostics. Movement costs are normalized utility costs, not monetary revenue deductions. Charging departures count completed cycles separately from navigation/admission events.

## Validation and limitations

`continuation_tests.log`: 21 passing focused tests. `current_contract_regressions.log`: three passing original prospective tests with refreshed test-fixture fingerprints. The earlier three stale-source fixture errors remain in `continuation_regressions.log`; historical manifests were not altered. Actual source restore/reset evidence is in `runtime_preflight.json`. Full checkpoint/RNG and cross-episode reset equivalence are recorded in `recovery_validation.json` only on success. No full episode is executed for preflight.

A single-seed development continuation does not establish policy superiority, convergence, independent evaluation or differential privacy. At this historical preflight stage, outcomes and final analysis were pending; the final record above supersedes that status. Inspect completion and failure markers manually; no automatic final-analysis task is launched.

## Reporting correction and safe retry

PID 90581 exited on a NumPy `int64` JSON reporting error after Episode 3 Slot 1 ran in memory. Its 3,164-row passenger partition was uncommitted; no slot metrics or new checkpoint were persisted. The log, markers, configuration and uncommitted partition are preserved in `failed_attempt_90581/`. Resume uses unchanged `exposure_0032` (Episode 2 Slot 16, 256 updates, epsilon 0.875, federation round 32); Episode 3 Slot 1 is replayed from restored RNG and learner state. Archived rows are excluded from active evidence.

Strict recursive numeric JSON conversion now covers slot logging, metric projections and atomic markers. Unsupported types and nonfinite values fail explicitly; no blanket string conversion is used. Future exceptions preserve their traceback and set live status to FAILED. Exact pre-fix checkpoint/source hashes authorize only this reporting compatibility transition; scientific source and component verification remain enforced. All 26 bounded tests passed; see `serialization_tests.log` and `serialization_recovery_validation.json`. No simulation was rerun for this repair. New PID/startup state is recorded by the existing detached launcher in `launch.json`.

## Historical DST source incident — stopped at that time

See [incident and recovery evidence](dst_incident/README.md). PID 90943 exited on an invalid raw TLC drop-off civil timestamp; the approved policy requires source review. Recovery is Episode 19 Slot 4 (`exposure_0292`), next Slot 5. Uncommitted Slot 5 evidence is quarantined; failure occurred during Slot 6 ingestion. Sixteen temporal tests pass, but no timestamp correction or exclusion policy has been invented. No relaunch was performed.

## Approved source timestamp exclusion policy (2026-11-27)

The user approved `AUDITED_INVALID_CIVIL_TIMESTAMP_EXCLUSION_V1` as an implementation-level source-data quality decision, not a requirement claimed from either master document. Required historical civil timestamps are strictly resolved; unresolved nonexistent, ambiguous or unmappable values exclude the source row before request creation. No timestamp shifting, fabricated duration, or raw-data mutation occurs. Generated simulation timestamps retain fail-closed UTC validation. Legacy ingestion remains strict unless the explicit policy is enabled.

Timestamp-only preflight scanned 1,326,061 unique source rows in the remaining approved window union. Two invalid source records (3000000585682 and 3000000585784) both occur in Episode 19 Slot 6; each appears once in the remaining schedule. Both reasons are NONEXISTENT_DROPOFF_CIVIL_TIME. No protected evaluation records were read. The failing slot reconciles 1,777 raw rows = 1,746 eligible + 29 existing invalid-trip exclusions + 2 civil-time exclusions. Slot 5 remains 2,256 = 2,212 eligible + 44 existing exclusions. Timestamp exclusions take precedence, so overlapping invalid-fare/duration reasons cannot double-count a row. The 1,326,059 timestamp-resolved preflight rows are not claimed to all satisfy the other eligibility filters.

Source identities, original timestamps, affected fields, reasons, dataset SHA256 and policy version are recorded in `civil_time_policy/unique_invalid_sources.json`; `excluded_exposures.json` adds episode/slot/exposure identities. Runtime `exclusions/episodeNN_slotNN.json` records the same fields and denominator counts, with hashes in the full checkpoint evidence ledger. Repeated exposures retain one source identity and distinct exposure identities. Invalid source records never become requests or passenger contributions; proactive zero-request pricing contexts retain their existing replay semantics.

The prior verification of 260 committed partitions / 697,272 requests is reused: all timestamps were resolvable, so the policy preserves those requests. The newly identified March records are outside the frozen January–February sensitivity calibration; calibration artifacts remain unchanged. No model, pricing, reward, utility, FedAvg or resource settings changed.

Recovery remains `exposure_0292`, Episode 19 Slot 4, 2,336 updates, epsilon 0.1, next Slot 5. Its component hashes verify. Archived uncommitted Slot 5 evidence stays outside the active evidence directory. Checkpoint compatibility permits only the exact pre-policy manifest and approved runner/checkpoint-source transition; future checkpoints fingerprint both the policy and ingestion implementation and policy manifest. Existing full-state/RNG restoration is unchanged. Forty-three focused/regression tests passed, including the existing 16 temporal tests. See `civil_time_policy/tests.log`, `actual_ingestion_validation.json` and `recovery.json`. The original blocked incident and raw source evidence are retained.
