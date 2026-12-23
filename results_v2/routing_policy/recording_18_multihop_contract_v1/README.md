# Recording 18 confirmed multi-hop membership and pending conventions

**Membership CONFIRMED. Static validation PASS. Complete experimental conventions NOT_APPROVED. First 36D training run NOT_READY.** No training, inference, physical simulation, privacy experiment, development-data decoding or protected-label access occurred.

## Exact ordered membership

These are the original proposal arrays, unchanged and bound to the strict configurable builders. Their feature dimensions are 18/36/54, never historical 50/98.

- **18D / 9 positions:** R01, R02, R03, R04, R05, R06, R07, R08, R09.
- **36D / 18 positions:** R01, R02, R03, R04, R05, R06, R07, R08, R09, R12, R14, R18, R25, R23, R21, R17, R10, R13.
- **54D / 27 positions:** R01, R02, R03, R04, R05, R06, R07, R08, R09, R12, R14, R18, R25, R23, R21, R17, R10, R13, R29, R32, R38, R49, R46, R43, R37, R26, R36.

```text
18D ordered (dr,dc): [[0, 0], [-1, 0], [-1, 1], [0, 1], [1, 1], [1, 0], [1, -1], [0, -1], [-1, -1]]
36D ordered (dr,dc): [[0, 0], [-1, 0], [-1, 1], [0, 1], [1, 1], [1, 0], [1, -1], [0, -1], [-1, -1], [-2, 0], [-2, 2], [0, 2], [2, 2], [2, 0], [2, -2], [0, -2], [-2, -2], [-2, 1]]
54D ordered (dr,dc): [[0, 0], [-1, 0], [-1, 1], [0, 1], [1, 1], [1, 0], [1, -1], [0, -1], [-1, -1], [-2, 0], [-2, 2], [0, 2], [2, 2], [2, 0], [2, -2], [0, -2], [-2, -2], [-2, 1], [-3, 0], [-3, 3], [0, 3], [3, 3], [3, 0], [3, -3], [0, -3], [-3, -3], [-1, 3]]
```

Rows increase south; columns east. GridID translation uses the existing 142-grid raster lookup, never GridID arithmetic. See [coordinate and feature indices](ordered_offsets.csv) and [complete versioned contract](scientific_contract.json). Each position contributes raw mean USD followed by raw population SD USD (ddof=0), normalized in that same order. No private Pmin/client identifier enters public inputs. Architectures are input → 128 ReLU → 64 ReLU → 9 logits; parameter counts 11,273 / 13,577 / 15,881 are arithmetic specifications, not instantiated models.

## Three distinct domains

1. **Observations:** exactly the selected 9/18/27 positions. Missing positions retain their feature slots and explicit masks.
2. **Teacher destinations:** this contract **proposes** using those same selected positions as expanded utility candidates. Membership confirmation does not alone approve teacher expansion. It changes learning labels as well as inputs.
3. **Executable actions:** always nine immediate relative moves including STAY, with invalid/unsupported moves masked. A farther selected destination is reached through a graph path; the emitted label is only its first action, never a jump.

## Proposed conventions requiring explicit approval

The [decision register](decision_register.csv) separates confirmed membership from pending rules. The proposed convention bundle preserves north-first indexing; chooses the **first eligible maximum raw U1 in the explicit destination order**; maps the chosen target through the historical fewest-edge/lexicographic graph path; requires causal prices at target AND first hop; and preserves boundary/missing masks. Exact utility comparisons are unquantized, with no rounding/tolerance ties. Intermediate path cells must exist and may be outside the represented observation set. No support-driven rerouting is introduced.

**Tie distinction:** equal paths to one target use shortest-edge/lexicographic path order. Equal utility between different targets uses first maximum in the ordered membership list. The earlier multi-hop proposal used shortest-path/lexicographic priority between equal-utility targets, so this is a separately versioned proposed convention. The unchanged historical `APPROVED_ACTION_SUPPORT_V1` fingerprint includes that older target tie as well as mask rules. This contract cites it as a source; it does **not** claim full fingerprint equivalence or modify the historical implementation.

For example, equally useful R14 and R13 choose R14 under first-maximum membership order, but R13 under the historical cross-target path-priority tie. Both paths remain physically valid. The focused fixture verifies the resulting NE versus N first actions.

Private raw utility remains `U1 = 0.5 × erfc((Pmin − mean)/(sqrt(2) × max(population_SD, 1e−6)))`. E7's raw floating-point calculation is reused. Zero SD uses the existing safeguard; normalized inputs never determine utility. Target U1 and immediately achieved first-hop U1 remain separate diagnostic fields. Utility is modeled preference satisfaction, not observed satisfaction or a performance result.

## Validation evidence

- [All-origin validation](all_origin_validation.json): **142 origins × 3 dimensions = 426 layouts**, plus **1,278** independent formula/first-maximum fixture decisions. Ordered features, independent graph connectivity, physical first-hop reachability and each separate mask pass.
- [January source verification](january_source_validation.json): all **192,000 saved client-slot rows** exactly match one-hop raw features, normalized states, masks, grids, raw utilities, labels and selected/next grid evidence. Saved preference assignments match seed42 and 500/250/250 clients with Pmin = Pbase × 0.5/1/1.5. Array hashes match E7's saved source manifest. Historical memories and labels are not rewritten or regenerated as datasets.
- The January evidence has **1,754 unique timestamp-origin contexts** and **4,801 actually present context/preference combinations**. Each higher-hop calculation is a static diagnostic on this same source population; no replacement training memory/label artifact is produced. Snapshot decisions span January6–17, and all observation cutoffs are no later than decisions. February evaluation metadata is referenced only; its data are not decoded.

| Hop | Proposed action differs from saved one-hop (of192,000) | First-max vs old target-tie action changes | First-max vs old target-tie destination changes | Normalized scalar features >1 |
|---|---:|---:|---:|---:|
| 1 | 0 | 0 | 0 | 0 |
| 2 | 36,517 | 129 | 129 | 7 |
| 3 | 46,302 | 257 | 282 | 8 |

These counts quantify convention/teacher-scope effects, not accuracy or improvement. The first-max versus old-tie comparison holds each selected membership set fixed; the one-hop comparison also changes the candidate destinations. Range counts use unique context scalar features, not client-weighted records. Existing January scales `[145.0, 166.36326585217066]` are reused unchanged; finite exceedances are retained, not clipped. No new fit or alternate normalization was chosen.

[Aggregate utility checks](january_utility_summary.csv) are public diagnostic evidence. [Restricted utility examples](restricted_utility_examples.csv) include private threshold values for bounded validation only (file mode0600; directory0700); they are not platform/network inputs. Each CSV row is a diagnostic, not a new historical or training label record.

## 36D experiment preparation and checkpoint compatibility

[Prepared configuration](experiment_36d_config.json) reuses E7's NONPRIVATE, seed42, 1,000 clients, batch64, Adam0.001, one local update/client/round, persistent local moments, equal-client FedAvg, and exactly500 rounds. Expected accounting remains500,000 local updates /32,000,000 presentations. Source record identities, chronological memories, preference assignment and per-client sampling protocol are preserved. Higher-hop states and labels are **not** yet materialized. The intended 7,384 development contexts are source-bound by metadata; utilities/responses would need the approved expanded-candidate evaluator.

Resource guards remain E7's: minimum free disk5GiB, maximum RSS6GiB, output4GiB, worker time86,400s. Future initialization must be fresh and dimension-specific; no E7 weights can serve as 36D weights. No launch command or executable worker is supplied.

Static checkpoint metadata binds the complete new contract, ordered offsets, dimension, path/tie rules, source memory/prices and normalization. Tests reject E7/18D metadata and mismatches. **Actual 36D learner checkpoint/resume is not yet validated:** E7's existing model, compiled step, training input checks and logits are hard-coded18D. A separate dimension-aware learner/memory/evaluation adapter and bounded recovery pilot are required after approval. Historical E7 code remains untouched.

The new scientific fingerprint is `6b50a880cc40ac674bbe16aecb715329163efe4d065dc2c7d5973b7a1c3f456a`. Membership is fixed; an explicit later approval must create an approved contract identity rather than toggle a flag inside this pending static version.

## Preservation, tests and next step

See [tests](tests.json), [test log](tests.log), [provenance](provenance.json), and [final validation](final_validation.json). Existing E1/E4/E7, seed replication checkpoints, old geometry/source artifacts, master documents, approved support code, pricing DQN and integrated MD3 are preserved. Existing 57 focused/broader tests run without model construction or optimizer updates. Files added for this task are `src/routing_study/multihop_contract.py`, `tests/test_recording18_multihop_contract.py`, `scripts/validate_recording18_contract.py`, and this versioned evidence directory; existing builder implementations are reused unchanged.

Remaining qualifications: directional asymmetry is intentional membership; historical raster lineage includes Jan–Mar; causal completed-trip fare availability remains a research assumption; master left-first versus historical north-first discrepancy and the previously reported5,720 affected historical labels are preserved. No useful learning convergence or higher-hop utility improvement has been demonstrated by this static task.

**Next:** explicitly approve the complete teacher-scope/path/tie/mask/normalization bundle in the decision register. Then implement and validate the separate 36D E7-protocol adapter and recovery/evaluation paths before requesting a training launch. This contract cannot start training.

Reproduce in a fresh identical checkout/output directory with `PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=/private/tmp/recording18_geometry_mpl /Users/prajwalhk/miniconda3/envs/ridehailing-phd/bin/python scripts/validate_recording18_contract.py`. The script refuses to overwrite an existing contract directory. The `--finish` option only reruns bounded static tests/documentation/preservation checks on existing evidence.
