# MD3 conditional passenger-sensitivity validation

**Outcome: CONFIRMED WEATHER-CLUSTER CONSTRUCTION DEFECT.** Saved draws reproduce the pools actually selected, but the implementation does not construct the intended weather-cluster pools. This blocks declaring the full conditional contract faithful. No sampler, calibration, pricing, model, checkpoint or historical result was changed. No training, simulation, inference or historical-request resampling occurred.

## Identity and population

The authoritative baseline is the completed [50-episode MD3 experiment](../../pricing_dqn/2026-11-26_md3_episode03_ep50_continuation/README.md), not the historical13D/V3 sampler. Its `OBSERVED_OD_DISTANCE_PRICING_V1` contract uses `JAN_FEB_OBSERVED_TRIP_DISTANCE_EMPIRICAL_V1`. The governing combined master requires empirical/generated validation; [December reconciliation](../../publication/december_master_reconciliation/README.md) supplies the version distinction.

All **800 committed passenger partition hashes and counts** were checked against the saved index. The analysis covers **2,067,097 draws**: **1,587,535 distance-supported trip-proxy draws** and **479,562 explicit outside-distance-support weighted-bin fallback draws**. Calibration contains **4,519,480 positive finite January–February trip proxies**, selected with Parquet predicates before analysis. No March17–31 records were accessed. The source file fingerprint is `5eddccd2599ed801997f9b448d2f734864b24530bca9a44d492611c84200831f`, matching the frozen methodology contract.

Distance categories are [0,2),[2,5),[5,10),[10,20),[20,45),[45,75]. Trip calibration additionally requires 1.5≤km<75 and |relative price deviation|≥0.05. Exactly75 belongs to the final runtime category but is outside empirical calibration; below1.5 or above75 uses the explicit fallback. No boundary is silently clipped. Time groups are local New York T1<04:00,T2<06:00,T3<16:00,T4 thereafter.

The empirical unit is a **positive trip-level proxy observation**, not observed willingness to pay. Sampling is uniform over observations, so an exact epsilon atom has probability equal to its multiplicity divided by pool N. The fallback is separately labelled: positive0.5-km bin estimates weighted by original request counts. The two estimands are never pooled for distribution tests. The recorded5000-observation selection requirement is existing sampler policy, not a new statistical adequacy threshold.

## Confirmed implementation defect

[Sampler source](../../../src/pricing/distance_pricing.py), line51, builds clusters with:

```python
zip(d.weather_code, d.T)
```

In pandas `d.T` is the transposed DataFrame; iterating it yields original row-index labels, not the values of column `"T"`. Integer index labels do not match `(weather_code, "T1")` mapping keys. All constructed cluster labels are empty. Raw-weather and time/distance pools still exist, so runtime falls through rather than raising.

The source hash matches the frozen continuation configuration. A focused test executes the **actual parsed source expression** on a two-row fixture: actual labels are `['', '']`, whereas explicit column access yields `['T1_G1', '']`. This is direct mechanism evidence, not a speculative distribution-fit diagnosis.

**35 observed conditional groups /109,825 draws** selected a different pool than the intended supported-cluster-first rule: approximately **5.31% of all draws /6.92% of distance-supported draws**. These are T1 contexts in the first five distance categories. Existing raw-weather pools or T1 pooled distributions were selected instead. Unsupported/small intended clusters are not counted as defects merely because fallback is used.

The initial intended-rule comparison is retained under [intended_rule_diagnostic](intended_rule_diagnostic/README.md). Its mismatches must not be interpreted as invalid draws from the pools actually used. Main tables use the exact executed selection. `intended_selected_pool` and `cluster_rule_discrepancy` expose the distinction.

## Distribution comparisons

- [Group inventory](conditional_group_inventory.csv): **241 observed keys**, plus **90 calibration weather/time/distance cells with no generated evidence**. No arbitrary generated-N cutoff suppresses sparse groups.
- [Exact summary comparison](empirical_generated_comparison.csv): counts, population SD, mean, P10/P25/P50/P75/P90, extrema, full-atom ECDF discrepancy and proposed envelope.
- [PMF comparison](pmf_deviation_summary.csv): calibration-derived quantile bins, empirical probability, generated count/probability and signed difference. Bins retain ties; degenerate bins are not forced to equal probability.
- [Support/fallback](support_and_fallback_report.csv): selected pool, raw-weather-specific support, tail proportions, atom membership and intended-rule discrepancy.
- [ECDF plotting data](ecdf_plot_data.csv): a compact subset of exact ECDF points. Statistics use all atoms; plots do not pretend to display every atom.

All generated values are finite and positive. **Zero selected-pool nonmembers and zero out-of-support draws** were found. Decimal CSV round-trip differences are matched within `1e-12 × max(1,|epsilon|)` for atom membership/ECDF only; original recorded values are retained for moments. Maximum round-trip differences are reported. All empirical and generated binned probabilities normalize. No new truncation, parametric fit, extrapolated tail or validation-fitted boundary was introduced.

No approved quantitative adequacy threshold was found in the inspected contract/reconciliation. We therefore report, but do not approve, the simultaneous DKW reference envelope

`δ_g = sqrt(log(2G/0.05)/(2n_g)), G=241`.

It treats each pool as fixed and draws as conditionally IID. The family-wise5% choice is a **proposal**, not a research pass/fail policy. PRNG state continuation and repeated training exposures do not establish independent held-out validation. Comparison with the sampler’s own calibration checks implementation fidelity, not external realism.

**240/241 groups fall within this proposed envelope.** The exception is `d2_w1_T3_trip` (5–10km, weather1,T3): n=24,210, pool N=283,083, ECDF discrepancy0.014237 versus envelope0.013764; empirical/generated means2.473409/2.521578. This small exceedance alone is not a proven RNG defect or authority to alter the distribution. The cluster-construction defect is the primary correctness blocker and further speculative investigation stops here.

Generated group sizes range1–195,835;35 groups have fewer than30 draws. These are reported, not automatically rejected. The largest ECDF discrepancy0.956475 is a one-draw fallback group, for which the proposed envelope exceeds1 and is uninformative. Large extrema/tail differences in such groups cannot establish truncation. Ninety unobserved calibration cells remain unevaluated. Current outputs contain no independent validation population: **independent validation N=0**.

![Largest observed group](figures/group_1.png)

![Largest ECDF discrepancy, sparse diagnostic](figures/group_2.png)

The second figure deliberately illustrates a sparse diagnostic, not a substantive adequacy failure. [Figure manifest](figure_source_manifest.json) identifies source tables and group selections.

## Acceptance implications

[Acceptance evidence](acceptance_implications.csv) uses only recorded passenger values, grouped by distance/weather/time and actual pool. It reports raw/bounded ceiling summaries, rejection margins (`offer − bounded ceiling`), acceptance, assignment and floor effects. All recorded ceilings and decisions match:

`P_raw = P_base + (P_base/epsilon) × (L−L_base)/L_base`

`P_bounded = max(P_raw, observed minimum)` within the six categories; above75 raw is retained. USD and kilometre units, Pbase22.354198442390455 and Lbase4.616983790655043 are unchanged.

Totals reconcile to **700,490 accepted, 1,366,607 rejected and 556,115 assigned**. Floors increased **68,355 ceilings**, changing **zero acceptance decisions**. The2–5km group has63,624 acceptances among764,286 exposures (8.3246%). These are training exposures, not independent people or a causal sampler-effect estimate.

Correcting cluster selection would change which empirical pool supplies some draws. **The resulting acceptance/revenue change is not identified by these saved data.** No counterfactual draws or simulation were generated. High rejection does not by itself establish sampler failure, nor does acceptance reconciliation validate the defective cluster selection.

## RNG, tests and preservation

Runtime seed42 initializes primary/fallback samplers with seed43 using NumPy default_rng/PCG64. Episode continuation preserves the provider object; checkpoints serialize/restore both sampler RNG states. A small index-only fixture validates state restoration; historical draw streams were not resampled and full checkpoint replay was not rerun. Existing exact-recovery evidence remains historical evidence.

[Provenance](provenance.json) records calibration/source hashes, committed partition-index fingerprint, counts, RNG scope and **747 passing consistency checks**. These include reconstruction of the executed selection, support membership, identities, normalization and acceptance. Passing them does **not** mean intended cluster fidelity passes. [Focused tests](tests.log) additionally exercise the actual faulty source expression, PMF counts, figure/table identities, unchanged hashes and README links. [Package checks](package_validation.json) record figure/table hashes and preservation.

Only this new evidence directory was written. Scientific code and prior results are preserved. The old binned sampler appears solely as the explicitly executed MD3 fallback, not as a substitute main calibration. Group definitions/reference values retain development-informed selection, environmental weather remains retrospective for passenger conditioning, and120-minute decision-weather availability remains an assumption.

## Decision and one next task

**Intended weather-cluster contract: FAILED. Selected-pool resampling: support-consistent, with one descriptive statistical flag. Independent empirical realism: NOT TESTED.** No statistical threshold is silently frozen and no new family/tail rule is proposed.

**Next single task:** authorize a minimal, versioned correction of cluster construction to explicit time-column access, with focused cluster-first/fallback selection tests and compatibility safeguards. Preserve these historical50-episode results and do not relabel their checkpoint as having used the corrected distribution. Stop before any retraining or counterfactual simulation; those require separate authorization. Scientific approval of adequacy criteria, empirical-tail policy and the trip-proxy estimand remains separate from fixing this demonstrated code defect.
