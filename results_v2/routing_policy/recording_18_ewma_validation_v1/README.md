# Recording 18: decision reconciliation and Eq5/Eq6 reference validation

**Complete: bounded reference validation. Integrated MD3 and historical routing experiments are unchanged.** The actual six-decision DOCX is present and directly verified. [Read the versioned correction/addendum](decision_reconciliation.md).

## Existing functionality reused

`src/simulation/research_observability.py::ewma_reference` already supplies an independent scalar implementation; `src/simulation/master_od_contract.py::ewma` implements the master recurrence used by `MasterOperationalGridState`. The new [standalone audit boundary](../../../src/routing_study/ewma_validation.py) delegates to the existing scalar helper. It adds explicit finite coefficients/measurements, successful-outcome/reward and UTC slot checks, duplicate rejection, sample/revenue outputs and a zero-dispatch flag. It is not imported by an integrated runtime.

For successful offered prices p:

- mean_sample = sum(p)/N; mu_new = alpha*mean_sample + (1-alpha)*mu_previous.
- deviation_sample = mean(abs(p-mu_previous)); sigma_new = beta*deviation_sample + (1-beta)*sigma_previous.
- N=0: retain both estimates, report null samples and zero_dispatch=true. This proposed implementation convention is not specified by the journal.

All prices, means and deviations are USD; sigma is absolute deviation, not variance or population SD. Alpha=beta=0.1 is a proposed experimental setting only. The actual saved integrated run used0.3/0.3 and was compared with those exact coefficients. Analytical endpoint tests allow[0,1]; the integrated configuration's existing(0,1] domain is preserved.

## Tests

**41 tests passed, zero failures/errors.** [Focused tests](../../../tests/test_recording18_ewma_validation.py), [test results](test_results.json), [full bounded log](tests.log). Coverage: hand arithmetic, multiple destinations, rejected/unmatched exclusion, no-dispatch denominator, zero deviation, finite values/overflow, coefficient boundaries, previous-mean and sequential updates, repeatability/input/RNG preservation, UTC/DST and future-data rejection, reward consistency and historical population-SD behavior. No optimizer, model inference or simulation rollout was executed.

## One genuine saved-slot comparison

Fixed selection: corrected-MD3 Episode1 Slot1,2026-03-01 05:00-05:30 UTC (00:00-00:30 New York). Final committed passenger records and actual pre/post grid state suffice; no taxi history was regenerated.

- Source population: 4,493 rows = 4,434 eligible + 59 excluded.
- Eligible outcomes: 919 successful assignments; 3,272 rejected; 243 accepted-unmatched.
- Successful-dispatch revenue: $21,306.70; use recorded offered prices, never original TLC `observed_fare`.
- All142 grids compared: 57 with successes and 85 zero-dispatch carry-forward cases.
- Maximum absolute discrepancies: mean 7.11e-15 USD; deviation 1.78e-15 USD, within1e-12 relative/absolute tolerance.
- Example grid46: N=258, revenue=$5637.933333, prior mean=17.447426937, prior deviation=11.638686977, sample mean=21.852454780, sample previous-mean deviation=6.591330947, updated mean=18.768935290, updated deviation=10.124480168 USD.

[All142 grid calculations](saved_evidence_comparison.csv) and [source/reconciliation details](saved_evidence_validation.json). The original eligible passenger partition and public diagnostic payload are hash-bound to the same saved scientific checkpoint receipt. The early full checkpoint was subject to rolling retention; no weights were loaded or restoration claimed. Request-event timestamps and final slot outcomes establish the slot boundary; the export lacks separate exact per-passenger dispatch timestamps and assigned vehicle IDs, so no missing event histories are inferred. This validates one slot, not a new fleet or charging experiment.

## Preserved scope and remaining dependency

[Contract](eq05_eq06_contract.json), [source provenance](provenance.json), [validation](validation.json), [reproduction script](../../../scripts/validate_recording18_ewma.py). Historical population-SD features, teacher labels/masks/ties, E1/E4/E7, seed42/43 results, the negative learning-rate run, integrated EWMA parameters, models and scientific documents are unchanged. No protected March labels were accessed. Charging-Z/DP is not implemented.

Next single task: obtain explicit approval of the ordered higher-hop geometry, dimensions, action/tie conventions, first-hop path and boundary/support rules in the existing decision sheet; only then implement separately versioned static geometry/teacher builders. Do not repeat the completed learning-rate experiment.

Reproduce with `PYTHONDONTWRITEBYTECODE=1 TF_CPP_MIN_LOG_LEVEL=3 /Users/prajwalhk/miniconda3/envs/ridehailing-phd/bin/python scripts/validate_recording18_ewma.py` from the repository root. Only this versioned evidence directory is written by the validator.
