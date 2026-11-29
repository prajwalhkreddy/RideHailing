# Latest Methodology Review — Revised Pricing

Empirical analysis only. No revised sampler, action mask, DQN state, dispatch rule, training or simulation has been activated. Master Document 3 is a targeted amendment; Master Document 1's OD/FedAvg architecture remains intact.

## Executive findings

January–February contains **6,810,587 already-cleaned source trips**. The preserved 1.5 ≤ distance <75 km scope contains **5,457,435**. The inclusive 5% fare-denominator rule retains **5,176,440 finite signed ratios**: **4,519,480 positive**, **656,960 negative**, zero exact-zero ratios. Negative observations remain in evidence; no absolute-value transform is applied. The six proposed distance categories are analytical proposals, not frozen runtime partitions.

Empirical probabilities have the lowest March1–15 within-support common-bin log loss in **all six categories**. Neither fitted alternative provides a reason to replace them. Positive support is not universally [0.2,8]; upper endpoints range from 11.22 to 271.65. Three positive development observations exceed their corresponding training support (one below and two above); no bounds are expanded from validation.

The preserved run still has **68,845 requests, 18,218 accepted, 50,627 rejected, 14,834 assigned, 3,384 accepted-unmatched and USD326,987.196945 successful-dispatch revenue**. Both episodes occurred March1, 00:00–16:00 New York time, not two independent days. Three recorded requests exceed75km; bounded diagnostics evaluate68,842 requests and explicitly leave those three unresolved.

## Amendment authority and decisions

[Full amendment matrix](tables/amendment_matrix.csv) distinguishes the previous methodology, source requirement, reuse, evidence, implementation and open decision.

**Confirmed analytical direction:** distance-specific trip sensitivity; empirical frequencies; candidate family comparison; distance-related fare feasibility; local/global popularity; joint passenger/driver response. **Suggested alternatives:** percentile bounds, Zipf frequency-rank interpretation, popularity as feature versus external rule, revised state inputs, two-sided ceiling. **Illustrations, not approved constants:** 0.2–8 support, particular mean/SD, six category endpoints, 0.001/0.005 thresholds, {0.85,…,1.15} factors, rupee examples, margin inequality. Existing successful-dispatch reward remains unchanged. No legal/statutory NYC fare bound is inferred from observed fares.

Sources: [Master Document 1](../../../notebooks/plan/masterdocument/MASTER%20DOCUMENT1.docx), [Master Document 3](../../../notebooks/plan/masterdocument/MASTER%20DOCUMENT3.docx). Complete document text, including tables and equations, was read; no claim of independently verified recording content or page rendering is made. Document3 §16 has eight inventory items; six are presently supported, while convergence and revised-policy revenue remain pending.

## Population, references and exclusions

Calibration: January1 inclusive to March1 exclusive. Development: March1 inclusive to March16 exclusive. March16 itself and March17–31 are not analysis inputs. Original-run counterfactuals use only the saved March1 two-episode CSV. January OD support remains unchanged.

Pbase = **22.354198442390455 USD**, Lbase = **4.616983790655043 km**, exactly matching the active V3/common-reference contract. [Original numerical provenance](../../../results/analysis/2026-11-13_pricing_v2_freeze_design/V2_NUMERICAL_FREEZE.md) defines Pbase as the request-weighted mean on the earlier [1,75)km population (7,946,921 trips), and Lbase as an interpolated fare-curve crossing. They are not January–February re-estimates. Fixed grouping definitions also have earlier development lineage. Consequently the validation is chronological conditional on these inherited project assumptions, **not fully independent model-selection evidence**. The current [1.5,75)km mean must not be substituted silently.

TLC `trip_distance` is miles, multiplied by1.609344. `fare` comes from TLC `fare_amount` USD, not total charges/tips/tolls/taxes. The source already excluded nonpositive fares/distances and distances above100miles; zero source-invalid observations here does not establish zero exclusions from raw TLC data.

$$
\epsilon_i=\frac{(L_i-L_{base})/L_{base}}{(P_i-P_{base})/P_{base}}
$$

Primary trip-level analysis preserves `abs(r_P)>=0.05` (USD1.1177099221195228 deviation), finite ratios and [1.5,75)km eligibility. This **trip-level rule is different from the current binned estimator's exact-zero-denominator rule**; it is not retroactively applied to the current sampler. Exact-zero fare denominators are undefined, never filled. Signed values are reported; fitted/sampling candidates use strictly positive values. No cap, clipping, winsorization or absolute-value conversion is imposed.

| category | source_N | eligible_trip_N | valid_signed_N | positive_N | negative_N |
| --- | --- | --- | --- | --- | --- |
| ABOVE_75_KM | 1151 | 0 | 0 | 0 | 0 |
| [0,2) | 2127394 | 775393 | 767815 | 744983 | 22832 |
| [2,5) | 2588621 | 2588621 | 2464719 | 2109133 | 355586 |
| [5,10) | 1066529 | 1066529 | 924182 | 655959 | 268223 |
| [10,20) | 686431 | 686431 | 679490 | 671871 | 7619 |
| [20,45) | 332049 | 332049 | 331869 | 329351 | 2518 |
| [45,75] | 8412 | 8412 | 8365 | 8183 | 182 |


[Reconciliation](tables/population_reconciliation.csv) uses disjoint sequential exclusion counts. [Denominator diagnostic](tables/denominator_diagnostic.csv) changes only5% to exact-zero exclusion; signed SDs rise, e.g. [2,5) from1.2323 to21.0562 and [5,10) from3.6654 to41.0945. This supports documenting denominator sensitivity, not automatically replacing the threshold. There are1,352,001 calibration trips below1.5km and1,151 above75km. Proposed categories are left-closed/right-open except [45,75]; exact75 remains excluded by the preserved eligibility rule (observed exact75 count is zero).

## Actual distributions and sampling recommendation

| category | N | mean | population_SD | median | minimum | maximum | fraction_above_8 | fraction_below_02 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [0,2) | 744983 | 1.34707 | 0.951902 | 1.10118 | 0.581976 | 13.1356 | 0.00463098 | 0 |
| [2,5) | 2109133 | 1.11153 | 0.946123 | 0.92451 | 8.16332e-05 | 11.2206 | 0.00293817 | 0.047941 |
| [5,10) | 655959 | 2.62153 | 2.48345 | 1.85223 | 0.0189027 | 22.8482 | 0.0436613 | 0.025218 |
| [10,20) | 671871 | 3.34069 | 2.46247 | 2.90678 | 0.0547005 | 64.8164 | 0.0345126 | 2.38141e-05 |
| [20,45) | 329351 | 2.7748 | 2.32952 | 2.49477 | 0.0913622 | 168.184 | 0.00647334 | 1.21451e-05 |
| [45,75] | 8183 | 5.13405 | 17.2168 | 2.21913 | 0.146453 | 271.645 | 0.0593914 | 0.000122205 |


[All quantiles and skewness](tables/elasticity_statistics.csv), [signed histogram](tables/signed_histogram.csv), [positive support](tables/positive_support.csv). Signed histogram bins include negative underflow, sixteen0.5 intervals over[0,8), and[8,+∞) overflow; probabilities sum to1 over valid signed ratios. Zero, if observed, belongs to[0,.5) but is excluded from positive sampling.

![Signed counts](figures/01_elasticity_counts.png)
![Percentage distributions](figures/01b_elasticity_percent.png)
![Binned empirical CDF](figures/01c_empirical_cdf.png)

For positive fits, each category uses its Jan–Feb empirical minimum/maximum as finite support, intersected with0.5-wide edges up to8 and one explicit[8,max] tail bin. Last edge inclusive. All three model types use the same bins and positive observations. The broad overflow bin preserves total tail mass but does **not** validate tail shape. Bin likelihood is multinomial cross-entropy per observation, not continuous density likelihood. No incompatible AIC/BIC or KS/AD p-values are reported.

Exponential rateλ minimizes common-bin negative log likelihood on finite observed support. λ=0 is the uniform limit. Zipf α uses either ascending elasticity-bin order or training-only descending observed-frequency rank (ties stable by elasticity-bin index); the latter permutation is fixed for validation. Rates are numerically optimized over[0,100], shapes over[0,20], with zero boundaries evaluated; all optima are interior. These are optimizer search bounds, not sampling truncations. [Parameters and diagnostics](tables/fit_comparison.csv) and [explicit rank/bin maps](tables/fit_bin_probabilities.csv) retain exact values.

| category | empirical | truncated_exponential | zipf_elasticity_order | zipf_training_frequency_rank |
| --- | --- | --- | --- | --- |
| [0,2) | 1.15269 | 1.40337 | 1.6529 | 1.20344 |
| [2,5) | 1.47187 | 1.73631 | 1.99424 | 1.54011 |
| [5,10) | 2.52271 | 2.53125 | 2.60255 | 2.57353 |
| [10,20) | 2.27631 | 2.72644 | 2.80458 | 2.3966 |
| [20,45) | 1.69505 | 2.61202 | 2.78239 | 1.77009 |
| [45,75] | 1.95533 | 2.59966 | 2.78698 | 2.13795 |


![Exponential fits](figures/02_exponential_fit.png)
![Zipf bin probabilities](figures/03_zipf_fit.png)
![Zipf rank frequencies](figures/03b_zipf_rank_frequency.png)

Recommendation: **distance-conditioned empirical observed-value resampling**, retaining frequencies, subject to approval of conditioning/sign/support. If implemented hierarchically, select a bin using empirical probability and draw uniformly among its recorded observations (duplicates retained); never use rank as elasticity or invent uniform numeric values inside a bin. This reproduces direct empirical sampling. Parametric bin-mass alternatives would require an explicit within-bin convention; empirical conditional resampling is the conservative comparison convention, not a validated parametric tail generator.

Development log loss in the table conditions on training support. Full-support log loss is infinite in the three categories with unseen tails. Empirical zero-probability bins are not smoothed. No model is made artificially finite by clipping validation. Retain those three exceptions and require an approved prospective support-escape policy before deployment.

[Weather/time cross-support](tables/weather_time_distance_support.csv) and [fallback summary](tables/weather_fallback_summary.csv) retain existing raw codes/T1–T4 and time-specific group mapping. Existing ordering is group → RAW code only forT1 → time pooled → pooled; the diagnostic applies the existing5,000-request criterion **within each distance category**, using only positive calibration counts. No cross-distance borrowing is silently introduced; insufficient pools are unsupported. Exact conditional distribution quality must be verified before activating this candidate cross-product. Temperature/wind alignment and assumed decision-time weather availability remain unresolved; no new thresholds are introduced.

## Fare boundaries and seven-action feasibility

Boundaries use all positive valid source fares in each proposed distance category, including distances below1.5km, rather than censoring them through elasticity eligibility. Calibration only; no validation-derived bounds. Raw min/max expose outliers. P1/P99 is a comparison, not an approved replacement.

| category | minimum | maximum | P01 | P99 |
| --- | --- | --- | --- | --- |
| [0,2) | 0.01 | 1000.03 | 3.7 | 43 |
| [2,5) | 0.01 | 581 | 8.6 | 44.19 |
| [5,10) | 0.01 | 496.5 | 14.9 | 63.2 |
| [10,20) | 0.01 | 900 | 21.1 | 78.19 |
| [20,45) | 0.01 | 1284.7 | 28.9644 | 122 |
| [45,75] | 2.9 | 2084.1 | 16.5066 | 283 |


![Fare boundaries](figures/05_fare_boundaries.png)
![Full fare distributions](figures/05b_fare_distribution.png)

[Exact action factors/offers/masks](tables/action_feasibility.csv): current seven offers are6.60,21.2833333333333,35.9666666666667,50.65,65.3333333333333,80.0166666666667,94.70 USD (factor=offer/Pbase; CSV retains fullprecision). Raw ranges admit all7 in every category. P1/P99 admits **3,2,3,4,5,6** in category order; no empty mask occurs in this particular diagnostic. Fixed seven-output dimension remains unchanged. No illustrative0.85–1.15 grid is adopted.

## Original and bounded passenger acceptance

$$
P_{raw}=P_{base}+\frac{P_{base}}{\epsilon}\frac{L-L_{base}}{L_{base}},\quad P_{lower}=\max(P_{min},P_{raw})
$$

Original recorded ceiling reconstruction has maximum error 2.27e-13USD. Fixed original offers and draws yield the exact original acceptance decisions. [Original totals](tables/original_population_totals.csv), [per-distance outcomes](tables/original_acceptance.csv), [counterfactuals](tables/passenger_ceiling_counterfactual.csv), [three outside-category requests](tables/passenger_outside_distance_support.csv).

Within68,842 covered requests:696 raw ceilings are negative. Raw minima affect697 ceilings but **no acceptance decisions**. P1 minima affect1,091 ceilings and turn59 rejections into acceptances:18,215→18,274 accepted (+0.0857 percentage points). P99 ceilings cover692 raw exceedances; two-sided diagnostic ends at18,151 accepted, with182 total changes (59 gains,123 losses). Three>75km requests remain unbounded/unresolved; no substitute bound is invented. These are **offline passenger-response counterfactuals**, not new assignments or revenue.

![Original acceptance](figures/04_original_acceptance.png)
![Bounded ceiling diagnostic](figures/08a_ceiling_diagnostic.png)

## Driver feasibility and unmatched observations

3,372 of3,384 accepted-unmatched requests occurred at the lowest offered fare;12 at21.283333USD. [Offer-level table](tables/unmatched_by_offer.csv). This concentration is verified, but cannot identify the binding cause for each request.

`src/dispatch/dispatch.py::find_eligible_vehicle` requires idle local/one-hop supply, EV threshold/trip-energy/station reserve forEVs, and offer≥persisted driver price preference; same-grid then neighbor, lowest-ID eligible. `src/simulation/od_pricing_runtime.py` applies passenger acceptance before this gate. It passes a reserve observer but no price observer; saved request exports lack complete candidate/gate histories. No-vehicle yields UNSERVED immediately in this active branch; there is no demonstrated passenger wait-expiry attribution. Explicit contention utility is a separate inactive branch. Do not classify all3,372 as minimum-price failures.

The offered fare and driver minimum acceptable dispatch price are comparable USD quantities in the implemented gate. They do not establish an actual driver-payment allocation. Successful assignment contributes gross offered fare to the preserved reward; no commission rate, separate driver payment or platform net-margin formula is established here. Repositioning utility uses distance-dependent normalized cost (`configuration.py` coefficient/(3√2), `operational_interface.py` metres/1000×cost_per_km); it is not silently subtracted from gross dispatch reward or called cash driver earnings.

![Unmatched concentration](figures/08b_unmatched.png)

## January destination popularity and causal distance

Local probability=count(origin,destination)/origin total; equivalent-population global probability=destination total/all total. **3,616,239 January eligible requests,9,572 supported pairs**. Every supported origin normalizes to1. [Local ranks](tables/local_destination_popularity.csv), [global ranks](tables/global_destination_popularity.csv), [top-k coverage](tables/destination_topk_coverage.csv).

| threshold | retained_pairs | removed_pairs | retained_request_mass | origins_empty | potential_fallback_requests | potential_fallback_fraction |
| --- | --- | --- | --- | --- | --- | --- |
| 0.001 | 6980 | 2592 | 0.980689 | 0 | 1597 | 0.023197 |
| 0.005 | 4250 | 5322 | 0.933718 | 0 | 5614 | 0.0815455 |


Thresholds are inclusive≥; potential fallback counts use68,845 recorded March1 development requests, including36 already unseenJanuary pairs. No request is excluded and no threshold is selected. Recommend local popularity as a **state feature**, replacing the current ordinal global-popularity component; do not also impose external destination pruning/order by default. Current runtime popularity is lagged three-hour global drop-off quintile encoding, not this normalized January probability: the equivalent January table is an analytical comparator, not a relabeling of runtime inputs.

![Destination ranks](figures/07_destination_popularity.png)

[January OD distance variation](tables/january_od_distance_variation.csv) computes candidate median distances only from January source trips and reconciles exact existing OD counts. Within-OD `std` is sample SD; min/max and category counts show variation. **6,402 of9,572 pairs span multiple categories**. Using median category misclassifies38.13% of January requests and37.20% of68,809 known-OD recorded development requests. [Action-mask mismatch](tables/causal_od_action_mask_mismatch.csv): P1/P99 masks differ for25,597 of68,806 evaluable requests;39 are unseen/outside-supported categories. Thus individual actual distance must not leak into pre-request decisions merely to resolve this ambiguity.

## Proposed state/action contract — not implemented

Current13D input: origin forecast, expected dispatches (F_hat×30), committed arrivals, nine masked global-routing probabilities, destination global-popularity ordinal. Grid IDs are **context keys, not numerical state features**. `src/pricing/od_contract.py::od_states` confirms this. Preserve all12 hierarchical/aggregate features.

Smallest proposed extension addressing Document3: replace the last popularity value with January local probability; append January representative OD distance, sine/cosine local time-of-day, and a fixed calibration-vocabulary weather encoding. This gives16+K inputs ifK one-hot weather features are used; it is a **proposal requiring explicit approval**, not a new architecture contract. Existing weather persistence/provenance must gate availability. Do not expose realized future demand, individual trip distance, sampled elasticity, or private driver attributes to the DQN. After requests arrive, the environment may use actual distance for passenger response.

Before activation, approve: which causal OD statistic defines the action category; how within-OD variation is handled; and a versioned empty-mask response. A fail-closed preflight for undefined masks is safer than silently choosing an infeasible action. Existing valid-unseen fallback must remain explicit, but its22.3542USD offer cannot be asserted feasible under every new category. Out-of-category/unseen requests must remain accounted for until a specific fallback/no-offer policy is approved. No new sampler/mask/state/checkpoint may be silently mixed with historical contracts.

## Inventory, reproducibility and validation

[Eight-item Document3 inventory](tables/master_document3_inventory.csv). Items6 and8's revised-policy revenue comparison are **PENDING**; item8's offline acceptance diagnostic is explicitly not a policy simulation. Twelve figures include count/percentage/CDF, both fit representations, original outcomes, fare distributions, popularity and unmatched evidence. [Figure metadata](tables/figure_metadata.csv) gives units, dates, sample size, methodology and numeric backing for every figure.

Reproduce with the project Python environment:

```bash
python -B scripts/analyze_meeting_review_03.py
python -B scripts/complete_meeting_review_03.py
python -B scripts/report_meeting_review_03.py
python -B -m unittest tests.test_meeting_review_03 tests.test_binned_sensitivity tests.test_two_episode_evidence tests.test_od_pricing -q
python -B scripts/validate_meeting_review_03.py
```

[Manifest](manifest.json), [compact source-referenced data dictionary](data/README.md), [test output](data/tests.log), [package checks](data/validation.json). Only bounded Jan1–Mar15 source queries and January OD queries were made. The supplemental read of Jan–Feb fare/distance columns provides numeric histogram backing, not a repeated fit. The new source-referenced Parquet preserves every selected source row, including excluded observations, without duplicating raw TLC fields. Historical artifacts and scientific runtime code remain unchanged.

No Mermaid diagrams are introduced; Mermaid validation is not applicable. New relative links/images and mathematical syntax are validated locally; GitHub browser rendering is not claimed. Figures received a contact-sheet visual review.

## Decisions and next single task

Approve the distance categories and trip-level conditioning change, sign policy, within-category weather/time support, raw-versus-robust fare bounds, which price variables are bounded, causal representative distance/mask policy, sparse/unseen/out-of-range handling, weather encoding and support-escape treatment. The observational elasticity proxy is not identified causal willingness-to-pay; substituting each trip's own computed elasticity reconstructs its fare algebraically and is not independent acceptance validation.

**Next single task:** freeze a versioned revised-pricing contract from these tables, resolving the causal OD mask/category and fare-bound choices before runtime implementation. Preserve empirical sampling as the recommended family; do not launch DQN training or resume the35-episode run.
