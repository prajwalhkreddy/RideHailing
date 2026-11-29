"""Render the offline review tables into an evidence README; no scientific changes."""
from pathlib import Path
import sys,json,re
import numpy as np,pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.analyze_meeting_review_03 import ROOT,OUT,LABELS,PBASE,LBASE,save,digest

def md(f):
 def fmt(x):
  if isinstance(x,float):return f'{x:.6g}' if np.isfinite(x) else str(x)
  return str(x)
 return '| '+' | '.join(f.columns)+' |\n| '+' | '.join(['---']*len(f.columns))+' |\n'+''.join('| '+' | '.join(fmt(x) for x in row)+' |\n' for row in f.itertuples(index=False,name=None))
def main():
 matrix=[
 ['Sensitivity','MD1 §3: 0.5km lower-edge/bin-mean population estimator; no deterministic personal-bin assignment','MD3 §§2–5: inspect trip-level distributions by distance; confirmed analytical requirement','src/pricing/binned_sensitivity.py; historical trip estimator contract','Signed/positive trip distributions and chronological fits completed','Versioned conditional empirical sampler only after approval','Proposed boundaries and conditioning change require approval'],
 ['References','Common Pbase/Lbase; exact values project-specific','Retain common references; rounded 22/4.63 illustrative','slot_v3.py pmax; existing frozen contract','Loaded and compared exact values; no recalibration','Reuse unchanged provisionally','Original references and grouping are development-informed, not independent Jan-Feb selection'],
 ['Sampling','Request-weighted empirical bin estimates; weather/time fallback','Empirical/exponential/Zipf comparison required; family not chosen','Existing empirical RNG/checkpoint interfaces','Jan-Feb fits versus March1–15 common-bin likelihood','Prefer empirical observed-value draws within supported distance/weather/time pool','Positive sign treatment; sparse cells; support escape'],
 ['Passenger bounds','Raw Pbase-scaled ceiling in authoritative run','Minimum-fare lower bound requested; two-sided cap only alternative','pmax; saved passenger evidence','Fixed-offer counterfactual; raw and P01/P99 ranges','New versioned threshold, not rewrite old evidence','Raw versus robust minima; whether ceiling gets an upper cap'],
 ['Action bounds','Seven fixed factors spanning 6.6–94.7 USD','Distance-specific feasible actions; seven example factors illustrative','OD actions and masks; January support','All seven exact offers assessed','Fixed seven outputs plus causal pre-request mask','Representative OD distance; category mismatch; empty-mask policy'],
 ['Popularity','13D state uses global lagged drop-off ordinal quintile','Local probability suggested; state OR external ordering alternatives','January positive OD counts; OD state builder','Global/local probabilities, ranks, thresholds','Recommend local probability replacing final ordinal feature','No threshold deletion; no simultaneous ordering by default'],
 ['State','Forecast + dispatch estimate + arrivals + nine routing probs + ordinal popularity','Distance/time/weather proposals, not mandate to discard hierarchy','src/pricing/od_contract.py od_states','Verified no raw grid-ID numeric features; January distance variability','Preserve hierarchy; add causal representative distance/time/weather only','Final input dimension/encoding approval; decision-time weather assumptions'],
 ['Joint feasibility','Passenger gate then idle/grid/EV/reserve/driver-price gates','Driver compensation and platform margin relationship not finalized','src/dispatch/dispatch.py; successful-dispatch reward','Unmatched attribution limited by saved observability','Later restricted gate diagnostics, not invented payment rule','Commission/payment/margin absent; no causal attribution'],
 ['Training/evaluation','Two 16-slot episodes only','Compare convergence/revenue after revised methodology','Existing validated OD/FedAvg/UTC/checkpoints','No new training or simulation','Separate approved future experiment','§16 convergence and policy-revenue comparison PENDING']]
 cols=['topic','previous_methodology','amendment_and_status','reuse','empirical_work','subsequent_implementation','unresolved_decision'];save('amendment_matrix',pd.DataFrame(matrix,columns=cols))
 inv=[(1,'Passenger sensitivity distribution','COMPLETE','01_elasticity_counts.png','signed_histogram.csv'),(2,'Empirical versus exponential','COMPLETE','02_exponential_fit.png','fit_comparison.csv'),(3,'Zipf bin/rank comparison','COMPLETE','03_zipf_fit.png','fit_bin_probabilities.csv'),(4,'Original acceptance/rejection','COMPLETE','04_original_acceptance.png','original_acceptance.csv'),(5,'Distance fare boundaries','COMPLETE','05_fare_boundaries.png','fare_boundaries.csv'),(6,'Revised DQN convergence comparison','PENDING_TRAINING','',''),(7,'Global/local popularity','COMPLETE','07_destination_popularity.png','local_destination_popularity.csv'),(8,'Revised-policy revenue and acceptance comparison','PENDING_SIMULATION; offline acceptance diagnostic only','08a_ceiling_diagnostic.png','passenger_ceiling_counterfactual.csv')]
 save('master_document3_inventory',pd.DataFrame(inv,columns=['document_item','deliverable','status','figure','table']))
 pop=pd.read_csv(OUT/'tables/population_reconciliation.csv');cal=pop[pop.split=='calibration'];stats=pd.read_csv(OUT/'tables/elasticity_statistics.csv');pos=stats[(stats.split=='calibration')&(stats.population=='positive')&(stats.N>0)]
 fit=pd.read_csv(OUT/'tables/fit_comparison.csv');comp=fit.pivot(index='category',columns='model',values='development_in_support_log_loss').reindex(LABELS).reset_index()
 fares=pd.read_csv(OUT/'tables/fare_boundaries.csv');fare=fares[(fares.split=='calibration')&fares.category.isin(LABELS)][['category','minimum','maximum','P01','P99']]
 thresholds=pd.read_csv(OUT/'tables/popularity_threshold_coverage.csv');support=pd.read_csv(OUT/'tables/positive_support.csv');manifest=json.loads((OUT/'manifest.json').read_text())
 ref='../../../results/analysis/2026-11-13_pricing_v2_freeze_design/V2_NUMERICAL_FREEZE.md'
 text=f'''# Latest Methodology Review — Revised Pricing

Empirical analysis only. No revised sampler, action mask, DQN state, dispatch rule, training or simulation has been activated. Master Document 3 is a targeted amendment; Master Document 1's OD/FedAvg architecture remains intact.

## Executive findings

January–February contains **6,810,587 already-cleaned source trips**. The preserved 1.5 ≤ distance <75 km scope contains **5,457,435**. The inclusive 5% fare-denominator rule retains **5,176,440 finite signed ratios**: **4,519,480 positive**, **656,960 negative**, zero exact-zero ratios. Negative observations remain in evidence; no absolute-value transform is applied. The six proposed distance categories are analytical proposals, not frozen runtime partitions.

Empirical probabilities have the lowest March1–15 within-support common-bin log loss in **all six categories**. Neither fitted alternative provides a reason to replace them. Positive support is not universally [0.2,8]; upper endpoints range from 11.22 to 271.65. Three positive development observations exceed their corresponding training support (one below and two above); no bounds are expanded from validation.

The preserved run still has **68,845 requests, 18,218 accepted, 50,627 rejected, 14,834 assigned, 3,384 accepted-unmatched and USD326,987.196945 successful-dispatch revenue**. Both episodes occurred March1, 00:00–16:00 New York time, not two independent days. Three recorded requests exceed75km; bounded diagnostics evaluate68,842 requests and explicitly leave those three unresolved.

## Amendment authority and decisions

[Full amendment matrix](tables/amendment_matrix.csv) distinguishes the previous methodology, source requirement, reuse, evidence, implementation and open decision.

**Confirmed analytical direction:** distance-specific trip sensitivity; empirical frequencies; candidate family comparison; distance-related fare feasibility; local/global popularity; joint passenger/driver response. **Suggested alternatives:** percentile bounds, Zipf frequency-rank interpretation, popularity as feature versus external rule, revised state inputs, two-sided ceiling. **Illustrations, not approved constants:** 0.2–8 support, particular mean/SD, six category endpoints, 0.001/0.005 thresholds, {{0.85,…,1.15}} factors, rupee examples, margin inequality. Existing successful-dispatch reward remains unchanged. No legal/statutory NYC fare bound is inferred from observed fares.

Sources: [Master Document 1](../../../notebooks/plan/masterdocument/MASTER%20DOCUMENT1.docx), [Master Document 3](../../../notebooks/plan/masterdocument/MASTER%20DOCUMENT3.docx). Complete document text, including tables and equations, was read; no claim of independently verified recording content or page rendering is made. Document3 §16 has eight inventory items; six are presently supported, while convergence and revised-policy revenue remain pending.

## Population, references and exclusions

Calibration: January1 inclusive to March1 exclusive. Development: March1 inclusive to March16 exclusive. March16 itself and March17–31 are not analysis inputs. Original-run counterfactuals use only the saved March1 two-episode CSV. January OD support remains unchanged.

Pbase = **{PBASE} USD**, Lbase = **{LBASE} km**, exactly matching the active V3/common-reference contract. [Original numerical provenance]({ref}) defines Pbase as the request-weighted mean on the earlier [1,75)km population (7,946,921 trips), and Lbase as an interpolated fare-curve crossing. They are not January–February re-estimates. Fixed grouping definitions also have earlier development lineage. Consequently the validation is chronological conditional on these inherited project assumptions, **not fully independent model-selection evidence**. The current [1.5,75)km mean must not be substituted silently.

TLC `trip_distance` is miles, multiplied by1.609344. `fare` comes from TLC `fare_amount` USD, not total charges/tips/tolls/taxes. The source already excluded nonpositive fares/distances and distances above100miles; zero source-invalid observations here does not establish zero exclusions from raw TLC data.

$$
\\epsilon_i=\\frac{{(L_i-L_{{base}})/L_{{base}}}}{{(P_i-P_{{base}})/P_{{base}}}}
$$

Primary trip-level analysis preserves `abs(r_P)>=0.05` (USD1.1177099221195228 deviation), finite ratios and [1.5,75)km eligibility. This **trip-level rule is different from the current binned estimator's exact-zero-denominator rule**; it is not retroactively applied to the current sampler. Exact-zero fare denominators are undefined, never filled. Signed values are reported; fitted/sampling candidates use strictly positive values. No cap, clipping, winsorization or absolute-value conversion is imposed.

{md(cal[['category','source_N','eligible_trip_N','valid_signed_N','positive_N','negative_N']])}

[Reconciliation](tables/population_reconciliation.csv) uses disjoint sequential exclusion counts. [Denominator diagnostic](tables/denominator_diagnostic.csv) changes only5% to exact-zero exclusion; signed SDs rise, e.g. [2,5) from1.2323 to21.0562 and [5,10) from3.6654 to41.0945. This supports documenting denominator sensitivity, not automatically replacing the threshold. There are1,352,001 calibration trips below1.5km and1,151 above75km. Proposed categories are left-closed/right-open except [45,75]; exact75 remains excluded by the preserved eligibility rule (observed exact75 count is zero).

## Actual distributions and sampling recommendation

{md(pos[['category','N','mean','population_SD','median','minimum','maximum','fraction_above_8','fraction_below_02']])}

[All quantiles and skewness](tables/elasticity_statistics.csv), [signed histogram](tables/signed_histogram.csv), [positive support](tables/positive_support.csv). Signed histogram bins include negative underflow, sixteen0.5 intervals over[0,8), and[8,+∞) overflow; probabilities sum to1 over valid signed ratios. Zero, if observed, belongs to[0,.5) but is excluded from positive sampling.

![Signed counts](figures/01_elasticity_counts.png)
![Percentage distributions](figures/01b_elasticity_percent.png)
![Binned empirical CDF](figures/01c_empirical_cdf.png)

For positive fits, each category uses its Jan–Feb empirical minimum/maximum as finite support, intersected with0.5-wide edges up to8 and one explicit[8,max] tail bin. Last edge inclusive. All three model types use the same bins and positive observations. The broad overflow bin preserves total tail mass but does **not** validate tail shape. Bin likelihood is multinomial cross-entropy per observation, not continuous density likelihood. No incompatible AIC/BIC or KS/AD p-values are reported.

Exponential rateλ minimizes common-bin negative log likelihood on finite observed support. λ=0 is the uniform limit. Zipf α uses either ascending elasticity-bin order or training-only descending observed-frequency rank (ties stable by elasticity-bin index); the latter permutation is fixed for validation. Rates are numerically optimized over[0,100], shapes over[0,20], with zero boundaries evaluated; all optima are interior. These are optimizer search bounds, not sampling truncations. [Parameters and diagnostics](tables/fit_comparison.csv) and [explicit rank/bin maps](tables/fit_bin_probabilities.csv) retain exact values.

{md(comp)}

![Exponential fits](figures/02_exponential_fit.png)
![Zipf bin probabilities](figures/03_zipf_fit.png)
![Zipf rank frequencies](figures/03b_zipf_rank_frequency.png)

Recommendation: **distance-conditioned empirical observed-value resampling**, retaining frequencies, subject to approval of conditioning/sign/support. If implemented hierarchically, select a bin using empirical probability and draw uniformly among its recorded observations (duplicates retained); never use rank as elasticity or invent uniform numeric values inside a bin. This reproduces direct empirical sampling. Parametric bin-mass alternatives would require an explicit within-bin convention; empirical conditional resampling is the conservative comparison convention, not a validated parametric tail generator.

Development log loss in the table conditions on training support. Full-support log loss is infinite in the three categories with unseen tails. Empirical zero-probability bins are not smoothed. No model is made artificially finite by clipping validation. Retain those three exceptions and require an approved prospective support-escape policy before deployment.

[Weather/time cross-support](tables/weather_time_distance_support.csv) and [fallback summary](tables/weather_fallback_summary.csv) retain existing raw codes/T1–T4 and time-specific group mapping. Existing ordering is group → RAW code only forT1 → time pooled → pooled; the diagnostic applies the existing5,000-request criterion **within each distance category**, using only positive calibration counts. No cross-distance borrowing is silently introduced; insufficient pools are unsupported. Exact conditional distribution quality must be verified before activating this candidate cross-product. Temperature/wind alignment and assumed decision-time weather availability remain unresolved; no new thresholds are introduced.

## Fare boundaries and seven-action feasibility

Boundaries use all positive valid source fares in each proposed distance category, including distances below1.5km, rather than censoring them through elasticity eligibility. Calibration only; no validation-derived bounds. Raw min/max expose outliers. P1/P99 is a comparison, not an approved replacement.

{md(fare)}

![Fare boundaries](figures/05_fare_boundaries.png)
![Full fare distributions](figures/05b_fare_distribution.png)

[Exact action factors/offers/masks](tables/action_feasibility.csv): current seven offers are6.60,21.2833333333333,35.9666666666667,50.65,65.3333333333333,80.0166666666667,94.70 USD (factor=offer/Pbase; CSV retains fullprecision). Raw ranges admit all7 in every category. P1/P99 admits **3,2,3,4,5,6** in category order; no empty mask occurs in this particular diagnostic. Fixed seven-output dimension remains unchanged. No illustrative0.85–1.15 grid is adopted.

## Original and bounded passenger acceptance

$$
P_{{raw}}=P_{{base}}+\\frac{{P_{{base}}}}{{\\epsilon}}\\frac{{L-L_{{base}}}}{{L_{{base}}}},\\quad P_{{lower}}=\\max(P_{{min}},P_{{raw}})
$$

Original recorded ceiling reconstruction has maximum error {manifest['raw_ceiling_max_error']:.3g}USD. Fixed original offers and draws yield the exact original acceptance decisions. [Original totals](tables/original_population_totals.csv), [per-distance outcomes](tables/original_acceptance.csv), [counterfactuals](tables/passenger_ceiling_counterfactual.csv), [three outside-category requests](tables/passenger_outside_distance_support.csv).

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

{md(thresholds[['threshold','retained_pairs','removed_pairs','retained_request_mass','origins_empty','potential_fallback_requests','potential_fallback_fraction']])}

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
'''
 (OUT/'README.md').write_text(text)
 # Compact data dictionary with no implied raw-source identity interchange.
 (OUT/'data/README.md').write_text('''# Source-referenced analytical data

[Review](../README.md) · [Manifest](../manifest.json)

`trip_elasticity.parquet` contains8,692,819 selected rows (Jan1–Mar15) in processed source scan order, referencing `data/processed/price_distance_sensitivity_record029/cleaned_price_distance_jan_mar_2026.parquet`. `source_row_index` is that artifact's original immutable cleaned-source position, not the replay's month/prepared-row request ID. These identities must not be joined without a verified crosswalk.

| Column | Definition / unit |
|---|---|
| source_row_index | Existing source observation identifier |
| pickup_timestamp | Source naive America/New_York civil timestamp; calendar filtering only, no elapsed-time simulation |
| weather_code | Original Meteostat categorical code, unchanged |
| hour | Original local hour |
| distance_km | Source miles×1.609344 |
| category | 0..5 follows proposed ordered categories; −1 above75; −2 invalid/negative |
| split | calibration Jan1–Feb28; development Mar1–15 |
| r_P | (source fare−Pbase)/Pbase, dimensionless |
| epsilon | Signed r_L/r_P; exact-zero/nonfinite denominator yields null |
| source_valid | Positive finite fare/distance and original≤100mile rule |
| scope | Source valid and1.5≤km<75 |
| resolved | abs(r_P)≥0.05 |
| valid | Scope, resolved and finite signed elasticity |
| positive | Valid and epsilon>0; fitting subset |

All selected observations remain present, including out-of-scope/negative values. No transformed magnitude or cap. Fare can be traced through the source identity; original raw TLC fields are deliberately not duplicated. The selected source rows' content hash and source document/code hashes are recorded in the manifest. Whole-quarter content was not hashed/read for this task; selected-row hashing avoids protected rows. Source files already had cleaning applied; raw pre-cleaning exclusion totals cannot be reconstructed from this population alone.

Histogram percentages use valid signed counts, not all trips. Positive fitting bins use inclusive extrema and a variable-width overflow tail, never fixed0.2–8 truncation. SD is population except the explicitly sample-SD January OD `std` column. Quantiles use NumPy linear interpolation. Likelihood is per-observation common-bin cross entropy; infinite held-out loss is retained for unsupported data, not numerically repaired.
''')
 # Figure metadata: full units/dates and numerical sources.
 meta=[]
 for p in sorted((OUT/'figures').glob('*.png')):
  n=p.name
  if n.startswith('01'):source='signed_histogram.csv';pop='5,176,440 signed calibration ratios';period='Jan1-Feb28 2026';units='dimensionless epsilon / requests, percent or cumulative probability';method='5% relative-fare denominator; negative underflow and >=8 overflow'
  elif n.startswith(('02','03')):source='fit_bin_probabilities.csv';pop='4,519,480 positive calibration ratios';period='Jan1-Feb28 2026';units='dimensionless epsilon bins/rank and probabilities';method='common-bin MLE; training-only support/rank; no p-values'
  elif n.startswith('05'):source='fare_histogram.csv' if 'distribution' in n else 'fare_boundaries.csv';pop='6,809,436 source fares in six categories';period='Jan1-Feb28 2026';units='USD, km, request counts';method='positive source fare_amount; full raw tails; quantile alternatives'
  elif n.startswith('07'):source='local_destination_popularity.csv';pop='3,616,239 January eligible requests';period='Jan1-Jan31 2026';units='frequency rank; normalized probability';method='January counts; top3 origins by request count'
  else:source='unmatched_by_offer.csv' if 'unmatched' in n else ('passenger_ceiling_counterfactual.csv' if 'ceiling' in n else 'original_acceptance.csv');pop='68,842 in-category of68,845 original requests; unmatched plot3,384';period='Mar1 2026 00:00-16:00 America/New_York';units='km, USD, passenger count or acceptance percent';method='original offers/draws; no simulation; three >75km separately accounted'
  meta.append(dict(figure=n,source_table=source,population=pop,period=period,units=units,method=method))
 save('figure_metadata',pd.DataFrame(meta))
 # Only add a clearly versioned root section; retain preceding text verbatim.
 root=ROOT/'README.md';s=root.read_text();heading='## Latest Methodology Review — Revised Pricing'
 block='''## Latest Methodology Review — Revised Pricing

[Master Document 3 empirical review](results_v2/publication/meeting_review_03/README.md) · [Amendment matrix](results_v2/publication/meeting_review_03/tables/amendment_matrix.csv) · [Figures and eight-item inventory](results_v2/publication/meeting_review_03/tables/master_document3_inventory.csv)

The requested distance-conditioned sensitivity, fare-boundary, fixed-offer passenger-ceiling and January local-popularity analyses are complete. Empirical probabilities outperform the tested exponential/Zipf candidates on March1–15 common-bin validation. Raw fare extremes admit all seven current actions; robust alternatives and causal OD category mismatches require decisions. Preliminary recommendation: retain empirical sampling and use local popularity as a state feature, without deleting low-popularity requests.

Remaining work is a versioned contract decision on distance categories, sign/support/fallbacks, fare bounds and causal action masks before implementation. Revised convergence/revenue comparisons remain pending. No production behavior, training, simulation, historical results or protected March17–31 data changed. Previous two-episode evidence remains authoritative.

'''
 if heading not in s:
  manifest['root_README_before_sha256']=digest(root);first=s.find('\n');root.write_text(s[:first+1]+'\n'+block+s[first+1:])
 manifest['source_sha256'][str(Path(__file__).resolve().relative_to(ROOT))]=digest(__file__);(OUT/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
if __name__=='__main__':main()
