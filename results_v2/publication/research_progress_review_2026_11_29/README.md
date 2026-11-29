# Research progress review —29 November2026

[Download the complete PDF](research_progress_review.pdf) · [Exact master inventory](tables/master_figure_table_inventory.csv)

## Contents

1. [Executive research summary](#executive-research-summary)

2. [Research objective and source interpretation](#research-objective-and-source-interpretation)

3. [Dataset, spatial and temporal environment](#dataset-spatial-and-temporal-environment)

4. [Demand prediction](#demand-prediction)

5. [Sensitivity and distribution selection](#sensitivity-and-distribution-selection)

6. [Exponential and Zipf alternatives](#exponential-and-zipf-alternatives)

7. [Passenger acceptance and price boundaries](#passenger-acceptance-and-price-boundaries)

8. [Destination popularity and feasible OD support](#destination-popularity-and-feasible-od-support)

9. [Pricing DQN and operational mathematics](#pricing-dqn-and-operational-mathematics)

10. [Private driver utility, EVs and federation](#private-driver-utility-evs-and-federation)

11. [Implementation progression and recovery history](#implementation-progression-and-recovery-history)

12. [Original versus revised experiments](#original-versus-revised-experiments)

13. [Training results and convergence](#training-results-and-convergence)

14. [Requirements and limitations](#requirements-and-limitations)


## Executive research summary

This review documents implementation and evidence through 29 November 2026. The goal is hierarchical pricing and private driver repositioning, with EV charging and federated routing-response estimation. Privacy-aware describes the research objective: the executed federation is NONPRIVATE, without a demonstrated differential-privacy guarantee.

The completed MD3 experiment contains 50 episodes, 800 slots, 6,400 pricing optimizer updates and 800 equal-client federation rounds. There are 2,106,749 source exposures; 2,067,097 eligible exposures; 39,652 excluded exposures; and 1,443,603 unique eligible source requests. Accepted700,490; rejected1,366,607; assigned556,115; accepted-unmatched144,375. Simulated gross assigned fare is USD12,526,438.39, not business profit.

CONVERGENCE_NOT_ESTABLISHED. Repeated-window revenue is23.35% higher, but windows are training exposures, not independent evaluation. Sparse rewards, substantial loss spikes and only61.72% Episode40-to50 feasible greedy agreement on identical saved states do not establish stable optimal behavior. No new simulation, training or protected-period evaluation was performed for this review.

Implemented, tested, trained, experimentally evaluated and independently validated are separate evidence levels. Engineering restoration and arithmetic checks are independently checked within saved artifacts; final policy effectiveness, privacy and generalization remain unvalidated.

![Hierarchical research framework](diagrams/hierarchy.png)

Figure 1. Schematic of implemented contracts; arrows indicate information flow, not experimental performance. See equations and source references.


## Research objective and source interpretation

Master Document1 defines anticipatory OD pricing, private utility-based routing, CNN demand forecasting, local routing learning and federated feedback. Master Document3 revises sensitivity distributions, distance-specific fare support and local destination popularity. Actual source extracts and the inventory preserve the wording, rather than treating code existence as fulfillment.

The original master pricing state has13 features. The current MD3 implementation has18: origin forecast requests; origin expected dispatch count; incoming vehicles; nine masked routing probabilities; origin-conditional destination probability; January category-median distance(km); local hour fraction; local weekday fraction; persisted temperature(C); persisted wind(km/h). Individual realized distance and sampled sensitivity are not pre-request state features.

The master proposes a deeper CNN and different temporal split; the executed corrected CNN uses7→14→7→1 convolution channels, Jan–Feb training, March1–15 validation and March16 development. These are explicit deviations, not silent source compliance. Master target-time examples are not entirely consistent; the runtime uses explicit issuance and target-interval metadata.


## Dataset, spatial and temporal environment

TLC historical records preserve source identity, pickup/drop-off timestamps, taxi zones, trip distance in miles and fare in USD. Distances convert with1.609344 km/mile. Exact request evidence, not timestamp matching alone, defines eligible populations. Raw historical records remain unchanged.

The legacy3000-unit EPSG2263 grid was3000 US-survey feet, approximately914.402m, with1213 valid cells. The activated EPSG32118 metre-based grid has142 cells, each3000m square, raster16×16. Cardinal movement is3km and diagonal movement3√2km. Taxi-zone/grid mapping and observed OD support are geographic approximations, not verified road paths.

January provides9572 observed OD pairs and23,818 distance-specific pricing contexts. Jan–Feb provides current empirical calibration. Historical replay exposes requests only at event times. UTC elapsed-time transitions preserve30-minute slots and120-second mini-slots while local NewYork calendar features handle DST. Nonexistent civil timestamps are audited exclusions, not shifted to invented times.

Complete source distance/fare/duration distribution regeneration was not authorized. Saved fare/sensitivity population tables are included; a full raw-duration distribution is unavailable in this bounded review and is not fabricated.

![Data preparation and conservation](diagrams/data_pipeline.png)

Figure 2. Schematic of implemented contracts; arrows indicate information flow, not experimental performance. See equations and source references.

![Fitting and evaluation boundaries](diagrams/data_boundaries.png)

Figure 3. Schematic of implemented contracts; arrows indicate information flow, not experimental performance. See equations and source references.

![Observed OD frequency support](figures/od_support.png)

Figure 4. 9,572 January pairs. Observed support is not a road-network reachability certificate. Ordered identities in underlying local table.


## Demand prediction

The seven channels are weekday, hour, period-within-hour, weather type, temperature(C), wind(km/h), and historical-average demand. Feature construction is causal; weather observations are assumed available after120minutes and persisted. This is a research availability assumption, not verified operational weather service latency.

The corrected Softplus CNN accepts7×16×16 tensors, uses3×3 same convolutions with14 and7 ReLU hidden channels, then one Softplus output and valid-cell masking. Adam0.001, batch64, seed42, validation early stopping patience10. Best epoch42; stopped52. Targets and metrics are original request counts, with142 valid grids.

Validation CNN MAE7.0137/RMSE26.0272 versus historical-average3.5184/18.2268. March16 development CNN8.9568/39.2321 versus5.0850/29.7716. The historical ReLU model was worse still. Softplus removed hard dead-output blocking but retained severe negative-preactivation saturation and near-zero positive-demand predictions. No superiority is claimed.

The 50-episode experiment uses the causal historical-average demand baseline, not the underperforming CNN. Forecast metadata specifies issuance, target interval, feature/weather protocol and grid/model identities. Protected March17–31 labels were not used.

![Corrected CNN architecture](diagrams/cnn_architecture.png)

Figure 5. Schematic of implemented contracts; arrows indicate information flow, not experimental performance. See equations and source references.

![Corrected causal CNN learning history](figures/cnn_losses.png)

Figure 6. One Softplus run, best epoch42, stopped52. Jan–Feb training; March1–15 validation. No protected labels.

![City demand: CNN versus historical average](figures/cnn_city.png)

Figure 7. March16 development day, summed valid-grid predictions in original request units. Not a protected test.

![Spatial demand comparison](figures/cnn_spatial.png)

Figure 8. First saved validation target (March1): all142 true3km cells, shared request-count color scale. This selection is chronological, not chosen for favorable errors.

![Low/high-demand grid forecast diagnostics](figures/cnn_high_low.png)

Figure 9. Selected by lowest/highest mean actual demand in saved validation/development predictions; descriptive selection, not training/model selection.

[CNN original-unit metrics](tables/cnn_metrics.csv)


## Sensitivity and distribution selection

Current MD3 trip-level elasticity: epsilon = [(L-Lbase)/Lbase] / [(P-Pbase)/Pbase]. Lbase=4.616983790655043km and Pbase=22.354198442390455USD are common references. Observations with absolute relative-fare denominator below0.05 are excluded. Positive finite values are eligible for empirical sampling; signed values remain diagnostic, not converted by absolute value.

Master Document1 instead defines a distance-binned estimator using bin representative distance and mean fare. Earlier Record029 used the reciprocal relative-price/relative-distance ratio and signed support; historical V1 used a positive absolute proxy. These versions are preserved and must not be pooled as one estimator. Current MD3 uses observed trip-level positive empirical distributions with distance/weather/time conditioning.

Calibration is January–February; March1–15 is development comparison, never silently folded into support. Supported empirical source distance is1.5≤L<75km; the runtime upper-category label includes75, so endpoint support is not evidence of observations exactly75km. Below1.5km and unsupported contexts use the documented prospective binned fallback. Training support cannot establish unseen-tail probabilities.

Pools preserve weather codes and T1<04:00,T2<06:00,T3<16:00,T4otherwise. Supported conditional pools require the existing minimum count; sparse groups use documented pooled fallbacks. Continuous temperature/wind conditioning was tested but not promoted; full CNN/sensitivity weather-feature alignment remains unresolved.

Historical request-count-weighted binned calibration had mean1.715299 and SD0.416015 on its own earlier population. These are not current MD3 trip-level summary statistics. Current six-category statistics, signed accounting, fit parameters and outside-support development counts are tabulated separately.

![Signed population accounting](figures/signed_accounting.png)

Figure 10. Jan–Feb calibration; original signed values are retained diagnostically. Negative values are not converted to positive in the active MD3 sampler.

![Positive sensitivity: complete saved support](figures/md3_f01.png)

Figure 11. Jan–Feb calibration, positive finite trip elasticity after the 5% relative-fare denominator exclusion. Bin mass, not density. Complete saved support; no arbitrary tail clipping. March1–15 development fit scores are tabulated, not used as new calibration data.

![Empirical cumulative distributions](figures/sensitivity_ecdf.png)

Figure 12. Jan–Feb calibration; cumulative saved-bin probabilities, a binned ECDF rather than exact individual-order ECDF.

[Sensitivity statistics](tables/elasticity_statistics.csv)

[Positive support and exceedance](tables/positive_support.csv)


## Exponential and Zipf alternatives

The exponential comparison uses saved support-truncated probabilities and fitted parameters. Zipf is fitted both in elasticity-bin order and training-frequency-rank order; these are different models. The frequency-rank plot uses actual saved alpha, not assumed textbook values. Development observations outside finite calibration support yield unavailable/infinite full-support log likelihood as recorded.

Empirical bin resampling remains the implemented choice. Fit-quality tables show calibration and development log losses and total variation. A visually decreasing rank plot is not proof of a physical power law. No new distribution fitting or tail parameter choice was performed.

![Empirical and truncated exponential](figures/md3_f02.png)

Figure 13. Jan–Feb calibration, positive finite trip elasticity after the 5% relative-fare denominator exclusion. Bin mass, not density. Complete saved support; no arbitrary tail clipping. March1–15 development fit scores are tabulated, not used as new calibration data.

![Empirical and fitted Zipf frequency ranks](figures/md3_f03.png)

Figure 14. Jan–Feb calibration, positive finite trip elasticity after the 5% relative-fare denominator exclusion. Bin mass, not density. Complete saved support; no arbitrary tail clipping. March1–15 development fit scores are tabulated, not used as new calibration data.

[Distribution comparison](tables/fit_comparison.csv)


## Passenger acceptance and price boundaries

Praw = Pbase + (Pbase/epsilon) × (L-Lbase)/Lbase. Pbounded = max(Praw, observed positive minimum fare). Acceptance is Poffer≤Pbounded. The adjustment is scaled by Pbase; older unscaled formulas are superseded historical formulations.

Observed floors are USD0.01 for the first five distance categories and USD2.90 for[45,75]km. Their classification is OBSERVED_EMPIRICAL_MINIMUM, not economically validated minimum fare. They are distinct from P1–P99 offered-price support and driver-private minimum fares.

Seven configured offered prices are USD6.60,21.283333,35.966667,50.65,65.333333,80.016667,94.70, obtained from common Pbase and fixed factors. Distance masks admit3,2,3,4,5,6 actions. All supported feasible offers exceed the observed floor. Across50episodes68,355 ceilings increased; supported and fallback acceptance checks recorded zero changed decisions.

The persistent2–5km acceptance limitation is substantive:63,624/764,286 accepted(8.3246%);700,662 rejected. Most requests are below common Lbase, making the sensitivity adjustment negative. The result is consistent with the chosen formula and action support, not proof of a calibrated willingness-to-pay mechanism.

Recorded example source3000000003073: L=2.02777344km, epsilon=0.8202089647, Praw=7.0699680746USD, offered35.9666666667USD; passenger rejects and reward is0. The source CSV retains accepted and unmatched examples as well. Values are recorded, not resampled.

![Sensitivity and offer feasibility](diagrams/passenger_pipeline.png)

Figure 15. Schematic of implemented contracts; arrows indicate information flow, not experimental performance. See equations and source references.

![Observed fares, offered bounds and ceiling floors](figures/md3_f05.png)

Figure 16. Jan–Feb valid fares; full observed extrema on log axis and P1–P99 on linear axis. Pbase is common, not distance-specific. Floors lack established economic validity.

![Exact feasible offered-price matrix](figures/action_mask.png)

Figure 17. January–February P1–P99 support, seven common prices. Passenger ceiling floors are separate. Counts 3/2/3/4/5/6.

![Fifty-episode acceptance and dispatch by distance](figures/md3_f04.png)

Figure 18. 2,067,097 eligible exposures, repeated training windows. Category mapping and fallback counts remain explicit in the source table.

[Complete distance outcomes](tables/run_distance_summary.csv)

[Exact action feasibility](tables/action_feasibility.csv)

[Recorded passenger examples](tables/worked_passenger_examples.csv)


## Destination popularity and feasible OD support

Local destination probability is count(origin,destination)/sum_dest count(origin,dest), using January only. Global destination probability normalizes across origins. The revision supplies conditional destination likelihood to pricing instead of ranking destinations identically for every origin.

The displayed origins are selected deterministically by lowest, median and highest January origin volume. Complete9572-pair probabilities are supplied. Feasible means empirically supported geography in this contract; water crossings and road-level reachability are not inferred from counts. Individual passenger distance is not revealed before arrival; January category-median distance is a quote-distance proxy.

![Global and origin-conditional popularity](figures/md3_f07.png)

Figure 19. January historical support; origins selected by lowest, median and highest total source counts, not outcomes. Top15 local destinations shown; full probabilities in tables.

![Observed OD frequency support](figures/od_support.png)

Figure 4. 9,572 January pairs. Observed support is not a road-network reachability certificate. Ordered identities in underlying local table.

![January OD-distance context distribution](figures/context_distribution.png)

Figure 20. 23,818 observed supported contexts; frequency of contexts, not passenger counts.


## Pricing DQN and operational mathematics

Network:18→64(ReLU)→64(ReLU)→7(linear). Epsilon-greedy selection is restricted to feasible actions. Replay capacity100,000; batch64; warm-up1000; eight updates per slot; Adam learning rate0.001; gamma0.99; soft target tau0.005. Epsilon=max(0.1,1-0.005 floor(updates/10)). These are frozen project settings, not all mandatory master equations.

For recorded action a: y = r + gamma(1-done) max_valid a_prime Qtarget(s_next,a_prime). Loss = mean[(y-Qonline(s,a))²]/2. Target parameters = tau×online +(1-tau)×target. Gross fare is recognized only on successful assignment. Supported-context rewards feed pricing replay; fallback assigned fare is reconciled separately.

With n successful dispatches and prices p: mu_t=(1-alpha)mu_prev+alpha mean(p); sigma_t=(1-beta)sigma_prev+beta mean(|p-mu_prev|); F_t=(1-delta)F_prev+delta n/30minutes. H_t=(1-kappa)H_prev+kappa observed charging wait. Alpha=beta=delta=kappa=0.3. No-observation mean/deviation/wait retain previous estimates; zero-dispatch frequency decays. The deviation uses the previous mean, not the new mean.

Expected dispatch state uses F×30minutes. Arrival commitments and vehicle travel are processed in UTC. Updates after slot t cannot modify completed pricing decisions. Source smoothing guidance differs from the approved0.3 configuration and is explicitly documented.

![Pricing network and learning](diagrams/dqn_architecture.png)

Figure 21. Schematic of implemented contracts; arrows indicate information flow, not experimental performance. See equations and source references.

![Causal slot execution](diagrams/slot_sequence.png)

Figure 22. Schematic of implemented contracts; arrows indicate information flow, not experimental performance. See equations and source references.


## Private driver utility, EVs and federation

U1=1-Phi((driver minimum fare-mu)/safeguarded sigma); U2=1-exp(-F×waiting tolerance); U3=1-exp(-Himax/safeguarded Hhat). Repositioning maximizes U1+U2 minus normalized movement cost; charging navigation uses its existing utility and safety branch. Himax=10minutes is PROJECT_CALIBRATION; planned5/10/20 sensitivity remains unexecuted.

Nine actions are STAY,N,NE,E,SE,S,SW,W,NW with explicit masks. The master uses a different illustrative numbering; no silent nine-to-five projection occurs. Travel consumes distance(km)×energy-per-km for EVs, with destination-to-station reserve checks. Non-EVs do not require battery/station reserve. UTC arrival guards preserve charging-state consistency.

Local routing network169→64→32→9 learns private utility labels with masked cross-entropy. Participating clients train only on eligible realized experience. Equal-client FedAvg averages updated client parameters; it is not sample-weighted here. New global probabilities enter subsequent origin-specific pricing states. The global network estimates private responses; it does not override private utility decisions.

5000vehicles comprise500EVs and4500non-EVs. The run records3,540,842 local optimizer updates and800 federation rounds. Current federation is NONPRIVATE: raw private preferences are not platform outputs, but no privacy accountant or end-to-end DP guarantee is demonstrated. Tests of20%/30% fleet composition are not penetration experiments.

Episode3–50 saved costs are79,397.458185 normalized reposition utility units and16.722718 charging utility units, not dollars. There are133 combined navigation/admission event records and no completed charging cycle recorded in that scope. Missing legacy counters are not zero-imputed.

![Private utility and routing feedback](diagrams/federation.png)

Figure 23. Schematic of implemented contracts; arrows indicate information flow, not experimental performance. See equations and source references.

![Mixed-fleet safety and transitions](diagrams/ev_states.png)

Figure 24. Schematic of implemented contracts; arrows indicate information flow, not experimental performance. See equations and source references.

![Federated routing progression](figures/routing_progression.png)

Figure 25. All50episodes; unavailable early routing-change fields remain missing. Nonzero change is not policy improvement.

![Recorded EV events and movement costs](figures/ev_progression.png)

Figure 26. Saved event records are not completed charging cycles. Missing historical cost counters remain unavailable, not zero.


## Implementation progression and recovery history

Available history begins with versioned implementation evidence, not an invented project inception date. October9 Record029 retained signed ratio calibration; October19 corrected the feet-versus-metres grid and activated142 true3km cells. October30–31 routing studies established central signal and federated protocol limitations. November7 V1, November14 V2 and November15 V3 successively revised sensitivity, weather and slot pricing contracts.

November17 master-alignment introduced successful-dispatch rewards, feasible OD identity, historical replay, weighted binned sensitivity, UTC/EWMA contracts and prospective non-learned routing. November18 online routing and deterministic recovery/coupling checks passed; corrected CNN remained inferior to historical average. November20 multi-episode orchestration established persistent learners with episode resets.

MD3 empirical work then introduced distance-conditioned trip sensitivities, P1–P99 masks and local popularity. The revised two-episode run completed32slots and256updates. The continuation inherited its exact Episode2 checkpoint, preserving learned state rather than restarting. Episodes1–35 cover first exposures;36–50 repeat first15 windows under MULTIPASS_TRAINING_EXPOSURE_V1.

PID90581 failed on NumPy int64 JSON reporting after uncommitted Episode3Slot1 evidence. Serialization was corrected without scientific changes and recovery resumed from exposure0032. A later DST source failure recovered from exposure0292(Episode19Slot4); uncommitted partitions were archived. Two source records with nonexistent civil drop-off times were explicitly excluded under an audited policy.

Final recovery is exposure0800, with rolling previous0796 and milestone pricing weights preserved. Detached launcher and caffeinate allowed independent execution.30GiB was warning-only; physical free-space and checkpoint allowance guards remained. Exact total wall-clock and interruption duration are not established by available slot metrics; do not infer them from directory dates.

![Fitting and evaluation boundaries](diagrams/data_boundaries.png)

Figure 3. Schematic of implemented contracts; arrows indicate information flow, not experimental performance. See equations and source references.

[Evidence-grounded implementation timeline](tables/implementation_timeline.csv)


## Original versus revised experiments

On68,845 matched eligible requests, original learned pricing accepted18,218, assigned14,834 and produced USD326,987.20. Revised learned pricing accepted18,172, assigned17,281 and produced USD390,721.18. Accepted-unmatched fell3384→891. These compare methodology versions, not a non-learning benchmark.

Changes include distance sensitivity, masks, local popularity and implementation corrections, so the comparison does not isolate a causal action-space effect. The two-episode comparison cannot be treated as a controlled50-episode convergence experiment. Full frozen-policy comparisons remain pending.

![Original/revised distance outcomes](figures/two_episode_distance.png)

Figure 27. Same68,845 eligible requests; methodology comparison, not a non-learning benchmark. Complete counts and denominators in source table.

[Original/revised two-episode evidence](tables/two_episode_comparison.csv)


## Training results and convergence

Supported learning reward USD12,447,158.90 plus fallback revenue USD79,279.49 reconciles to gross USD12,526,438.39. All50episodes are tabulated below; full800-slot evidence is supplied as CSV.39,652 exclusions comprise39,650 existing trip/geographic exclusions and2 audited civil-time exclusions. Unique source identities are not repeated training exposures.

15 matched episode pairs compare1vs36 through15vs50,240slots. Ordered eligible identities match exactly. Revenue rises USD3,290,918.38→4,059,192.28(+23.35%). Exploration, learned state and endogenous fleet conditions differ; this is descriptive within-training evidence, not independent policy evaluation.

Mean recorded slot loss42.3317, median21.2040, maximum1377.5949. Late Episode50 still contains a1196.2458 slot loss.46.67% of optimizer batches contain no positive reward; mean0.827 positive records per64.98.65% of supported contexts have zero reward. Completion and epsilon0.1 do not establish convergence.

All retained milestones2/10/20/30/40/50 were evaluated without updates on384 identical final-replay states,64per mask pattern. Model hashes remained unchanged. Episode40→50 greedy agreement61.71875%, mean absolute valid Q change0.91408. Some distance pools stabilize while others change. This corpus is late-training biased and cannot establish general policy stability.

CONVERGENCE_NOT_ESTABLISHED: reward/normalized outcomes change across passes; Bellman/gradient variability persists; fixed-state actions remain unstable. No numerical convergence threshold was invented.

![Reward and normalized revenue](figures/md3_f06.png)

Figure 28. 50 episodes, 16 slots each. Mean reward is supported slot reward/16, not discounted return or gross total. No independent evaluation.

![Raw learning instability](figures/training_loss.png)

Figure 29. 800 slot summaries, each averaging 8 updates. Raw trajectories are retained; no convergence threshold is assumed.

![Loss distribution and trailing mean](figures/loss_distribution.png)

Figure 30. Complete 800-slot training summaries; 16-slot trailing average supplements, not replaces, raw values.

![Exploration and replay](figures/exploration_replay.png)

Figure 31. Frozen epsilon floor 0.1; replay capacity100,000. Evictions are the recorded slot fields, not invented cumulative totals.

![Replay composition and context sparsity](figures/sparse_rewards.png)

Figure 32. 6,400 optimizer batches and 800 slots. Context denominator23,818; supported reward excludes fallback revenue.

![Request-weighted offer distribution](figures/distance_actions.png)

Figure 33. 50-episode supported requests only; these are request-weighted offers, not all pre-request context decisions.

![Identical-state milestone policy comparison](figures/policy_stability.png)

Figure 34. 384 fixed final-replay states, six masks, 64 each. Inference only, exploration off, hashes unchanged. Biased late-training corpus, not independent performance evaluation.

![Matched repeated-window comparison](figures/md3_f08.png)

Figure 35. 15 episode pairs / 240 slots, identical ordered eligible source identities. +23.35% descriptive revenue; learned/endogenous states and exploration differ. Not causal or held-out.

[All50episodes](tables/run_episode_summary.csv)

[All15matched episode pairs](tables/run_matched_windows.csv)

[Fixed-state policy diagnostics](tables/policy_distance_stability.csv)

[Matched distance outcomes](tables/matched_distance_summary.csv)


## Requirements and limitations

The inventory is extracted directly from both DOCX files, including table-cell paragraphs and output/checklist statements. Source page labels use cached Word lastRenderedPageBreak markers, not a newly rendered canonical pagination. Full source paragraphs remain available for auditing. Proposed examples are distinguished from executed settings.

MD3-F01–F05 andF07 have generated empirical evidence with limitations. F06 andF08 remain partial because controlled action-space convergence and compatible frozen-policy benchmarks have not run. Master1 full DP, EV penetration comparisons, protected test and road-feasibility claims remain unexecuted. Dataset duration summaries not present in reused evidence are explicitly missing.

Other limitations: below1.5km fallback, unvalidated economic floors, quote-distance proxy, assumed weather latency, incomplete continuous-weather sensitivity alignment, driver-price compatibility, historical-average forecasts, one EV share and one seed, normalized utility costs, sparse rewards and repeated exposure. Neither master is fully satisfied.

Recommended next single milestone: freeze a development-window policy-evaluation protocol and execute separately authorized matched frozen-policy benchmarks. Keep protected March17–31 evaluation sealed until protocol approval. Do not extend training or claim privacy from this report.

## Reproduction

```sh

MPLCONFIGDIR=/private/tmp/md3-mpl /Users/prajwalhk/miniconda3/envs/ridehailing-phd/bin/python -B results_v2/publication/research_progress_review_2026_11_29/scripts/build_review.py

```

Dependencies: existing research Python environment plus ReportLab and PyMuPDF installed in isolated /private/tmp/md3_report_dependencies. No scientific environment packages were changed. Rebuild uses saved aggregates only; bounded inference is separately reproducible with scripts/policy_stability.py.

[All800slots](tables/run_slot_summary.csv) · [All50episodes](tables/run_episode_summary.csv) · [15matched comparisons](tables/run_matched_windows.csv) · [Inference validation](validation/policy_inference.json) · [Source fingerprints](manifests/source_fingerprints.json)

[Authoritative run README](../../pricing_dqn/2026-11-26_md3_episode03_ep50_continuation/README.md) · [Prior scientific analysis](../md3_fifty_episode_analysis/README.md)

## MD3 requirement coverage

| requirement_id | figure_path | table_path | pdf_page | completion_status | limitation |
| --- | --- | --- | --- | --- | --- |
| MD3-F01 | figures/md3_f01.png | tables/elasticity_statistics.csv | 21 | COMPLETE_WITH_LIMITATIONS | Historical empirical or repeated-training evidence; not independent validation |
| MD3-F02 | figures/md3_f02.png | tables/fit_comparison.csv | 26 | COMPLETE_WITH_LIMITATIONS | Historical empirical or repeated-training evidence; not independent validation |
| MD3-F03 | figures/md3_f03.png | tables/fit_comparison.csv | 27 | COMPLETE_WITH_LIMITATIONS | Historical empirical or repeated-training evidence; not independent validation |
| MD3-F04 | figures/md3_f04.png | tables/run_distance_summary.csv | 33 | COMPLETE_WITH_LIMITATIONS | Historical empirical or repeated-training evidence; not independent validation |
| MD3-F05 | figures/md3_f05.png | tables/action_feasibility.csv | 31 | COMPLETE_WITH_LIMITATIONS | Historical empirical or repeated-training evidence; not independent validation |
| MD3-F06 | figures/md3_f06.png | tables/run_episode_summary.csv | 54 | PARTIAL_EXPERIMENTAL_EVIDENCE | Controlled action-space/frozen-policy benchmark not executed |
| MD3-F07 | figures/md3_f07.png | tables/local_destination_popularity.csv | 38 | COMPLETE_WITH_LIMITATIONS | Historical empirical or repeated-training evidence; not independent validation |
| MD3-F08 | figures/md3_f08.png | tables/run_matched_windows.csv | 61 | PARTIAL_EXPERIMENTAL_EVIDENCE | Controlled action-space/frozen-policy benchmark not executed |