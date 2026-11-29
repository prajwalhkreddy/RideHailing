"""Build publication documentation from verified projections; no scientific execution."""
from analyze_md3_fifty_episodes import *
import os,re,zipfile,xml.etree.ElementTree as ET

def main():
 z=json.loads((OUT/'experiment_summary.json').read_text());s=pd.read_csv(OUT/'tables/slot_summary.csv');g=pd.read_csv(OUT/'tables/distance_summary.csv');ep=pd.read_csv(OUT/'tables/episode_summary.csv')
 a=pd.read_csv(OUT/'tables/pricing_actions.csv');ad=a.groupby(['category','action','is_fallback'],dropna=False)[['requests','accepted','assigned','revenue']].sum().reset_index();emit('action_summary',ad)
 matched=pd.read_csv(OUT/'tables/matched_windows.csv');emit('matched_aggregate',pd.DataFrame([{c:matched[c].sum() for c in matched if c not in ['first_episode','repeat_episode','ordered_eligible_identity_match'] and not any(t in c for t in ['rate','per_request'])}]))
 # Original empirical fit artifacts are linked, never refitted.
 trace=pd.read_csv(RUN/'master_requirement_traceability.csv')
 trace['post_training_status']='IMPLEMENTED_WITH_RESEARCH_LIMITATIONS';trace['post_training_evidence']='README.md; tables/slot_summary.csv; tables/distance_summary.csv; tables/training_dynamics.csv; tables/federation_routing.csv'
 trace['fully_addressed_by_this_experiment']=False
 trace['post_training_note']='50 episodes completed; independent evaluation, DP, CNN integration and EV-penetration comparisons remain outstanding. Earlier status columns are historical preflight context.'
 emit('master_requirement_traceability',trace)
 # Two additional figures and exact plotted data.
 import matplotlib;matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 plt.rcParams.update({'font.size':10,'figure.dpi':160})
 q=g[g.category.isin(list('0123456'))][['category','acceptance_rate','dispatch_rate']];emit('09_distance_rates_data',q)
 f,ax=plt.subplots(figsize=(8,4));x=np.arange(len(q));ax.bar(x-.18,q.acceptance_rate,.36,label='Accepted');ax.bar(x+.18,q.dispatch_rate,.36,label='Assigned');ax.set_xticks(x,['0–2','2–5','5–10','10–20','20–45','45–75','>75']);ax.set(xlabel='Trip distance category (km)',ylabel='Fraction of eligible requests',ylim=(0,1.05));ax.legend();f.tight_layout();f.savefig(OUT/'figures/09_distance_rates.png');plt.close(f)
 q=ad[~ad.is_fallback].groupby('action').requests.sum().reset_index();emit('10_requested_actions_data',q)
 f,ax=plt.subplots(figsize=(7,4));ax.bar(q.action,q.requests);ax.set(xlabel='Configured action index (0–6)',ylabel='Request exposures (supported contexts)');f.tight_layout();f.savefig(OUT/'figures/10_requested_actions.png');plt.close(f)
 captions=['Gross successful-dispatch revenue; episodes differ in historical demand.','Gross revenue divided by eligible request exposures.','Slot means of eight half-squared Bellman losses; individual update losses were not retained. Linear scale preserves spikes.','Recorded exploration probability after slot updates.','Accepted and assigned requests divided by eligible requests.','Origin-grid routing response L2 change; Episodes 3–50 only.','Proactive OD-distance contexts with zero requests or zero reward; 23,818 contexts per slot.','Same ordered source populations, first versus repeated exposure; descriptive training comparison.','Distance-specific acceptance and assignment; >75 km uses a separate fallback.','Request-weighted selected actions; not all proactive zero-request decisions.']
 figurelinks=[]
 for p,caption in zip(sorted((OUT/'figures').glob('*.png')),captions):figurelinks.append(f'![{caption}](figures/{p.name})\n\n{caption} [Plotted data](tables/{p.stem}_data.csv).')
 # Add available denominators/rates and coverage explicitly.
 text=f'''# Master Document 3: fifty-episode training analysis

Completed development training, not independent policy evaluation. No new training, simulation or inference was used for the aggregation. Full checkpoint restoration is separately recorded in [restoration validation](restoration_validation.json).

## Experiment and validation

50 episodes × 16 slots = **800 slots**, **6,400 pricing optimizer updates**, **800 equal-client NONPRIVATE FedAvg rounds**, final epsilon **0.1**. Seed 42; 5,000 vehicles including 500 EVs. The final checkpoint is [exposure_0800](../../../models/pricing_dqn/md3_episode03_ep50_seed42/exposure_0800/manifest.json). [Completion marker](../../pricing_dqn/2026-11-26_md3_episode03_ep50_continuation/completion.json), [aggregation checks](aggregation_validation.json), [formula checks](formula_validation.json), [test log](tests.log), and [reproducibility manifest](reproducibility_manifest.json) distinguish live completion from retained historical failures.

Episodes 1–35 contain the first chronological pass; Episodes 36–50 repeat windows 1–15. The first pass covers March 1 00:00 through March 12 17:00 New York time using continuous UTC elapsed time across DST. Repeated windows retain learned weights, replay and private memories, including later first-pass observations. They are not prospectively independent reruns. No March17–31 evaluation data were accessed.

## Cumulative results

|Measure|Value|
|---|---:|
|Source request exposures|{z['source_rows']:,.0f}|
|Eligible exposures|{z['eligible']:,.0f}|
|Excluded exposures|{z['source_rows']-z['eligible']:,.0f}|
|Unique eligible historical sources|{z['unique_eligible_sources']:,}|
|Accepted / rejected|{z['accepted']:,.0f} / {z['rejected']:,.0f}|
|Assigned / accepted-unmatched|{z['assigned']:,.0f} / {z['accepted_unmatched']:,.0f}|
|Acceptance / dispatch rate|{z['accepted']/z['eligible']:.4%} / {z['assigned']/z['eligible']:.4%}|
|Assigned among accepted|{z['assigned']/z['accepted']:.4%}|
|Gross successful-dispatch revenue (USD)|{z['gross_revenue']:,.2f}|
|Supported learning reward (USD)|{z['supported_reward']:,.2f}|
|Fallback revenue (USD)|{z['fallback_revenue']:,.2f}|
|Revenue per eligible request / assignment (USD)|{z['gross_revenue']/z['eligible']:.4f} / {z['gross_revenue']/z['assigned']:.4f}|

Source = eligible + excluded; eligible = accepted + rejected; accepted = assigned + unmatched; gross revenue = supported reward + fallback revenue. There are **39,650 combined existing invalid-trip exclusions and two audited invalid civil-time exclusions**. The former saved counter combines nonfinite/negative fare or distance and invalid/nonpositive duration; a finer mutually exclusive breakdown is unavailable without reprocessing raw records. [Two original civil-time exclusions](dst_exclusions.json) remain distinct from eligible passengers. No invalid instant was shifted.

The original Episodes 1–2 reports omit raw-source denominators. Those 32 slot counts are reconciled from identical repeated windows 36–37, after exact ordered eligible-identity equality checks, and explicitly marked in the slot table. This is not a new independent raw-source audit. Unique counts refer to **eligible sources**, not all excluded raw identities.

All 800 request partitions are indexed with hashes; duplicate sources within a slot are rejected. Archived failed-attempt partitions are excluded by an explicit active-path allowlist. [Slot summaries](tables/slot_summary.csv), [episode summaries](tables/episode_summary.csv), [partition index](tables/passenger_partition_index.csv).

## Matched training windows

All **240 paired slots** have identical ordered eligible source identities and zero denominator differences. First-exposure revenue is **USD {z['matched_first_revenue']:,.2f}**, repeated-exposure revenue **USD {z['matched_repeat_revenue']:,.2f}**, a descriptive **{z['matched_revenue_percent_change']:.2f}%** increase. [Paired results](tables/matched_windows.csv) and [aggregate comparison](tables/matched_aggregate.csv) include assignments, acceptance, unmatched, supported/fallback reward and overlapping driver/EV candidate gates. Distance/offer/action distributions are joinable by episode in the accompanying tables.

Differences combine pricing learning, lower exploration, routing-response learning, retained memories and stochastic sensitivity/physical trajectories. No causal DQN-only attribution or statistical independence claim is justified.

## Learning and replay

The median slot-mean Bellman loss is **{z['loss_summary']['50%']:.4f}**, maximum **{z['loss_summary']['max']:.4f}** (Episode 9 Slot 12). Episode 50 Slot 13 still reaches 1,196.2458. The highest spike has gradient norm 2,336.0383 and eight sampled positive-reward counts [0,1,0,3,1,2,1,1]. These are observed associations; sampled TD targets and per-update losses were not persisted, so a specific causal explanation for each spike is unavailable.

**98.6483%** of proactive context transitions have zero reward and **97.4256%** have no request. Of 6,400 minibatches, **2,987 (46.6719%)** have no positive reward; the mean is **0.82734 positive items per batch of 64**. Replay saturates at 100,000 with continued eviction. Sparse reward and nonstationary training complicate interpretation. Recorded loss/gradient values remain finite, but the trajectory does **not establish convergence**. [Dynamics](tables/training_dynamics.csv), [largest spikes](tables/loss_spikes.csv).

## Passenger and driver compatibility

The 2–5 km category has **764,286 requests**, **63,624 accepted (8.3246%)**, and **700,662 passenger-price rejections**. **711,958** distances are below common Lbase (4.616983790655043 km). In the retained equation, positive elasticity and L<Lbase subtract from Pbase, making low ceilings structurally plausible. This is evidence of the current calibrated model and action support, not proof of observed real-world rejection. [Boundary diagnostics](tables/distance_boundary_diagnostics.csv) distinguish actual offer rejection from ceilings below the empirical P1 boundary.

Across all requests, the observed-minimum floor raises **68,355 ceilings ({z['floor_increased']/z['eligible']:.4%})** but changes **zero acceptance outcomes**, including separately checked fallback offers. Floors remain observed empirical minima, not economically validated minimum fares. Raw and bounded ceilings remain in original evidence.

Among **144,375 accepted-unmatched** requests, mutually exclusive recorded gate combinations are: **6,165 no idle vehicle**, **137,985 price gate only**, **207 both price and EV gates**, and **18 EV gate only**. Every unmatched request has zero eligible candidates. These are request-level gate-presence combinations, not unique drivers or individual candidate attribution. Candidate failures can overlap and repeat across requests. Price-gate presence alone does not mean every candidate failed price alone. Waiting-expiry diagnostics are always false by implementation; no independent waiting-time attribution is claimed. Short-distance [0,2) accounts for **108,650 unmatched**. [Gate combinations](tables/unmatched_gate_combinations.csv), [driver diagnostics](tables/driver_diagnostics.csv), [distance summary](tables/distance_summary.csv), [below-1.5 km subset](tables/distance_by_slot.csv).

The empirical draw summaries report realized sampled support, not a new fitted support estimate. Frozen Jan–Feb calibration and weather/time fallbacks remain unchanged. [Conditional draws](tables/conditional_sensitivity_draws.csv), [existing empirical/exponential/Zipf evidence](../meeting_review_03/README.md). OD fallback and sensitivity fallback are different fields.

## Hierarchy, movement and charging

**{z['local_updates']:,} local routing optimizer updates** and 800 global rounds are recorded. All recorded global versions match slot progression. Every one of the 768 measured continuation routing-response changes is nonzero (L2 range 0.13558–1.23385). Source fingerprints and final state rebuilding verify the existing path: private utility experiences → local Adam → equal-client aggregation → next-slot origin routing probabilities → 18-feature OD-distance state. The global response model does not replace private driver utility decisions. January origin-specific destination popularity remains fixed; no per-slot full probability or popularity snapshots are available for retrospective distribution analysis.

There are **133 charging event records** after differencing within-episode cumulative counters. They combine navigation and admission event types; aggregates cannot split these or identify unique vehicles. **Zero completed charging cycles** were recorded in Episodes 3–50; earlier cycle counts were not measured. Full-run charging duration/wait distributions are unavailable. Episodes 3–50 executed reposition and charging-navigation costs total **{z['reposition_utility_cost_ep03_50']:.6f}** and **{z['charging_navigation_utility_cost_ep03_50']:.6f} normalized utility units**, respectively, not USD. EV candidate failures total **9,251**, not unique vehicles. Fleet/energy/reward guards executed at each continuation slot; final restoration independently checks the terminal state. [Routing](tables/federation_routing.csv), [EV and charging](tables/ev_charging.csv).

## Master alignment and limitations

[Requirement traceability](tables/master_requirement_traceability.csv) preserves original preflight assertions as historical columns and adds post-training evidence/status. Master1's objective, EWMA/Bellman implementation, private utility, FedAvg response loop and Master3's distance-conditioned sampling, bounded preferences, feasible actions and local destination state are exercised. This experiment does **not** fully validate either master document.

Remaining limitations: historical-average rather than CNN demand; NONPRIVATE rather than differentially private FedAvg; below-1.5 km/out-of-support sensitivity fallback; sparse replay reward; unvalidated economic floors; historical trip/January representative distance proxy; assumed 120-minute weather persistence and unresolved feature alignment; only seed42 and 10% EV; no independent benchmark evaluation. No net-profit, commission, compensation, DP guarantee or CNN-superiority claims are made.

## Next single experiment — proposed, not executed

Freeze Episode50's pricing and routing weights and run the pre-approved development selection windows: March13 00:00–08:00, March14 08:00–16:00, March15 16:00–24:00 New York. Disable exploration and both optimizers, use identical source requests/initial fleets, and compare mask-valid lowest/reference/highest offer policies. The existing `DistancePricingRuntime.run_slot(policy=...)` and `reference_action(category)` support deterministic mask-valid comparators. A constant Pbase reference from the older benchmark matrix is separately labelled and may violate revised distance masks; it must not be silently treated as a feasible DQN action. Confirm this comparator protocol before execution. March16 is approved development confirmation, not untouched independent final testing; March17–31 remains protected. [Approved windows](../../pricing_dqn/2026-11-20_training_protocol_decision/evaluation_windows.csv), [prior benchmark matrix](../../pricing_dqn/2026-11-20_training_protocol_decision/benchmark_matrix.csv).

## Validation status and evidence gaps

Ten new aggregation tests pass. The combined bounded batch reports **31 passed and one error**: the existing `test_exact_checkpoint_migration` requires retired `exposure_0292/manifest.json`. Rolling retention removed that old generation during successful training. The test and historical evidence are unchanged; this is reported, not bypassed. The final `exposure_0800` restoration, source/component hashes and all 1,276 committed evidence entries pass. The current CSV projection agrees with the checkpoint's 768 committed continuation metrics, and the active evidence file set equals its ledger exactly. [Focused tests](focused_tests.log), [combined tests](tests.log), [package checks](reproducibility_manifest.json), [link checks](documentation_validation.json).

Original raw-source exclusion subreasons, intermediate complete model snapshots, individual TD residuals, full-run charging wait/duration and unique charging vehicles cannot be recovered from available aggregates. Blank fields retain missingness. [Matched distance results](tables/matched_distance_by_slot.csv), [matched action distributions](tables/matched_pricing_actions.csv), [matched operational coverage](tables/matched_operational.csv), and [pass totals](tables/pass_summary.csv) supplement the paired revenue table.

## Figures and reproducibility

{chr(10).join(figurelinks)}

[Data dictionary](DATA_DICTIONARY.md). Reproduce aggregation from repository root with `python -B scripts/analyze_md3_fifty_episodes.py` and `python -B scripts/supplement_md3_analysis.py`; documentation uses `scripts/document_md3_analysis.py`. The partition index is the bounded export mechanism: read only the listed files for desired episode/slot, preserving source identity and exposure identity. No full passenger duplicate is created.
'''
 (OUT/'README.md').write_text(text)
 # Machine-readable complete column catalog; table-level units and semantic caveats accompany it.
 catalog=[]
 for p in sorted((OUT/'tables').glob('*.csv')):
  for c in pd.read_csv(p,nrows=0).columns:catalog.append(dict(table=p.name,column=c))
 emit('column_catalog',pd.DataFrame(catalog))
 (OUT/'DATA_DICTIONARY.md').write_text('''# Data dictionary

[Complete table/column catalog](tables/column_catalog.csv) enumerates every column. All tables are derived from saved evidence; no new observations or draws are generated.

- `episode`, `slot`: 1-based training exposure positions; `exposure_sequence`: 0-based cumulative slot; `training_pass`: 1 chronological / 2 repeated. `historical_start`: UTC issuance/slot start, half-open 30-minute interval.
- `source_rows`, `eligible`, `excluded`, `accepted`, `rejected`, `assigned`, `accepted_unmatched`, `requests`, `n`: exposure counts unless explicitly labelled unique. `source_count_provenance` flags reconstructed original raw denominators.
- `gross_revenue`, `revenue`, `supported_reward`, `fallback_revenue`, offers and ceilings: USD. `revenue_per_request` divides by eligible requests; `revenue_per_dispatch` divides by assignments. Rates are fractions, not percentages.
- `category`: 0=[0,2), 1=[2,5), 2=[5,10), 3=[10,20), 4=[20,45), 5=[45,75], 6=>75 km. `all` is the full population; `below_1.5_km` overlaps category0 and must not be added to other categories.
- `epsilon` in slot/dynamics tables is exploration probability. `epsilon_*` in distance/conditional draw tables is passenger elasticity (dimensionless). Mean/SD use population moments; min/max describe realized draws. `factor` is dimensionless; action is 0-based configured index.
- `*_sum` stores additive numerators; divide by requests for means. Median columns in boundary diagnostics are per-slot/per-category medians, not additive or pooled medians. `ceiling_below_lowest_supported_offer` in that table refers to the saved empirical `offer_lower` P1 boundary, not necessarily the lowest discrete action.
- `fallback`/`is_fallback` in pricing/floor/distance tables denotes OD-context fallback. `fallback_level`/`condition` are sensitivity pool labels; they are not interchangeable.
- Driver `with_*` and gate combinations count requests with a recorded gate; `*_candidate_failures` count overlapping candidate checks. `no_eligible_candidate` on passenger-rejected rows is a placeholder because driver gates were not evaluated. Only accepted rows support driver-feasibility conclusions.
- `local_updates` is per-slot optimizer work; `local_participants` is recorded continuation client count. `federation_round`, `global_version`, pricing `optimizer_updates`, replay evictions are cumulative counters, not additive totals. `slot_optimizer_updates` is additive. Blank legacy counters mean unavailable, not zero.
- `loss_mean`: mean of eight half-squared Bellman losses per slot; `gradient_mean`: mean global gradient norm. `positive_reward_batch_counts`: eight recorded minibatch counts (batch size64). No per-update loss or TD residual distribution is available.
- `zero_request_contexts`/`zero_reward_contexts`: proactive contexts, not passenger counts. Replay occupancy is transitions. `movement_action_counts`: nine action counts in configured routing order. `routing_probability_L2_change`: dimensionless norm of successive routing-response matrices.
- `charging_events`: cumulative event-list length within an episode. `new_charging_event_records`: within-episode differences. Events may be navigation or admission; not unique vehicles. Completed cycles/reposition costs only cover Episodes3–50. Costs are normalized utility units, not dollars. `seconds`: wall duration; `RSS_bytes`: peak resident-memory bytes.
- Matched columns `_first`, `_repeat`, `_difference`: paired sums or rates and repeat minus first; identity equality is ordered eligible-source equality.
- `path` is repository-relative; `sha256` fingerprints the whole file. `ordered_source_sha256` hashes int64 source IDs in saved row order. Source IDs identify historical observations; episode/slot/source identifies an exposure.

Sources: original revised two-episode CSV partitions and slot metrics; continuation active Parquet partitions, slot metrics, exclusion audits, completion marker and checkpoint manifest/ledger. Archived failed attempts are never included. Missing reason detail, charging wait/duration, original movement counts and intermediate full model snapshots are not reconstructed. Source and output hashes are recorded in the reproducibility manifest.
''')
 root=ROOT/'README.md';old=root.read_text();start=old.index('## Completed fifty-episode Master Document 3 experiment') if '## Completed fifty-episode Master Document 3 experiment' in old else old.index('## Authorized 50-episode MD3 continuation');end=old.index('## Latest Methodology Review',start)
 new=f'''## Completed fifty-episode Master Document 3 experiment

[Scientific analysis, figures, tables and validation](results_v2/publication/md3_fifty_episode_analysis/README.md): **800 slots, 6,400 pricing updates and 800 NONPRIVATE FedAvg rounds**, final epsilon 0.1. Across **2,067,097 eligible exposures** (1,443,603 unique eligible sources), **700,490 accepted**, **556,115 assigned**, **144,375 accepted-unmatched**; gross dispatch revenue **USD 12,526,438.39**. Supported learning reward is USD 12,447,158.90; fallback revenue USD 79,279.49. Two audited civil-time exclusions are preserved.

[Episode table](results_v2/publication/md3_fifty_episode_analysis/tables/episode_summary.csv) · [Matched windows](results_v2/publication/md3_fifty_episode_analysis/tables/matched_windows.csv) · [Final checkpoint manifest](models/pricing_dqn/md3_episode03_ep50_seed42/exposure_0800/manifest.json). Repeated windows have identical eligible source identities and 23.35% higher descriptive training revenue. Persistent loss spikes, sparse rewards, driver-price incompatibility and 2–5 km passenger rejection preclude a convergence or causal-effect claim. Historical-average demand, assumed weather persistence, empirical floors, a single 10% EV fleet and nonprivate federation remain explicit limitations. Next: frozen-policy development-window benchmarks, not protected evaluation. Historical sections below describe their original scope.

'''
 root.write_text(old[:start]+new+old[end:])
 print('Documentation written')
if __name__=='__main__':main()
