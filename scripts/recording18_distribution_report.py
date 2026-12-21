"""Figures and Markdown from Recording 18 validated numerical tables only."""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from src.routing_study.distribution_validation import ACTIONS

COLORS={'E1':'#28639B','E4':'#CB7930','E7':'#16816A'}
GROUPS=['H05','H10','H15','MIXED']

def mdtable(headers,rows):
 return '| '+' | '.join(headers)+' |\n| '+' | '.join(['---']*len(headers))+' |\n'+''.join('| '+' | '.join(map(str,r))+' |\n' for r in rows)


def publish(out,root,docs,summary,per,pairs,examples,weighting):
 figdir=out/'figures';figdir.mkdir(exist_ok=True)
 plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':160})
 fig,axes=plt.subplots(1,2,figsize=(12,4.8),constrained_layout=True)
 for ax,weight,title in zip(axes,['EQUAL_CONTEXT','LEGACY_RECORDING16_HOP1_VEHICLE_FREQUENCY'],['Primary: equal contexts','Secondary: historical policy occupancy']):
  for k,arm in enumerate(COLORS):
   f=summary[(summary.arm==arm)&(summary.weighting==weight)].set_index('scenario').loc[GROUPS]
   ax.bar(np.arange(4)+(k-1)*.24,f.kl_q_p,.24,color=COLORS[arm],label=arm)
  ax.set(xticks=np.arange(4),xticklabels=GROUPS,ylabel='Mean directed KL(q || p), nats',title=title)
 for ax in axes: ax.set_ylim(0,2.3)
 fig.legend(*axes[0].get_legend_handles_labels(),loc='outside lower center',ncol=3,frameon=False)
 fig.savefig(figdir/'kl_by_preference.png');plt.close(fig)
 fig,axes=plt.subplots(2,2,figsize=(11,8),constrained_layout=True)
 for ax,group in zip(axes.flat,GROUPS):
  for arm in COLORS:
   f=per[(per.arm==arm)&(per.scenario==group)]
   ax.scatter(f.euclidean,f.kl_q_p,s=4,alpha=.18,c=COLORS[arm],label=arm,rasterized=True)
  ax.set(title=group,xlabel='Context Euclidean distance',ylabel='Context KL(q || p), nats')
 axes[0,0].legend(markerscale=4);fig.savefig(figdir/'kl_vs_euclidean.png');plt.close(fig)
 fig,axes=plt.subplots(2,2,figsize=(11,7.8),constrained_layout=True)
 for ax,group in zip(axes.flat,GROUPS):
  for arm in COLORS:
   v=np.sort(per[(per.arm==arm)&(per.scenario==group)].kl_q_p.to_numpy())
   ax.step(v,np.arange(1,len(v)+1)/len(v),where='post',label=arm,color=COLORS[arm])
  ax.set(title=group,xlabel='Context KL(q || p), nats',ylabel='Empirical cumulative fraction',ylim=(0,1.01))
 axes[0,0].legend();fig.savefig(figdir/'context_kl_distribution.png');plt.close(fig)
 for context in [0,3692,7383]:
  fig,axes=plt.subplots(2,2,figsize=(12,8.5),constrained_layout=True)
  f=examples[examples.context==context]
  for ax,group in zip(axes.flat,GROUPS):
   g=f[(f.scenario==group)&(f.arm=='E1')].sort_values('action_index')
   ax.bar(np.arange(9),g.empirical_frequency,width=.65,color='#BBBBBB',label='Raw-utility teacher responses')
   for arm in COLORS:
    a=f[(f.scenario==group)&(f.arm==arm)].sort_values('action_index')
    ax.plot(np.arange(9),a.model_probability,marker='o',ms=4,lw=1.4,color=COLORS[arm],label='Student '+arm)
   vals=[f[(f.scenario==group)&(f.arm==a)].context_kl.iloc[0] for a in COLORS]
   ax.set(xticks=np.arange(9),xticklabels=ACTIONS,ylim=(-.02,1.05),ylabel='Probability / response frequency',title=f'{group}: KL E1/E4/E7 = '+ '/'.join(f'{v:.3f}' for v in vals))
  handles,labels=axes[0,0].get_legend_handles_labels()
  fig.legend(handles,labels,loc='outside lower center',ncol=4,frameon=False)
  row=f.iloc[0];fig.suptitle(f'Context {context} • origin {int(row.origin)} • {row.timestamp}\nSame raw state/mask across arms; 1,000 utility responses per preference scenario',fontsize=12)
  fig.savefig(figdir/f'response_context_{context}.png');plt.close(fig)
 eq=summary[summary.weighting=='EQUAL_CONTEXT']
 rows=[]
 for group in GROUPS:
  ss=eq[eq.scenario==group].set_index('arm')
  for arm in COLORS:
   r=ss.loc[arm];rows.append([group,arm,f'{r.kl_q_p:.6f}',f'{r.euclidean:.6f}',f'{r.mse_per_action:.6f}',f'{r.aggregate_euclidean:.6f}'])
 comparison=mdtable(['Preference','Arm','KL (nats)','Mean L2','MSE / action','Aggregate L2'],rows)
 weighted=[]
 for group in GROUPS:
  ss=summary[(summary.scenario==group)&(summary.weighting!='EQUAL_CONTEXT')].set_index('arm')
  weighted.append([group]+[f'{ss.at[a,"kl_q_p"]:.6f}' for a in COLORS])
 variation=[]
 for group in GROUPS:
  r=pairs[(pairs.arm=='E7')&(pairs.scenario==group)&(pairs.metric=='kl_q_p')].iloc[0]
  variation.append([group,int(r.better_count),int(r.equal_within_tolerance),int(r.worse_count),f'{100*r.worse_count/7384:.2f}%',f'{r.min_difference:.6f}',f'{r.max_difference:.6f}'])
 representative=[]
 for context in [0,3692,7383]:
  f=examples[(examples.context==context)&(examples.scenario=='MIXED')]
  r=f[f.arm=='E1'].sort_values('action_index')
  counts=', '.join(f'{x.action}={x.raw_utility_response_count}' for x in r.itertuples() if x.raw_utility_response_count)
  mask=', '.join(r.loc[r.feasible,'action'])
  representative.append([context,counts,mask]+[f'{f[f.arm==a].context_kl.iloc[0]:.6f}' for a in COLORS])
 lines=[]
 for group in GROUPS:
  s=eq[eq.scenario==group].set_index('arm');rank=' < '.join(s.sort_values('kl_q_p').index)
  metric_ranks={m:' < '.join(s.sort_values(m).index) for m in ['euclidean','mse_per_action','aggregate_euclidean']}
  lines.append(f'- **{group}:** KL ranks {rank}; E7−E1 = {s.at["E7","kl_q_p"]-s.at["E1","kl_q_p"]:+.6f} nats. Other ascending rankings: '+ '; '.join(f'{k}: {v}' for k,v in metric_ranks.items())+'.')
 findings='''# Recording 18 distribution-validation findings

The teacher is the saved raw-historical-price/private-Pmin utility maximizer; the student is the shared neural policy. All calculations reuse completed checkpoints' **saved numerical outputs**, with no model loading, inference, response regeneration or training. KL(q || p) is a proposed research metric; the meeting did not finalize it.

## Equal-context results

'''+comparison+'\n'+ '\n'.join(lines)+'''

Each mean uses exactly 7,384 February development contexts. MSE divides squared discrepancy by 9 actions, including masked positions, not by feasible-action count. Mean L2 and the L2 distance between averaged distributions are separately reconciled against the original tables. CE and directed KL use natural logarithms (nats).

For homogeneous one-hot responses, KL equals cross-entropy. For MIXED, cross-entropy is the 0.50/0.25/0.25 average of homogeneous CE, but **KL(MIXED) = CE(MIXED) − entropy(q_MIXED)**. Averaging homogeneous KL would answer a different question and overstate the mixture's distribution discrepancy.

## Variation across contexts

'''+mdtable(['Scenario','E7 better','Equal ±1e−12','E7 worse','Worse %','Minimum ΔKL','Maximum ΔKL'],variation)+'''

These are paired descriptive differences over fixed states, not independent-seed significance tests. Across all states the KL ECDF and full-tail scatter retain every observation; no high-loss examples were clipped or removed. Mean improvement does not imply per-context dominance or calibrated probabilities. The scenario-specific tail quantiles, SD and maxima are in preference_group_comparison.csv; quantiles use the empirical inverse CDF.

## Weighting evidence

'''+mdtable(['Scenario','E1 weighted KL','E4 weighted KL','E7 weighted KL'],weighted)+f'''

A legitimate **saved simulated-vehicle occupancy** comparison exists for the historical Recording 16 one-hop evaluation. Exact UTC-time/grid joins recover 52,000 vehicle observations across the same 7,384 contexts: {weighting['positive_contexts']} have positive counts and {weighting['zero_occupancy_contexts']} have recorded zero occupancy. Missing contexts: zero. Counts range {weighting['min_count']}–{weighting['max_count']}. They were reconciled with 52 original 1,000-vehicle rosters and the existing occupancy export; no trajectory was regenerated.

This is a separately labeled, retrospective **policy-dependent** weighting sensitivity check, not independent real-world NYC occupancy. The historical policy was STAY-dominated; its distribution does not measure how E1/E4/E7 would physically move vehicles. The same fixed spatial weights are used across arms and scenarios; these are not preference-specific occupancy estimates. Equal-context weighting remains primary. No passenger counts or 1,000-response constants are treated as occupancy. January training origins cannot weight February states. Real-world vehicle-frequency weighting remains unavailable.

## Three previously frozen examples

'''+mdtable(['Context','Positive teacher counts (MIXED)','Feasible actions','E1 KL','E4 KL','E7 KL'],representative)+'''

Each teacher distribution contains 1,000 responses. Zero-height bars mean zero teacher selections for that action, or an explicitly infeasible action; they never mean that no vehicles made decisions. Full nine-action counts, masks, probabilities, stable log probabilities and the unchanged raw state are in representative_response_examples.csv. Student curves are distinguished from gray teacher-frequency bars.

These three pre-existing examples are illustrative, not randomly sampled summaries of 7,384 contexts. Their rankings can differ from population averages. Use full per-context distributions and paired differences when judging fit; a few selected examples cannot establish representative probability matching.

## Numerical and scientific limitations

Finite supported saved logits permit stable log-softmax. A masked action has exact probability zero and log probability −infinity; its zero response mass contributes zero. A supported true zero with positive q would give mathematical +infinity, preserved by the analytical implementation. A finite log probability whose exponent underflows is a numerical representation issue and keeps finite KL. No epsilon smoothing, probability clipping or refitting is used. Actual nonfinite results stop publication; the validated dataset's finite/nonfinite counts are explicit in calculation_validation.json.

This one-seed, fixed-February evaluation measures fit to modeled utility responses, not observed human behavior, probability calibration, stationary convergence, personalized optimality or physical routing superiority. Homogeneous H05/H10/H15 scenarios evaluate the same mixed-trained model; no homogeneous training arms were created. The public state excludes private Pmin.

## Roadmap boundary and next action

Historical mean/population SD (ddof=0) price features differ from the master's EWMA mean/mean-absolute-deviation estimates. Master Equation (5) uses alpha for the mean; Equation (6) uses beta for deviation from the previous mean. Suggested alpha/beta values are not approved replacements. No historical feature or utility is changed.

North-first STAY,N,NE,E,SE,S,SW,W,NW actions and deterministic first-maximum teachers remain frozen. The master left-first discrepancy affects 5,720 historical tie labels under alternative priority; random-tie discussion does not replace them. Higher-hop 36D/54D offsets remain unresolved. Routing-only Equation (19), Equation (21) FedAvg, Z/charging, DP, learning rate, and integrated MD3/CNN/DQN behavior are unchanged.

**One next executable research action:** freeze the primary distribution discrepancy and weighting estimand in a versioned evaluation decision, using these directed-KL and weighting results. Keep equal-context KL proposed until that decision; do not start a new learning-rate, multi-hop or DP campaign.
'''
 (out/'scientific_findings.md').write_text(findings)
 scope='''# Scientific scope and authority

The combined master remains the overall authority. Three_Recordings_Detailed_Explanation_Updated.docx is the latest meeting interpretation; it proposes research metrics and experiments, without replacing frozen contracts. Sources and paragraph indices are recorded in requirement_traceability.csv and their SHA256 values in provenance.json.

This package extends only postprocessing: stable directed KL(q || p), nine-action MSE, exact historical-distance reconciliation, paired context summaries and a separately labeled historical occupancy-weighting sensitivity analysis. It reads no protected March labels, performs no new model inference, and does not deserialize checkpoints or regenerate teachers. Original checkpoints are verified by hashes only.

Teacher responses are simulated raw-U1 utility choices, not observed human behavior. E1/E4/E7 share raw contexts, masks and teachers; public model probabilities do not determine the teacher. H05/H10/H15 have private multipliers 0.5/1.0/1.5; MIXED has 500/250/250 clients. All are frozen evaluations of mixed-trained networks.

No changes are made to routing-only Y Equation (19), Equation (21), normalization, quantization, private preferences, histories, action order, geometry, labels, models or any integrated MD3 component. Historical population SD is not master EWMA absolute deviation. Alpha belongs to mean Equation (5), beta to deviation Equation (6). The suggested 0.1 smoothing values, higher learning rate and random ties are not approved replacements. Higher-hop geometry, Z and DP remain pending.

Primary weighting is equal across 7,384 fixed February states. Historical Recording16 simulated occupancy is a secondary policy-dependent spatial measure; real-world vehicle occupancy is unavailable. No constant response counts or trip counts are substituted for vehicle observations.
'''
 (out/'scientific_scope.md').write_text(scope)
 new='Three_Recordings_Detailed_Explanation_Updated.docx'
 requirements=[('same_context_distribution',new,[12,15,16],'COMPLETE','Exact saved logits, counts, context/grid/mask joins; no new inference.'),('directed_kl',new,[19,21,22],'COMPLETE_AS_PROPOSED_METRIC','Stable saved log-softmax; direction/nats/zeros explicit; final primary metric pending.'),('weighting',new,[25,26,27,28],'QUALIFIED_COMPLETE','Equal context primary; exact historical policy-dependent occupancy secondary; no human-observed weights.'),('nine_action_mse',new,[29,30,31],'COMPLETE','Sum squared error divided by N*9.'),('teacher_student_and_preferences',new,[55,59,60,61,62,65,66,68],'COMPLETE','Four frozen preference scenarios, same mixed-trained networks; teacher frequencies separate from student probabilities.'),('smoothing_boundary',new,[74,77,78,79,80],'DOCUMENTED_NO_CHANGE','Alpha mean / beta previous-mean absolute deviation; historical SD differs; no coefficient replacement.'),('higher_hop',new,[87,88],'BLOCKED_OUT_OF_SCOPE','Authoritative geometry/path/indexing unresolved; no new offsets.'),('ties',new,[93,96],'FROZEN_NO_CHANGE','Historical deterministic north-first labels preserved.'),('learning_rate',new,[51,53],'PENDING_OUT_OF_SCOPE','No training or learning-rate treatment.'),('privacy',new,[33,113,114,115],'PENDING_OUT_OF_SCOPE','No DP or privacy-superiority claim.'),('master_equations','FINAL_COMBINED_MASTER_DOCUMENT_NO_CONTENT_OMITTED.docx',[555,556,557,560],'AUTHORITATIVE_PRESERVED','Master equations unchanged; SD-versus-absolute-deviation distinction explicit.')]
 records=[]
 for item,doc,indices,status,evidence in requirements:
  records.append({'requirement':item,'source_document':doc,'zero_based_docx_paragraphs':json.dumps(indices),'source_excerpts':' | '.join(docs[doc][i] for i in indices),'status':status,'evidence_or_boundary':evidence})
 pd.DataFrame(records).to_csv(out/'requirement_traceability.csv',index=False)
 (out/'README.md').write_text('''# Recording 18 — Saved distribution validation v1

Bounded postprocessing of completed Recording 17 E1/E4/E7 (500 NONPRIVATE FedAvg rounds each). **Directed KL is a proposed research metric, not a finalized meeting decision.** No new training, inference, simulation or protected-label access.

## Primary results: equal context weighting

'''+comparison+'''

All three arms use the same 7,384 February contexts, nine-action masks and raw-U1 teachers. Units: KL in nats, L2 dimensionless, MSE squared probability. MSE uses exactly N×9; aggregate L2 is not mean context L2. Full conclusions, individual exceptions and qualified occupancy results are in [scientific findings](scientific_findings.md).

## Read the evidence

- [Scientific scope and master boundaries](scientific_scope.md)
- [Metric definitions and zero/infinity policy](metric_definitions.json)
- [Experiment/source/checkpoint identities](source_identity.json)
- [Per-context metrics](per_context_metrics.csv)
- [Preference comparison: equal and occupancy-weighted](preference_group_comparison.csv)
- [Metric rankings and differences](metric_comparison.csv)
- [Original Euclidean reconciliation](euclidean_reconciliation.csv)
- [Paired E4/E7 context differences versus E1](paired_context_comparison.csv)
- [Occupancy evidence and limitations](context_weighting_evidence.json)
- [Exact historical vehicle-context weights](vehicle_context_weights.csv)
- [All nine probabilities, teacher counts, masks and raw states for three examples](representative_response_examples.csv)
- [Requirement traceability](requirement_traceability.csv)
- [Source hashes and implementation provenance](provenance.json)
- [Calculation validation](calculation_validation.json)
- [Tests](test_results.json)
- [Final validation and artifact hashes](final_validation.json)

## Figures

1. [Directed KL by preference](figures/kl_by_preference.png): equal contexts primary; separately labeled historical-policy occupancy secondary.
2. [KL versus Euclidean on every identical context](figures/kl_vs_euclidean.png): all points retained, no tail clipping.
3. [Context KL distributions](figures/context_kl_distribution.png): complete ECDFs, not selected examples.
4. [Frozen context 0](figures/response_context_0.png)
5. [Frozen context 3692](figures/response_context_3692.png)
6. [Frozen context 7383](figures/response_context_7383.png)

Gray bars are saved utility-teacher frequencies; colored student curves are saved model probabilities. Every scenario has 1,000 responses per context. Zero bars mean zero selections or masked actions, never missing decisions. Each of the three example figures includes H05/H10/H15/MIXED. Examples are not representative sampling evidence; E7 can improve aggregate metrics while worsening individual contexts.

## Reproduction and limitations

From the repository root, the publication calculation is `python scripts/recording18_distribution_validation.py`; it performs only deterministic saved-array/CSV reductions and verifies source hashes before and after calculation. The analytical implementation is `src/routing_study/distribution_validation.py`; focused tests are `tests/test_recording18_distribution_validation.py`. The test runner deliberately excludes model/inference/update tests. Existing evidence is never overwritten.

The original population uses January-only training normalization; development is fixed February data, one seed. Historical features are population SD, not the master's EWMA absolute deviation. North-first deterministic ties, the master left-first discrepancy (5,720 historical labels), and unresolved 36D/54D geometry remain unchanged. Z, DP, higher learning rates and integrated MD3 are outside scope. Modeled raw-U1 responses are not human observations or proof of calibration/convergence.

**Next action:** freeze a versioned primary metric and weighting decision using this evidence before any further routing campaign.
''')
