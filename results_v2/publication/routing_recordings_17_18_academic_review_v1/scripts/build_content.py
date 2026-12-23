"""Create review prose, requirement traceability and current navigation from saved evidence."""
from pathlib import Path
import csv,json,os,tempfile
OUT=Path(__file__).resolve().parents[1];ROOT=OUT.parents[2]
def rows(name):return list(csv.DictReader((OUT/'tables'/name).open()))
def fmt(x,n=6):return f'{float(x):.{n}f}'
def percent(x):return f'{100*float(x):.2f}%'
def rel(p):return os.path.relpath(ROOT/p,OUT)
def link(label,p):return f'[{label}]({rel(p)})'
RP='results_v2/routing_policy/';PUB='results_v2/publication/'
S={
'S1':('Combined Master', 'notebooks/plan/masterdocument/FINAL_COMBINED_MASTER_DOCUMENT_NO_CONTENT_OMITTED.docx'),
'S2':('Recording 17 guidelines','notebooks/plan/masterdocument/Final_Routing_Policy_Implementation_Guidelines_Recordings_17_Equation19.docx'),
'S3':('Recordings 18 / 18(2) / 18(3)','notebooks/plan/masterdocument/Three_Recordings_Detailed_Explanation_Updated.docx'),
'S4':('Six-decision document','notebooks/plan/masterdocument/Final_Implementation_Decisions_Six_Pending_Questions.docx'),
'S5':('Recording 16 review',PUB+'recording_16_learning_review_v1/README.md'),
'S6':('E1/E4/E7 verified review',PUB+'recording_17_onehop_review_v1/README.md'),
'S7':('Distribution validation',RP+'recording_18_distribution_validation_v1/README.md'),
'S8':('Controlled learning rate',RP+'recording_18_learning_rate_v1/final_validation.json'),
'S9':('Seed-43 replication',RP+'recording_18_seed_replication_v1/final_validation.json'),
'S10':('EWMA validation',RP+'recording_18_ewma_validation_v1/README.md'),
'S11':('36D approved campaign',RP+'recording_18_multihop_36d_campaign_v1/approved_contract.json'),
'S12':('54D approved campaign',RP+'recording_18_multihop_54d_campaign_v1/approved_contract.json'),
'S13':('Matched three-way evidence',RP+'recording_18_18d_36d_54d_matched_comparison_v1/final_validation.json'),
'S14':('Three-way scientific consolidation',PUB+'recording_18_three_hop_comparison_v1/README.md'),
'S15':('Corrected MD3 two-episode evidence',PUB+'corrected_md3_two_episode_meeting_review/v1/README.md'),
'S16':('Historical MD3 fifty episodes',PUB+'md3_fifty_episode_analysis/README.md')}
req=[]
def requirement(id,src,section,deliverable,status,evidence,limit='',action='None for the bounded deliverable'):
 req.append(dict(requirement_id=id,source_document=S[src][1],source_section=section,requested_deliverable=deliverable,status=status,evidence=evidence,numerical_validation='numeric_validation.json; evidence_provenance.json' if status=='COMPLETE_VALIDATED' else 'See linked evidence and limitation',limitations=limit,remaining_action=action))
C='COMPLETE_VALIDATED';P='PARTIAL';N='PENDING'
requirement('R01','S2','1.2, 1.3','Routing-only Y Eq.19 and separate equal-client Eq.21',C,S['S6'][1],'Charging Z and logical OR are excluded')
requirement('R02','S2','4, 4.1, 4.2','Genuine local memory, raw U1, masks and stored Y examples',C,PUB+'recording_17_onehop_review_v1/memory_examples.csv','Simulation preferences, not actual personal data')
requirement('R03','S2','5','Training-fitted normalization and frozen development transforms',C,RP+'recording_17_eq19_routing_v1/normalization_bounds.json','January-only Recording17 fit; older Recording16 normalizer differs')
for name,sec in [('E1','7 E1'),('E4','7 E4'),('E7','7 E7')]:
 requirement(name,'S2',sec,f'{name} one-hop completed treatment',C,S['S6'][1],'Single seed42 treatment; one-hop E1/E7 also replicated at seed43')
for name,desc in [('E2','36D 64-32 normalized'),('E3','54D 64-32 normalized'),('E5','36D 64-32 normalized plus quantized'),('E6','54D 64-32 normalized plus quantized')]:
 requirement(name,'S2','7; 14; 15',desc,N,'tables/experiment_matrix.csv','128-64 campaigns are not substitutes','Separately authorize the exact missing Recording17 condition; no execution in this closeout')
requirement('R04','S2','8, 14','Three normalized and three quantized 64-32 raw loss curves',P,S['S6'][1],'Only E1 and E4 exist in the requested baseline matrix','Complete E2/E3/E5/E6 before publishing the full baseline curve sets')
requirement('R05','S2','9','Nine model probabilities vs independent utility responses',C,PUB+'recording_17_onehop_review_v1/response_distribution_examples.csv','Empirical means modeled utility decisions, not observed human behavior')
requirement('R06','S2','9.3','Per-context Euclidean and aggregate distances',C,S['S7'][1],'Different estimands; aggregate distance hides local mismatch')
requirement('R07','S2','10','Homogeneous and mixed preference evaluation',C,S['S6'][1],'Evaluation scenarios on mixed-trained networks; not four separately trained populations')
requirement('R08','S3','2.2; six-decision §1','Explicit KL(q||p), zeros and finite numerical reporting',C,S['S7'][1],'Stable logit CE; no arbitrary probability smoothing')
requirement('R09','S3','2.3; six-decision §2','Equal-context and vehicle-frequency weighting',P,S['S7'][1],'Equal-context primary; legacy simulated occupancy is policy-dependent, not observed traffic weights','Obtain independent observation frequencies before a population-exposure claim')
requirement('R10','S3','3.2; six-decision §6','Controlled higher-initial decaying-rate comparison',C,S['S8'][1],'0.1/r with r=1..500 equals 0.1/(1+t), t=0..499; negative result, one seed')
requirement('R11','S4','6','Paired seed replication where feasible',C,S['S9'][1],'Seed42/43 one-hop E1/E7 only; no multi-hop seed robustness')
requirement('R12','S3','3.6; six-decision §5','EWMA Eq.5/6 arithmetic and no-dispatch handling',C,S['S10'][1],'41 tests and one saved slot; standalone features remain population SD, not EWMA deviation')
requirement('R13','S3','4.2; six-decision §3/4','Approved 18D/36D/54D memberships, masks and paths',C,S['S12'][1],'Selected asymmetric sets, not complete square rings; historical north-first labels preserved')
requirement('R14','S3','4.2','36D 128-64 500-round campaign',C,RP+'recording_18_multihop_36d_campaign_v1/final_validation.json','One seed; expanded observations and teacher candidates change together')
requirement('R15','S3','4.2','54D 128-64 500-round campaign',C,RP+'recording_18_multihop_54d_campaign_v1/final_validation.json','One seed; nine immediate actions only')
requirement('R16','S3','2; 4.2; 6','All 36 fixed-teacher/preference distribution comparisons',C,S['S13'][1],'Same 7384 contexts; no causal superiority or significance claim')
requirement('R17','S3','3.4/3.5; 4.1/4.2','Preference-wise immediate U1 and target opportunity',C,S['S14'][1],'Offline modeled scores; no physical routing or satisfaction improvement established')
requirement('R18','S2','8; 12','Useful learning convergence',P,S['S14'][1],'500 rounds and client variability recorded; stable useful convergence unestablished','Assess against documented distribution and utility findings; no automatic extension')
requirement('R19','S2','13 stage3','Specified privacy aggregation mechanism and parameters','BLOCKED',S['S2'][1],'Exact algorithm/parameters absent in supplied guidance','Specify mechanism, threat model/privacy unit, clipping/noise, sampling, accounting and budget before DP training')
requirement('R20','S3','2.4; 5 phase3; 6','Privacy-cost versus distribution-mismatch robustness',N,S['S3'][1],'No matching validated private campaign','After privacy contract is fixed, separately authorize controlled robustness evaluation')
requirement('R21','S2','1.1/1.2; 13','Charging Z / full Eq.19 in this standalone study',N,S['S2'][1],'Existing charging mechanics do not establish a validated Z-label learning arm','Implement and validate full requested scope only in a separately authorized phase')
requirement('R22','S1','1; 5–10','Integrated pricing, dispatch, routing, EV and checkpoint interfaces',P,S['S15'][1],'Corrected 32-slot review and historical 50 episodes exist; full benchmark/EV/privacy evaluation pending','Preserve bounded integrated evidence and scope remaining integration explicitly')
requirement('R23','S2','13; §15','Integrate selected Recording17/18 routing policy into DQN/joint system',N,S['S15'][1],'Existing 169D integrated routing differs from these 18/36/54D standalone models','Version compatibility and idle-only participation before later joint training')
requirement('R24','S1','4; 12','CNN and complete master performance evaluation',P,S['S16'][1],'CNN below historical baseline; full protected benchmarks/EV10/20/30 and privacy outcomes absent','Complete separately authorized master evaluations without using standalone completion as a substitute')
requirement('R25','S2','16, 17','Frozen identities, checkpoints and source preservation',C,'evidence_provenance.json','Historical checkpoints hashed, never loaded in this closeout')
requirement('X01','S3','Scope boundary','Separate proposed multi-step M1–M7 workstream','NOT_IN_CURRENT_SCOPE','Not a mandatory Recording17–18 deliverable','No new plan or approvals requested','None in this documentation closeout')
with (OUT/'requirement_completion_matrix.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(req[0]));w.writeheader();w.writerows(req)
open_items='''# Outstanding source-required work

The completed 128–64 campaigns do not replace Recording 17 §7's 64–32 matrix.

| Item | Status | Exact outstanding requirement |
|---|---|---|
| E2 | PENDING | 36D, 64–32–9, normalized, 500 rounds |
| E3 | PENDING | 54D, 64–32–9, normalized, 500 rounds |
| E5 | PENDING | 36D, 64–32–9, normalized plus quantized, 500 rounds |
| E6 | PENDING | 54D, 64–32–9, normalized plus quantized, 500 rounds |
| Privacy mechanism | BLOCKED | Recording 17 §13 names a later aggregation mechanism without its exact algorithm or parameters. Define threat model/privacy unit, clipping/noise, sampling, release/accounting and budget before any privacy claim or training. |
| Privacy robustness | PENDING | Recording 18 §2.4 and §6 ask whether mismatch changes with privacy cost. No private counterpart exists. |
| Charging Z | PENDING | The current standalone learner uses Y only; full Eq.19 and its OR condition remain outside these completed arms. |
| Routing integration | PENDING for these models | Existing integrated 169D routing and pricing evidence is preserved; the selected 18/36/54D models have not been validated as replacements. Later integration requires version compatibility and idle/unassigned participation. |
| Master evaluation | PARTIAL | Bounded corrected two-episode and historical 50-episode MD3 evidence exists; final benchmarks, EV penetration effects and privacy outcomes remain unvalidated. |

Approved geometry, ordering, masks and tie/path rules remain closed decisions. The negative inverse-round learning-rate and Adam-reset findings do not justify repeating those treatments. Useful convergence and actual physical utility improvements remain unproved; this is a limitation, not an authorization for an optimizer search.

**Next documented milestone:** review the four missing baseline conditions and separately authorize their completion under the existing approved geometry and scientific controls. Freeze the missing privacy specification before a later DP phase. No experiments are launched by this review.

The separate M1–M7 horizon-consistent proposal is not a mandatory Recording 17–18 requirement. It is excluded from this next-work list. No additional timing/cohort/success approvals are requested here.

See [requirement-completion matrix](requirement_completion_matrix.csv) for exact source sections and retained evidence, and [review README](README.md) for authority links.
'''
(OUT/'open_items_and_decisions.md').write_text(open_items)
# Shared document content. Each page is a deliberate, printable scientific unit.
pages=[];figure_count=0;table_count=0

def page(title,paras=(),tables=(),figs=()):
 global figure_count,table_count
 f=[];t=[]
 for name,cap,width in figs:
  figure_count+=1;f.append(dict(file='figures/'+name+'.png',caption=f'Figure {figure_count}. '+cap,width=width))
 for headers,data,caption,widths in tables:
  table_count+=1;t.append(dict(headers=headers,rows=data,caption=f'Table {table_count}. '+caption,widths=widths))
 pages.append(dict(title=title,paragraphs=list(paras),tables=t,figures=f))
u=rows('matched_immediate_utility.csv');dist=rows('matched_distribution_metrics.csv');gaps=rows('teacher_opportunity_gap.csv');tr=rows('training_diagnostics.csv');one=rows('onehop_metrics.csv')
U={(r['group'],r['policy']):r for r in u};D={(r['group'],r['policy'],r['teacher']):r for r in dist};G={(r['group'],r['policy']):r for r in gaps}
page('Routing policy learning: academic review',[
 'Recordings 17, 18, 18(2) and 18(3) | 23 December 2026 | Version 1',
 'Executive finding. The completed 18D, 36D and 54D 128–64 networks each reached 500 genuine NONPRIVATE FedAvg rounds. Larger observation sets and destination teachers improve some imitation measures, but the 18D policy retains the highest immediate modeled U1 across all tested preferences. Numerical completion does not establish useful convergence, observed satisfaction or real-world dispatch benefit.',
 'This review consolidates completed evidence only. It does not train models, generate predictions, change teacher labels, run vehicles, inspect protected March labels or alter historical scientific artifacts. The five main E1/E4/E7/36D/54D checkpoints are hash-verified without loading.',
 'Recording 17 is not fully complete: E2/E3/E5/E6, the four 36D/54D 64–32 normalized and quantized conditions, have no matching validated campaigns in the bounded evidence inventory. Completed 128–64 results are additional capacity experiments. Privacy aggregation and privacy robustness remain pending.',
 'Reading guide: scope and mathematics (pp.2–3), geometry and memory (pp.4–5), learning evidence (pp.6–11), matched outcomes (pp.12–16), requirements and decisions (pp.17–18). Source IDs S1–S16 are listed at the end. Full-precision CSVs accompany rounded display values.'
],tables=[(['Policy','Expected U1','Greedy U1'],[[p,fmt(U['MIXED',p]['expected_immediate_u1']),fmt(U['MIXED',p]['greedy_immediate_u1'])] for p in ['18D','36D','54D']],'MIXED immediate first-hop utility; identical 7,384 February contexts [S13]. Units: dimensionless modeled U1.',[2200,3580,3580])])
page('Scope within the full research architecture',[
 'The Combined Master [S1] defines a coupled NYC ride-hailing system: CNN demand prediction, passenger sensitivity and acceptance, destination-specific pricing DQN, dispatch, private driver repositioning, EV charging and federated routing responses. Aggregate routing probabilities enter later pricing states; they do not replace each driver’s private utility rule.',
 'The present standalone scope is deliberately narrower: U1-only Y labels, public price mean/population-SD features, nine immediate actions, all 1,000 participating clients and NONPRIVATE equal-client FedAvg. No dispatch, battery dynamics, charging Z or pricing learner is active in these campaigns. The full master uses idle/unassigned participants and richer state variables.',
 'Integrated evidence already exists [S15–S16]: the corrected MD3 review contains 32 committed slots and 762,176 OD transitions; an older historical MD3 campaign reached 50 episodes with a later-confirmed sensitivity-cluster defect. These are distinct versioned results. Neither proves that the new standalone models have been integrated or that the full master is complete.',
 'Authority hierarchy: the master defines the full architecture; Recording 17 defines the standalone matrix; Recording 18 defines later validation questions; approved contracts settle executed choices; frozen outputs determine numerical claims. A standalone original journal file was not located in the bounded source collection. Equations are checked against the actual master and meeting transcriptions, not a substitute paper.'
],figs=[('architecture','Standalone public/private interface within the broader master. Schematic, no numerical axes. Private simulation preferences remain local; parameter uploads are NONPRIVATE. Sources: S1 §§1,7–8 and S2 §§1,13.',6.5)])
page('Raw utility, routing-only loss and aggregation',[
 'Private price preference is Pmin_i = c_i × 22.354198442390455 USD, with c_i in {0.5, 1.0, 1.5}. The mixed population contains 500/250/250 clients. Raw unquantized statistics determine teacher utility: U1_i(g) = 0.5 erfc[(Pmin_i − mu_g)/(sqrt(2) max(SD_g, 10⁻⁶))]. This normal-tail model produces a dimensionless opportunity score; it is not a measured satisfaction probability.',
 'Routing-only Equation (19): C_i = −(1/N_i) Σ_n log p_i(Y_n | s_n). One masked softmax converts nine logits to probabilities; infeasible actions have zero probability. Stable log-sum-exp supplies CE. The full paper indicator includes Y OR charging Z; this study specializes to Y and does not claim to implement the full objective.',
 'Equation (21): phi_global = (1/M) Σ_i phi_i_local. Each round broadcasts the global weights, each client takes one Adam step on its deterministically sampled chronological memory, and the platform averages local parameters equally. Adam moments persist locally across broadcasts. The scalar plotted loss is an equal-client mean of local pre-update losses, not the frozen global model’s development loss.',
 'The fixed source population is 192,000 January 6–17 experiences, 192 per client. Development has 7,384 February 16–28 contexts: 52 timestamps × 142 grids. All four preference scenarios use identical public contexts. Raw U1 teacher responses are independent of policy outputs. No private Pmin or client ID is a network feature.'
],tables=[(['Frozen control','Value'],[['Clients / preferences','1,000 / 500–250–250'],['Batch / local steps','64 / one step per client per round'],['Adam / rounds','0.001 / 500 actual aggregations'],['Per-arm updates / presentations','500,000 / 32,000,000'],['Normalization scales (USD)','Mean 145; population SD 166.36326585217066'],['Evaluation','Final frozen checkpoint; zero optimizer updates']],'Core completed-campaign controls [S6, S11–S13]. Learning-rate treatment is separately identified on p.9.',[3900,5460])])
page('Approved geometry changes information and teachers',[
 'The raster has 142 valid 3-km grids on a 16×16 index. One-hop uses nine represented positions; two-hop uses 18 including R13; three-hop uses 27 including R36 and contains the two-hop set. They are selected nested memberships, not full 25/49-cell square neighborhoods. Their directional asymmetry is retained and disclosed.',
 'Each represented position contributes [raw mean USD, raw population SD USD] in the approved order. Normalization preserves interleaving. Boundary/unused cells and missing prices remain explicitly masked; placeholder model values do not mean observed zero fares. Geographic, price-support and utility-evaluable masks remain distinct.',
 'Higher-hop teachers choose among represented destinations using maximum raw U1, then the approved fewest-edge and lexicographic north-first path conventions. Causal support is required at both the target and executed first-hop grid. The network still returns exactly nine immediate actions. Expanded observations, candidate destinations, labels and input-layer parameter counts change together, so this is not an observation-only ablation.',
 'Historical action order is STAY,N,NE,E,SE,S,SW,W,NW. The master’s left-first convention would change 5,720 historical labels; no silent remapping occurred. Later approved 36D/54D campaign contracts [S11–S12] supersede earlier geometry proposals, without rewriting them.'
],figs=[('geometry','Confirmed 9/18/27 position sets. Axes are relative cells (3 km each); boxed origin, north at negative row. Nine physical output actions remain unchanged. Source: confirmed membership arrays and approved campaign contracts.',6.5)])
# Genuine examples: preserve all raw fields in companion CSV; show available values only.
mem=rows('memory_examples.csv');samples=[next(x for x in mem if x['category']==c) for c in ['STAY','MOVE','TIE']]
mt=[]
for a,label in enumerate(['STAY','N','NE','E','SE','S','SW','W','NW']):
 row=[label]
 for r in samples:
  raw=json.loads(r['raw_state']);row += ['NA' if raw[2*a] is None else f'{raw[2*a]:.3f} / {raw[2*a+1]:.3f}',fmt(r[f'utility_{a}'],4) if r[f'utility_{a}'] else 'NA']
 mt.append(row)
page('Saved local memories make the teacher auditable',[
 'These are genuine saved January experiences from the validated one-hop memory export [S6], not new teacher calculations. Private attributes are synthetic research-client preferences, not actual personal data. NA denotes an unavailable candidate; the corresponding action is excluded. The full original raw/model state, grids, masks, source indices and precision are retained in tables/memory_examples.csv.',
 *[f"Example {chr(65+i)} ({r['category']}): client {r['client_id']}, origin {r['origin_grid']}, {r['timestamp']}; Pmin={float(r['pmin']):.6f} USD. Stored Y={r['chosen_y_zero_based']} (zero based), {r['teacher_first_hop_action']}, next grid {r['next_grid']}; gap={float(r['utility_gap']):.9g}; {r['ties']} exact best-utility tie(s). Mask={r['feasible_action_mask']}." for i,r in enumerate(samples)],
 'The selected labels agree with the saved utility maximum and north-first deterministic tie rule. Display rounding does not determine ties. E4 quantizes only model features; its teacher labels and raw U1 remain identical to E1/E7.'
],tables=[(['Action','A: mu / SD','A: U1','B: mu / SD','B: U1','C: mu / SD','C: U1'],mt,'Raw USD statistics and all nine saved U1 values for examples A/B/C. NA is unavailable; full precision and source provenance accompany the report.',[850,1570,1000,1570,1000,1570,1800])])
page('Recording 16: valid implementation, failed behavior',[
 'The earlier 1/2/3-hop study used 18D/50D/98D representations and 192 collection slots, with 129 genuine FedAvg rounds and 129,000 local updates per arm. These are historical controls, not the later selected 18D/36D/54D geometry. Each original policy chose STAY on 623,971 of 624,000 frozen rollout decisions [S5].',
 'Centralized optimization fit the saved training actions much better (83.3198%, 91.5958%, 89.8109%) but generalized poorly in corrected homogeneous-development CE (12.915660, 15.832631, 19.841030 nats). Training-fit ceilings and mixed-development ceilings concern different populations. This evidence does not identify parameter averaging itself as defective.',
 'MASKED_LOGIT_SPACE_CE_V1 corrected probability-underflow reporting using stable masked logits; it changed reported CE, not saved weights or action decisions. The one-hop Adam-reset control left training and both fixed-development confusion matrices unchanged. Tiny CE changes and floating-point residuals are not improved routing. Repeating reset lacks a new justification.',
 'Recording 16 causal prices were verified, but its frozen normalizer used data through February 15; prospective January-only normalization was not established there. Recording 17 separately froze January training bounds. Do not merge these contracts or loss curves.'
],figs=[('stay_dominance','Original Recording16 greedy STAY behavior, from saved historical decisions. This is a distinct experiment/population from the fixed 7,384-context evaluations [S5].',6.0)])
baseone=[r for r in one if r['population']=='MIXED']
# Actual export uses DEV_MIXED in some versions.
if not baseone:baseone=[r for r in one if 'MIXED' in r['population']]
assert len(baseone)==3
page('E1/E4/E7: quantization did not improve this baseline',[
 'E1 and E4 use 18–64–32–9 (3,593 parameters). E7 uses 18–128–64–9 (11,273 parameters). Each completed 500 rounds with matched source examples, preferences, masks and minibatch schedule. Architecture-specific initialization is deterministic; differently shaped weights are not byte-identical.',
 'E4 replaces normalized public values by ten training-fitted interval midpoints. Bounds are frozen for development, out-of-range inputs are counted, and unavailable cells retain their masks. Raw utility and teacher labels are never quantized. Recording 17 discusses normalization versus quantization as an experiment, not a guaranteed improvement.',
 'E7 improves action discrimination, distribution matching and modeled utility relative to E1 at seed42. E4 has worse action and probability metrics. These final-checkpoint observations do not establish a stable learning plateau or physical service benefit. The missing 36D/54D 64–32 conditions cannot be represented by the completed capacity arms.'
],tables=[(['Arm','Accuracy','Non-STAY recall','STAY','Dev. CE'],[[r['arm'],percent(r['accuracy']),percent(r['nonstay_recall']),percent(r['stay_fraction']),fmt(r['masked_ce'])] for r in baseone],'One-hop MIXED frozen development; 7,384 contexts and 1,000 responses per context. CE in nats [S6].',[1100,1950,2410,1500,2400])],figs=[('onehop_loss','E1 versus E7, raw equal-client local routing-only Equation (19) CE. X: actual rounds; Y: nats. Same one-hop teacher, 1,000 clients per round [S6].',6.3)])
page('Distribution matching is evaluated on the same context',[
 'For each fixed context, p is the model’s nine masked probabilities; q is the frequency of independently utility-selected actions from the 1,000-client population. Homogeneous H05/H10/H15 scenarios evaluate the same mixed-trained model with different private teacher thresholds. They are not separately trained homogeneous networks.',
 'Primary KL(q||p) = Σ_a q_a log(q_a/p_a), in nats, with zero-q terms equal to zero and no arbitrary smoothing. Stable masked CE obeys KL = CE − H(q). Mean per-context L2 = mean ||p−q||₂; distance between aggregate vectors is a different quantity. MSE per action divides squared L2 by nine.',
 'The approved primary summary weights each of 7,384 contexts equally. Supplementary legacy vehicle-frequency/occupancy weights are policy dependent; they are not measured external exposure frequencies. Context heterogeneity and aggregate cancellation prevent interpreting a low aggregate distance as universally accurate response prediction.',
 'The representative saved state below compares every model and teacher using the same timestamp, origin and feasible actions. The model never generates the empirical bars. A common public-state model need not predict each private client’s optimal action; population fit and individual preference identifiability are distinct.'
],figs=[('response','Saved context 3692, all nine actions, MIXED preference scenario. Policy probabilities versus utility-response frequencies; 1,000 modeled responses. X: actions; Y: probability. Source: S6 response_distribution_examples.csv.',6.5)])
page('The rate control was negative; capacity replicated twice',[
 'The controlled learning-rate arm kept E7 architecture, seed42, inputs, labels, client participation and budget fixed while using Adam 0.1/r for actual rounds r=1…500. This is 0.1/(1+t) with zero-based t. It worsened MIXED development KL by 0.400142 nats and expected U1 by 0.020366; greedy STAY reached about 97.43%. It was not promoted [S8].',
 'A separate matched seed43 replication trained E1 and E7 from fresh architecture-specific weights. E7’s primary KL and expected-U1 advantage reproduced in all four preference scenarios. The MIXED E7−E1 KL changes were −0.170678 (seed42) and −0.137596 (seed43); expected-U1 changes were +0.011384 and +0.009886 [S9].',
 'Two paired seeds support a descriptive consistency statement, not statistical significance or broad seed robustness. The multi-hop conditions have one main trained seed each. The learning-rate and optimizer diagnostics do not justify a search or repeating failed treatments in this closeout.'
],tables=[(['Controlled finding','Seed42','Seed43'],[['E7−E1 MIXED KL (nats)','−0.170678','−0.137596'],['E7−E1 expected U1','+0.011384','+0.009886'],['E7−E1 greedy U1','+0.035603','+0.021948']],'Paired capacity effects from saved seed_pair_comparison.csv [S9]. Lower KL and higher U1 are favorable, with different meanings.',[4480,2440,2440])],figs=[('learning_rate','Constant Adam 0.001 versus inverse-round 0.1/r. Equal-context development KL(q||p), nats, by preference; 7,384 contexts per arm/group [S8].',6.2)])
page('EWMA validation is separate from the routing SD feature',[
 'Equation (5): mu_t = alpha × mean(successful dispatch prices) + (1−alpha) mu_previous. Equation (6): deviation_t = beta × mean(|successful price−mu_previous|) + (1−beta) deviation_previous. The reference for the absolute deviation is the previous estimate, not the new mean. Both quantities use USD.',
 'These equations are not a population-variance or population-SD update. Standalone routing retains its historical completed-trip mean/population-SD features. The review does not retrofit EWMA features into trained models. Meeting alpha=beta≈0.1 is a suggestion, not a journal constant; the recorded integrated slot used 0.3/0.3.',
 'Forty-one frozen tests cover arithmetic, coefficient endpoints, no successful dispatch, zero deviation, time boundaries and finite outputs. In zero-dispatch slots the implementation carries both estimates forward and logs the absence of observations; it does not fabricate a mean zero. Missing charging waits are not observed zeros.',
 'A genuine corrected-MD3 Episode1 Slot1 comparison used 4,434 eligible requests, 919 assignments and USD 21,306.70 successful-dispatch revenue. Across 142 grids, 57 had successes and 85 retained their previous values. Maximum mean/deviation discrepancies were 7.11×10⁻¹⁵ / 1.78×10⁻¹⁵ USD [S10].',
 'This is an existing saved-slot arithmetic validation, not a new simulation, full charging-cycle study or proof that EWMA-based routing generalizes. The local slot is March1 00:00–00:30 New York; this closeout reads its frozen aggregate evidence only, never protected March labels.'
],tables=[(['Grid46 quantity','Recorded value'],[['Successful assignments','258'],['Revenue (USD)','5,637.933333'],['Prior mean / deviation (USD)','17.447426937 / 11.638686977'],['Sample mean / previous-mean deviation','21.852454780 / 6.591330947'],['Updated mean / deviation (USD)','18.768935290 / 10.124480168']],'Illustrative saved-grid calculation, alpha=beta=0.3; display rounded [S10].',[4580,4780])])
page('Three 500-round campaigns: lower loss is not convergence',[
 'The approved 18D, 36D and 54D campaigns use 128–64 hidden layers, respectively 11,273 / 13,577 / 15,881 parameters. Each has 500 rounds, 500,000 optimizer updates and 32,000,000 presentations. Pilot updates are excluded. Final frozen evaluation has zero updates and identical February contexts.',
 'All final local losses are lower than their starts. However, continuing late-round slopes, substantial variation across clients and different native teacher labels prevent a useful-convergence claim. Each point is local CE before aggregation, not the development loss of the averaged global model. No intermediate development checkpoint was selected for this comparison.',
 'The expanded arms jointly change observations and teacher opportunities. A lower native-teacher loss cannot isolate architecture, information or label difficulty. Compare fixed-teacher development distributions separately. Saved gradient scopes differ: 54D maximum-gradient reporting in the consolidated table covers late rounds only, not an invented full-run maximum.'
],tables=[(['Policy','Start CE','Final CE','Late50 mean','Final client SD'],[[r['policy'],fmt(r['first_ce'],4),fmt(r['final_ce'],4),fmt(r['late50_mean_ce'],4),fmt(r['final_client_ce_sd'],4)] for r in tr],'Raw client-local routing-only Y CE (nats), 1,000 clients per round [S14].',[1500,1800,1800,2160,2100])],figs=[('threehop_loss','Unsmoothed 500-round equal-client mean CE and client variation. Different native teachers; 500 observations per curve, 1,000 local losses per round. Source: raw_training_curves.csv [S14].',6.5)])
page('Fixed-teacher comparison separates imitation metrics',[
 'The complete matrix contains 3 policies × 3 teachers × 4 preference scenarios = 36 comparisons. Each uses the same 7,384 contexts and compatible nine-action support. The full-precision table includes KL, CE, entropy, Euclidean distance, accuracy, balanced accuracy, non-STAY recall and STAY fraction. All 36 rows reconcile exactly with the authoritative matched-source columns [S13].',
 'Against the fixed three-hop MIXED teacher, 54D has a small KL advantage, but 36D has higher greedy action agreement and non-STAY recall. KL evaluates the full probability vector; accuracy measures only argmax agreement. They need not rank policies identically. Neither is immediate economic utility.',
 'The 54D−36D mixed KL difference is about −0.002604 nats. Its daily direction varies (nine days better, four worse in the saved paired analysis). A marginal mean advantage does not establish robust superiority. Thirteen temporally related development days are not independent trained seeds.'
],tables=[(['Policy','KL(q||p)','Accuracy','Non-STAY recall'],[[p,fmt(D['MIXED',p,'54D']['kl_q_p']),percent(D['MIXED',p,'54D']['accuracy']),percent(D['MIXED',p,'54D']['nonstay_recall'])] for p in ['18D','36D','54D']],'Fixed 54D teacher, MIXED population, identical 7,384 contexts. KL in nats; action measures in percent [S13].',[1400,2600,2600,2760])],figs=[('matched_kl','All 36 matched KL comparisons. X: fixed teacher; Y: policy; color: equal-context KL(q||p), nats; four preference panels. Source: matched_distribution_metrics.csv [S13–S14].',6.3)])
page('Immediate modeled utility favors the one-hop policy',[
 'Expected immediate U1 weights the raw first-hop utilities by all nine model probabilities. Greedy immediate U1 uses the action with maximum model probability. Neither quantity is the teacher’s maximum destination opportunity. All means use the same 7,384 development contexts.',
 '18D has the highest expected and greedy immediate U1 in every homogeneous group and in the 500/250/250 mixture. The same expected/greedy ordering holds on each of the 13 saved development days. This is a descriptive matched result, not an independent-seed confidence statement.',
 'U1 decreases as Pmin rises: this is consistent with the fixed normal-tail utility definition. Calling it observed driver satisfaction would overstate the evidence. There are no newly executed physical trajectories, dispatch gains, waiting-time benefits or passenger outcomes in these standalone comparisons.'
],tables=[(['Group','18D expected / greedy','36D expected / greedy','54D expected / greedy'],[[g,*[fmt(U[g,p]['expected_immediate_u1'])+' / '+fmt(U[g,p]['greedy_immediate_u1']) for p in ['18D','36D','54D']]] for g in ['H05','H10','H15','MIXED']],'Matched first-hop U1, dimensionless. Source: authoritative matched_immediate_utility.csv; six-decimal display [S13].',[1000,2780,2780,2800])],figs=[('immediate_utility','Expected and greedy immediate modeled U1 by preference. Identical development denominator; no physical rollout. Full source precision is retained in the companion table [S13–S14].',6.3)])
page('Distant opportunities do not guarantee a better first move',[
 'Increasing the destination set raises native teacher target opportunity: MIXED 0.916595 → 0.959726 → 0.977938. Yet those same teacher choices have first-hop U1 0.916595 → 0.860011 → 0.844917. The destination statistic evaluates a farther current-snapshot option; the executed action remains one neighboring edge.',
 'Better imitation of an expanded teacher can therefore coexist with lower immediate utility. The teacher labels may direct a vehicle toward a strong farther destination through an unattractive first hop. This horizon mismatch is a possible interpretation of the saved static results, not a demonstrated multi-step outcome or causal mechanism.',
 'No assumption is made about future prices, speed, travel cost or cumulative reward. These results do not show that the distant benefit will materialize after travel. The separate optional multi-step proposal is outside mandatory Recording17–18 next work and is not advanced in this documentation closeout.'
],tables=[(['Native teacher','Target U1','First-hop U1','Gap'],[[p,fmt(G['MIXED',p]['teacher_target_u1']),fmt(G['MIXED',p]['teacher_firsthop_u1']),fmt(G['MIXED',p]['target_minus_firsthop_u1'])] for p in ['18D','36D','54D']],'MIXED native-teacher opportunities on 7,384 contexts; target and first hop refer to the same teacher decisions [S14].',[2100,2420,2420,2420])],figs=[('teacher_gap','Native teacher destination versus first-hop modeled U1. Current-snapshot opportunities, not a realized trajectory. Source: teacher_opportunity_gap.csv [S14].',6.3)])
page('Completion is scoped to the exact requested configurations',[
 'The companion requirement_completion_matrix.csv supplies source document/section, exact deliverable, evidence, status, limitation and remaining action for each review item. COMPLETE_VALIDATED means the named bounded deliverable, never completion of the full research architecture.',
 'The most important remaining experimental gap is source-explicit: Recording17 §7 requires 64–32 normalized and normalized-plus-quantized 36D/54D conditions. Bounded inventory of current Recording17/18 campaign manifests finds no matching completed arms. No curves or outcomes are fabricated from 128–64 campaigns.',
 'Privacy robustness is a later requirement. The supplied guidance names a privacy aggregation mechanism but does not specify its complete algorithm or parameters. Local data retention and FedAvg alone do not imply differential privacy. Existing code is not a validated private counterpart to these experiments.'
],tables=[(['Requirement family','Status','Verified boundary'],[['E1 / E4 / E7 one-hop','COMPLETE_VALIDATED','500 rounds each; matched frozen evaluation'],['36D / 54D 128–64','COMPLETE_VALIDATED','Approved geometry; 500 rounds each'],['E2 / E3 / E5 / E6 64–32','PENDING','Four exact missing baseline conditions'],['Distribution / preference evaluation','COMPLETE_VALIDATED','Independent utility responses; KL and L2'],['Rate control / one-hop replication','COMPLETE_VALIDATED','Negative rate result; seed42/43 capacity'],['EWMA reference / saved slot','COMPLETE_VALIDATED','Not standalone population-SD replacement'],['Useful convergence','PARTIAL','Curves exist; usefulness unproved'],['Privacy mechanism / robustness','BLOCKED / PENDING','No defined and validated private campaign'],['Charging Z / these models in DQN','PENDING','Distinct from existing integrated mechanics'],['Full Master evaluation','PARTIAL','Bounded MD3 evidence; benchmarks remain']],'Concise status sheet. Full row-level source traceability is in requirement_completion_matrix.csv.',[3250,2500,3610])])
page('Research decisions and reproducibility boundary',[
 'The next source-required milestone is the four missing 64–32 conditions under existing approved geometry and controls, subject to separate execution authorization. Do not reopen completed geometry, north-first ordering, target/first-hop support or the approved path rule. Do not repeat the negative rate or Adam-reset treatments without new evidence.',
 'Before DP training, specify the exact aggregation mechanism, protected unit and threat model, clipping/noise, participation sampling, accountant, releases and privacy budget. Then evaluate the documented privacy–mismatch hypothesis under controlled conditions. No privacy cost or guarantee is invented here.',
 'Broader integration remains separate: the master calls for idle/unassigned participation, charging Z and joint pricing/routing. Existing corrected two-episode and historical 50-episode results are preserved, but they neither validate replacement by these standalone models nor finish EV, charging, final benchmark or privacy evaluation.',
 'Preservation and reproducibility. The evidence manifest binds source DOCX/CSV/JSON/figures and final checkpoint hashes; no model was deserialized. The build scripts only copy frozen tables, draw source-backed figures and format documents. All 36 matched metric rows reconcile exactly; two prior mixed-utility decimals differ by at most two float64 units, with authoritative matched-source decimals used here and unchanged six-decimal conclusions.',
 'Limitations: empirical responses are simulated utility choices; source fares proxy opportunities; model selection has development exposure; selected geometry is asymmetric; one multi-hop seed limits robustness; population SD is not EWMA deviation; public inputs cannot identify private individual actions; no physical benefit, causal superiority, significance or convergence is claimed.'
],tables=[(['Source IDs','Authority / retained evidence'],[['S1–S4','Combined Master; Recording17 guide; three Recording18 notes; six-decision document'],['S5–S7','Recording16 diagnostics; E1/E4/E7 review; distribution validation'],['S8–S10','Rate control; seed replication; EWMA validation'],['S11–S14','Approved 36D/54D contracts; matched comparison; scientific consolidation'],['S15–S16','Corrected two-episode review; historical MD3 fifty-episode analysis']],'Exact repository-relative source links and SHA-256 identities are provided in README.md and evidence_provenance.json.',[1700,7660])])
assert len(pages)==16
# Full-page matrices keep all source annotations legible in print.
for idx,title in [(13,'All preference-wise teacher opportunity gaps'),(11,'All 36 matched distribution comparisons')]:
 figures=pages[idx]['figures'];pages[idx]['figures']=[]
 pages.insert(idx+1,dict(title=title,paragraphs=['Each panel uses the same 7,384 February contexts. Full-precision source tables accompany this report; visual annotations are rounded display values.'],tables=[],figures=figures))
pages[4]['tables'][0]['widths']=[840,1840,1000,1840,1000,1840,1000]
(OUT/'report_content.json').write_text(json.dumps(dict(title='NYC Routing-Policy Research Review',review_date='23 December 2026',pages=pages,report_figures=figure_count,report_tables=table_count,sources=S),indent=2,ensure_ascii=False)+'\n')
# Local entry point and source index.
exp=rows('experiment_matrix.csv')
mat='| Experiment | Hops / input | Hidden layers | Preprocessing | Rounds | Status |\n|---|---|---|---|---:|---|\n'+'\n'.join(f"| {r['experiment']} | {r['hops']} / {r['input_dimension']}D | {r['architecture'].replace('-9','')} | {r['preprocessing']} | {r['rounds']} | {r['status']} |" for r in exp)
readme=f'''# Recording 17–18 academic research review

**Review date: 23 December 2026. Documentation-only closeout.** This is the authoritative entry point for the current academic review; historical reviews retain their dated scope.

## Executive summary

The completed 18D/36D/54D 128–64 campaigns each reached 500 genuine NONPRIVATE FedAvg rounds. 54D has a small MIXED KL advantage against the fixed three-hop teacher; 36D has stronger action accuracy and non-STAY recall against that teacher. **18D has the highest immediate modeled expected and greedy U1 in every tested preference group.** Falling local loss does not establish useful convergence, physical improvement or observed satisfaction.

The Recording17 baseline matrix is incomplete: **E2, E3, E5 and E6 remain PENDING**. Their 36D/54D 64–32 normalized/quantized conditions cannot be replaced by 128–64 results. Privacy aggregation and robustness remain unvalidated. The full Master architecture is not complete merely because these standalone experiments finished.

## Review documents

- [Academic PDF](routing_research_review.pdf)
- [Editable Word report](routing_research_review.docx)
- [Editable meeting PowerPoint](routing_research_slides.pptx)
- [Requirement-completion matrix](requirement_completion_matrix.csv)
- [Source-required outstanding work](open_items_and_decisions.md)
- [Figure and table inventory](figure_table_inventory.csv)

## Completed and pending experimental configurations

{mat}

Each completed main arm has 500,000 local updates and 32,000,000 presentations, 1,000 clients and 500/250/250 preferences. Additional completed controls: the E7 inverse-round learning-rate arm and paired seed43 E1/E7 replication. Homogeneous preference scenarios are frozen evaluations of mixed-trained models, not separate training campaigns.

## Findings and interpretation

| MIXED result | 18D | 36D | 54D |
|---|---:|---:|---:|
| Expected immediate U1 | 0.774772 | 0.763474 | 0.761441 |
| Greedy immediate U1 | 0.797035 | 0.769738 | 0.764252 |
| Native teacher target U1 | 0.916595 | 0.959726 | 0.977938 |
| Native teacher first-hop U1 | 0.916595 | 0.860011 | 0.844917 |
| KL versus fixed 54D teacher (nats) | 1.575167 | 1.411380 | 1.408776 |

All means use 7,384 identical February contexts. U1 is dimensionless modeled price opportunity. Different teacher destinations, observations and labels change together; these results are not an observation-only ablation. Static target opportunity is not realized multi-step utility.

Recording16 showed near-universal STAY, poor centralized development CE despite better fit, and a negative Adam-reset action result. Stable logit-space CE repaired reporting underflow, not models. Recording17 uses a separate January-only normalizer. E4 quantization did not improve E1's development discrimination. E7 capacity improved one-hop distribution fit and U1 at seeds42 and43; this does not establish general seed robustness. The controlled 0.1/r schedule worsened outcomes and is not recommended for repetition.

## Scope and sources

The master defines CNN, passenger acceptance, OD-DQN, dispatch, private utility, EV charging and federated/privacy integration. Standalone routing uses U1-only Y, nine immediate actions and all 1,000 clients. Full integrated operation has richer state and idle/unassigned participation. No Z or DP completeness is claimed.

'''+'\n'.join(f'- **{key}:** '+link(name,path) for key,(name,path) in S.items())+'''

The standalone original journal was not located in the bounded repository source collection. Mathematics was checked against the actual master and recording documents, which transcribe the paper; this is disclosed rather than silently substituting a different manuscript. Later approved geometry contracts supersede earlier pending geometry text. Master left-first versus historical north-first and 5,720 affected labels remain disclosed and unchanged.

## Figures and exact tables

'''+ '\n'.join(f"- [{r['title']}]({r['file']})" for r in csv.DictReader((OUT/'figure_table_inventory.csv').open()) if r['kind']=='figure')+'''

- [All 36 matched KL/action comparisons](tables/matched_distribution_metrics.csv)
- [Preference-wise immediate U1](tables/matched_immediate_utility.csv)
- [Destination versus first-hop U1](tables/teacher_opportunity_gap.csv)
- [Raw 500-round curves](tables/raw_training_curves.csv) and [client/late-round diagnostics](tables/training_diagnostics.csv)
- [One-hop metrics](tables/onehop_metrics.csv), [saved memory examples](tables/memory_examples.csv), [independent response distributions](tables/response_distribution_examples.csv)
- [Learning-rate KL](tables/learning_rate_kl.csv) and [paired seed effects](tables/seed_pair_comparison.csv)
- [Campaign/checkpoint identities](tables/experiment_identity.csv)

## Remaining milestones and limitations

Complete the four source-required 64–32 conditions only after separate authorization. Freeze the missing privacy mechanism and parameters before DP robustness testing. Keep charging-Z and integration of these specific standalone models separate from existing bounded MD3 mechanics. Final benchmarks, EV effects, protected evaluation and observed physical utility remain incomplete.

The optional M1–M7 multi-step proposal is not mandatory Recording17–18 work and is excluded from the next-step requirements. No new proposal or approval request is made here.

## Reproduction and validation

[Numeric reconciliation](numeric_validation.json) · [Evidence and source hashes](evidence_provenance.json) · [Final document validation](final_validation.json).

The package scripts read saved evidence and generate documents only; they do not deserialize models, run inference or generate labels. Source CSVs retain their precision. Two prior publication MIXED decimals differ by at most two float64 units; the authoritative matched-source values are used here, with no six-decimal display change. Build and render tooling/version details are recorded in final validation. Document page/slide inspection and link validation are reported only after completion.

Historical datasets, experimental outputs, scientific code and checkpoints are unchanged. The root README is the only existing document updated.
'''
(OUT/'README.md').write_text(readme)
# Root: one current section, retain older body as dated historical reference.
scratch=Path(tempfile.gettempdir())/'recording1718_review';before=(scratch/'root_readme_before.txt').read_text()
old=before.replace('# Hierarchical OD Pricing and Private-Utility Repositioning for NYC Ride-Hailing\n','',1)
old=old.replace('actual two-episode and 50-episode runs not launched.','the corrected two-episode run is now complete ([review](results_v2/publication/corrected_md3_two_episode_meeting_review/v1/README.md)); corrected full-50 qualification remains separate.')
old=old.replace('prepared without training; support/split decisions pending.','historical preparation snapshot; the later approved standalone campaigns and reviews are linked in the current status above.')
old=old.replace('Corrected training results do not yet exist; a separately frozen fresh campaign is required. No training was started.','A fresh corrected two-episode run subsequently completed; see the [corrected review](results_v2/publication/corrected_md3_two_episode_meeting_review/v1/README.md). The preserved historical 50-episode run remains methodologically distinct.')
old=old.replace('**Current status: training and post-training analysis complete.','**29 November historical status: training and post-training analysis complete.')
old=old.replace('Next gate: exact version-matched conditional sensitivity validation, then price feasibility and independent routing evidence before any revised training.','That dated next-gate statement is superseded by the later validation and corrected two-episode evidence linked above.')
prefix='''# Hierarchical OD Pricing and Private-Utility Repositioning for NYC Ride-Hailing

This repository implements an NYC ride-hailing research platform coupling CNN demand prediction, empirical passenger acceptance/sensitivity, OD pricing DQN, dispatch, private vehicle utility, federated routing responses, EV charging and integrated simulation. Differential privacy and full-system effectiveness remain separate unfinished research obligations. Bounded implementation and training evidence do not establish deployment readiness.

## Current Research Status — 23 December 2026

**Authoritative academic review:** [Recording 17–18 review README](results_v2/publication/routing_recordings_17_18_academic_review_v1/README.md) · [PDF](results_v2/publication/routing_recordings_17_18_academic_review_v1/routing_research_review.pdf) · [Word](results_v2/publication/routing_recordings_17_18_academic_review_v1/routing_research_review.docx) · [PowerPoint](results_v2/publication/routing_recordings_17_18_academic_review_v1/routing_research_slides.pptx).

Verified completed work includes Recording16 routing/STAY/optimization investigations; Recording17 E1/E4/E7; Recording18 distribution validation, controlled learning-rate comparison, seed43 E1/E7 replication and EWMA reference validation; the approved 18D/36D/54D 128–64 campaigns; and the fixed-teacher three-way comparison. The current academic closeout consolidates these results without new experiments. Useful convergence is not established.

The corrected MD3 two-episode run is complete with a 32-slot review. The historical 50-episode MD3 run is preserved and has a distinct, later-corrected sensitivity-cluster contract. No completed corrected 50-episode campaign or integration of the new standalone 18/36/54D networks is claimed. CNN underperformance, broader benchmark/EV/charging evaluation and privacy remain limitations.

### Routing experiment matrix

| Experiment | Hop / input | Network | Preprocessing | FedAvg rounds | Scientific status | Evidence |
|---|---|---|---|---:|---|---|
'''
for r in exp:
 evidence='[Review]('+r['evidence']+')' if r['status']==C else '[Missing-condition record](results_v2/publication/routing_recordings_17_18_academic_review_v1/requirement_completion_matrix.csv)'
 prefix+=f"| {r['experiment']} | {r['hops']} / {r['input_dimension']}D | {r['architecture']} | {r['preprocessing']} | {r['rounds']} | {r['status']} | {evidence} |\n"
prefix+='''
Completed main arms use 1,000 clients (500/250/250 private preferences), 500,000 local updates and 32,000,000 presentations per arm. The inverse-round rate control and seed43 E1/E7 replication each retain their own manifests. Historical Recording16 50D/98D models are not the approved 36D/54D conditions.

### Scientific findings

On the same 7,384 February contexts, mixed expected immediate U1 is **0.774772 / 0.763474 / 0.761441** for 18D/36D/54D; greedy U1 is **0.797035 / 0.769738 / 0.764252**. 18D ranks highest in every tested preference group. Against the fixed three-hop MIXED teacher, KL is **1.575167 / 1.411380 / 1.408776 nats**: 54D has a small KL edge, while 36D has stronger action accuracy and non-STAY recall. [Exact matched tables](results_v2/publication/routing_recordings_17_18_academic_review_v1/tables/matched_distribution_metrics.csv) · [Immediate U1](results_v2/publication/routing_recordings_17_18_academic_review_v1/tables/matched_immediate_utility.csv).

Native teacher target opportunity rises with horizon, while its physically executable first-hop U1 falls. Better imitation is therefore distinct from higher immediate modeled utility. All findings are offline modeled outcomes; they do not demonstrate observed vehicle trajectories, dispatch improvements, satisfaction, meaningful convergence or privacy. Multi-hop arms have one primary seed. [Destination/first-hop evidence](results_v2/publication/routing_recordings_17_18_academic_review_v1/tables/teacher_opportunity_gap.csv).

### Remaining required work and implementation boundary

**E2/E3/E5/E6 remain PENDING:** 36D/54D 64–32 normalized and normalized-plus-quantized conditions explicitly requested by Recording17. The 128–64 campaigns are not substitutes. The exact privacy aggregation mechanism/parameters must be specified before privacy-cost robustness training; charging Z and full Equation(19) remain outside these standalone arms. [Requirements matrix](results_v2/publication/routing_recordings_17_18_academic_review_v1/requirement_completion_matrix.csv) · [Outstanding decisions](results_v2/publication/routing_recordings_17_18_academic_review_v1/open_items_and_decisions.md).

Standalone routing uses all-participating 1,000-client NONPRIVATE FedAvg and a U1-only price state. Full master integration involves idle-only participation, pricing feedback, dispatch, EV charging and eventual private aggregation. Existing integrated 169D routing evidence is not proof that the standalone models have been integrated. Approved geometry and ties remain fixed. The optional M1–M7 multi-step workstream is not a mandatory next step in this review.

### Documentation and evidence index

'''+ '\n'.join(f'- [{key}: {name}]({path})' for key,(name,path) in S.items())+'''

- [36D completed campaign](results_v2/routing_policy/recording_18_multihop_36d_campaign_v1/README.md)
- [54D completed campaign](results_v2/routing_policy/recording_18_multihop_54d_campaign_v1/README.md)
- [Final academic package validation](results_v2/publication/routing_recordings_17_18_academic_review_v1/final_validation.json)

Repository roles remain: `src/` scientific implementation, `scripts/` entry points, `tests/` checks, `data/` original/versioned inputs, `models/` checkpoints, `results/` historical evidence, and `results_v2/` current versioned research. Preserve existing workflows and historical source links below.

## Historical documentation and execution snapshots

Everything below retains its original dated scientific scope. Older statements about “latest”, pending launches or next steps are historical, not current execution instructions; the dated current-status section above supersedes them. Historical versions are not interchangeable with the corrected MD3 or Recording17–18 contracts.

'''
old=old.replace('the latest MD3 run is complete through Episode50','the historical uncorrected MD3 run completed Episode50')
(ROOT/'README.md').write_text(prefix+old)
print('Content:',len(pages),'pages',figure_count,'report figures',table_count,'report tables',len(req),'requirement rows')
