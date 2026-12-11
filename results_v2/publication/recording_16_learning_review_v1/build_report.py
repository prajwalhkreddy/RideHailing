"""Editable Word and PDF from one reviewed content model; no scientific execution."""
from pathlib import Path
import json, html
import pandas as pd
from docx import Document
from docx.shared import Inches,Pt,RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,Image,PageBreak
from reportlab.lib.styles import getSampleStyleSheet,ParagraphStyle
from reportlab.lib import colors
from PIL import Image as PILImage
B=Path(__file__).resolve().parent
T=pd.read_csv(B/'tables/training_fit.csv');D=pd.read_csv(B/'tables/corrected_development.csv');O=pd.read_csv(B/'tables/original_frozen_performance.csv');R=pd.read_csv(B/'tables/adam_reset_training.csv');RD=pd.read_csv(B/'tables/adam_reset_development.csv')
L=pd.read_csv(B/'sources/prior_review/tables/loss_diagnostics.csv');P=pd.read_csv(B/'sources/prior_review/tables/preference_performance.csv')
REQ=pd.read_csv(B/'requirement_completion_matrix.csv');DEC=pd.read_csv(B/'scientific_decisions_and_pending_work.csv')
pages=[]
def page(title,sub=''):p={'title':title,'subtitle':sub,'items':[]};pages.append(p);return p['items']
def para(p,t):p.append({'kind':'paragraph','text':t})
def table(p,headers,rows,caption,widths=None):p.append({'kind':'table','headers':headers,'rows':rows,'caption':caption,'widths':widths})
def fig(p,path,caption,height=2.55):p.append({'kind':'figure','path':'figures/'+path,'caption':caption,'height':height})
def pct(v):return f'{100*v:.4f}'
def num(v):return f'{v:.6f}'
p=page('Recording 16: learning review','NONPRIVATE academic progress and scientific decisions | Version 1')
para(p,'The standalone routing implementation and matched experiments are complete. Useful federated decision learning has not been demonstrated: the original policies select STAY whenever it is evaluable, including on their training data. The completed Adam-state reset control does not recover movement-label discrimination. Differential-privacy training remains a scientific decision gate, not the next automatic execution step.')
table(p,['Evidence layer','Verified finding'],[
['Implementation','Three 192-slot arms; 129 FedAvg rounds and 129,000 local updates per arm.'],
['Original frozen behavior','623,971 / 624,000 decisions are STAY in each arm (99.9954%).'],
['Learnability control','Central training accuracy 83.32%, 91.60%, 89.81%; FedAvg approximately 65-67%.'],
['Generalization','Central improves development agreement but has much worse corrected CE.'],
['Adam reset','Exactly unchanged train and fixed-development confusion counts; small CE improvements only.'],
['Numerical correction','Stable masked-logit CE replaces six invalid infinite central development summaries.']],'Table 1. Decision-relevant evidence; different populations are identified on subsequent pages.',[.24,.76])
para(p,'Scientific interpretation: a tested protocol-level fitting failure is observed. Neither parameter averaging itself, private-preference ambiguity alone, nor persistent local Adam state has been established as the dominant cause. Decreasing local loss is insufficient evidence of convergence to a useful policy.')
para(p,'Decision requested: freeze the useful-learning criteria and one remaining optimizer-mechanism question before authorizing further fitting. Do not repeat Adam-reset trials without a new hypothesis. Before DP, also freeze the privacy unit, release boundary, accounting and numerical budget.')
para(p,'Scope: completed evidence only. This package performs table arithmetic, hash checks and document generation; no training, model inference, simulation, resampling or protected March-label access. Sources [S1-S7]; full precision is retained in companion CSVs.')
p=page('1. Architecture and population contracts','Implementation completion is separate from demonstrated policy quality')
para(p,'Causal historical NYC price mean/deviation -> normalized public neighbourhood state -> private U1 teacher destination -> relative first-hop label -> local masked cross-entropy update -> equal-client FedAvg -> frozen nine-action policy. The isolated study uses U1 only, 1,000 available vehicles and zero EV penetration; it does not execute pricing DQN, dispatch, U2 waiting utility or U3 charging utility. [S1, S7]')
para(p,'Observation radii use 18, 50 and 98 features respectively. Every network has 64-ReLU and 32-ReLU hidden layers and nine linear logits. Increasing observation radius never permits a two-hop or three-hop physical action. Geographic, causal-price and utility-evaluable support remain distinct; target and executed first-hop price support are both required.')
table(p,['Population','Period / size','Interpretation'],[
['Original training','Jan 6-17; 192 slots; 192,000 rows/hop','1,000 homogeneous clients; Pmin/Pbase = 1.'],
['Original frozen rollout','Feb 16-28; 624 slots; 624,000 decisions/hop','Policy-dependent occupancy; 50/25/25 preference mix.'],
['Fixed development','Feb 16-28; 142 origins x 4 times x 13 days = 7,384','Common contexts, independent of rollout occupancy.'],
['Fixed mixture','22,152 preference comparisons; weighted N = 7,384','0.5/1/1.5 Pbase, weights 0.50/0.25/0.25.'],
['Fitting probe','500 saved training rows; 125 client IDs','Resubstitution diagnostic; not an independent holdout.']],'Table 2. Population boundaries. Local times are New York; saved events retain UTC. [S2-S5]',[.23,.37,.40])
para(p,'The normalization is frozen, but its inherited offline fit extends through February 15 local time. It is not a prospective January-6-only preprocessing fit. Historical trip availability is a documented causal research assumption, not verified TLC publication latency. No new preprocessing fit is performed here.')
para(p,'Support identity: APPROVED_ACTION_SUPPORT_V1. Exact SHA-256: 46ca7d9b6740ea2728d38f924d68e01834b8c53b219d2f87f0e1b0966b385f08. All retained outputs use nine relative actions, ordered STAY, N, NE, E, SE, S, SW, W, NW.')
p=page('2. The original three-hop learning curves','Actual aggregation rounds, not collection slots')
fig(p,'original_three_hop_fedavg_loss.png','Figure 1. Original published NONPRIVATE three-curve figure, copied byte-for-byte. Mean local training CE against actual FedAvg aggregation round; not full-population frozen CE. [S1]',2.8)
table(p,['Hop','Rounds','Updates','First CE','Last CE','Upward steps'],[[str(r.hop),str(r.rounds),f'{r.local_updates:,}',num(r.first_loss),num(r.last_loss),f'{r.upward_steps}/128'] for r in L.itertuples()],'Table 3. Saved aggregation history reconciled with loss diagnostics. CE is in nats. [S1, S7]')
para(p,'Each arm collects 63 warm-up slots, then performs 129 active rounds with 1,000 participants per round. There are 129,000 client-round participations and 8,256,000 example presentations per arm. Each client contributes one update on its latest 64 chronological experiences; successive windows overlap by 63 examples.')
para(p,'Loss falls but remains variable. Last-20-round population SD is 0.05629 / 0.05546 / 0.05581, with negative slopes around 0.008-0.009 nats per round. These traces do not establish a stationary solution, repeatability across seeds, calibrated probabilities or useful frozen decisions. The terminal policy behavior provides stronger evidence against a useful-convergence claim.')
p=page('3. Frozen utility and physical decisions','Classification and modeled utility answer different questions')
fig(p,'utility_regret.png','Figure 2. Original frozen rollout. Selected-target U1 is derived as maximum reachable U1 minus target regret; immediate achieved U1 is the actual first-hop utility. Both are dimensionless. [S1, S2]',2.65)
table(p,['Hop','Agreement %','Immediate U1','Target U1','Immediate regret','Target regret'],[[str(int(r.hop)),pct(r.evaluation_accuracy),num(r.evaluation_achieved_first_hop_u1),num(r.selected_target_u1),num(r.evaluation_one_hop_regret),num(r.evaluation_target_opportunity_regret)] for r in O.itertuples()],'Table 4. Identical 624,000-decision denominators; display rounding only.',[.08,.18,.18,.18,.19,.19])
para(p,'Hop 3 has the highest observed immediate mean U1 (0.751553), only 0.000713 above Hop 1; Hop 2 is slightly lower. No multi-seed uncertainty supports a superiority claim. Larger observation sets increase the available target maximum (0.918677, 0.971155, 0.990360) but do not translate into materially better immediate achieved utility.')
para(p,'Immediate regret = best supported one-hop U1 - achieved first-hop U1. Target regret = best reachable target U1 - best target U1 associated with the chosen action. The separately saved reachable-utility gap compares the reachable maximum with immediate U1. These comparators must not be interchanged.')
para(p,'All arms make only 29 moves, in the first development slot where STAY is unsupported: Hop 1 E=29; Hop 2 NE=24, SE=5; Hop 3 N=5, NE=9, SE=15. Thereafter every arm stays. No invalid action or empty evaluable context is reported. More movement would not inherently mean better utility. U1 is a modeled price-tail utility, not observed driver satisfaction.')
p=page('4. STAY collapse is already present in training','Support scarcity and private ambiguity do not explain its scale')
fig(p,'stay_dominance.png','Figure 3. Original training teachers contain substantial movement supervision. Predicted STAY differs across populations because support and occupancy differ. [S2, S3]',2.05)
para(p,'Training teacher STAY frequencies are 64.5177%, 66.9896% and 66.6677%; roughly one-third of labels are movement. Yet all 191,923 STAY-supported training rows per hop predict STAY. Balanced accuracy is approximately 11.15%, close to equal recall from recognizing only one of nine classes. Fixed development predicts STAY on 7,196 / 7,384 contexts (97.4540%).')
para(p,'The saved logit audit shows a strictly positive STAY advantage wherever supported, not an argmax tie. Later rollout contexts all have evaluable movement choices; mask scarcity explains forced departures but not immobility. Feature order, restored weights and masks were checked in completed diagnoses without a confirmed defect.')
para(p,'Teacher ties still matter for interpreting agreement: 45,295 / 98,551 / 118,345 training rows have a selected STAY label tied with an equally optimal movement. The approved shortest-path tie rule is unchanged. Exact label disagreement need not imply utility loss.')
table(p,['Hop','Training inputs','Training ceiling','Mixed-development ceiling'],[['1','802','100%','83.3830%'],['2','767','100%','85.6413%'],['3','896','100%','86.5791%']],'Table 5. Empirical public-only agreement ceilings use exact float32 state bytes plus mask, and original population weights. [S3, S5]')
para(p,'The earlier 83-87% ceilings apply to mixed February contexts, not homogeneous January training. Central training accuracies exceeding those numbers are not a contradiction or evidence of private-feature leakage. The finite training groups have no conflicting labels; that does not establish a universal Bayes ceiling or guaranteed achievable network accuracy.')
p=page('5. Centralized fitting versus FedAvg','Matched examples do not mean matched optimization trajectories')
fig(p,'fit_vs_development.png','Figure 4. Centralized training fits far more action labels. Development agreement improves but remains far below training. Each panel uses its own explicitly stated population. [S4, S6]',2.6)
table(p,['Hop','Central train %','FedAvg train %','Central dev %','FedAvg dev %'],[[str(h),pct(T[(T.hop==h)&(T.arm=='CENTRAL')].iloc[0].accuracy),pct(T[(T.hop==h)&(T.arm=='FRESH_FEDAVG')].iloc[0].accuracy),pct(D[(D.hop==h)&(D.arm=='CENTRAL')&(D.population=='DEV_PMIN_1')].iloc[0].accuracy),pct(D[(D.hop==h)&(D.arm=='FRESH_FEDAVG')&(D.population=='DEV_PMIN_1')].iloc[0].accuracy)] for h in [1,2,3]],'Table 6. Development is the fixed homogeneous 1x Pbase context set, not the original rollout.')
para(p,'Within each hop, initial weights, seed 42, architecture, batch contents/order, labels, masks, Adam learning rate 0.001, 129,000 optimizer calls and 8,256,000 presentations match. Central makes 129,000 sequential updates using one Adam history. FedAvg makes 129 common-start rounds, one update per client followed by equal-client averaging; local Adam moments persist across rebases. Matching calls cannot equate global update cadence or optimizer trajectories.')
para(p,'Central training balanced accuracy is 64.85% / 80.64% / 78.29%, with non-STAY recall 62.85% / 78.60% / 76.42%. Fresh FedAvg reproduces the original majority-STAY metrics. This establishes avoidable fitting error under the tested federated protocol, not a proof that averaging is defective. No centralized-control utility rollout was executed; improved classification cannot be presented as improved realized vehicle utility.')
p=page('6. Cross-entropy correction and interpretation','A reporting defect, followed by valid evidence of confident errors')
para(p,'The old reporting path applied -log(max(p_teacher, float64_tiny)) to float32 softmax probabilities. The floor rounded to float32 zero; underflowed teacher probabilities therefore produced infinity. Six central development summaries were invalid. Training already used stable masked logit-space sparse CE; this reporting fix did not alter its optimizer objective. [S5, S6]')
para(p,'MASKED_LOGIT_SPACE_CE_V1 computes CE_i = logsumexp(z_valid) - z_teacher, and the weighted mean is sum(w_i CE_i) / sum(w_i). It validates finite logits/losses and teacher-mask validity. Saved corrected evaluation covers 12 development populations with unchanged decision confusion counts and checkpoint weights. Infinity was not clipped or replaced with an arbitrary finite value.')
fig(p,'corrected_ce.png','Figure 5. Corrected fixed homogeneous development CE, including high-loss tails. Central accuracy is better, but probability errors are much costlier. [S6]',2.45)
table(p,['Hop','Central mean','Central median','Central P99','FedAvg mean'],[[str(h)]+[num(D[(D.hop==h)&(D.arm=='CENTRAL')&(D.population=='DEV_PMIN_1')].iloc[0][c]) for c in ['masked_ce','median_ce','p99_ce']]+[num(D[(D.hop==h)&(D.arm=='FRESH_FEDAVG')&(D.population=='DEV_PMIN_1')].iloc[0].masked_ce)] for h in [1,2,3]],'Table 7. All CE values are nats; exact metrics and mixed-population values accompany the report.')
para(p,'Central training CE (2.173911 / 0.873647 / 1.447237) worsens versus FedAvg for Hops 1 and 3 despite higher accuracy. The completed audit bounds their wrong-prediction mean CE below by 12.7212 / 13.8706 nats. Fewer, more confident errors can increase mean CE. These are aggregate bounds, not measured training tails. Central/fresh training per-example tails remain unavailable; finite historical aggregates are explicitly retained, not newly recomputed.')
p=page('7. Adam-state reset: a negative behavioral result','One controlled 1-hop experiment; no justified expansion from this result alone')
fig(p,'adam_reset_negative.png','Figure 6. Resetting local Adam every broadcast changes probabilities slightly but not action outcomes. Training N=192,000; fixed development N=7,384. [S6]',2.5)
table(p,['Metric','Persistent original','Reset'],[[label,fmt(R[R.arm=='ORIGINAL'].iloc[0][k]),fmt(R[R.arm=='FEDAVG_ADAM_RESET_PER_BROADCAST_V1'].iloc[0][k])] for k,label,fmt in [('accuracy','Train accuracy (%)',pct),('balanced_accuracy','Balanced accuracy (%)',pct),('nonstay_recall','Non-STAY recall (%)',pct),('masked_ce','Train CE (nats)',num)]],'Table 8. Same 129-round / 129,000-update / 8,256,000-presentation budget.')
para(p,'Homogeneous development CE falls from 2.470537 to 2.442607; mixed development CE falls from 2.452081 to 2.423815. Train CE falls by 0.003748 nats. Training, homogeneous-development and mixture-development confusion matrices are exactly unchanged. There is no recovered movement discrimination. One seed and one hop limit generalization; reset is not a universal proof that optimizer-state history never matters.')
para(p,'The generated reset README nevertheless recommends 2/3-hop expansion. Source inspection finds strict > comparisons on balanced accuracy and non-STAY recall; CSV round-trip residuals of 5.55e-17 and 6.05e-17 satisfy them despite identical confusion counts. That recommendation is unsupported. This package records the discrepancy without editing the original README, runner or experiment. No Adam-reset repetition is recommended.')
para(p,'Mean global delta norms change from 0.033135 to 0.034929, and mean local delta norms from 0.043921 to 0.045796. These scalar changes do not establish harmful gradient cancellation. No teacher-probability underflow occurs in the new training evidence.')
p=page('8. Mechanisms: diagnosed versus unproven','Use the controls to narrow explanations, not to over-attribute failure')
table(p,['Mechanism / issue','Evidence classification','Interpretation'],[
['Training underfit','OBSERVED','Movement labels remain poorly fitted on original training rows.'],
['Class imbalance / tie structure','OBSERVED','STAY majority and utility-equivalent teacher ties; contribution not isolated.'],
['Private-preference ambiguity','CONFIRMED on mixed contexts','Absent on homogeneous saved training; cannot explain its collapse.'],
['Development shift','OBSERVED','Prices, time range, preference mixture and occupancy differ; causal shares unknown.'],
['Persistent local Adam state','TESTED; negative recovery','Reset does not change actions in this one-hop control.'],
['Averaging cancellation','UNPROVEN','Only scalar norms, not per-round vector/moment alignment, are persisted.'],
['Effective global update cadence','UNRESOLVED','129 federated broadcasts versus 129,000 sequential central steps.'],
['CE reporting underflow','CONFIRMED; versioned correction','Stable-logit evaluation repairs numbers, not policy weights.']],'Table 9. Mechanism inventory synthesized from completed controls. [S2-S6]',[.29,.29,.42])
para(p,'FedAvg uses all 1,000 clients after warm-up, one newest-64 chronological batch per client, broadcast global weights, persistent per-client Adam and an equal-client parameter mean. The accumulation uses float64 before global float32 weights. Nonzero gradients are recorded; a universal zero-gradient explanation is unsupported.')
para(p,'Median round-global change divided by mean local change is 0.765 / 0.542 / 0.598. These values show incomplete alignment, not that averaging causes the failure. The central norm ratio spans 1,000 sequential updates and is not directly comparable.')
para(p,'The fixed 500-row resubstitution probes can include later saved examples during early reporting, but do not choose checkpoints or affect updates. Latest-64 windows repeatedly expose recent examples; terminal local loss and whole-population fit differ. This supports concern about nonuniform fitting, without proving catastrophic forgetting. The experiment stops at a fixed final slot, not an early-stopping optimum.')
p=page('9. Preferences, utility and remaining coverage','Population-level public predictions are not personalized optimal decisions')
table(p,['Hop','Pmin / Pbase','Agreement %','Achieved U1','Immediate regret','Target regret'],[[str(int(r.hop)),f'{r.multiplier:.1f}',pct(r.accuracy),num(r.achieved_first_hop_u1),num(r.one_hop_regret),num(r.target_opportunity_regret)] for r in P.itertuples()],'Table 10. Original mixed rollout: low/medium/high groups contain 312,000 / 156,000 / 156,000 decisions per hop. [S1, S7]',[.07,.17,.18,.18,.20,.20])
para(p,'High-Pmin drivers have lower modeled achieved U1 and larger regret. This follows both the utility definition and observed choices; it is not evidence about their reported satisfaction. The unchanged 1x group still has only 14.51% / 8.98% / 8.11% action agreement in original rollouts, so preference mismatch alone is insufficient to explain poor generalization.')
para(p,'Six approved preference multipliers are 0.25, 0.50, 0.75, 1.00, 1.25 and 1.50. Static support checks cover all six, but learned-policy utility evidence exists only at 0.50, 1.00 and 1.50. No missing preference results are interpolated. Fixed homogeneous diagnostic contexts now exist; they are not matched homogeneous physical rollouts.')
para(p,'Public input contains price statistics, not private Pmin. Identical states/masks can require different teacher actions across private preferences. A common public policy cannot promise individual optimality. Ties further separate exact classification from utility; proposed future acceptance criteria should explicitly address this distinction.')
para(p,'Supported candidate fractions in original evaluation are 98.2987%, 98.5570%, 98.5625%. These are candidate coverage, not nine-action mask coverage. All 624,000 contexts per arm are evaluable, with zero omissions. The evidence does not justify expanding physical action reach or claiming that larger neighbourhoods improve useful learning.')
p=page('10. Recording 16 requirement completion','COMPLETE denotes evidence delivered, not scientific success')
table(p,['ID','Requirement','Status','Evidence / gap'],[[r.id,r.requirement,r.status,r.finding] for r in REQ.itertuples()],'Table 11. Recording 16 and 16(2) roadmap mapped to the completed evidence. Full machine-readable matrix accompanies the package.',[.08,.26,.15,.51])
para(p,'The roadmap requires useful FedAvg learning before a DP comparison. The three-curve deliverable is complete; this prerequisite remains unmet. No DP performance, privacy budget consumption or privacy-induced utility reduction has been observed. Quantization is optional in the roadmap and was not introduced by this consolidation.')
p=page('11. Decisions required before DP training','A decision package, not execution authorization')
for r in DEC.itertuples():
 para(p,f'{r.id} — {r.decision}. {r.question_or_action} {r.constraint}.')
para(p,'Existing privacy notes describe a proposed trusted central aggregator, driver-level replacement sensitivity, clipping before equal-client averaging and composition across releases. They explicitly leave C, noise multiplier, epsilon and delta unresolved. Secure noise and private diagnostic/checkpoint release policy also remain unresolved. Seeded research noise is not an approved secure privacy implementation. [S7]')
para(p,'Recommended next single task: freeze a bounded NONPRIVATE optimization decision protocol addressing effective global-update cadence, with a single controlled question, predefined fit/development/utility criteria and explicit update-vector diagnostics if needed. This is a recommendation for approval, not a newly selected hyperparameter or authorized run. DP and integrated MD3 training should not start from this package.')
p=page('12. Evidence, numerical validity and limitations','Reproducible consolidation with preserved historical evidence')
para(p,'Verification: 75 published artifact SHA-256 checks pass, including all seven original comparison artifacts, corrected development outputs and final reset evidence. The package binds 107 source files, retains original CSV precision, and independently reconciles actual rounds, budgets and reset confusion counts. Source hashes are checked again after document generation. No raw March data or model objects are opened.')
table(p,['Source ID','Authoritative evidence'],[
['S1','Original comparison: action_support_v1/activation_v1/comparison_campaign_v1/comparison/'],
['S2','stay_dominance_diagnosis_v1/'],['S3','frozen_generalization_diagnosis_v1/'],['S4','optimization_isolation_v1/'],['S5','optimization_result_audit_v1/'],['S6','fedavg_optimizer_state_isolation_v1/ and corrected_evaluation_v1/'],['S7','Prior NONPRIVATE review, consolidated Recording 16 roadmap and dp_protocol_decisions.md']],'Table 12. Sources S1-S6 are relative to results_v2/routing_policy/recording_16_standalone_study/. Exact paths and hashes are in evidence_provenance_manifest.json.',[.16,.84])
para(p,'Validation receipts have different meanings. Original completion certifies artifacts and execution; it did not catch infinite central CE. The later audit explicitly failed that numerical gate, and the completed versioned correction now supplies valid development CE. Historical finite training means are retained with their evidence limitation; missing per-example central/fresh training tails are not fabricated.')
para(p,'Uncertainty: one seed; no demonstrated useful convergence; inherited offline normalization; overlapping chronological memories; no independent fitted-model holdout beyond the fixed development period; no causal isolation of averaging, recency or effective global-step budget; no centralized/reset physical-utility rollout; incomplete preference and satisfaction coverage.')
para(p,'Document production: the Word report is rendered to pages and visually checked; the delivered PDF is that Word rendering. The editable slide deck is also rendered and inspected. Artifact, table, figure and link checks are recorded in package_validation.json.')
para(p,'Navigation: README.md links the report, editable slides, original source CSVs, requirement matrix, scientific decisions and provenance. Figures are numbered; numeric tables display rounded values with unrounded companions. This review does not supersede or rewrite any historical experiment.')
(B/'report_content.json').write_text(json.dumps(pages,indent=2))
# Word: explicit standard_business_brief preset; memo masthead.
doc=Document();sec=doc.sections[0]
sec.page_width=Inches(8.5);sec.page_height=Inches(11)
for k in ['top_margin','bottom_margin','left_margin','right_margin']:setattr(sec,k,Inches(1))
sec.header_distance=sec.footer_distance=Inches(.492)
for name,size,color,before,after in [('Normal',11,'202733',0,6),('Title',26,'0B2545',0,10),('Subtitle',12,'55616D',0,10),('Heading 1',16,'2E74B5',16,8),('Heading 2',13,'2E74B5',12,6),('Heading 3',12,'1F4D78',8,4),('Caption',9,'55616D',4,4)]:
 s=doc.styles[name];s.font.name='Calibri';s.font.size=Pt(size);s.font.color.rgb=RGBColor.from_string(color);pf=s.paragraph_format;pf.space_before=Pt(before);pf.space_after=Pt(after);pf.line_spacing=1.1
sec.header.paragraphs[0].text='RECORDING 16  |  NONPRIVATE LEARNING REVIEW  |  v1'
sec.header.paragraphs[0].style=doc.styles['Caption']
f=sec.footer.paragraphs[0];f.alignment=2;f.style=doc.styles['Caption'];f.add_run('Recording 16  •  ');fld=OxmlElement('w:fldSimple');fld.set(qn('w:instr'),'PAGE');f._p.append(fld)
for i,pg in enumerate(pages):
 if i:doc.add_page_break()
 doc.add_paragraph(pg['title'],style='Title' if i==0 else 'Heading 1');doc.add_paragraph(pg['subtitle'],style='Subtitle')
 for it in pg['items']:
  if it['kind']=='paragraph':doc.add_paragraph(it['text'])
  elif it['kind']=='figure':
   path=B/it['path'];im=PILImage.open(path);w=min(6.5,it['height']*im.width/im.height);doc.add_picture(str(path),width=Inches(w));doc.add_paragraph(it['caption'],style='Caption')
  else:
   t=doc.add_table(rows=1,cols=len(it['headers']));t.autofit=False;t.style='Table Grid';weights=it['widths'] or [1/len(it['headers'])]*len(it['headers']);widths=[round(9360*w) for w in weights];widths[-1]=9360-sum(widths[:-1]);pr=t._tbl.tblPr
   pr.find(qn('w:tblW')).set(qn('w:type'),'dxa');pr.find(qn('w:tblW')).set(qn('w:w'),'9360')
   ind=OxmlElement('w:tblInd');ind.set(qn('w:w'),'120');ind.set(qn('w:type'),'dxa');pr.append(ind)
   mar=OxmlElement('w:tblCellMar')
   for edge,v in [('top',80),('bottom',80),('start',120),('end',120)]:e=OxmlElement('w:'+edge);e.set(qn('w:w'),str(v));e.set(qn('w:type'),'dxa');mar.append(e)
   pr.append(mar)
   for col,w in zip(t._tbl.tblGrid.gridCol_lst,widths):col.set(qn('w:w'),str(w))
   rows=[it['headers']]+it['rows']
   for j,vals in enumerate(rows):
    cells=t.rows[0].cells if j==0 else t.add_row().cells
    for c,v,w in zip(cells,vals,widths):
     c.width=Inches(w/1440);c.text=str(v);c.vertical_alignment=1
     for pp in c.paragraphs:
      pp.paragraph_format.space_before=Pt(3);pp.paragraph_format.space_after=Pt(3);pp.paragraph_format.line_spacing=1.05
      for rr in pp.runs:rr.font.size=Pt(9);rr.bold=j==0
     if j==0:
      sh=OxmlElement('w:shd');sh.set(qn('w:fill'),'F2F4F7');c._tc.get_or_add_tcPr().append(sh)
    trpr=t.rows[j]._tr.get_or_add_trPr();no=OxmlElement('w:cantSplit');trpr.append(no)
   rep=OxmlElement('w:tblHeader');t.rows[0]._tr.get_or_add_trPr().append(rep)
   doc.add_paragraph(it['caption'],style='Caption')
doc.save(B/'Recording_16_Learning_Review.docx')
# Independent PDF from identical content; no claim of Word rendering equivalence.
styles=getSampleStyleSheet();styles.add(ParagraphStyle(name='BodyR',fontName='Helvetica',fontSize=10,leading=14,spaceAfter=8,textColor=colors.HexColor('#202733')));styles.add(ParagraphStyle(name='CapR',fontName='Helvetica',fontSize=8,leading=10,spaceBefore=4,spaceAfter=8,textColor=colors.HexColor('#55616D')));styles.add(ParagraphStyle(name='HeadR',fontName='Helvetica-Bold',fontSize=20,leading=25,spaceAfter=10,textColor=colors.HexColor('#0B2545')));styles.add(ParagraphStyle(name='SubR',fontName='Helvetica',fontSize=11,leading=14,spaceAfter=16,textColor=colors.HexColor('#55616D')));styles.add(ParagraphStyle(name='CellR',fontName='Helvetica',fontSize=8,leading=10,wordWrap='CJK'))
def esc(s):return html.escape(str(s)).replace('—',' - ').replace('–','-')
flows=[]
for i,pg in enumerate(pages):
 if i:flows.append(PageBreak())
 flows.extend([Paragraph(esc(pg['title']),styles['HeadR']),Paragraph(esc(pg['subtitle']),styles['SubR'])])
 for it in pg['items']:
  if it['kind']=='paragraph':flows.append(Paragraph(esc(it['text']),styles['BodyR']))
  elif it['kind']=='figure':
   im=PILImage.open(B/it['path']);h=it['height']*72;w=h*im.width/im.height
   if w>468:h*=468/w;w=468
   flows.extend([Image(str(B/it['path']),width=w,height=h),Paragraph(esc(it['caption']),styles['CapR'])])
  else:
   rows=[[Paragraph(('<b>'+esc(v)+'</b>') if j==0 else esc(v),styles['CellR']) for v in vals] for j,vals in enumerate([it['headers']]+it['rows'])]
   weights=it['widths'] or [1/len(it['headers'])]*len(it['headers']);tab=Table(rows,colWidths=[468*w for w in weights],repeatRows=1,hAlign='LEFT');tab.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#F2F4F7')),('GRID',(0,0),(-1,-1),.35,colors.HexColor('#C8CED4')),('VALIGN',(0,0),(-1,-1),'MIDDLE'),('LEFTPADDING',(0,0),(-1,-1),6),('RIGHTPADDING',(0,0),(-1,-1),6),('TOPPADDING',(0,0),(-1,-1),6),('BOTTOMPADDING',(0,0),(-1,-1),6)]));flows.extend([tab,Paragraph(esc(it['caption']),styles['CapR'])])
def furniture(c,doc):
 c.setFont('Helvetica',8);c.setFillColor(colors.HexColor('#647080'));c.drawString(72,762,'RECORDING 16  |  NONPRIVATE LEARNING REVIEW  |  v1');c.drawRightString(540,36,str(doc.page));c.drawString(72,36,'Completed evidence only • No new training or inference')
SimpleDocTemplate(str(B/'Recording_16_Learning_Review.pdf'),pagesize=(612,792),leftMargin=72,rightMargin=72,topMargin=62,bottomMargin=54).build(flows,onFirstPage=furniture,onLaterPages=furniture)
print(json.dumps({'content_sections':len(pages),'figures':sum(it['kind']=='figure' for p in pages for it in p['items']),'tables':sum(it['kind']=='table' for p in pages for it in p['items'])}))
