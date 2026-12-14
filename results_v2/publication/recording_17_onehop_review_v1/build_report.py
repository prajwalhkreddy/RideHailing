"""Publication-only DOCX and text builder; consumes validated CSVs."""
from pathlib import Path
import csv,json,sys
from docx import Document
from docx.shared import Inches,Pt,RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.enum.text import WD_ALIGN_PARAGRAPH
O=Path(__file__).resolve().parent
read=lambda n:list(csv.DictReader((O/n).open()))
comp=read('verified_comparison.csv');late=read('late_round_diagnostics.csv');mem=read('memory_examples.csv');req=read('requirement_completion.csv');contexts=read('fixed_context_examples.csv');resp=read('response_distribution_examples.csv')
get=lambda a,p:next(x for x in comp if x['arm']==a and x['population']==p)
f=lambda x,n=4:f'{float(x):.{n}f}'
pct=lambda x:f'{float(x)*100:.2f}%'
A=['E1','E4','E7'];G=['H05','H10','H15','MIXED'];act=['STAY','N','NE','E','SE','S','SW','W','NW']
e1=get('E1','MIXED');e4=get('E4','MIXED');e7=get('E7','MIXED')
delta=lambda k:float(e7[k])-float(e1[k])
conclusions=f'''# Recording 17 — One-Hop Interim Results

E1, E4 and E7 each completed 500 actual NONPRIVATE FedAvg rounds, 500,000 local optimizer updates and 32,000,000 presentations of the same 192,000 source examples. All three use seed 42 and the same 1,000 clients (500/250/250 price preferences). This is the one-hop interim subset, not completion of the three-hop matrix.

E7 improves training accuracy from {pct(get('E1','TRAIN')['accuracy'])} to {pct(get('E7','TRAIN')['accuracy'])}; mixed-development accuracy improves from {pct(e1['accuracy'])} to {pct(e7['accuracy'])} ({delta('accuracy')*100:+.4f} percentage points). Mixed frozen CE falls from {f(e1['masked_ce'],6)} to {f(e7['masked_ce'],6)} nats, and mean per-state Euclidean distance falls from {f(e1['euclidean_distance'],6)} to {f(e7['euclidean_distance'],6)}. Policy-expected modeled U1 increases by {delta('policy_expected_u1'):+.8f}; policy-greedy modeled U1 by {delta('policy_greedy_u1'):+.8f}.

E4 worsens the main loss, action classification and distribution-matching measurements. It is not uniformly worse on every U1 metric: mixed expected U1 changes by {float(e4['policy_expected_u1'])-float(e1['policy_expected_u1']):+.10f}, while mixed greedy U1 declines. Do not interpret this tiny expected-utility difference as a general quantization advantage.

All last 50-round slopes remain negative. These descriptive diagnostics do not establish stationary or useful convergence; no predeclared stationarity criterion, independent seeds, calibration test or closed-loop routing evaluation is present. E7 improves mean CE while extreme tails worsen (mixed p99 {f(e7['p99_ce'])} versus {f(e1['p99_ce'])}; maximum {f(e7['max_ce'])} versus {f(e1['max_ce'])} nats).

Every development scenario uses the same 7,384 fixed February16–28 contexts and 1,000 simulated utility responses per context. H05/H10/H15 are frozen evaluation preferences, not separately trained homogeneous models. The network sees public mean/SD features, not private Pmin. Utility responses come from saved raw-U1 teacher actions, not policy decisions. Modeled U1 is not observed human satisfaction.

Normalization was fitted on Jan6–17 training memories only. Finite development exceedances are retained in E1/E7; E4 uses training-fitted midpoint bins with documented saturation. Completed-trip availability remains a research assumption. North-first actions and deterministic ties remain unchanged; master left-first priority would alter 5,720 historical tie labels. The 36D/54D offset arrays and ordering remain unresolved. No Z, DP, integrated DQN or MD3 treatment was added.

Next decision: freeze an acceptable NONPRIVATE probability-matching and modeled-utility criterion, then authorize an independent-seed replication of the E1/E7 capacity contrast before treating the gain as robust or proceeding to DP. This package initiates no experiment.
'''
# Human typography: insert missing spaces from source compact identifiers in prose.
for old,new in [('from{','from{')]:pass
(O/'scientific_conclusions.md').write_text(conclusions)
d=Document();sec=d.sections[0];sec.page_width=Inches(8.5);sec.page_height=Inches(11)
for attr in ['top_margin','bottom_margin','left_margin','right_margin']:setattr(sec,attr,Inches(1))
sec.header_distance=sec.footer_distance=Inches(.492)
for name,size,col,before,after in [('Normal',11,'17232E',0,6),('Title',26,'17232E',0,10),('Subtitle',12,'52616E',0,8),('Heading 1',16,'2E74B5',16,8),('Heading 2',13,'2E74B5',12,6),('Heading 3',12,'1F4D78',8,4),('Caption',9,'52616E',4,6)]:
 s=d.styles[name];s.font.name='Calibri';s.font.size=Pt(size);s.font.color.rgb=RGBColor.from_string(col);s.paragraph_format.space_before=Pt(before);s.paragraph_format.space_after=Pt(after);s.paragraph_format.line_spacing=1.1
 if name.startswith('Heading'):s.paragraph_format.keep_with_next=True
for name in ['Table Text','Source Note','Equation']:
 if name not in d.styles:d.styles.add_style(name,1)
 d.styles[name].base_style=d.styles['Normal'];d.styles[name].font.size=Pt(9 if name!='Equation' else 11);d.styles[name].paragraph_format.space_after=Pt(4);d.styles[name].paragraph_format.space_before=Pt(4 if name=='Source Note' else 0)
d.styles['Equation'].font.name='Cambria Math'
h=sec.header.paragraphs[0];h.text='RECORDING 17  |  ONE-HOP INTERIM RESULTS';h.style=d.styles['Caption']
foot=sec.footer.paragraphs[0];foot.alignment=WD_ALIGN_PARAGRAPH.RIGHT
foot.add_run('Source-backed research review  |  ')
fld=OxmlElement('w:fldSimple');fld.set(qn('w:instr'),'PAGE');foot._p.append(fld)
for r in foot.runs:r.font.size=Pt(9)
def p(s,style=None):return d.add_paragraph(s,style)
def heading(s):d.add_heading(s,1)
def page(s):d.add_page_break();heading(s)
def table(headers,rows,widths=None):
 t=d.add_table(rows=1,cols=len(headers));t.autofit=False;t.style='Table Grid'
 widths=widths or [9360//len(headers)]*len(headers);widths[-1]=9360-sum(widths[:-1])
 pr=t._tbl.tblPr
 for name,attrs in [('tblW',{'w':'9360','type':'dxa'}),('tblInd',{'w':'120','type':'dxa'})]:
  el=pr.find(qn('w:'+name))
  if el is None:el=OxmlElement('w:'+name);pr.append(el)
  for k,v in attrs.items():el.set(qn('w:'+k),v)
 mar=OxmlElement('w:tblCellMar')
 for side,val in [('top',80),('bottom',80),('start',120),('end',120)]:
  el=OxmlElement('w:'+side);el.set(qn('w:w'),str(val));el.set(qn('w:type'),'dxa');mar.append(el)
 pr.append(mar)
 for col,w in zip(t._tbl.tblGrid.gridCol_lst,widths):col.set(qn('w:w'),str(w))
 for i,values in enumerate([headers]+list(rows)):
  cells=t.rows[0].cells if i==0 else t.add_row().cells
  row=cells[0]._tc.getparent();rp=row.get_or_add_trPr();n=OxmlElement('w:cantSplit');rp.append(n)
  if i==0:rp.append(OxmlElement('w:tblHeader'))
  for cell,value,w in zip(cells,values,widths):
   cell.width=Inches(w/1440);cell._tc.get_or_add_tcPr().find(qn('w:tcW')).set(qn('w:w'),str(w));cell.text=str(value)
   for para in cell.paragraphs:para.style=d.styles['Table Text']
   if i==0:
    shade=OxmlElement('w:shd');shade.set(qn('w:fill'),'F2F4F7');cell._tc.get_or_add_tcPr().append(shade)
    for run in cell.paragraphs[0].runs:run.bold=True
 return t
def fig(file,caption,width=6.5):d.add_picture(str(O/'figures'/file),width=Inches(width));p(caption,'Caption')
def source(s):p('Source: '+s,'Source Note')
# 1
p('Recording 17 —\nOne-Hop Interim Results','Title');p('E1 normalized • E4 ten-bin quantization • E7 capacity comparison','Subtitle')
p('Scientific review of completed 500-round NONPRIVATE experiments. Evidence-only consolidation; no training, inference or simulation performed.')
heading('Capacity improves the tested one-hop policy')
p(f"E7 improves mixed-development action accuracy by {delta('accuracy')*100:.2f} percentage points and mean per-state distribution distance by {-delta('euclidean_distance'):.4f}. Its modeled expected and greedy U1 also improve. This is a controlled one-seed result, not evidence of closed-loop routing superiority.")
table(['Mixed-development measure','E1','E4','E7'],[[label,*[(pct(get(a,'MIXED')[key]) if percent else f(get(a,'MIXED')[key])) for a in A]] for label,key,percent in [('Accuracy','accuracy',True),('Balanced accuracy','balanced_accuracy',True),('Non-STAY recall','nonstay_recall',True),('Greedy STAY fraction','stay_fraction',True),('Frozen CE (nats)','masked_ce',False),('Mean per-state distance','euclidean_distance',False),('Policy-expected U1','policy_expected_u1',False),('Policy-greedy U1','policy_greedy_u1',False)]],[4050,1770,1770,1770])
source('verified_comparison.csv; 7,384 identical contexts per scenario. MIXED uses 500/250/250 preference counts.')
p('E4 worsens the principal learning and probability-matching measurements. Its expected mixed U1 is virtually unchanged, while its greedy U1 decreases. Improvement and failure are metric-specific.')
p('Decision boundary: one-hop implementation and evaluations are complete; higher-hop geometry, robust convergence, privacy and integrated-system conclusions remain open.')
# 2
page('1. Matched experiment and source contract')
table(['Condition','Frozen definition'],[['Training population','192,000 unique saved examples; 192 chronological records per client'],['Training period','January 6–17; fixed original occupancy contexts'],['Development','February 16–28; 52 timestamps × 142 origins = 7,384 contexts'],['Clients / preferences','1,000 clients; 500/250/250 at 0.5/1.0/1.5 × Pbase'],['Pbase','$22.354198442390455; private Pmin = multiplier × Pbase'],['Optimizer','Adam 0.001; batch 64; one local step; persistent per-client moments'],['Aggregation','Equal-client FedAvg; float64 parameter accumulation, float32 broadcast'],['Budget / seed','500 rounds; 500,000 local updates; 32,000,000 presentations; seed 42'],['Treatment','E4: quantization only. E7: widths 64/32 → 128/64 only.'],['Parameters','E1/E4: 3,593; E7: 11,273. Shape-specific deterministic initialization.']],[2400,6960])
p('The 18D state contains public mean and population-standard-deviation prices for nine relative positions. It excludes private Pmin and client identity. All arms preserve the same teachers, masks, memory order and complete 500-round minibatch sequence.')
p('One-hop actions: STAY, N, NE, E, SE, S, SW, W, NW. Geographic feasibility and causal price support remain distinct; the approved common utility-evaluable mask controls labels, local CE and evaluation.')
p('Source identities, checkpoint SHA256 values and all checked files are recorded in evidence_provenance_manifest.json. Checkpoints were hashed, not instantiated as models.')
source('Original scientific/frozen contracts, training_population_manifest.json, normalization_bounds.json and 1,500 committed round partitions.')
# 3
page('2. Routing-only Equation (19) learning')
p('For client c and its local minibatch B, the Y-only objective is:')
p('L_c = −(1 / |B|) Σᵢ log pθ(Yᵢ | xᵢ, Mᵢ)','Equation')
p('The plotted value is the mean of 1,000 pre-update client-local losses at each communication round. Cross-entropy uses natural logarithms (nats) and one masked softmax. Charging Z and the paper’s Y-or-Z condition are omitted explicitly.')
fig('loss_E1_E4.png','Figure 1. E1 versus E4: all 500 raw, unsmoothed client-local Equation (19) values.')
fig('loss_E1_E7.png','Figure 2. E1 versus E7: increasing capacity lowers the recorded local objective.')
source('sources/E1, E4 and E7/aggregation_history.csv; no moving-average smoothing.')
# 4
page('3. Variability and late-round behavior')
fig('variation_and_late_rounds.png','Figure 3. Across-client variation and raw final 50 rounds. The spread is not an independent-seed confidence interval.')
table(['Local CE diagnostic','E1','E4','E7'],[[label,*[f(r[key],n) for r in late]] for label,key,n in [('Round 1','first_loss',6),('Round 500','last_loss',6),('Rounds 451–500 mean','mean_451_500',6),('Across-round SD (last 50)','sd_451_500',6),('Last-50 slope (nats/round)','slope_per_round_451_500',7),('Change vs rounds 401–450','late_mean_change',6),('Mean client SD (last 50)','mean_client_sd_451_500',6)]],[4050,1770,1770,1770])
p('All three last-50 slopes remain negative. Loss is still improving on average; the observed variation and single run do not establish a stationary limit. The linear slope is descriptive, not a significance test, because rounds reuse memories and are serially dependent.')
p('Equation (21) is the equal-client parameter-averaging operation. It is not this loss curve. Frozen CE is evaluated on a single final global model; local CE is measured during client-specific optimization. Their magnitudes and meanings must remain separate.')
source('client_loss_variation.csv; late_round_diagnostics.csv. Raw client records remain in each arm’s rounds/ directory.')
# 5
page('4. Fitting versus development generalization')
fig('action_metrics.png','Figure 4. Training discrimination and frozen mixed-development accuracy. Percentages use their own stated populations.')
table(['Training measure','E1','E4','E7'],[[label,*[(pct(get(a,'TRAIN')[key]) if percent else f(get(a,'TRAIN')[key])) for a in A]] for label,key,percent in [('Accuracy','accuracy',True),('Balanced accuracy','balanced_accuracy',True),('Non-STAY recall','nonstay_recall',True),('Greedy STAY fraction','stay_fraction',True),('Frozen CE (nats)','masked_ce',False)]],[4050,1770,1770,1770])
p(f"E7 training accuracy is {pct(get('E7','TRAIN')['accuracy'])}; mixed-development accuracy is {pct(e7['accuracy'])}. The gap remains substantial. Development STAY falls from {pct(e1['stay_fraction'])} to {pct(e7['stay_fraction'])}, while non-STAY recall improves from {pct(e1['nonstay_recall'])} to {pct(e7['nonstay_recall'])}.")
p(f"Mean CE improves, but tail losses do not uniformly improve: mixed-development p99 rises from {f(e1['p99_ce'])} to {f(e7['p99_ce'])} nats and maximum CE rises from {f(e1['max_ce'])} to {f(e7['max_ce'])}. Neither calibrated probabilities nor universally better predictions have been demonstrated.")
source('Saved training/development logits, masks and labels; evaluation_metrics.csv and action_confusion.csv. No new forward pass.')
# 6
page('5. Response distributions: two distances')
p('For each fixed state, 1,000 private utility-based responses define the empirical frequency vector q. The learned masked-softmax vector p is compared with q. Model predictions never generate the response frequencies.')
p('Mean per-state distance = (1 / N) Σⱼ ‖pⱼ − qⱼ‖₂','Equation')
p('Aggregate distance = ‖(1 / N) Σⱼ pⱼ − (1 / N) Σⱼ qⱼ‖₂','Equation')
table(['MIXED distance','E1','E4','E7'],[['Mean per-state',*[f(get(a,'MIXED')['euclidean_distance'],6) for a in A]],['Between aggregate vectors',*[f(get(a,'MIXED')['distance_between_aggregate_distributions'],6) for a in A]]],[4050,1770,1770,1770])
p('The aggregate measure can be small even when individual states are mismatched. It is not interchangeable with mean per-state distance. These are unitless Euclidean distances between nine-action distributions; they are not Equation (19) losses.')
fig('response_context_0.png','Figure 5. Pre-existing example context 0, unchanged across arms. Zero-height bars retain all nine action positions.')
p('Selected states 0, 3692 and 7383 were already exported by the experiments; they are illustrative, not performance-selected or representative-sampling estimates. Every figure uses MIXED 500/250/250 preferences and exactly 1,000 valid responses.')
source('response_distribution_examples.csv; fixed_context_examples.csv; source aggregate_response_comparison.csv.')
# 7
page('6. Fixed contexts and feasible actions')
for row in contexts:
 mask=json.loads(row['feasible_mask']);j=row['context'];rr=[next(r for r in resp if r['arm']==a and r['group']=='MIXED' and r['context']==j) for a in A]
 p(f"Context {j} | origin {row['origin']} | {row['timestamp']} UTC")
 p('Feasible actions: '+', '.join(a for a,b in zip(act,mask) if b)+'. Distances E1/E4/E7: '+ ' / '.join(f(r['euclidean_distance'],6) for r in rr)+'.','Source Note')
fig('response_context_3692.png','Figure 6. Context 3692: the model distributions and raw-utility response frequencies share one feasibility context.')
fig('response_context_7383.png','Figure 7. Context 7383: boundary masks are preserved; no unavailable action is assigned probability.')
# 8
page('7. Preference groups and modeled utility')
p('Each scenario evaluates all 7,384 contexts with 1,000 responses per context: 7,384,000 modeled responses per arm/scenario. H05/H10/H15 have 1,000 identical preference multipliers; MIXED has 500/250/250. These are frozen evaluations of the same mixed-trained network, not independently trained homogeneous policies.')
table(['Group','Arm','Teacher U1','Expected U1','Greedy U1','Mean distance'],[[g,a,*[f(get(a,g)[k],5) for k in ['teacher_mean_u1','policy_expected_u1','policy_greedy_u1','euclidean_distance']]] for g in G for a in A],[1100,700,1890,1890,1890,1890])
page('7a. Reading the utility comparison')
fig('distance_and_utility.png','Figure 8. Source-backed distance and expected modeled U1 by preference scenario.')
p('Teacher U1 is the selected raw-utility maximum. Expected policy U1 averages raw candidate utilities under softmax probabilities; greedy policy U1 uses the model argmax. These are modeled price utilities, not observed satisfaction or evidence of realized vehicle movements.')
source('preference_utility_summary.csv; response_distributions.csv. MIXED classification uses 22,152 grouped rows with weights 0.5/0.25/0.25, totaling 7,384 context-equivalents.')
# 9
page('8. Genuine local-memory examples')
p('The companion CSV retains all 20 recorded examples. Raw statistics, raw U1, private Pmin, teacher labels, ties, next grids and normalized states are copied from saved evidence; E4 model inputs are extracted directly from its saved quantized-state archive.')
chosen=[next(r for r in mem if r['category']=='MOVE'),next(r for r in mem if r['category']=='TIE')]
for n,r in enumerate(chosen):
 if n:page('8a. A recorded tie and its resolution')
 d.add_heading(f"{r['category']}: client {r['client_id']}, slot {r['source_slot']}, origin {r['origin_grid']}",2)
 p(f"Pmin ${float(r['pmin']):.6f}; teacher {r['teacher_first_hop_action']}; recorded next grid {r['next_grid']}; maximum {f(r['max_utility'],8)}, second-best {f(r['second_best_utility'],8)}, gap {f(r['utility_gap'],8)}; ties {r['ties']}.")
 raw=json.loads(r['raw_state']);norm=json.loads(r['E1_E7_model_state']);q=json.loads(r['E4_model_state']);mask=json.loads(r['feasible_action_mask'])
 table(['Action','Raw μ / σ ($)','Normalized μ / σ','E4 μ / σ','Raw U1'],[[a,('unavailable' if raw[2*k] is None else f'{raw[2*k]:.4f} / {raw[2*k+1]:.4f}'),f'{norm[2*k]:.4f} / {norm[2*k+1]:.4f}',f'{q[2*k]:.4f} / {q[2*k+1]:.4f}',f(r['utility_'+str(k)],6) if mask[k] else 'masked'] for k,a in enumerate(act)],[850,2400,2400,2100,1610])
source('memory_examples.csv; full-precision values in CSV. Selected action here is the recorded utility teacher, not an inferred learned action.')
#10
page('9. Teacher semantics and information boundaries')
p('Raw utility is calculated before normalization or quantization:')
p('U1(g; Pmin) = ½ erfc[(Pmin − μg) / (√2 max(σg, 10⁻⁶))]','Equation')
p('The stored teacher Y maximizes raw U1 over supported feasible actions. Exact ties select the first action in the frozen STAY,N,NE,E,SE,S,SW,W,NW order. A feature transform never changes private Pmin, raw statistics, raw U1 or Y.')
p('The original memory-example CSV contains an earlier illustrative quantized vector. That field is retained under an explicit legacy name; the actual E4 input is separately copied from E4’s frozen quantized_states.npz. No quantization values are recomputed or silently substituted.')
p('Raw missing grid statistics remain null/unavailable. Zero-encoded public features do not mean an observed zero fare: masks still exclude unsupported actions. CSV JSON vectors preserve exact action ordering and all 18 input positions.')
p('E1/E7 normalization was fitted only on the January 6–17 training memories. Development has 348 normalized values above one, retained without clipping in E1/E7. E4 uses fixed training-fitted ten-bin midpoint bounds; its saved diagnostics account for saturation. Causal completed-trip price availability remains an assumption-based research protocol, not verified operational availability.')
p('The network is public-state-only. The same logits apply across H05/H10/H15/MIXED at an identical state; their empirical responses and utilities differ through private preference values. Population-level matching cannot establish personalized optimality for each driver.')
p('The master’s left-first ordering differs from the active north-first convention. A different tie priority affects 5,720 historical labels; this package preserves the approved active labels and reports the discrepancy. No 36D/54D offset set is inferred from a feature count.')
source('normalization_bounds.json, scientific contracts, geometry_decision.json, local_memory_examples.csv and the authoritative Equation19 implementation guide.')
#11
page('10. Recording 17 requirement completion')
table(['Requirement','Status','Evidence or unresolved scope'],[[r['requirement'],r['status'],r['evidence_or_gap']] for r in req],[2800,1750,4810])
p('The exact source excerpts and text-node references are preserved in requirement_completion.csv. COMPLETE refers only to the bounded one-hop deliverable described in that row. This publication does not complete the three-hop normalized/quantized experiment matrix.')
p('Homogeneous preference response/utility evaluation is complete on fixed states. Separate homogeneous training campaigns, calibrated-probability guarantees, actual satisfaction measurements and closed-loop utility effects are not established by these results.')
#12
page('11. Scientific decisions and reproducibility')
p('Supported conclusion: under this one-seed matched contract, larger hidden layers improve training discrimination, development action metrics, probability matching and modeled U1. Ten-bin quantization worsens the main learning/matching measurements. Neither result establishes stationary convergence or integrated-system superiority.')
p('Before DP or integrated pricing, freeze what counts as acceptable NONPRIVATE distribution matching and modeled utility. Then authorize an independent-seed E1/E7 replication if robustness is the next priority. Resolve authoritative higher-hop offsets and tie ordering separately before expanding the observation geometry.')
table(['Preserved identity','SHA256 prefix'],[[a+' scientific contract',json.loads((O/'evidence_provenance_manifest.json').read_text())['arms'][a]['identity'][:24]] for a in A]+[[a+' round500 checkpoint',json.loads((O/'evidence_provenance_manifest.json').read_text())['arms'][a]['checkpoint_sha256'][:24]] for a in A],[4000,5360])
p('Full 64-character identities and hashes are available in evidence_provenance_manifest.json. The audit verifies 1,829 distinct source files and 65 published artifact hashes; it checks committed client counts, 500-round sampling equality, saved logits/labels, probability normalization, masks, response denominators and both Euclidean definitions.')
p('Reproduction boundaries: no new model inference, checkpoint model loading, fitting, optimization, simulation or protected March-label access. Scientific calculations are descriptive reductions of saved evidence. Original experiments and checkpoints remain unchanged.')
p('Package navigation: README.md; verified_comparison.csv; verified_differences.csv; late_round_diagnostics.csv; memory_examples.csv; response_distribution_examples.csv; fixed_context_examples.csv; requirement_completion.csv; evidence_provenance_manifest.json; package_validation.json.')
source('Authoritative Final_Routing_Policy_Implementation_Guidelines_Recordings_17_Equation19.docx; copied source CSVs and hashed original contracts/round records.')
d.save(O/'Recording_17_OneHop_Interim_Results.docx')
js=lambda name,v:(O/name).write_text(json.dumps(v,indent=2)+'\n')
js('document_design.json',dict(preset='standard_business_brief',header='memo_masthead',page='Letter',margins_inches=1,body_font='Calibri',body_pt=11,body_line_spacing=1.10,table_width_dxa=9360,table_indent_dxa=120,overrides={'Table Text':'9pt compact numeric tables','Source Note':'9pt with4pt before/after','Equation':'Cambria Math11pt'},expected_pages=14,figures=8,tables=len(d.tables)))
print('DOCX created',len(d.tables),'tables',len(d.inline_shapes),'figures')
