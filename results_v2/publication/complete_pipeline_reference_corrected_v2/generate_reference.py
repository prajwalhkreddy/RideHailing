"""Document-only builder. Run from repository root; requires reportlab and Pillow.
Reads audit registers and saved figures, never imports scientific runtime modules.
"""
from pathlib import Path
import csv,json,hashlib,shutil,html,re
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,PageBreak,Image,KeepTogether
from reportlab.lib.styles import getSampleStyleSheet,ParagraphStyle
from reportlab.lib import colors
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.graphics.shapes import Drawing,Rect,String,Line
from PIL import Image as PI
ROOT=Path.cwd(); OUT=ROOT/'results_v2/publication/complete_pipeline_reference_corrected_v2'; AUD=ROOT/'results_v2/publication/complete_pipeline_pdf_audit'
OUT.mkdir(exist_ok=True);(OUT/'figures').mkdir(exist_ok=True);(OUT/'evidence').mkdir(exist_ok=True)
def read(n):return list(csv.DictReader((AUD/n).open()))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
mods=read('module_io_contracts.csv');eqs=read('equation_verification.csv');issues=read('missing_requirements.csv');claims=read('claim_by_claim_audit.csv');nums=read('numerical_reconciliation.csv');statuses=read('implementation_status_matrix.csv');figs=[r for r in read('figure_table_validation.csv') if r['kind']=='figure']
prov=json.loads((AUD/'provenance.json').read_text())
for row in mods:
 if row['tests']=='tests/test_spatial_migration.py': row['tests']='tests/test_metric_grid.py'
(OUT/'citation_correction.json').write_text(json.dumps({'audit_reference':'tests/test_spatial_migration.py','corrected_reference':'tests/test_metric_grid.py','reason':'Original audit citation does not exist; existing metric-grid tests are the appropriate reference. Original audit preserved.'},indent=2))
for f in AUD.iterdir():
 if f.suffix in {'.csv','.json'}:shutil.copy2(f,OUT/'evidence'/f.name)
for r in figs:
 assert sha(ROOT/r['source_file'])==r['source_sha256'];assert sha(ROOT/r['data_file'])==r['data_sha256']
 shutil.copy2(ROOT/r['source_file'],OUT/'figures'/Path(r['source_file']).name)
for k,v in prov['identity']['campaign_identity']['sources'].items():assert sha(ROOT/k)==v,k
pdfmetrics.registerFont(TTFont('Body','/System/Library/Fonts/Supplemental/Arial.ttf'))
pdfmetrics.registerFont(TTFont('Strong','/System/Library/Fonts/Supplemental/Arial Bold.ttf'))
pdfmetrics.registerFontFamily('Body',normal='Body',bold='Strong',italic='Body',boldItalic='Strong')
st=getSampleStyleSheet()
for name,size,lead in [('BodyText',10,14),('Heading1',20,25),('Heading2',13,17),('Heading3',11,15)]:st[name].fontName='Body' if name=='BodyText' else 'Strong';st[name].fontSize=size;st[name].leading=lead;st[name].spaceAfter=8
st.add(ParagraphStyle(name='Small',fontName='Body',fontSize=8,leading=11,spaceAfter=5,wordWrap='CJK'))
st.add(ParagraphStyle(name='Equation',fontName='Body',fontSize=10,leading=15,backColor=colors.HexColor('#eef3f7'),borderPadding=8,spaceBefore=6,spaceAfter=12))
st.add(ParagraphStyle(name='Caption',fontName='Strong',fontSize=10,leading=13,spaceAfter=7))
story=[];table_manifest=[]
def clean(s):return str(s).replace('–','-').replace('—',' - ').replace('×',' x ')
def para(s,style='BodyText'):return Paragraph(html.escape(clean(s)),st[style])
def p(s,style='BodyText'):story.append(para(s,style))
def title(s):p(s,'Heading1')
def sub(s):p(s,'Heading2')
def page():story.append(PageBreak())
def table(headers,rows,widths=None,name=''):
 data=[[para(x,'Small') for x in headers]]+[[para(x,'Small') for x in r] for r in rows]
 t=Table(data,colWidths=widths or [487/len(headers)]*len(headers),repeatRows=1,hAlign='LEFT')
 t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#dce8ef')),('VALIGN',(0,0),(-1,-1),'TOP'),('GRID',(0,0),(-1,-1),.3,colors.HexColor('#b8c7d1')),('LEFTPADDING',(0,0),(-1,-1),6),('RIGHTPADDING',(0,0),(-1,-1),6),('TOPPADDING',(0,0),(-1,-1),5),('BOTTOMPADDING',(0,0),(-1,-1),5)]));story.append(t);story.append(Spacer(1,9))
 table_manifest.append({'table':name or headers[0],'rows':len(rows),'source':'Audit registers and explicitly cited implementation; see evidence/'})
def equation(s):story.append(Paragraph(html.escape(clean(s)).replace('\n','<br/>'),st['Equation']))

# Main reference: active semantics rather than an edit of the inaccurate original.
title('Corrected MD3\nComplete implementation reference')
p('Version 2 | 7 December 2026 | Evidence-bound technical reference','Heading2')
p('Experiment: CORRECTED_MD3_TWO_EPISODE_REVIEW_SEED42')
p('This document describes the implementation and the completed two-episode experiment. It corrects all 14 registered document findings without changing code, calibration, checkpoints or results. It is not a declaration of complete master conformance or policy superiority.')
sub('Executive summary')
p('The run completed 32 half-hour slots with 5,000 vehicles, including 500 EVs. It processed 68,845 eligible requests, assigned 17,326, and recorded USD 389,197.45 in successful-dispatch revenue. Pricing performed 256 optimizer updates; online nonprivate routing performed 149,312 local updates and 32 equal-client aggregation rounds.')
p('The active demand forecast is a January grid/half-hour historical mean, not the trained CNN. Passenger sensitivity uses corrected V2 trip-level empirical pools, not the master binned estimator. Private utility governs physical routing; learned global probabilities provide feedback to pricing. Runtime repositioning occurs after slot requests, which differs from the master-prescribed ordering.')
p('Open decisions remain: estimator alignment, routing sequence, continuous-weather sensitivity alignment, and the interpretation of realized passenger weather versus assumed-available decision weather. Two charging starts and zero recorded completions do not establish complete charging-cycle validation.')
sub('Reading and verification guide')
p('Sections 1-7 explain runtime mathematics and results. Section 8 provides every module contract. Section 9 preserves the equation-by-equation crosswalk. Sections 10-12 expose status, corrections and provenance. Companion evidence files preserve all audit registers and exact numeric values. The generation script is editable and reproduces the report without scientific execution.')
page();title('1. Architecture and information timing')
d=Drawing(487,230)
labels=['Historical sources / frozen contracts','Forecast + 18D OD-distance states','Masked pricing -> event-time requests','Acceptance -> dispatch -> arrivals','Private routing -> EWMA -> local learning','Equal-client FedAvg -> next-slot states']
for i,label in enumerate(labels):
 y=198-i*36;d.add(Rect(15,y,455,27,fillColor=colors.HexColor('#edf3f7'),strokeColor=colors.HexColor('#8095a4')));d.add(String(27,y+9,label,fontName='Body',fontSize=10))
 if i<5:d.add(Line(240,y,240,y-9,strokeColor=colors.HexColor('#8095a4')))
story.append(d)
p('Replay learning and recoverable evidence commits follow the slot transition. Arrows describe actual implemented dependencies, not a replacement research architecture. Global routing updates cannot affect already completed slot decisions.')
sub('A. Master-prescribed sequence')
p('Master section 9.2 places idle-driver routing before passenger request realization. Pricing, private routing, passenger realization/dispatch, state evolution and subsequent updates must be interpreted in that normative ordering. See the preserved master extraction and H01 resolution.')
sub('B. Implemented MD3 sequence')
p('At slot start, validate state/forecast metadata and select one masked action for every supported origin-destination-distance-category context. Realize historical requests only afterward. For each of 15 two-minute mini-slots, advance to each request event, sample passenger sensitivity, decide acceptance and immediately dispatch. Advance through the mini-slot end. After all requests: complete the dispatch ledger; route idle drivers; update EWMA; advance the slot timestamp; finish local routing learning/FedAvg; construct next states; reconcile rewards; append replay and perform configured pricing updates; commit scientific and diagnostic evidence.')
p('Source: src/simulation/distance_pricing_runtime.py::_run_slot. Repositioning uses prior estimates and starts at the end boundary. Changing this order is a scientific change requiring a versioned decision. This reference does not claim that the current order matches section 9.2.')
page();title('2. Data, clocks and weather')
p('TLC completed trips supply source identities, pickup/dropoff civil timestamps, pickup/dropoff zones, mapped grids, original fare and distance. They are replay proxies for demand, not observations of rejected customers or individual willingness to pay. Source rows and exclusions are retained. Original acquisition completeness was not independently established by this audit.')
equation('L_km = 1.609344 × trip_distance_miles; elapsed_minutes = (dropoff_UTC - pickup_UTC) / 60 seconds')
p('The frozen geometry has 142 valid 3-km grids on a 16 × 16 raster. Cardinal movement is 3,000 m; diagonal movement is 3,000 sqrt(2) m; STAY is zero. January mapped trips define feasible OD support and 23,818 origin-destination-distance-category contexts per slot. Individual request distance is not replaced by the January representative context distance.')
sub('Civil-time and event contract')
p('AUDITED_INVALID_CIVIL_TIMESTAMP_EXCLUSION_V1 interprets source civil timestamps in America/New_York. Unresolved nonexistent or ambiguous civil times are excluded and accounted for before numeric/duration eligibility. Valid instants convert to UTC. Slots are [t,t+30 min), mini-slots use floor(elapsed seconds/120); UTC durations govern arrivals and charging. No nonexistent New York half-hour is synthesized. Stable event ordering includes exact pickup offset and request identity.')
sub('Two different weather interfaces')
p('Decision weather uses a documented research assumption: observation_time + 120 minutes <= issuance_time, with issuance t - 30 minutes. Temperature is Celsius and wind is km/h. This is assumed observation availability, not verified operational forecast delivery. Passenger sensitivity instead receives the realized slot WeatherCode at request processing; it is not the same persisted-weather input. This modeling distinction remains explicit and does not establish that a real-time passenger weather feed has been validated.')
sub('Active demand and trained CNN')
p('JANUARY_HISTORICAL_AVERAGE_DEMAND_V1 returns nonnegative fractional counts by grid and local half-hour using January arithmetic means. It is not weekday-conditioned and does not run CNN inference. Metadata binds issuance, target interval, grid mask, preprocessing/model identity and weather protocol; future/oracle or mismatched metadata is rejected.')
page();title('3. Passenger sensitivity and pricing')
sub('Master formulation versus active MD3')
equation('Master binned method: ε_b = [(L_b - L_base)/L_base] / [(mean(P in bin b) - P_base)/P_base]')
p('The master groups distance observations into 0.5-km bins before estimating elasticity. That formulation is preserved as normative/historical context; it is not the active corrected MD3 estimator. Whether to align the implementation with it or approve the trip-level alternative remains a methodology decision.')
equation('Active MD3: ε_i = [(L_i - L_base)/L_base] / [(P_i - P_base)/P_base]')
p('P_base = 22.354198442390455 USD; L_base = 4.616983790655043 km. These are inherited common frozen references, not re-estimated during the run. Active calibration retains January-February trip rows with 1.5 <= L_i < 75 km, absolute relative fare deviation >= 0.05, and positive finite ε_i. The observation is an individual trip, not a bin mean and not an absolute value of every signed ratio. The retained population is 4,519,480 rows.')
equation('Pr(ε = x | selected pool G) = count{i in G : ε_i = x} / N_G')
p('Uniform random row-index sampling preserves empirical multiplicities. There are 105 corrected V2 pools; each selected pool requires at least 5,000 observations. Distance category is combined with time and weather cluster. T1 is 00:00-04:00, T2 04:00-06:00, T3 06:00-16:00, T4 16:00-24:00 local time. Selection tries mapped cluster, then raw weather code in T1 only, then time-pooled, then distance-pooled. Eleven cluster pools were restored by the corrected construction; five T1-G1 pools qualify. Hashes bind ordered pool values and source population.')
p('For L < 1.5 km or L > 75 km, the separate pre-existing prospective binned empirical sampler is used and identified in evidence. Exactly 75 km maps to the final supported category although calibration rows are strictly below 75. Failure to find supported finite positive observations raises an error; no fabricated tail or parametric family is introduced. Sensitivity sampling RNG uses seed 43 and is checkpointed.')
p('Continuous Temperature/WindSpeed do not condition these pools. The tested extension was not promoted. Categorical weather/time conditioning is implemented; full CNN/sensitivity weather-feature alignment is unresolved.')
page();title('3.1 Fares, masks and acceptance')
equation('a_j = [6.6 + j(94.7 - 6.6)/6] / P_base, j = 0,...,6; P_offer = a_j P_base')
factors=[(6.6+j*(94.7-6.6)/6)/22.354198442390455 for j in range(7)]
table(['Index','Factor (4 decimals)','Offer (USD, cents)'],[[j,f'{a:.4f}',f'{a*22.354198442390455:.2f}'] for j,a in enumerate(factors)],name='Exact ladder rounded for display')
table(['Distance category (km)','Valid action indices','Observed minimum (USD)'],[['[0,2)','0,1,2','.01'],['[2,5)','1,2','.01'],['[5,10)','1,2,3','.01'],['[10,20)','1,2,3,4','.01'],['[20,45)','2,3,4,5,6','.01'],['[45,75]','1,2,3,4,5,6','2.90']],name='Masks and empirical minima')
equation('M_c(j) = 1[P01_c <= a_j P_base <= P99_c]\nP_raw = P_base + (P_base / ε) × (L_trip - L_base)/L_base\nP_bounded = max(P_raw, observed_valid_Pmin_c); accept iff P_offer <= P_bounded')
p('Masks use calibration P1-P99 offer support. All feasible supported offers exceed their category minimum. Floors are OBSERVED_EMPIRICAL_MINIMUM, not economically validated minimum fares. They raised 2,604 of 68,845 eligible ceilings (3.7824%) and changed zero acceptance outcomes in this run, including the separately audited fallback outcomes. Raw and bounded ceilings are both preserved. Above 75 km the raw ceiling is used without a category floor.')
p('A valid unseen context uses the feasible factor closest to 1; outside the fare categories it uses factor 1. Fallback revenue is reported separately and is not credited to a nonexistent supported-context replay transition. Source fare is calibration/evidence, not the DQN offer. No conclusion about true willingness to pay follows from the completed-trip proxy.')
page();title('4. Exact neural interfaces')
features=[('0','Origin forecast','requests / 30 min; January baseline'),('1','Origin smoothed dispatch estimate','30 × F_hat; requests / slot'),('2','Incoming vehicles','count of prior commitments ending in origin during (t,t+30 min]'),('3-11','Routing probabilities 0-8','masked probability vector; sums to one'),('12','Local destination probability','January count(o,d) / sum_d count(o,d)'),('13','January category median distance','km; context representative, not current trip distance'),('14','Local hour fraction','(hour + minute/60)/24'),('15','Local weekday fraction','Monday=0 to Sunday=6, divided by 6'),('16','Persisted temperature','Celsius, no OD z-score'),('17','Persisted wind','km/h, no OD z-score')]
table(['Index','Meaning','Units / transform'],features,[42,150,295],name='18D pricing state')
p('State is finite float32[18]. Features 0-13 are not arbitrary standardized scores. The raw ledger value in the base builder is explicitly replaced by 30 × F_hat before the final OD state. Incoming vehicles are distinct from idle vehicles; idle supply is not an extra hidden feature. Network: 18 -> 64 ReLU -> 64 ReLU -> 7 linear Q outputs. Current source: src/rl/distance_pricing_dqn.py; the 13D od_pricing_dqn.py is a historical precursor.')
sub('Routing state and roles')
equation('routing_state = concat[(mu_g, sigma_g, F_hat_g) for 9 positions; H_hat for 142 grids] ∈ R^169')
p('Positions: STAY, N, NE, E, SE, S, SW, W, NW. Invalid-neighbour triples are zero and corresponding actions masked; STAY remains valid. Units: USD, USD, assignments/minute and minutes. Network: 169 -> 64 -> 32 -> 9, masked probability output. Private preferences determine actual utility choices; global network probabilities estimate responses for origin-specific pricing inputs. Learned probabilities do not automatically override private physical decisions.')
page();title('4.1 CNN interface and measured quality')
table(['Channel','Encoding'],[['DayOfWeek','0..6 / 6'],['Hour','0..23 / 23'],['PeriodWithinHour','00 minutes=0; 30 minutes=1'],['WeatherType','numeric code / 27'],['Temperature','training mean/std; source Celsius'],['WindSpeed','training mean/std; source km/h'],['HistoricalAverageDemandDistribution','causal training-only mean / training historical-plane SD']],[190,297],name='Seven CNN channels')
p('CNN tensor: float32[N,7,16,16]; target/output [N,1,16,16], evaluated only on 142 valid cells. Convolutional channels 7 -> 14 -> 7 -> 1, 3 × 3 same-padding filters, hidden ReLU, final Softplus and valid-grid mask. Causal historical feature uses training-only weekday/half-hour, half-hour and grid fallbacks. This differs from the active January baseline. Targets remain original request counts; outputs are nonnegative fractional counts.')
p('Corrected research training used January-February fit, March 1-15 validation, March 16 development only; seed 42, Adam 0.001, batch 64, at most 100 epochs, patience 10, chronological/no shuffle. Oracle weather is not an operational forecast. Legacy full-quarter constants are not authorization to access protected labels.')
equation('MAE = mean_valid |prediction - target|; RMSE = sqrt(mean_valid (prediction - target)^2)')
table(['Population','CNN MAE / RMSE','Baseline MAE / RMSE'],[['Validation','7.013677 / 26.027186','3.518426 / 18.226779'],['March 16 development','8.956793 / 39.232116','5.085002 / 29.771590']],[160,160,167],name='Saved CNN prediction metrics')
p('Units are requests per valid grid/half-hour. These saved metrics were reconciled without inference. The baseline outperforms the CNN; no CNN superiority is claimed. Integration with pricing is an interface capability, not a completed CNN-driven MD3 experiment.')
page();title('5. Dispatch, movement and charging')
equation('Eligible(v,r) = idle(v) AND grid(v) ∈ {origin(r) ∪ neighbours(origin(r))}\nAND P_offer(r) >= private_min_price(v) AND EV_safe(v,r)')
p('Select the lowest vehicle ID among eligible same-grid vehicles; only if that set is empty search eligible direct neighbours and select the lowest ID there. This is a priority rule, not a single nearest-distance optimization. Non-EVs are exempt from battery/station reserve guards; EVs must not require charging, must cover trip energy and retain destination-to-station reserve. Source: src/dispatch/dispatch.py::find_eligible_vehicle.')
p('Requests are processed in stable event-time order; each assignment immediately changes availability, so later requests compete against updated state. This active legacy engineering dispatcher does not introduce a multi-mini-slot passenger waiting queue. Rejection and accepted-but-unmatched are separate. Successful assignment earns offered fare immediately; trip completion is a later event and is not the reward trigger.')
equation('R(o,d,c,t) = sum of P_offer(r) for successfully assigned requests in context (o,d,c,t)\nSystem revenue = supported-context replay reward + fallback assignment revenue')
p('Configured reposition speed is 15 km/h; EV capacity 75 kWh, minimum energy 7.5 kWh, consumption 0.15 kWh/km and charging power 30 kW (subject to station capacity). These are simulation parameters, not observed TLC energy measurements. Source: config/config.yaml.')
p('Passenger commitments use recorded trip duration in UTC. Repositioning remains one-hop; cardinal/diagonal travel uses metric geometry and the existing motion/energy parameters. EV navigation follows reachable station paths, executes movement edges and obeys arrival reserve checks. No trajectories absent from event evidence are reconstructed.')
sub('Charging observations are not charging outcomes')
p('Queues and charger capacity constrain admission. At a station grid the EWMA input is the current queue-wait snapshot mean; an empty queue contributes observed zero. At nonstation grids it is missing, so the previous estimate is retained. Stations 28, 36, 37 and 46 each record zero throughout 32 slots: 128 station observations. In the selected-grid plot, grid 46 is observed-zero; grids 19, 50, 75 and 116 have missing observations and retained estimates.')
p('The run records two charging starts and zero recorded completions. Empty queue snapshots, initialized zero estimates and absence of completed cycles are distinct. The report supports bounded charging integration, not full-cycle throughput or waiting-time validation.')
page();title('5.1 Private utility and EWMA')
equation('U1(v,g) = 0.5 erfc[(Pmin_v - mu_g)/(max(sigma_g, floor_sigma) sqrt(2))]\nU2(v,g) = 1 - exp(-F_hat_g Wmax_v)\nC(v,g) = distance_m(v,g)/1000 × cost_per_km\nchosen move = argmax_feasible [U1 + U2 - C]')
p('Pmin is the private driver minimum (USD); mu and sigma are USD. F_hat is assignments/minute; Wmax is minutes. U1/U2 and normalized repositioning cost are utility quantities. Positive denominator floors guard zero deviation. U2 is capped below 1 with nextafter(1,0). Ties follow deterministic action index; no learned network override is implied.')
equation('U3(v,g_station) = 1 - exp[-Hmax_v / max(H_hat_g, floor_H)]\ncharging destination = argmax_reachable_station [U3 - path cost]')
p('Numerical safeguards are 1e-6 USD for sigma and 1e-6 minutes for H. Shared cost_per_km = 0.25/(3 sqrt(2)); diagonal one-hop cost is 0.25. F and H initialize to zero; historical fare means/standard deviations initialize mu/sigma from the verified pre-decision bootstrap. These are explicit project settings, not empirical waiting measurements. Source: routing/configuration.py and routing_configuration.json.')
p('Hmax and H_hat are minutes. Convert both to master slot units by dividing by 30; U3 is unchanged. Likewise F_slot=30 F_minute and W_slot=W_minutes/30 preserve U2. Reachability and EV reserve remain constraints; no feasible station is not silently repaired.')
equation('mu_new = 0.3 mean(P_assigned) + 0.7 mu_old\nsigma_new = 0.3 mean(|P_assigned - mu_old|) + 0.7 sigma_old\nF_new = 0.3 N_assigned/30 + 0.7 F_old\nH_new = 0.3 H_observed + 0.7 H_old')
p('These implement master equations 5-8 with previous-mean absolute deviation, not variance or deviation around the newly updated mean. With no assignments, mu/sigma hold; observed zero assignment count decays F. Missing H holds, observed zero H decays. All four coefficients are 0.3. Master guidance of 0.1-0.2 is not the frozen experimental setting. No tuning is performed here. Sources: master_od_contract.py::ewma and routing/operational_interface.py.')
page();title('6. Learning, replay and recovery')
equation('With exploration probability e, sample uniformly from valid actions; otherwise argmax_valid Q_online(s,a).\ny = r + 0.99 (1-done) max_valid Q_target(s_next,a)\nLoss = 0.5 mean[(stop_gradient(y) - Q_online(s,recorded_action))^2]\ntheta_target <- 0.995 theta_target + 0.005 theta_online\ne = max(0.1, 1 - 0.005 floor(pricing_optimizer_updates/10))')
p('Masked current/next actions are stored in replay. Terminal transitions never bootstrap. Adam learning rate 0.001, batch 64, replay capacity 100,000, warm-up 1,000, eight pricing updates after each eligible slot. Warm-up is not the master approximate 1.5 × batch guidance. Finite gradients/weights are checked. Final epsilon is 0.875; slot 32 begins at 0.88. The sampled-action Bellman loss is implemented; ambiguous master current-argmax prose is not silently substituted.')
equation('routing p(a|x) = exp(z_a - max_valid z) / sum_valid exp(z), with invalid probabilities zero\nlocal CE = mean[-log p(chosen_private_action | retained state)]\nW_global,new = (1/K) sum_{k=1..K} W_local,k')
p('Local learning uses up to the latest 32 retained examples, one local epoch, Adam 0.001. Local model weights reset from the current global model; local optimizer state persists. Only eligible updated clients participate, weighted equally (aggregation sample_count=1). New global version becomes available at the next slot boundary. Privacy mode is NONPRIVATE: retaining private preferences locally does not provide differential privacy.')
sub('Recoverable evidence and bounded horizon')
p('Checkpoints preserve learner/target, replay, local/global routing state, optimizer/private memories, RNG, fleet/charging state and contract fingerprints. Scientific checkpoint, review evidence and diagnostics are bound by receipts before the authoritative pointer advances; this is a recoverable journal protocol, not one filesystem-wide atomic operation. Mismatched calibration, DST, dimensions or provenance are rejected. Recovery evidence is saved validation, not a new resume experiment in this document task.')
p('The review contract hard-stops at exactly 2 × 16 slots. The separate 50-episode scheduler is not authorization or evidence of a completed corrected campaign. Frozen evaluation is configured for episodes 7,14,21,28,35,42,49,50 over three March 13-15 windows, greedy masked actions with no learning/replay mutation; select mean revenue with earliest exact tie. It was not exercised by this two-episode run. March 17-31 remains protected.')
page();title('7. Reconciled experiment results')
table(['Quantity','Episode 1','Episode 2','Total'],[['Source','30,783','39,323','70,106'],['Eligible','30,359','38,486','68,845'],['Excluded','424','837','1,261'],['Accepted','7,544','10,771','18,315'],['Rejected','22,815','27,715','50,530'],['Assigned','6,779','10,547','17,326'],['Accepted unmatched','765','224','989'],['Revenue USD','161,606.05','227,591.39592866052','389,197.44592866045']],[130,115,115,127],name='Request and revenue reconciliation')
p('Full precision sums can differ in final binary floating-point bits; currency displays are rounded only for reading. Supported reward USD 386,287.68333333335 plus fallback USD 2,909.7625953271713 reconciles system revenue. Exact slot totals and comparison tolerances are preserved in evidence/numerical_reconciliation.csv.')
table(['Measure','Verified value'],[['Contexts / slot','23,818 triples, not unique OD pairs'],['Total transitions','762,176'],['Pricing optimizer updates','256'],['Local routing updates / FedAvg rounds','149,312 / 32'],['Fleet / EVs','5,000 / 500 (10%)'],['EWMA rows / missing / observed zero','18,176 / 10,168 / 3,004'],['Charging starts / recorded completions','2 / 0']],[275,212],name='Learning and operational totals')
p('These are bounded execution results. Two episodes do not establish convergence, optimality, superiority over controls, complete routing effectiveness or publication readiness. Historical 50-episode results used the prior defective cluster construction and must not be presented as a corrected-calibration campaign.')
# Preserve 16 original figures; dense but readable, two per page.
notes={'grid_H_hat':'Grid 46 has observed empty-station-queue zeros. Other selected grids have missing observations and retained estimates; flat zero does not establish completed waiting times.', 'imbalance':'Beginning idle supply minus later eligible arrivals is a descriptive comparison across different times, not contemporaneous shortage or proof of routing improvement.', 'epsilon':'Configured exploration probability is not a measured count of random versus greedy branch choices.', 'loss':'Recorded half-squared TD losses do not demonstrate policy convergence.', 'movement':'Recorded grid inflows and outflows are aggregates, not complete individual trajectories.', 'reward':'Reward is earned on successful dispatch, not merely acceptance or later trip completion.', 'reward_composition':'Many supported contexts have zero assigned fare; this is not a passenger rejection rate.', 'supply_demand':'Keep forecast demand, later realized demand and beginning idle supply separate.', 'supply_ep1':'All 142 valid grids; true slot-start snapshots, not inferred from end state.', 'supply_ep2':'All 142 valid grids; episode reset must not be interpreted as overnight movement.'}
page();title('7.1 Recorded scientific figures')
for i,r in enumerate(figs):
 if i and i%2==0:page();title('7.1 Recorded figures (continued)')
 name=Path(r['source_file']).stem;path=OUT/'figures'/Path(r['source_file']).name
 w,h=PI.open(path).size;scale=min(487/w,218/h)
 p(f'Figure {i+1}. {r["title"]}','Caption');story.append(Image(str(path),w*scale,h*scale))
 p(notes.get(name,'Recorded committed values; descriptive evidence from two episodes. No convergence or causal performance claim is inferred.'),'Small')
 p('Source: '+r['data_file']+' | columns: '+(r['columns'] if len(r['columns'])<190 else 'see figure_table_manifest.csv for exact column inventory')+'. Original image bytes preserved.','Small')
# Module chapters carry every field, not a flattened unreadable wide table.
page();title('8. Complete pipeline input/output index')
table(['Stage','Module','Interface summary'],[[r['stage'],r['module'],r['input_schema']+' → '+r['output_schema']] for r in mods],[35,125,327],name='22-stage pipeline I/O index')
for i,r in enumerate(mods):
 page();title(f'8.{i+1} {r["module"]}')
 for label,key in [('Inputs','input_schema'),('Information availability','information_boundary'),('Process','transformation'),('Outputs','output_schema'),('Units','units'),('Fallback / error','error_fallback'),('Downstream consumer','downstream_consumer'),('Source and symbol location','source_symbol_line'),('Focused test references','tests'),('Saved evidence','evidence'),('Status','status')]:
  sub(label);p(r[key])
 p('This contract is bounded to the recorded run and cited source version. Test references identify existing tests, not tests newly executed for this document. Full runtime fields and provenance remain available in the companion audit matrix. Private preferences are restricted evidence, not public platform inputs.','Small')
# Equation crosswalk, 2 per page, using corrected implemented formula from audit.
for i,r in enumerate(eqs):
 if i%2==0:page();title('9. Equation and source crosswalk')
 sub(f'E{i+1:02d}. {r["equation"]}')
 equation(r['implemented_formula'])
 p('Authority: '+r['master_section_equation']+'; source '+r['source_symbol_line'],'Small')
 p('Units: '+r['units']+'. Boundary behavior: '+r['zero_empty_missing_handling'])
 p('Configuration: use the equation-specific values in sections 3-6; Pbase/Lbase are common constants, not parameters of every equation. Original audit disposition: '+r['verdict']+'. Related corrected issue: '+(r['issue_id'] or 'none')+'.')
 p('Original page(s): '+r['pdf_pages']+'. The implemented expression above is authoritative for this reference; differences from the master are disclosed rather than repaired.','Small')
page();title('10. Status and pending research')
table(['Module / research item','Classification','Evidence / limitation'],[[r['module'],r['classification'].replace('_',' '),r['evidence']+'; '+r['limitation']] for r in statuses],[125,130,232],name='Implementation status matrix')
page();title('10.1 Prioritized pending-work register')
for heading,body in [('A. Scientific methodology decisions','Resolve trip-level versus binned sensitivity, routing-before versus routing-after requests, continuous-weather alignment, realized passenger-weather availability and master slot-unit interpretation. Preserve approved settings while decisions remain open.'),('B. Required evaluation','After a frozen approved protocol, run matched frozen-policy benchmarks and corrected extended-training evaluation. Do not infer superiority from two episodes; do not use historical defective-cluster results as corrected results.'),('C. Evidence-led model improvements','CNN integration requires an explicit experiment; saved CNN metrics are worse than the baseline. Full routing effectiveness requires physical movement and utility outcomes, not probability convergence alone. No architecture rewrite is recommended here.'),('D. Privacy and EV studies','Active FedAvg remains nonprivate. Differential privacy/accounting, EV penetration comparisons and completed charging-cycle validation remain separate work. Existing fixtures do not substitute for these experiments.'),('E. Publication and reproducibility','Preserve source hashes and portable evidence, resolve methodology statements, conduct final publication checks and keep protected-period evaluation gated. Optional ablations, including expanded hops, require their own evidence and authorization.')]:sub(heading);p(body)
page();title('11. Resolution of the 14 audit findings')
resolution=[]
for r in issues:
 block_start=len(story)
 sub(r['id']+' | '+r['severity']+' | original pages '+r['pdf_pages'])
 p('Original claim: '+r['pdf_statement']);p('Corrected reference: '+r['required_correction']);p('Evidence: '+r['evidence'],'Small')
 decision=r['id'] in {'C01','H01','H02','M07'}
 p('Resolution: document corrected; methodology '+('decision remains explicitly open.' if decision else 'is not changed.'))
 block=story[block_start:];del story[block_start:];story.append(KeepTogether(block))
 resolution.append({**r,'resolution':'DOCUMENT_CORRECTED; METHODOLOGY_OPEN' if decision else 'DOCUMENT_CORRECTED','methodology_decision_remains':decision,'corrected_statement':r['required_correction']})
page();title('12. Notation and provenance')
table(['Symbol','Definition / unit'],[['o,d,c,t','origin, destination, distance category, UTC decision slot'],['P_i; L_i','original trip fare USD; original trip distance km'],['P_base; L_base','frozen common reference fare USD; distance km'],['ε_i','dimensionless passenger sensitivity proxy'],['mu; sigma','smoothed dispatch price mean and mean absolute deviation, USD'],['F_hat; H_hat','assignments/minute; charging queue snapshot estimate in minutes'],['Q; r; gamma','discounted return USD; assigned-fare reward USD; discount 0.99'],['e; tau','exploration probability; soft target coefficient 0.005'],['S_idle,total','sum of idle vehicles only; not total fleet'],['W_global; K','routing model parameters; participating updated clients']],[125,362],name='Notation glossary')
p('Original PDF SHA256: '+prov['pdf_sha256'],'Small');p('Master SHA256: '+prov['master_sha256'],'Small');p('Git HEAD: '+prov['git_head'],'Small')
for label,obj in [('Sensitivity',prov['identity']['campaign_identity']['sensitivity']),('DST policy',prov['identity']['campaign_identity']['civil_time_contract'])]:
 sub(label)
 for k,v in obj.items():p(k+': '+str(v),'Small')
p('Authoritative run: results_v2/pricing_dqn/corrected_md3_two_episode_review/unattended_run_001/. Meeting figures: results_v2/publication/corrected_md3_two_episode_meeting_review/v1/. Source-level evidence and exact hashes are in provenance.json and evidence/. The original PDF and audit are preserved unchanged.')
p('Verification limits: no acquisition re-download, no training/inference/simulation, no new checkpoint replay, no protected evaluation. Saved receipts and bounded prior tests support recovery claims. This is a source/evidence verification of the reference, not a new independent experimental replication.')

def footer(c,doc):
 c.setFont('Body',8);c.setFillColor(colors.HexColor('#506675'));c.drawString(54,27,'Corrected MD3 | Implementation reference v2 | Bounded evidence');c.drawRightString(541,27,str(doc.page))
file=OUT/'Corrected_MD3_Complete_Implementation_Reference_v2.pdf'
SimpleDocTemplate(str(file),pagesize=(595,842),leftMargin=54,rightMargin=54,topMargin=45,bottomMargin=48,title='Corrected MD3 complete implementation reference v2',author='Research implementation evidence review').build(story,onFirstPage=footer,onLaterPages=footer)
def writecsv(path,rows):
 with path.open('w') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
writecsv(OUT/'correction_resolution_matrix.csv',resolution)
writecsv(OUT/'figure_table_manifest.csv',[dict(kind='figure',number=i+1,title=r['title'],file='figures/'+Path(r['source_file']).name,source=r['source_file'],data=r['data_file'],columns=r['columns'],sha256=r['source_sha256']) for i,r in enumerate(figs)]+[dict(kind='table',number=i+1,title=r['table'],file='Corrected_MD3_Complete_Implementation_Reference_v2.pdf',source=r['source'],data='evidence/',columns='See printed table headers',sha256='') for i,r in enumerate(table_manifest)])
provenance={'authority':prov,'audit_input_hashes':{p.name:sha(p) for p in AUD.iterdir() if p.is_file()},'scientific_sources_unchanged':True,'generation':'reportlab; no scientific modules imported','source_figures_byte_identical':16,'pdf_sha256':sha(file)}
(OUT/'provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
print(json.dumps({'pdf':str(file),'modules':len(mods),'equations':len(eqs),'figures':len(figs),'tables':len(table_manifest)}))
