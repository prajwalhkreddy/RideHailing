"""Read-only source analysis and publication builder; no model imports or inference."""
from pathlib import Path
import json,hashlib,shutil,sys,zipfile,re,ast,xml.etree.ElementTree as ET
import numpy as np,pandas as pd
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.append('/private/tmp/recording16_review_deps')
from docx import Document
from docx.shared import Inches,Pt,RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,Image,PageBreak
from reportlab.lib.styles import getSampleStyleSheet,ParagraphStyle
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.utils import ImageReader
OUT=Path(__file__).resolve().parent
ROOT=Path.cwd();RUN=ROOT/'results_v2/routing_policy/recording_16_standalone_study/action_support_v1/activation_v1/comparison_campaign_v1';SRC=RUN/'comparison'
for n in ['sources','tables','figures','provenance']:(OUT/n).mkdir(exist_ok=True)
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
def js(p,v):Path(p).write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')
def copy(p,d):shutil.copy2(p,OUT/d)
manifest=json.loads((SRC/'final_validation.json').read_text());assert manifest['status']=='COMPARISON_READY' and len(manifest['artifacts'])==7
validation=[]
for n,h in manifest['artifacts'].items():
 assert sha(SRC/n)==h;validation.append(dict(file=str((SRC/n).relative_to(ROOT)),sha256=h,verified=True));copy(SRC/n,'sources/'+n)
copy(SRC/'final_validation.json','sources/final_validation.json')
configs=[];armvals=[];client_rows=[]
for hop in (1,2,3):
 p=RUN/f'hop{hop}';c=json.loads((p/'frozen_configuration.json').read_text());configs.append(c)
 for n in ['frozen_configuration.json','complete.json','arm_validation.json','evaluation_complete.json']:
  copy(p/n,f'provenance/hop{hop}_{n}')
 done=json.loads((p/'complete.json').read_text());ev=json.loads((p/'evaluation_complete.json').read_text());av=json.loads((p/'arm_validation.json').read_text());armvals.append(av)
 identity=hashlib.sha256(json.dumps(c,sort_keys=True,allow_nan=False,separators=(',',':')).encode()).hexdigest()
 assert done['state']=='COMPLETE' and done['identity']==identity==av['identity']
 assert av['status']=='VALID' and av['rounds']==192 and av['training_rows']==192000 and av['evaluation_rows']==624000
 assert ev['optimizer_updates']==0 and ev['action_support_fingerprint']==c['action_support_fingerprint']
 assert c['mode']=='NONPRIVATE' and c['ev_share']==0 and c['utilities']==['U1']
 assert sha(p/'checkpoints/current.json')==av['checkpoint']
 f=pd.read_csv(p/'training_metrics.csv',usecols=['slot_round','participants','local_optimizer_updates','federation_round'])
 for r in f.itertuples():
  ids=ast.literal_eval(r.participants);assert len(ids)==r.local_optimizer_updates
  if r.local_optimizer_updates:assert ids==list(range(1000))
 client_rows.append(dict(hop=hop,unique_participating_clients=1000,clients_per_active_round=1000,active_rounds=int((f.local_optimizer_updates>0).sum()),client_round_participations=int(f.local_optimizer_updates.sum()),first_active_slot=int(f.loc[f.local_optimizer_updates>0,'slot_round'].min())))
for k in ['seed','fleet_count','Pbase','batch_size','training_times','evaluation_times','normalization_bounds','normalization_fit_end','bundle_sha256','bundle_manifest_sha256','historical_source_hashes','action_support_contract','action_support_fingerprint','comparison_identity','source_hashes']:
 assert all(c[k]==configs[0][k] for c in configs),k
c=configs[0]
assert c['action_support_fingerprint']=='46ca7d9b6740ea2728d38f924d68e01834b8c53b219d2f87f0e1b0966b385f08'
for k,h in [(c['bundle'],c['bundle_sha256']),(c['bundle_manifest'],c['bundle_manifest_sha256']),*c['source_hashes'].items()]:assert sha(ROOT/k)==h
copy(ROOT/c['bundle_manifest'],'provenance/input_bundle_manifest.json')
for n in ['scientific_compatibility_validation.json','checkpoint_integrity_validation.json','root_cause_analysis.md','final_validation.json','recovery_status.json','correction_manifest.json']:
 copy(RUN/'recovery_001'/n,'provenance/recovery_'+n)
road=ROOT/'notebooks/plan/masterdocument/Recording_16_16_2_Implementation_Roadmap.docx';copy(road,'sources/Recording_16_16_2_Implementation_Roadmap.docx')
with zipfile.ZipFile(road) as z:r=ET.fromstring(z.read('word/document.xml'))
ns={'w':'http://schemas.openxmlformats.org/wordprocessingml/2006/main'}
(OUT/'sources/roadmap_text.txt').write_text('\n'.join(''.join(n.text or '' for n in p.findall('.//w:t',ns)) for p in r.findall('.//w:p',ns)))
ps=RUN.parent.parent/'preference_summary.csv';copy(ps,'sources/six_level_support_summary.csv');six=pd.read_csv(ps)
assert sorted(six.preference_multiplier.unique())==[.25,.5,.75,1.,1.25,1.5]
summary=pd.read_csv(SRC/'comparison_summary.csv');history=pd.read_csv(SRC/'aggregation_history.csv');groups=pd.read_csv(SRC/'preference_group_metrics.csv');moves=pd.read_csv(SRC/'movement_distribution.csv')
loss=[]
for h,f in history.groupby('hop'):
 assert len(f)==192 and f.slot_round.tolist()==list(range(1,193));a=f[f.local_optimizer_updates>0];assert a.federation_round.tolist()==list(range(1,130))
 x=a.mean_local_ce.to_numpy();assert np.isfinite(x).all()
 loss.append(dict(hop=h,rounds=129,local_updates=int(a.local_optimizer_updates.sum()),first_loss=x[0],last_loss=x[-1],first10_mean=x[:10].mean(),last10_mean=x[-10:].mean(),loss_min=x.min(),loss_max=x.max(),population_sd=x.std(),last20_population_sd=x[-20:].std(),last20_slope_per_round=np.polyfit(np.arange(20),x[-20:],1)[0],upward_steps=int((np.diff(x)>0).sum()),successive_steps=128))
loss=pd.DataFrame(loss);loss.to_csv(OUT/'tables/loss_diagnostics.csv',index=False);pd.DataFrame(client_rows).to_csv(OUT/'tables/participation.csv',index=False)
grows=[]
metrics=['masked_ce','accuracy','achieved_first_hop_u1','maximum_reachable_u1','one_hop_regret','target_opportunity_regret','reachable_utility_gap','stay']
for (h,p),g in groups.groupby(['hop','preference']):
 grows.append(dict(hop=h,Pmin_USD=p,multiplier=p/c['Pbase'],vehicle_slot_count=int(g['count'].sum()),**{k:np.average(g[k],weights=g['count']) for k in metrics}))
group=pd.DataFrame(grows);group.to_csv(OUT/'tables/preference_performance.csv',index=False)
for h,g in groups.groupby('hop'):
 assert g['count'].sum()==624000
 for k in metrics:assert np.isclose(np.average(g[k],weights=g['count']),summary.set_index('hop').loc[h,'evaluation_'+k],rtol=0,atol=1e-14)
actions=['STAY','N','NE','E','SE','S','SW','W','NW'];moves['action_name']=moves.action.map(dict(enumerate(actions)));moves['percent']=moves['count']/624000*100
for h,g in moves.groupby('hop'):assert g['count'].sum()==624000
moves.to_csv(OUT/'tables/movement_percentages.csv',index=False)
# Existing first-partition evidence establishes when the only movements occurred.
geometry=pd.read_parquet(ROOT/c['topology']);edges={(int(r.GridID),int(r.ActionIndex)):int(r.NeighbourGridID) for r in geometry.itertuples()}
move_checks=[]
for h in (1,2,3):
 f=pd.read_csv(RUN/f'hop{h}/evaluation/slot_0000.csv');moving=f[f.action!=0]
 assert len(moving)==29 and all((int(r.origin),int(r.action)) in edges for r in moving.itertuples())
 published=moves[moves.hop==h].set_index('action')['count'];assert int(published.drop(0).sum())==29
 for a in range(1,9):assert int((moving.action==a).sum())==int(published[a])
 move_checks.append(dict(hop=h,moves_in_first_evaluation_slot=29,moves_in_remaining_623_slots=0,all_recorded_moves_geographically_feasible=True))
js(OUT/'tables/movement_reconciliation.json',move_checks)
cover=[]
for h,g in groups.groupby('hop'):
 cover.append(dict(hop=h,training_available_candidate_fraction=float(summary.set_index('hop').loc[h,'supported_candidate_fraction']),evaluation_available_candidate_fraction=float((g.supported_candidates*g['count']).sum()/(g.reachable_candidates*g['count']).sum()),evaluation_vehicle_slots=624000,evaluable_contexts=624000,omitted_contexts=0,note='Candidate availability is not the fraction of nine evaluable actions; context counts rely on validated frozen evaluation.'))
pd.DataFrame(cover).to_csv(OUT/'tables/coverage.csv',index=False)
levels=[]
for v in [.25,.5,.75,1,1.25,1.5]:levels.append(dict(multiplier=v,Pmin_USD=v*c['Pbase'],support_audit='COMPLETE: static contexts',learned_policy_evaluation='AVAILABLE: heterogeneous fleet' if v in [.5,1,1.5] else 'UNAVAILABLE: not evaluated',homogeneous_frozen_evaluation='UNAVAILABLE'))
pd.DataFrame(levels).to_csv(OUT/'tables/six_level_evidence_matrix.csv',index=False)
decisions=[('Three-hop NONPRIVATE loss comparison','COMPLETE','129 actual FedAvg rounds per arm; exact three-curve figure.'),('Scientific convergence claim','PARTIAL','Loss declines; no stationarity, validation-trajectory or multi-seed evidence.'),('Mean price utility and regret','COMPLETE','624,000 vehicle-slots per arm; achieved and target metrics separated.'),('Satisfaction distribution','PENDING','Do not reinterpret mean U1 as an observed satisfied-driver percentage; band mapping not frozen.'),('Six preference levels','PARTIAL','Six-level support audit; only 0.5/1.0/1.5 learned-policy performance.'),('Homogeneous/heterogeneous comparison','PARTIAL','Homogeneous 1.0 training and heterogeneous evaluation; no matched homogeneous frozen rollouts.'),('Differential privacy comparison','PENDING','All completed arms are explicitly NONPRIVATE.'),('Greedy baseline and full-system ablations','PENDING','No matched closed-loop greedy baseline; no pricing/dispatch/charging ablations here.'),('Normalization and causal observations','COMPLETE','Frozen bundle and normalization identity; documented offline-fit window caveat.'),('Two/three-hop physical movement','COMPLETE','Observation expansion only; all executed actions remain one-hop.')]
pd.DataFrame(decisions,columns=['requirement','status','evidence_or_gap']).to_csv(OUT/'tables/decision_matrix.csv',index=False)
js(OUT/'source_validation.json',dict(status='PASS',published_artifacts_verified=7,artifacts=validation,matched_configuration=True,prepared_input_hashes_verified=True,scientific_source_hashes_verified=True,checkpoint_pointer_receipts_verified=True,original_raw_monthly_files_rehashed=False,raw_source_lineage='Reused frozen manifests and prior validated source hashes; no protected labels read',group_metrics_reconcile=True,movement_totals_reconcile=True,all_three_arms_terminal_success=True,read_only_postprocessing=True))
js(OUT/'provenance.json',dict(source_campaign=str(RUN.relative_to(ROOT)),roadmap_sha256=sha(road),support_fingerprint=c['action_support_fingerprint'],original_artifacts=validation,additional_sources={str(p.relative_to(ROOT)):sha(p) for p in [ps,road,RUN/'recovery_001/final_validation.json']},builder_sha256=sha(__file__),derived_metrics='Weighted by actual group vehicle-slot counts; population SD ddof=0; descriptive final-20-round OLS slope; no hypothesis tests or resampling',limitations=['Single seed','Correlated vehicle-slot observations','Three evaluated preference levels only','No intermediate frozen utility trajectory','No empirical satisfaction-band contract'],runtime='Existing analysis environment plus temporary document dependencies; no scientific environment installs'))
# Six compact scientific figures.
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False});palette=['#245b85','#d17a27','#488b68']
copy(SRC/'fedavg_loss_by_aggregation.png','figures/fedavg_loss_by_aggregation.png')
fig,ax=plt.subplots(figsize=(8,2.4));ax.axis('off');boxes=[('Causal NYC fares','Mean / population SD'),('Private U1 teacher','Target → first hop'),('Local masked CE','64-sample warm-up'),('Equal-client FedAvg','Frozen 9-action policy')]
for i,(a,b) in enumerate(boxes):
 x=.01+i*.25;ax.text(x,.65,a+'\n\n'+b,transform=ax.transAxes,ha='left',va='center',fontsize=9,bbox=dict(boxstyle='round,pad=.55',fc='#eef3f7',ec='#245b85'))
 if i<3:ax.annotate('',xy=(x+.245,.65),xytext=(x+.205,.65),xycoords='axes fraction',arrowprops=dict(arrowstyle='->'))
ax.text(.01,.10,'18D / 50D / 98D public inputs • no private Pmin input • physical actions stay one-hop',fontsize=10);fig.savefig(OUT/'figures/architecture.png',dpi=180,bbox_inches='tight');plt.close(fig)
fig,axs=plt.subplots(1,2,figsize=(8,3.2));x=np.arange(3)
for k,label,off in [('evaluation_achieved_first_hop_u1','Achieved',-.18),('evaluation_maximum_reachable_u1','Target maximum',.18)]:axs[0].bar(x+off,summary[k],.36,label=label)
axs[0].set(xticks=x,xticklabels=['1-hop','2-hop','3-hop'],ylim=(0,1.05),ylabel='Mean U1 (dimensionless)');axs[0].legend(fontsize=8)
for k,label,off in [('evaluation_one_hop_regret','Immediate regret',-.18),('evaluation_target_opportunity_regret','Target regret',.18)]:axs[1].bar(x+off,summary[k],.36,label=label)
axs[1].set(xticks=x,xticklabels=['1-hop','2-hop','3-hop'],ylim=(0,.27),ylabel='Mean regret');axs[1].legend(fontsize=8);fig.tight_layout();fig.savefig(OUT/'figures/utility_regret.png',dpi=180);plt.close(fig)
fig,ax=plt.subplots(figsize=(8,3.1))
for h,col in zip((1,2,3),palette):
 g=group[group.hop==h];ax.plot(g.multiplier,g.achieved_first_hop_u1,'o-',label=f'{h}-hop',color=col)
ax.set(xlabel='Private Pmin / Pbase',ylabel='Mean achieved U1',xticks=[.5,1,1.5],ylim=(0,1));ax.legend();fig.tight_layout();fig.savefig(OUT/'figures/preference_utility.png',dpi=180);plt.close(fig)
fig,axs=plt.subplots(1,2,figsize=(8,3.1));axs[0].bar(x,summary.evaluation_accuracy*100,color=palette);axs[0].set(xticks=x,xticklabels=['1-hop','2-hop','3-hop'],ylabel='Frozen action agreement (%)',ylim=(0,20))
axs[1].bar(x,summary.training_accuracy_final_checkpoint*100,color=palette);axs[1].set(xticks=x,xticklabels=['1-hop','2-hop','3-hop'],ylabel='Post-hoc training agreement (%)',ylim=(0,100));fig.tight_layout();fig.savefig(OUT/'figures/action_accuracy.png',dpi=180);plt.close(fig)
fig,axs=plt.subplots(1,2,figsize=(8,3.1));axs[0].bar(x,[99.99535256410257]*3,color=palette);axs[0].set(xticks=x,xticklabels=['1-hop','2-hop','3-hop'],ylim=(0,100),ylabel='STAY (% of all decisions)')
for h,col in zip((1,2,3),palette):
 g=moves[(moves.hop==h)&(moves.action>0)];axs[1].bar(np.arange(8)+(h-2)*.24,g['count'],.24,label=f'{h}-hop',color=col)
axs[1].set(xticks=np.arange(8),xticklabels=actions[1:],ylabel='Movement count (29 per arm)');axs[1].legend(fontsize=8);fig.tight_layout();fig.savefig(OUT/'figures/movement.png',dpi=180);plt.close(fig)
# Presentation text: display rounding is explicit; source CSVs remain byte-for-byte intact.
pages=[]
def page(title):
 p={'title':title,'items':[]};pages.append(p);return p['items']
def para(p,t):p.append(('text',t))
def table(p,heads,rows):p.append(('table',[heads,*rows]))
def figure(p,name,caption):p.append(('figure',(name,caption)))
def link(p,label,path):p.append(('link',(label,path)))
p=page('Recording 16 | NONPRIVATE routing review')
para(p,'Meeting review • 10 December 2026 • Matched seed-42, 1/2/3-hop observation study. Post-processing only; no training, evaluation rerun or model inference was performed.')
para(p,'Main finding: expanding neighbourhood information raises the best visible target utility, but does not demonstrate a meaningful improvement in executed routing. Every arm makes only 29 movements among 624,000 frozen decisions; all remaining decisions are STAY. Training loss declines, but this is not evidence of useful policy convergence.')
table(p,['Frozen metric','1-hop','2-hop','3-hop'],[
 ['Action agreement (%)',*[f'{v:.6f}' for v in summary.evaluation_accuracy*100]],
 ['Achieved U1',*[f'{v:.6f}' for v in summary.evaluation_achieved_first_hop_u1]],
 ['Target maximum U1',*[f'{v:.6f}' for v in summary.evaluation_maximum_reachable_u1]],
 ['Immediate regret',*[f'{v:.6f}' for v in summary.evaluation_one_hop_regret]],
 ['Target regret',*[f'{v:.6f}' for v in summary.evaluation_target_opportunity_regret]],
 ['STAY (%)',*[f'{v:.6f}' for v in summary.evaluation_stay*100]]])
para(p,'Hop 3 has the highest observed achieved U1 (0.751553155874358), only 0.0007134842811097 above Hop 1. Hop 2 has the lowest immediate regret (0.16760646742845484). These small differences do not establish statistical superiority or improvement over a matched STAY/greedy rollout.')
para(p,'Decision: retain these results as a completed NONPRIVATE comparison, but do not label the routing policy converged or ready for DP/full-system claims. First diagnose the nearly deterministic STAY behavior and action-label mismatch using existing evidence.')
para(p,'Reading convention: U1 and regret are dimensionless model quantities, not observed dispatch satisfaction rates. Tables display rounded values; companion original CSVs preserve all published digits. Counts refer to vehicle-slot decisions, not independent people or trips.')
link(p,'Original full-precision comparison table','sources/comparison_summary.csv')
p=page('Architecture and matched configuration')
figure(p,'architecture.png','Figure 1. Private U1 supplies training labels; private Pmin is absent from the public network input. No pricing DQN, dispatch or charging is present.')
table(p,['Contract','Frozen setting'],[
 ['Fleet and seed','1,000 non-EVs; seed 42; identical initial placement protocol'],['Inputs / actions','18D / 50D / 98D; nine relative one-hop actions in every arm'],['Network','64-ReLU / 32-ReLU / 9 logits; masked softmax'],['Local learning','Fresh run; Adam 0.001; persistent client optimizer state; latest 64 experiences'],['FedAvg','Equal-client NONPRIVATE aggregation; 1,000 clients each active round'],['Training','Jan 6–17, 2026; 16 half-hour slots/day, 00:00–08:00 New York'],['Development','Feb 16–28; 624 half-hour slots; frozen policy; no updates'],['Price inputs','Causal 180-minute historical fare mean / population SD; prior same-grid fallback'],['Normalization','Mean / 500; SD / 362.945157; frozen fit end Feb 15 23:30 New York'],['Preference','Train: 1.0 × Pbase. Evaluation: 50/25/25% at 0.5/1.0/1.5 × Pbase']])
para(p,'Pbase = 22.354198442390455 USD. Training creates 192,000 experiences per arm. Warm-up is per client: slots 1–63 have no optimizer updates; slot 64 starts aggregation. Normalization uses the approved offline fit window through February 15, not a prospective January 6 information cutoff.')
para(p,'Geographic feasibility, causal price support and utility-evaluable action masks remain separate. Eligible targets require supported target and executed first-hop prices. Two/three-hop information does not create two/three-hop physical actions.')
p=page('FedAvg learning: declining loss, unproven convergence')
figure(p,'fedavg_loss_by_aggregation.png','Figure 2. Original published figure, unchanged. Horizontal axis is actual aggregation round, not collection slot or optimizer step.')
table(p,['Diagnostic','1-hop','2-hop','3-hop'],[
 ['Actual aggregation rounds','129','129','129'],['Client-round participations','129,000','129,000','129,000'],['Local optimizer updates','129,000','129,000','129,000'],
 ['First local CE',*[f'{x:.6f}' for x in loss.first_loss]],['Last local CE',*[f'{x:.6f}' for x in loss.last_loss]],['Loss population SD',*[f'{x:.6f}' for x in loss.population_sd]],['Increasing steps / 128',*[str(x) for x in loss.upward_steps]],['Last-20 slope / round',*[f'{x:.6f}' for x in loss.last20_slope_per_round]]])
para(p,'All arms learn relative to their initial local loss. Hop 1 ends with the lowest local CE, while Hop 3 has the lowest post-hoc training and frozen-evaluation CE. These are different objectives and populations; they must not be conflated.')
para(p,'Mid-run loss rebounds are visible, especially for Hop 3. Late losses remain variable (last-20 population SD about 0.056) with negative slopes, not an established stationary plateau. The client batches, positions and weather-independent fare contexts change with time. There is no intermediate frozen-utility series, multi-seed replication or predeclared convergence tolerance. The data support optimization progress, not a convergence claim.')
link(p,'Exact loss and variability diagnostics','tables/loss_diagnostics.csv')
p=page('Frozen utility and action agreement')
figure(p,'utility_regret.png','Figure 3. Larger observed neighbourhoods increase target opportunity; immediately achieved utility remains about 0.75. Regret definitions differ across panels.')
figure(p,'action_accuracy.png','Figure 4. Post-hoc training agreement is 64.5–67.0%; frozen development agreement is 8.5–14.8%. Targets differ with neighbourhood size.')
para(p,'Immediate regret = best supported one-hop U1 minus executed first-hop U1. Target regret = best eligible target U1 minus best eligible target U1 reachable through the chosen first action. Target-minus-achieved gap is a third metric; it also includes the observation horizon. Higher multi-hop regret is not automatically evidence of worse local movement because the benchmark set is larger.')
para(p,'Expanded observations lower frozen CE (2.495029 → 2.350895 → 2.349271), but action agreement falls (14.785096% → 9.197596% → 8.512019%). Neither trend establishes more useful movement. Training/evaluation distributions differ in time, private preferences and behavior: training follows private utility labels, whereas frozen rollout follows the learned policy.')
p=page('Private preference groups and missing levels')
figure(p,'preference_utility.png','Figure 5. Achieved U1 falls sharply as the private minimum-price preference increases. Lines for different hops nearly overlap.')
table(p,['Pmin / Pbase','Hop','N vehicle-slots','Achieved U1','Agreement %','Immediate regret'],[[f'{r.multiplier:.2f}',str(int(r.hop)),f'{int(r.vehicle_slot_count):,}',f'{r.achieved_first_hop_u1:.6f}',f'{100*r.accuracy:.4f}',f'{r.one_hop_regret:.6f}'] for r in group.sort_values(['multiplier','hop']).itertuples()])
para(p,'The low/high achieved-U1 gap is about 0.372–0.375. This is partly inherent to raising Pmin in the same price distribution and is not, by itself, a fairness or causal identifiability estimate. The public state omits Pmin; identical public states therefore cannot support different personalized predictions. Heterogeneous targets expose this limitation, but this experiment does not quantify irreducible label conflict or isolate it from temporal/rollout shift.')
para(p,'Six approved levels have static support evidence: 0.25, 0.5, 0.75, 1.0, 1.25 and 1.5 × Pbase. Learned-policy utility exists only at 0.5, 1.0 and 1.5. No performance values are invented for the other three levels. Homogeneous frozen-policy comparisons are also missing.')
link(p,'Six-level availability matrix','tables/six_level_evidence_matrix.csv')
p=page('Movement: almost universal STAY')
figure(p,'movement.png','Figure 6. Every arm chooses STAY 99.9953525641% of the time. The right panel magnifies the 29 actual movements; it does not imply movement is beneficial.')
table(p,['Action','1-hop count','2-hop count','3-hop count'],[[a,*[str(int(moves[(moves.hop==h)&(moves.action==i)]['count'].iloc[0])) for h in (1,2,3)]] for i,a in enumerate(actions)])
para(p,'All 29 moves per arm occur in the first evaluation slot. The subsequent 623,000 vehicle-slot decisions per arm are all STAY. Movement totals reconcile to the published distribution; each first-slot movement maps to an actual geographic neighbour. Frozen evaluation enforces causal first-hop price support, and all three validation receipts report complete populations.')
para(p,'Different initial movement directions can lead to different grid occupancies and hence tiny later utility differences even when all later actions are STAY. The reports do not prove why the network prefers STAY; no logits, gradients or new inference were inspected here. More movement is not a success criterion without the utility and cost context.')
link(p,'Full movement counts and percentages','tables/movement_percentages.csv')
p=page('Coverage, provenance and interpretation limits')
table(p,['Coverage denominator','1-hop','2-hop','3-hop'],[
 ['Training candidate availability (%)',*[f'{100*x["training_available_candidate_fraction"]:.4f}' for x in cover]],['Development candidate availability (%)',*[f'{100*x["evaluation_available_candidate_fraction"]:.4f}' for x in cover]],['Evaluated vehicle-slots','624,000','624,000','624,000'],['Omitted evaluation contexts','0','0','0']])
para(p,'Candidate availability counts price-supported candidates among geographically reachable candidates; it is not the fraction of nine evaluable actions. Complete evaluation means no empty evaluable mask prevented a context. The published summaries do not contain an average nine-action mask cardinality; that quantity is not reconstructed or fabricated.')
para(p,'Across 115,872 grid-time input contexts, 69,748 have rolling support, 41,964 use causal same-grid fallback and 4,160 are unsupported. These are input contexts, not vehicle requests. Support is shared across arms; reachable candidate populations differ with hop and realized locations.')
para(p,'All seven comparison artifact hashes match. Three terminal arm identities, frozen-evaluation receipts, checkpoint-pointer hashes, causal prepared-bundle hashes and bound scientific-source hashes reconcile. Raw monthly TLC files were not reprocessed or rehashed; their recorded lineage is retained. No protected March labels were accessed.')
para(p,'Recovery provenance: Hop 3 finished all training, then hit the RSS guard in evaluation. Evaluation-only recovery preserved its final checkpoint and reproduced existing partitions before completing evaluation. This publication retains the failure and compatibility records without treating the interruption as a scientific failure.')
para(p,'What is supported: successful matched nonprivate optimization and frozen evaluation; larger visible target opportunities; nearly unchanged immediate utility; strong STAY concentration; substantial preference-group utility differences. What is unresolved: useful policy convergence, independent-seed robustness, private-preference identifiability magnitude, comparable homogeneous evaluation, calibrated satisfaction bands, DP effects and full-system value.')
link(p,'Machine-readable source validation','source_validation.json')
p=page('Recording 16 alignment and next decision')
table(p,['Requirement','Status','Evidence / remaining gap'],decisions)
para(p,'Requirement mapping uses the repository’s consolidated Recording 16 / 16(2) roadmap, especially sections 3–9 and 10–12. It is an implementation-oriented secondary source; the original recording transcripts were not independently re-audited for this package.')
para(p,'Recommended single next task: a bounded saved-evidence audit of training teacher-action frequencies versus frozen per-action confusion, stratified by grid, time and preference. Determine whether dominant STAY predictions reflect label imbalance, behavior-distribution shift or conflicting private-preference labels before proposing any retraining or DP campaign.')
para(p,'No intervention, additional training duration, architecture change or preference-input change is approved by this report. A scientifically material correction needs its own explicit decision. No empirical uncertainty interval is claimed from highly dependent vehicle-slot rows.')
link(p,'Decision matrix','tables/decision_matrix.csv');link(p,'Portable package index','README.md')
# DOCX and PDF share the same content model. Explicit page breaks keep tables readable.
doc=Document();sec=doc.sections[0];sec.page_width=Inches(8.5);sec.page_height=Inches(11)
sec.top_margin=sec.bottom_margin=sec.left_margin=sec.right_margin=Inches(1);sec.header_distance=sec.footer_distance=Inches(.492)
style=doc.styles['Normal'];style.font.name='Calibri';style.font.size=Pt(11);style.paragraph_format.space_before=Pt(0);style.paragraph_format.space_after=Pt(6);style.paragraph_format.line_spacing=1.1
for name,size,before,after in [('Heading 1',16,16,8),('Heading 2',13,12,6),('Heading 3',12,8,4)]:
 st=doc.styles[name];st.font.name='Calibri';st.font.size=Pt(size);st.font.color.rgb=RGBColor.from_string('2E74B5');st.paragraph_format.space_before=Pt(before);st.paragraph_format.space_after=Pt(after)
sec.header.paragraphs[0].text='RECORDING 16  |  NONPRIVATE RESEARCH REVIEW'
sec.header.paragraphs[0].runs[0].font.size=Pt(8)
f=sec.footer.paragraphs[0];f.alignment=2;f.add_run('Review v1  •  ');fld=OxmlElement('w:fldSimple');fld.set(qn('w:instr'),'PAGE');f._p.append(fld)
styles=getSampleStyleSheet();styles.add(ParagraphStyle(name='BodyReview',fontName='Helvetica',fontSize=10,leading=13,spaceAfter=8));styles.add(ParagraphStyle(name='HeadReview',fontName='Helvetica-Bold',fontSize=17,leading=20,textColor=colors.HexColor('#245b85'),spaceAfter=14));styles.add(ParagraphStyle(name='CellReview',fontName='Helvetica',fontSize=8,leading=10));styles.add(ParagraphStyle(name='CaptionReview',fontName='Helvetica-Oblique',fontSize=8,leading=10,spaceAfter=9))
story=[];embedded=0
from xml.sax.saxutils import escape
for pi,p in enumerate(pages):
 if pi:doc.add_page_break();story.append(PageBreak())
 doc.add_heading(p['title'],1);story.append(Paragraph(escape(p['title']),styles['HeadReview']))
 for kind,value in p['items']:
  if kind=='text':doc.add_paragraph(value);story.append(Paragraph(escape(value),styles['BodyReview']))
  elif kind=='table':
   t=doc.add_table(rows=0,cols=len(value[0]));t.style='Table Grid';t.autofit=False;w=9360//len(value[0]);pr=t._tbl.tblPr
   tw=pr.find(qn('w:tblW'));tw.set(qn('w:w'),'9360');tw.set(qn('w:type'),'dxa');ind=OxmlElement('w:tblInd');ind.set(qn('w:w'),'120');ind.set(qn('w:type'),'dxa');pr.append(ind)
   margins=OxmlElement('w:tblCellMar')
   for side,n in [('top',80),('bottom',80),('start',120),('end',120)]:e=OxmlElement('w:'+side);e.set(qn('w:w'),str(n));e.set(qn('w:type'),'dxa');margins.append(e)
   pr.append(margins)
   word_widths=[9360//len(value[0])]*len(value[0])
   if len(value[0])==2:word_widths=[2400,6960]
   if pi==7:word_widths=[2500,1200,5660]
   for col,cw in zip(t.columns,word_widths):col.width=Inches(cw/1440)
   for ri,row in enumerate(value):
    cells=t.add_row().cells
    for cell,v,cw in zip(cells,row,word_widths):
     cell.width=Inches(cw/1440);cell.text=str(v)
     for pp in cell.paragraphs:
      pp.paragraph_format.space_after=Pt(3)
      for rr in pp.runs:rr.font.size=Pt(8);rr.bold=ri==0
    trpr=t.rows[-1]._tr.get_or_add_trPr();trpr.append(OxmlElement('w:cantSplit'))
   pdfrows=[[Paragraph(escape(str(v)),styles['CellReview']) for v in row] for row in value]
   widths=[468/len(value[0])]*len(value[0])
   if len(value[0])==2:widths=[120,348]
   if pi==7:widths=[125,60,283]
   rt=Table(pdfrows,colWidths=widths,repeatRows=1);rt.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#f2f4f7')),('GRID',(0,0),(-1,-1),.35,colors.HexColor('#bac5cf')),('VALIGN',(0,0),(-1,-1),'TOP'),('TOPPADDING',(0,0),(-1,-1),5),('BOTTOMPADDING',(0,0),(-1,-1),5)]));story.extend([rt,Spacer(1,8)])
  elif kind=='figure':
   name,caption=value;path=OUT/'figures'/name;fig_width=396 if name=='fedavg_loss_by_aggregation.png' else 468;doc.add_picture(str(path),width=Inches(fig_width/72));cap=doc.add_paragraph(caption);cap.paragraph_format.space_after=Pt(6)
   for rr in cap.runs:rr.font.size=Pt(8);rr.italic=True
   iw,ih=ImageReader(str(path)).getSize();story.extend([Image(str(path),width=fig_width,height=fig_width*ih/iw),Paragraph(escape(caption),styles['CaptionReview'])]);embedded+=1
  else:
   label,path=value;pp=doc.add_paragraph();rel=doc.part.relate_to(path,'http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink',is_external=True);h=OxmlElement('w:hyperlink');h.set(qn('r:id'),rel);rr=OxmlElement('w:r');tx=OxmlElement('w:t');tx.text=label;rr.append(tx);h.append(rr);pp._p.append(h)
   story.append(Paragraph(f'<link href="{path}" color="#245b85">{escape(label)}</link>',styles['BodyReview']))
doc.save(OUT/'Recording_16_NONPRIVATE_Review.docx')
def footer(canvas,document):
 canvas.setFont('Helvetica',8);canvas.setFillColor(colors.HexColor('#56616d'));canvas.drawString(72,28,'Recording 16 | Saved-evidence review | NONPRIVATE');canvas.drawRightString(540,28,str(document.page))
SimpleDocTemplate(str(OUT/'Recording_16_NONPRIVATE_Review.pdf'),pagesize=(612,792),rightMargin=72,leftMargin=72,topMargin=52,bottomMargin=48).build(story,onFirstPage=footer,onLaterPages=footer)
# Preserve original source README links within the portable hierarchy.
for h in (1,2,3):
 (OUT/f'hop{h}').mkdir(exist_ok=True)
 for n in ['arm_validation.json','frozen_configuration.json']:copy(RUN/f'hop{h}'/n,f'hop{h}/{n}')
index='# Recording 16 NONPRIVATE routing review — v1\n\n'
index+='**Finding:** all arms complete 129 FedAvg rounds, but frozen policies choose STAY in 623,971 / 624,000 decisions each. Loss reduction is not evidence of useful policy convergence. Hop 3 has marginally highest achieved U1; no material superiority is established.\n\n'
index+='- [Word report](Recording_16_NONPRIVATE_Review.docx)\n- [PDF report](Recording_16_NONPRIVATE_Review.pdf)\n- [Source validation](source_validation.json)\n- [Provenance](provenance.json)\n- [Decision matrix](tables/decision_matrix.csv)\n\n'
index+='Original CSVs preserve published numeric precision. Report tables and figures use labeled display rounding. Preference performance exists at only three levels; six-level static support checks are not six-level policy evaluation. U1 is a modeled price-tail utility, not observed satisfaction. No training, inference, simulation, resampling, DP or protected-label access occurred.\n\n'
index+='The PDF was generated from the same content model as the Word report. LibreOffice is unavailable on this host, so DOCX page rendering is unavailable; PDF pages receive independent visual inspection. Do not interpret PDF QA as rendered Word QA.\n\n'
for folder in ['sources','tables','figures','provenance']:
 index+=f'## {folder.title()}\n\n'
 for f in sorted((OUT/folder).iterdir()):index+=f'- [{f.name}]({folder}/{f.name})\n'
index+='\nRecommended next task: audit saved teacher-action frequencies and per-action frozen confusion by grid/time/preference to explain STAY dominance before any new training decision.\n'
(OUT/'README.md').write_text(index)
js(OUT/'document_build.json',dict(preset='standard_business_brief',named_overrides={'table_font_pt':8,'pdf_body_font':'Helvetica 10pt','pdf_margins_points':[72,72,52,48]},embedded_figures=embedded,report_sections=len(pages),docx_rendered=False,reason='LibreOffice/soffice unavailable',pdf_generated=True))
print(json.dumps({'output':str(OUT),'source_hashes':len(validation),'figures':embedded,'report_sections':len(pages)}))
