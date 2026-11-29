"""Rebuild review from saved evidence only. No training, simulation or model loading."""
from pathlib import Path
import sys,json,hashlib,shutil,re,zipfile,xml.etree.ElementTree as ET,subprocess,html
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.append('/private/tmp/md3_report_dependencies')
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Image,Table,TableStyle,PageBreak,KeepTogether
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
R=Path(__file__).resolve().parents[4];O=Path(__file__).resolve().parents[1]
A=R/'results_v2/publication/md3_fifty_episode_analysis';E=R/'results_v2/publication/meeting_review_03';C=R/'results_v2/cnn_demand/2026-11-18_softplus_causal_research_training'
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':140,'savefig.dpi':160,'axes.prop_cycle':plt.cycler(color=['#0072B2','#D55E00','#009E73','#CC79A7','#E69F00'])})
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
sources={};figs=[];tables=[];sections=[]
def source(p):
 p=Path(p);sources[str(p.relative_to(R))]=sha(p);return p

def read(p):return pd.read_csv(source(p))
def copy_table(p,name=None):
 name=name or p.name; dest=O/'tables'/name
 if p.resolve()!=dest.resolve():shutil.copy2(source(p),dest)
 return read(dest)
for p in (A/'tables').glob('*.csv'):copy_table(p,'run_'+p.name)
for name in ['elasticity_statistics','signed_histogram','fit_bin_probabilities','fit_comparison','positive_support','denominator_diagnostic','fare_boundaries','action_feasibility','global_destination_popularity','local_destination_popularity','population_reconciliation','weather_time_distance_support','weather_fallback_summary','original_acceptance']:
 copy_table(E/'tables'/f'{name}.csv')
for name in ['training_history','metrics','city_metrics','grid_diagnostics']:
 copy_table(C/f'{name}.csv','cnn_'+name+'.csv')
copy_table(E/'two_episode_comparison_v3/tables/previous_vs_revised_comparison.csv','two_episode_comparison.csv')
ep=read(A/'tables/episode_summary.csv');dyn=read(A/'tables/training_dynamics.csv');dist=read(A/'tables/distance_summary.csv');pairs=read(A/'tables/matched_windows.csv')
assert len(ep)==50 and len(dyn)==800 and ep.eligible.sum()==2067097 and ep.assigned.sum()==556115
assert abs(ep.gross_revenue.sum()-12526438.387781935)<1e-6
cats=['[0,2)','[2,5)','[5,10)','[10,20)','[20,45)','[45,75]']

def savefig(name,title,caption,src,folder='figures'):
 f=plt.gcf();f.tight_layout();f.savefig(O/folder/f'{name}.png',bbox_inches='tight');f.savefig(O/folder/f'{name}.svg',bbox_inches='tight');plt.close(f)
 figs.append(dict(id=len(figs)+1,name=name,title=title,caption=caption,path=f'{folder}/{name}.png',source=src));return name

def lineplots(name,df,x,ys,labels,title,caption,src,boundary=False):
 fig,axs=plt.subplots(len(ys),1,figsize=(9,max(3,2.5*len(ys))))
 axs=np.atleast_1d(fig.axes)
 for ax,y,label in zip(axs,ys,labels):
  ax.plot(df[x],df[y],lw=1);ax.set_ylabel(label);ax.grid(alpha=.2)
  if boundary:ax.axvline(35.5,color='#D55E00',ls='--',label='Second pass');ax.axvline(15,color='gray',ls=':',label='Exploration floor (~Ep15)')
 axs[-1].set_xlabel(x.replace('_',' '));axs[0].set_title(title)
 if boundary:axs[0].legend(fontsize=8)
 return savefig(name,title,caption,src)
# Full support: histogram mass (not density) uses actual saved positive bins, including extreme tails.
bins=read(E/'tables/fit_bin_probabilities.csv');fits=read(E/'tables/fit_comparison.csv');stats=read(E/'tables/elasticity_statistics.csv')
for kind,name,title in [('empirical','md3_f01','Positive sensitivity: complete saved support'),('truncated_exponential','md3_f02','Empirical and truncated exponential'),('zipf_training_frequency_rank','md3_f03','Empirical and fitted Zipf frequency ranks')]:
 fig,axs=plt.subplots(3,2,figsize=(10,10))
 for cat,ax in zip(cats,axs.flat):
  b=bins[(bins.category==cat)&(bins.model==kind)].copy()
  if kind=='zipf_training_frequency_rank':b=b.sort_values('training_frequency_rank');x=b.training_frequency_rank;ax.set_xscale('log');xlabel='Historical frequency rank'
  else:x=np.sqrt(b.lower*b.upper);ax.set_xscale('log');xlabel='Elasticity (log scale; full support)'
  ax.plot(x,b.observed_probability*(100 if kind=='empirical' else 1),'o-',ms=3,label='Observed bin mass')
  if kind!='empirical':
   row=fits[(fits.category==cat)&(fits.model==kind)].iloc[0];ax.plot(x,b.fitted_probability,'s--',ms=3,label=f'Fit: {row.parameter_name}={row.parameter:.4g}')
  ax.set_title(f'{cat} km; N={int(b.observed_count.sum()):,}');ax.set_ylabel('Percent per bin' if kind=='empirical' else 'Probability per bin');ax.set_xlabel(xlabel);ax.legend(fontsize=7);ax.grid(alpha=.2)
 savefig(name,title,'Jan–Feb calibration, positive finite trip elasticity after the 5% relative-fare denominator exclusion. Bin mass, not density. Complete saved support; no arbitrary tail clipping. March1–15 development fit scores are tabulated, not used as new calibration data.', 'tables/fit_bin_probabilities.csv')
fig,axs=plt.subplots(3,2,figsize=(10,9))
for cat,ax in zip(cats,axs.flat):
 b=bins[(bins.category==cat)&(bins.model=='empirical')].sort_values('upper');ax.step(b.upper,b.observed_probability.cumsum(),where='post');ax.set_xscale('log');ax.set_title(cat+' km');ax.set_xlabel('Elasticity (log full support)');ax.set_ylabel('Cumulative probability');ax.set_ylim(0,1)
savefig('sensitivity_ecdf','Empirical cumulative distributions','Jan–Feb calibration; cumulative saved-bin probabilities, a binned ECDF rather than exact individual-order ECDF.','tables/fit_bin_probabilities.csv')
pop=read(E/'tables/population_reconciliation.csv');pc=pop[pop.split=='calibration'];fig,ax=plt.subplots(figsize=(10,4));pc.set_index('category')[['positive_N','negative_N','zero_N']].plot.bar(stacked=True,ax=ax);ax.set_ylabel('Historical observations');ax.set_title('Signed sensitivity accounting before positive sampling');savefig('signed_accounting','Signed population accounting','Jan–Feb calibration; original signed values are retained diagnostically. Negative values are not converted to positive in the active MD3 sampler.','tables/population_reconciliation.csv')
af=read(E/'tables/action_feasibility.csv');af=af[af['range']=='P01_P99'];matrix=af.pivot(index='category',columns='action',values='feasible').reindex(cats);fig,ax=plt.subplots(figsize=(9,4));ax.imshow(matrix.astype(float),vmin=0,vmax=1,cmap='Blues',aspect='auto');ax.set_yticks(range(6),cats);offers=af.sort_values('action').drop_duplicates('action').offered_price.to_numpy();ax.set_xticks(range(7),[f'{x:.2f}' for x in offers]);ax.set_xlabel('Configured offer (USD)');ax.set_ylabel('Distance (km)')
for i in range(6):
 for j in range(7):ax.text(j,i,'Allowed' if matrix.iloc[i,j] else 'Masked',ha='center',va='center',color='white' if matrix.iloc[i,j] else 'black',fontsize=8)
savefig('action_mask','Exact feasible offered-price matrix','January–February P1–P99 support, seven common prices. Passenger ceiling floors are separate. Counts 3/2/3/4/5/6.','tables/action_feasibility.csv')
fa=read(E/'tables/fare_boundaries.csv');fa=fa[fa.split=='calibration'].set_index('category').reindex(cats);fig,axs=plt.subplots(2,1,figsize=(9,7));
for col in ['minimum','maximum','P01','P99','Pbase']:axs[0].plot(range(6),fa[col],'o-',label=col)
axs[0].set_yscale('log');axs[0].set_ylabel('USD (log; full observed range)');axs[0].legend(ncol=5,fontsize=8)
for col in ['P01','P99','Pbase']:axs[1].plot(range(6),fa[col],'o-',label=col)
axs[1].plot(range(6),[.01]*5+[2.9],'s--',label='Ceiling floor');axs[1].set_ylabel('USD');axs[1].set_ylim(bottom=0);axs[1].legend()
for ax in axs:ax.set_xticks(range(6),cats);ax.set_xlabel('Distance (km)')
savefig('md3_f05','Observed fares, offered bounds and ceiling floors','Jan–Feb valid fares; full observed extrema on log axis and P1–P99 on linear axis. Pbase is common, not distance-specific. Floors lack established economic validity.','tables/fare_boundaries.csv')
fig,ax=plt.subplots(figsize=(9,4));idx=np.arange(len(dist));ax.bar(idx-.2,dist.acceptance_rate*100,.4,label='Accepted / eligible');ax.bar(idx+.2,dist.dispatch_rate*100,.4,label='Assigned / eligible');ax.set_xticks(idx,[str(x) for x in dist.category]);ax.set_xlabel('Category ID (0–5 distance; other IDs fallback)');ax.set_ylabel('Percent');ax.legend();savefig('md3_f04','Fifty-episode acceptance and dispatch by distance','2,067,097 eligible exposures, repeated training windows. Category mapping and fallback counts remain explicit in the source table.','tables/run_distance_summary.csv')
ep['mean_slot_supported_reward']=ep.supported_reward/16
lineplots('md3_f06',ep,'episode',['mean_slot_supported_reward','gross_revenue','revenue_per_request'],['Mean supported reward / slot (USD)','Gross assigned fare (USD)','USD / eligible exposure'],'Reward and normalized revenue','50 episodes, 16 slots each. Mean reward is supported slot reward/16, not discounted return or gross total. No independent evaluation.', 'tables/run_episode_summary.csv',True)
lineplots('training_loss',dyn,'exposure_sequence',['loss_mean','gradient_mean'],['Mean half-squared Bellman loss','Mean gradient L2'],'Raw learning instability','800 slot summaries, each averaging 8 updates. Raw trajectories are retained; no convergence threshold is assumed.','tables/run_training_dynamics.csv')
dyn['rolling_loss']=dyn.loss_mean.rolling(16,min_periods=1).mean();fig,axs=plt.subplots(1,2,figsize=(10,4));axs[0].plot(dyn.exposure_sequence,dyn.loss_mean,alpha=.4,label='Raw');axs[0].plot(dyn.exposure_sequence,dyn.rolling_loss,label='16-slot trailing mean');axs[0].legend();axs[0].set_xlabel('Exposure sequence');axs[0].set_ylabel('Loss');axs[1].hist(dyn.loss_mean,bins=40);axs[1].set_xlabel('Slot mean loss');axs[1].set_ylabel('Slots');savefig('loss_distribution','Loss distribution and trailing mean','Complete 800-slot training summaries; 16-slot trailing average supplements, not replaces, raw values.','tables/run_training_dynamics.csv')
lineplots('exploration_replay',dyn,'exposure_sequence',['epsilon','optimizer_updates','replay_occupancy','evictions'],['Epsilon','Cumulative optimizer updates','Replay entries','Evictions'],'Exploration and replay','Frozen epsilon floor 0.1; replay capacity100,000. Evictions are the recorded slot fields, not invented cumulative totals.','tables/run_training_dynamics.csv')
counts=np.concatenate([np.array(json.loads(x)) for x in dyn.positive_reward_batch_counts]);pd.DataFrame({'positive_reward_records_in_batch':counts}).to_csv(O/'tables/batch_composition.csv',index=False);fig,axs=plt.subplots(1,2,figsize=(10,4));axs[0].hist(counts,bins=np.arange(counts.max()+2)-.5);axs[0].set_xlabel('Positive rewards / 64-item batch');axs[0].set_ylabel('Optimizer batches');axs[1].plot(dyn.exposure_sequence,dyn.zero_reward_contexts/23818*100,label='Zero reward');axs[1].plot(dyn.exposure_sequence,dyn.zero_request_contexts/23818*100,label='Zero requests');axs[1].set_ylabel('% of 23,818 contexts');axs[1].set_xlabel('Exposure sequence');axs[1].legend();savefig('sparse_rewards','Replay composition and context sparsity','6,400 optimizer batches and 800 slots. Context denominator23,818; supported reward excludes fallback revenue.','tables/run_training_dynamics.csv')
actions=read(A/'tables/action_summary.csv');act=actions[~actions.is_fallback].pivot_table(index='category',columns='action',values='requests',aggfunc='sum').fillna(0);fig,ax=plt.subplots(figsize=(9,4));act.div(act.sum(axis=1),axis=0).plot.bar(stacked=True,ax=ax);ax.set_ylabel('Share of supported request offers');ax.legend(title='Action',ncol=7,fontsize=7);savefig('distance_actions','Request-weighted offer distribution','50-episode supported requests only; these are request-weighted offers, not all pre-request context decisions.','tables/run_action_summary.csv')
fig,axs=plt.subplots(1,2,figsize=(10,4));axs[0].plot(pairs.first_episode,pairs.gross_revenue_first,'o-',label='First exposure');axs[0].plot(pairs.first_episode,pairs.gross_revenue_repeat,'o-',label='Repeated exposure');axs[0].set_ylabel('Gross fare USD');axs[0].set_xlabel('Matched first episode');axs[0].legend();axs[1].plot(pairs.first_episode,pairs.acceptance_rate_first*100,'o-',label='First');axs[1].plot(pairs.first_episode,pairs.acceptance_rate_repeat*100,'o-',label='Repeat');axs[1].set_ylabel('Accepted / eligible (%)');axs[1].set_xlabel('Matched first episode');axs[1].legend();savefig('md3_f08','Matched repeated-window comparison','15 episode pairs / 240 slots, identical ordered eligible source identities. +23.35% descriptive revenue; learned/endogenous states and exploration differ. Not causal or held-out.','tables/run_matched_windows.csv')
glob=read(E/'tables/global_destination_popularity.csv');loc=read(E/'tables/local_destination_popularity.csv');origin=loc.groupby('origin').request_count.sum() if 'request_count' in loc else loc.groupby('origin')['count'].sum();origins=origin.sort_values().iloc[[0,len(origin)//2,-1]].index.tolist();fig,axs=plt.subplots(2,2,figsize=(10,8));axs[0,0].plot(glob.global_rank,glob.global_probability);axs[0,0].set_title('All January global destinations');axs[0,0].set_xlabel('Global rank');axs[0,0].set_ylabel('Probability')
for ax,o in zip(list(axs.flat)[1:],origins):
 b=loc[loc.origin==o].sort_values('local_rank').head(15);ax.plot(b.local_rank,b.local_probability,'o-',label='Local');ax.plot(b.local_rank,b.global_probability,'s--',label='Global same destination');ax.set_title(f'Origin {o}; January volume {int(origin[o]):,}');ax.set_xlabel('Local rank (top15)');ax.set_ylabel('Probability');ax.legend(fontsize=8)
savefig('md3_f07','Global and origin-conditional popularity','January historical support; origins selected by lowest, median and highest total source counts, not outcomes. Top15 local destinations shown; full probabilities in tables.','tables/local_destination_popularity.csv')
heat=loc.pivot(index='origin',columns='destination',values='count').fillna(0);fig,ax=plt.subplots(figsize=(8,6));im=ax.imshow(np.log1p(heat),aspect='auto',cmap='viridis');fig.colorbar(im,ax=ax,label='log(1 + January request count)');ax.set_xlabel('Destination index (ordered grid IDs)');ax.set_ylabel('Origin index (ordered grid IDs)');savefig('od_support','Observed OD frequency support','9,572 January pairs. Observed support is not a road-network reachability certificate. Ordered identities in underlying local table.','tables/local_destination_popularity.csv')
# CNN: existing predictions only, never inference here.
fc=source(C/'forecasts.parquet');pred=pd.read_parquet(fc);hist=read(C/'training_history.csv');lineplots('cnn_losses',hist,'epoch',['train_MSE','validation_MSE'],['Masked training MSE','Masked validation MSE'],'Corrected causal CNN learning history','One Softplus run, best epoch42, stopped52. Jan–Feb training; March1–15 validation. No protected labels.','tables/cnn_training_history.csv')
city=pred.groupby(['split','target_start'])[['observed_demand','predicted_demand','baseline_demand']].sum().reset_index();city.to_csv(O/'tables/cnn_city_series.csv',index=False);dev=city[city.split.astype(str).str.contains('dev|march16',case=False,regex=True)];dev=dev if len(dev) else city.tail(48);fig,ax=plt.subplots(figsize=(10,4));
for col,label in [('observed_demand','Actual'),('predicted_demand','CNN'),('baseline_demand','Historical average')]:ax.plot(range(len(dev)),dev[col],label=label)
ax.set_xlabel('March16 chronological 30-minute interval');ax.set_ylabel('City request count');ax.legend();savefig('cnn_city','City demand: CNN versus historical average','March16 development day, summed valid-grid predictions in original request units. Not a protected test.','tables/cnn_city_series.csv')
try:
 import geopandas as gpd
 grid=gpd.read_parquet(source(R/'data/processed/grid_lookup.parquet'));first=pred[pred.target_start==pred.target_start.min()];joined=grid.rename(columns={'GridID':'Grid_ID'}).merge(first,on='Grid_ID');vmax=max(joined.observed_demand.max(),joined.predicted_demand.max());fig,axs=plt.subplots(1,3,figsize=(11,5))
 for ax,col,title in zip(axs,['observed_demand','predicted_demand','baseline_demand'],['Actual','CNN','Historical average']):joined.plot(column=col,ax=ax,vmin=0,vmax=vmax,cmap='viridis',legend=True);ax.set_title(title);ax.set_axis_off()
 savefig('cnn_spatial','Spatial demand comparison','First saved validation target (March1): all142 true3km cells, shared request-count color scale. This selection is chronological, not chosen for favorable errors.','results_v2/cnn_demand/2026-11-18_softplus_causal_research_training/forecasts.parquet')
except Exception as ex:raise RuntimeError('Spatial evidence must be resolved, not silently omitted') from ex
# Additional saved-evidence comparisons and operational charts.
comparison=copy_table(E/'two_episode_comparison_v3/tables/distance_wise_comparison.csv','distance_two_episode_comparison.csv')
fig,axs=plt.subplots(1,2,figsize=(10,4))
for label,b in comparison.groupby('experiment'):
 axs[0].plot(b.distance_category,b.acceptance_rate*100,'o-',label=label);axs[1].plot(b.distance_category,b.successful_dispatch_rate*100,'o-',label=label)
for ax,title in zip(axs,['Accepted / eligible','Assigned / eligible']):ax.set_title(title);ax.set_xlabel('Distance category ID');ax.set_ylabel('Percent');ax.legend()
savefig('two_episode_distance','Original/revised distance outcomes','Same68,845 eligible requests; methodology comparison, not a non-learning benchmark. Complete counts and denominators in source table.','tables/distance_two_episode_comparison.csv')
context=copy_table(E/'implementation_validation_v1/january_contexts.csv','january_contexts.csv');fig,ax=plt.subplots(figsize=(8,4));context.groupby('distance_category').size().plot.bar(ax=ax);ax.set_ylabel('Supported OD-distance contexts');ax.set_xlabel('Distance category');savefig('context_distribution','January OD-distance context distribution','23,818 observed supported contexts; frequency of contexts, not passenger counts.','tables/january_contexts.csv')
fed=read(A/'tables/federation_routing.csv');fe=fed.groupby('episode')[['local_updates','routing_probability_L2_change']].agg({'local_updates':'sum','routing_probability_L2_change':'mean'}).reset_index();fe.to_csv(O/'tables/federation_episode.csv',index=False);lineplots('routing_progression',fe,'episode',['local_updates','routing_probability_L2_change'],['Local optimizer updates','Mean routing probability L2 change'],'Federated routing progression','All50episodes; unavailable early routing-change fields remain missing. Nonzero change is not policy improvement.','tables/federation_episode.csv',True)
ev=read(A/'tables/ev_charging.csv');ee=ev.groupby('episode')[['new_charging_event_records','reposition_cost','charging_navigation_cost']].sum(min_count=1).reset_index();ee.to_csv(O/'tables/ev_episode.csv',index=False);lineplots('ev_progression',ee,'episode',['new_charging_event_records','reposition_cost'],['Combined navigation/admission records','Normalized utility cost'],'Recorded EV events and movement costs','Saved event records are not completed charging cycles. Missing historical cost counters remain unavailable, not zero.','tables/ev_episode.csv',True)
rank=pred.groupby('Grid_ID').observed_demand.mean().sort_values();chosen=[rank.index[0],rank.index[-1]];fig,axs=plt.subplots(2,1,figsize=(10,6))
for ax,g in zip(axs,chosen):
 b=pred[pred.Grid_ID==g].sort_values('target_start').tail(48)
 for col in ['observed_demand','predicted_demand','baseline_demand']:ax.plot(range(len(b)),b[col],label=col)
 ax.set_title(f'Grid{g}: '+('lowest' if g==chosen[0] else 'highest')+' saved evaluation mean');ax.set_ylabel('Requests /30min');ax.legend(fontsize=7)
axs[-1].set_xlabel('March16 interval');savefig('cnn_high_low','Low/high-demand grid forecast diagnostics','Selected by lowest/highest mean actual demand in saved validation/development predictions; descriptive selection, not training/model selection.','results_v2/cnn_demand/2026-11-18_softplus_causal_research_training/forecasts.parquet')

# fixed-state detail without a second model invocation
z=np.load(O/'validation/fixed_state_corpus.npz');q=np.load(O/'validation/fixed_state_q_values.npz');mask=z['masks'];cat=np.digitize(z['states'][:,13],[2,5,10,20,45]);rows=[]
for a,b in zip([2,10,20,30,40],[10,20,30,40,50]):
 qa=q[f'episode_{a}'];qb=q[f'episode_{b}'];aa=np.where(mask,qa,-np.inf).argmax(1);ab=np.where(mask,qb,-np.inf).argmax(1)
 for c in [-1,0,1,2,3,4,5]:
  ix=np.ones(len(cat),bool) if c==-1 else cat==c
  if ix.any():rows.append(dict(first=a,last=b,category=c,N=int(ix.sum()),agreement=float((aa[ix]==ab[ix]).mean()),mean_absolute_price_change_USD=float(np.abs(offers[aa[ix]]-offers[ab[ix]]).mean()),mean_absolute_q_change=float(np.abs(qb[ix]-qa[ix])[mask[ix]].mean())))
pol=pd.DataFrame(rows);pol.to_csv(O/'tables/policy_distance_stability.csv',index=False);fig,axs=plt.subplots(1,2,figsize=(10,4));b=pol[pol.category==-1];axs[0].bar([f'{a}–{c}' for a,c in zip(b['first'],b['last'])],b.agreement*100);axs[0].set_ylabel('Feasible greedy agreement (%)');axs[0].set_ylim(0,100);axs[1].bar([f'{a}–{c}' for a,c in zip(b['first'],b['last'])],b.mean_absolute_price_change_USD);axs[1].set_ylabel('Mean absolute selected-price change (USD)');savefig('policy_stability','Identical-state milestone policy comparison','384 fixed final-replay states, six masks, 64 each. Inference only, exploration off, hashes unchanged. Biased late-training corpus, not independent performance evaluation.','tables/policy_distance_stability.csv')
# Architecture diagrams use actual contracts, not hypothetical results.
diagrams=[('hierarchy','Hierarchical research framework',['Causal historical demand\n+ January OD support','18D OD-distance states\nmasked pricing DQN','Passenger acceptance\nFCFS successful assignment','Private driver utility\nlocal routing learning','Equal-client NONPRIVATE FedAvg\nnext-slot probabilities']),('data_pipeline','Data preparation and conservation',['TLC source rows\nstable source identity','Civil-time + trip eligibility\naudited exclusions','Zone/grid mapping\ntrue3km /142cells','January contexts\nJan–Feb calibration','UTC event-time replay\nMarch training exposures']),('cnn_architecture','Corrected CNN architecture',['7 x16 x16 features\ncausal historical average','Conv3x3:14 ReLU','Conv3x3:7 ReLU','Conv3x3:1 Softplus','Valid-grid mask\nfractional count forecast']),('passenger_pipeline','Sensitivity and offer feasibility',['Jan–Feb trip elasticity\n5% denominator exclusion','Positive empirical pools\ndistance/weather/time','Pre-request offer\nP1–P99 action mask','Praw: Pbase-scaled response\nmax with observed floor','Acceptance then driver gates\nreward only assigned']),('dqn_architecture','Pricing network and learning',['18 input features','Dense64 ReLU','Dense64 ReLU','7 linear Q outputs\nvalid-action masking','Replay: half-squared Bellman\nsoft target tau=.005']),('federation','Private utility and routing feedback',['Private utility selects action','Realized local experience\n169D state /9 actions','Local Adam cross-entropy\npersistent client optimizer','Equal-client weight average\nnew global version','Masked origin probabilities\nsubsequent pricing states']),('slot_sequence','Causal slot execution',['Freeze available inputs\nprice all supported contexts','120-second mini-slots\nrealized arrivals only','FCFS dispatch + movement\nEV charging / UTC arrivals','EWMA and routing learning\nFedAvg next version','Next state + replay\n8 pricing updates / checkpoint']),('ev_states','Mixed-fleet safety and transitions',['Idle EV / non-EV','Private utility decision\nEV reserve check only for EV','Passenger or reposition travel\nUTC elapsed-time arrival','EV charging navigation\nstation reserve enforced','Timed charging / release\nnon-EVs bypass battery guard']),('data_boundaries','Fitting and evaluation boundaries',['January OD support','Jan–Feb sensitivity\nassumed causal weather','March1–12 training windows\nrepeated multipass exposures','March16 development evidence\nnot independent final test','March17–31 protected\nnot evaluated'])]
for name,title,boxes in diagrams:
 fig,ax=plt.subplots(figsize=(7,7));ax.set_xlim(0,1);ax.set_ylim(0,5);ax.axis('off')
 for i,txt in enumerate(boxes):
  y=4.5-i
  ax.text(.5,y,txt,ha='center',va='center',fontsize=12,bbox=dict(boxstyle='round,pad=.7',fc='#E8F2F8',ec='#0072B2'))
  if i<4:ax.annotate('',xy=(.5,y-.7),xytext=(.5,y-.3),arrowprops=dict(arrowstyle='->',color='#444444',lw=1.5))
 savefig(name,title,'Schematic of implemented contracts; arrows indicate information flow, not experimental performance. See equations and source references.','src/simulation/distance_pricing_runtime.py',folder='diagrams')
# Exact source extraction, including tables, with cached Word pagination.
ns={'w':'http://schemas.openxmlformats.org/wordprocessingml/2006/main'};extract=[]
for num in [1,3]:
 path=source(R/f'notebooks/plan/masterdocument/MASTER DOCUMENT{num}.docx');root=ET.fromstring(zipfile.ZipFile(path).read('word/document.xml'));page=1;section='Preamble'
 for p in root.findall('.//w:body//w:p',ns):
  text=''.join(p.itertext()) if False else ''.join(t.text or '' for t in p.findall('.//w:t',ns));start=page;page+=len(p.findall('.//w:lastRenderedPageBreak',ns))
  if not text.strip():continue
  if re.match(r'^\d+[.) ]',text) and len(text)<180:section=text
  extract.append(dict(master_document=f'MD{num}',section=section,page=start,original_requirement=text))
(O/'manifests/master_document_extract.json').write_text(json.dumps(extract,indent=2,ensure_ascii=False))
# Requirements are extracted from actual paragraphs; broad inclusion prevents output/checklist omissions.
req=[]
for row in extract:
 t=row['original_requirement'];lower=t.lower()
 if re.search(r'graph|figure|table|plot|output|report|evaluat|compar|benchmark|experiment|must |should |required|checklist|mae|rmse|privacy|penetration',lower):
  status='PARTIAL_EXPERIMENTAL_EVIDENCE';lim='Scope and implementation differences documented; source wording is not proof of experimental execution.';sec='Requirements and limitations';fig='';tab=''
  if any(x in lower for x in ['privacy','differential','benchmark','20%','30%','test set','secure aggreg']):status='NOT_YET_EXECUTED';lim='No corresponding final private/benchmark/protected or EV-penetration experiment in the verified run.'
  if any(x in lower for x in ['temperature','wind']):status='PARTIAL_EXPERIMENTAL_EVIDENCE';lim='Forecast weather persistence assumed; sensitivity grouping does not fully condition on continuous weather.'
  if 'cnn' in lower or 'demand' in lower:sec='Demand prediction';fig='figures/cnn_city.png';tab='tables/cnn_metrics.csv'
  elif any(x in lower for x in ['sensitivity','elasticity','exponential','zipf']):sec='Sensitivity and distribution selection';fig='figures/md3_f01.png';tab='tables/fit_comparison.csv'
  elif any(x in lower for x in ['reward','revenue','convergence']):sec='Training results and convergence';fig='figures/md3_f06.png';tab='tables/run_episode_summary.csv'
  req.append({**row,'requirement_id':f"{row['master_document']}-R{sum(x['master_document']==row['master_document'] for x in req)+1:03d}",'required_axes_or_content':t,'purpose':'Source-specified research evidence or contract','implementation_status':'See section; implementation is distinct from evaluation','available_evidence':tab or 'README.md','figure_path':fig,'table_path':tab,'pdf_section':sec,'pdf_page':'','completion_status':status,'limitation':lim,'outstanding_work':'Frozen independent evaluation and unresolved source differences where applicable'})
for n,title,figure,table in [(1,'Distance-specific sensitivity distribution','md3_f01','elasticity_statistics'),(2,'Empirical versus exponential','md3_f02','fit_comparison'),(3,'Zipf rank-frequency','md3_f03','fit_comparison'),(4,'Distance acceptance and rejection','md3_f04','run_distance_summary'),(5,'Distance price boundaries','md3_f05','action_feasibility'),(6,'DQN convergence','md3_f06','run_episode_summary'),(7,'Destination popularity','md3_f07','local_destination_popularity'),(8,'Revenue and acceptance comparison','md3_f08','run_matched_windows')]:
 candidates=[x for x in extract if x['master_document']=='MD3' and (f'Graph {n}' in x['original_requirement'] or f'Figure {n}' in x['original_requirement'])]
 start=next(i for i,x in enumerate(extract) if x['master_document']=='MD3' and x['original_requirement'].startswith('16. Graphs'))
 block=extract[start:]
 k=next(i for i,x in enumerate(block) if x['original_requirement']==str(n))
 candidates=block[k:k+4]
 exact=' | '.join(x['original_requirement'] for x in candidates)
 req.append(dict(requirement_id=f'MD3-F{n:02}',master_document='MD3',section='16. Required graphs and tables',page=candidates[0]['page'] if candidates else 'See exact extract',original_requirement=exact,required_axes_or_content=title,purpose='Mandatory review evidence',implementation_status='Generated from saved evidence',available_evidence=f'tables/{table}.csv',figure_path=f'figures/{figure}.png',table_path=f'tables/{table}.csv',pdf_section=title,pdf_page='',completion_status='PARTIAL_EXPERIMENTAL_EVIDENCE' if n in [6,8] else 'COMPLETE_WITH_LIMITATIONS',limitation='Controlled action-space/frozen-policy benchmark not executed' if n in [6,8] else 'Historical empirical or repeated-training evidence; not independent validation',outstanding_work='Independent frozen-protocol evaluation'))
inv=pd.DataFrame(req)
# Exact paired distance accounting from existing aggregates.
mat=read(A/'tables/matched_distance_by_slot.csv').groupby(['pass','category'])[['requests','accepted','assigned','unmatched','revenue']].sum().reset_index();mat['rejected']=mat.requests-mat.accepted;mat['acceptance_rate']=mat.accepted/mat.requests;mat.to_csv(O/'tables/matched_distance_summary.csv',index=False)
# Evidence-version dates, not invented execution timestamps.
timeline=[
('2026-10-09','Signed Record029 sensitivity','results/analysis/2026-10-09_price_distance_sensitivity_record029_full_jan_mar/README.md','Historical reciprocal ratio and full-quarter support; superseded'),
('2026-10-19','True3km grid migration','results/analysis/2026-10-19_true_3km_grid_migration/README.md','Corrected feet-to-metres geometry;142cells'),
('2026-10-30','Behavioral routing training','results/analysis/2026-10-30_final_behavioral_routing_training/README.md','Historical routing models; future-lineage restriction for prospective work'),
('2026-11-07','Passenger-sensitive V1','results/analysis/2026-11-07_passenger_sensitive_pricing_v1/README.md','Historical positive-proxy and pricing contracts'),
('2026-11-15','Slot pricing V3','results/analysis/2026-11-15_source_aligned_slot_pricing_v3/README.md','Versioned slot pricing and runtime recovery'),
('2026-11-17','Weighted binned calibration','results_v2/passenger_sensitivity/2026-11-17_request_weighted_calibration/README.md','Provisional common references and empirical population weighting'),
('2026-11-18','Causal CNN correction','results_v2/cnn_demand/2026-11-18_softplus_causal_research_training/README.md','Corrected timing and Softplus; historical average remained better'),
('2026-11-18','Hierarchical coupling validation','results_v2/federated_learning/2026-11-18_hierarchical_coupling_validation/README.md','Private utility and next-state learned response distinguished'),
('2026-11-26','MD3 continuation record','results_v2/pricing_dqn/2026-11-26_md3_episode03_ep50_continuation/continuation_configuration.json','Inherited Episode2; multipass50episode protocol'),
('2026-11-29','Consolidated post-training review','results_v2/publication/md3_fifty_episode_analysis/experiment_summary.json','800slots reconciled; no independent policy effectiveness claim')]
for _,_,path,_ in timeline:source(R/path)
pd.DataFrame(timeline,columns=['evidence_version_date','milestone','source','change_and_limitation']).to_csv(O/'tables/implementation_timeline.csv',index=False)

def markdown_table(df):
 return '| '+' | '.join(df.columns)+' |\n| '+ ' | '.join(['---']*len(df.columns))+' |\n'+'\n'.join('| '+' | '.join(str(x).replace('|','/') for x in row)+' |' for row in df.itertuples(index=False,name=None))
# Narrative is editable source, generated from verified records and explicit source comparisons.
def section(title,paragraphs,images=(),table_specs=()):sections.append(dict(title=title,paragraphs=paragraphs,images=list(images),table_specs=list(table_specs)))
section('Executive research summary',[
'This review documents implementation and evidence through 29 November 2026. The goal is hierarchical pricing and private driver repositioning, with EV charging and federated routing-response estimation. Privacy-aware describes the research objective: the executed federation is NONPRIVATE, without a demonstrated differential-privacy guarantee.',
'The completed MD3 experiment contains 50 episodes, 800 slots, 6,400 pricing optimizer updates and 800 equal-client federation rounds. There are 2,106,749 source exposures; 2,067,097 eligible exposures; 39,652 excluded exposures; and 1,443,603 unique eligible source requests. Accepted700,490; rejected1,366,607; assigned556,115; accepted-unmatched144,375. Simulated gross assigned fare is USD12,526,438.39, not business profit.',
'CONVERGENCE_NOT_ESTABLISHED. Repeated-window revenue is23.35% higher, but windows are training exposures, not independent evaluation. Sparse rewards, substantial loss spikes and only61.72% Episode40-to50 feasible greedy agreement on identical saved states do not establish stable optimal behavior. No new simulation, training or protected-period evaluation was performed for this review.',
'Implemented, tested, trained, experimentally evaluated and independently validated are separate evidence levels. Engineering restoration and arithmetic checks are independently checked within saved artifacts; final policy effectiveness, privacy and generalization remain unvalidated.'],['hierarchy'])
section('Research objective and source interpretation',[
'Master Document1 defines anticipatory OD pricing, private utility-based routing, CNN demand forecasting, local routing learning and federated feedback. Master Document3 revises sensitivity distributions, distance-specific fare support and local destination popularity. Actual source extracts and the inventory preserve the wording, rather than treating code existence as fulfillment.',
'The original master pricing state has13 features. The current MD3 implementation has18: origin forecast requests; origin expected dispatch count; incoming vehicles; nine masked routing probabilities; origin-conditional destination probability; January category-median distance(km); local hour fraction; local weekday fraction; persisted temperature(C); persisted wind(km/h). Individual realized distance and sampled sensitivity are not pre-request state features.',
'The master proposes a deeper CNN and different temporal split; the executed corrected CNN uses7→14→7→1 convolution channels, Jan–Feb training, March1–15 validation and March16 development. These are explicit deviations, not silent source compliance. Master target-time examples are not entirely consistent; the runtime uses explicit issuance and target-interval metadata.'])
section('Dataset, spatial and temporal environment',[
'TLC historical records preserve source identity, pickup/drop-off timestamps, taxi zones, trip distance in miles and fare in USD. Distances convert with1.609344 km/mile. Exact request evidence, not timestamp matching alone, defines eligible populations. Raw historical records remain unchanged.',
'The legacy3000-unit EPSG2263 grid was3000 US-survey feet, approximately914.402m, with1213 valid cells. The activated EPSG32118 metre-based grid has142 cells, each3000m square, raster16×16. Cardinal movement is3km and diagonal movement3√2km. Taxi-zone/grid mapping and observed OD support are geographic approximations, not verified road paths.',
'January provides9572 observed OD pairs and23,818 distance-specific pricing contexts. Jan–Feb provides current empirical calibration. Historical replay exposes requests only at event times. UTC elapsed-time transitions preserve30-minute slots and120-second mini-slots while local NewYork calendar features handle DST. Nonexistent civil timestamps are audited exclusions, not shifted to invented times.',
'Complete source distance/fare/duration distribution regeneration was not authorized. Saved fare/sensitivity population tables are included; a full raw-duration distribution is unavailable in this bounded review and is not fabricated.'],['data_pipeline','data_boundaries','od_support'])
section('Demand prediction',[
'The seven channels are weekday, hour, period-within-hour, weather type, temperature(C), wind(km/h), and historical-average demand. Feature construction is causal; weather observations are assumed available after120minutes and persisted. This is a research availability assumption, not verified operational weather service latency.',
'The corrected Softplus CNN accepts7×16×16 tensors, uses3×3 same convolutions with14 and7 ReLU hidden channels, then one Softplus output and valid-cell masking. Adam0.001, batch64, seed42, validation early stopping patience10. Best epoch42; stopped52. Targets and metrics are original request counts, with142 valid grids.',
'Validation CNN MAE7.0137/RMSE26.0272 versus historical-average3.5184/18.2268. March16 development CNN8.9568/39.2321 versus5.0850/29.7716. The historical ReLU model was worse still. Softplus removed hard dead-output blocking but retained severe negative-preactivation saturation and near-zero positive-demand predictions. No superiority is claimed.',
'The 50-episode experiment uses the causal historical-average demand baseline, not the underperforming CNN. Forecast metadata specifies issuance, target interval, feature/weather protocol and grid/model identities. Protected March17–31 labels were not used.'],['cnn_architecture','cnn_losses','cnn_city','cnn_spatial','cnn_high_low'],[('CNN original-unit metrics','cnn_metrics.csv',None)])
section('Sensitivity and distribution selection',[
'Current MD3 trip-level elasticity: epsilon = [(L-Lbase)/Lbase] / [(P-Pbase)/Pbase]. Lbase=4.616983790655043km and Pbase=22.354198442390455USD are common references. Observations with absolute relative-fare denominator below0.05 are excluded. Positive finite values are eligible for empirical sampling; signed values remain diagnostic, not converted by absolute value.',
'Master Document1 instead defines a distance-binned estimator using bin representative distance and mean fare. Earlier Record029 used the reciprocal relative-price/relative-distance ratio and signed support; historical V1 used a positive absolute proxy. These versions are preserved and must not be pooled as one estimator. Current MD3 uses observed trip-level positive empirical distributions with distance/weather/time conditioning.',
'Calibration is January–February; March1–15 is development comparison, never silently folded into support. Supported empirical source distance is1.5≤L<75km; the runtime upper-category label includes75, so endpoint support is not evidence of observations exactly75km. Below1.5km and unsupported contexts use the documented prospective binned fallback. Training support cannot establish unseen-tail probabilities.',
'Pools preserve weather codes and T1<04:00,T2<06:00,T3<16:00,T4otherwise. Supported conditional pools require the existing minimum count; sparse groups use documented pooled fallbacks. Continuous temperature/wind conditioning was tested but not promoted; full CNN/sensitivity weather-feature alignment remains unresolved.',
'Historical request-count-weighted binned calibration had mean1.715299 and SD0.416015 on its own earlier population. These are not current MD3 trip-level summary statistics. Current six-category statistics, signed accounting, fit parameters and outside-support development counts are tabulated separately.'],['signed_accounting','md3_f01','sensitivity_ecdf'],[('Sensitivity statistics','elasticity_statistics.csv',['split','category','population','N','mean','population_SD','median','minimum','maximum']),('Positive support and exceedance','positive_support.csv',None)])
section('Exponential and Zipf alternatives',[
'The exponential comparison uses saved support-truncated probabilities and fitted parameters. Zipf is fitted both in elasticity-bin order and training-frequency-rank order; these are different models. The frequency-rank plot uses actual saved alpha, not assumed textbook values. Development observations outside finite calibration support yield unavailable/infinite full-support log likelihood as recorded.',
'Empirical bin resampling remains the implemented choice. Fit-quality tables show calibration and development log losses and total variation. A visually decreasing rank plot is not proof of a physical power law. No new distribution fitting or tail parameter choice was performed.'],['md3_f02','md3_f03'],[('Distribution comparison','fit_comparison.csv',['category','model','parameter','train_N','development_N','development_outside_N','train_log_loss','development_in_support_log_loss'])])
section('Passenger acceptance and price boundaries',[
'Praw = Pbase + (Pbase/epsilon) × (L-Lbase)/Lbase. Pbounded = max(Praw, observed positive minimum fare). Acceptance is Poffer≤Pbounded. The adjustment is scaled by Pbase; older unscaled formulas are superseded historical formulations.',
'Observed floors are USD0.01 for the first five distance categories and USD2.90 for[45,75]km. Their classification is OBSERVED_EMPIRICAL_MINIMUM, not economically validated minimum fare. They are distinct from P1–P99 offered-price support and driver-private minimum fares.',
'Seven configured offered prices are USD6.60,21.283333,35.966667,50.65,65.333333,80.016667,94.70, obtained from common Pbase and fixed factors. Distance masks admit3,2,3,4,5,6 actions. All supported feasible offers exceed the observed floor. Across50episodes68,355 ceilings increased; supported and fallback acceptance checks recorded zero changed decisions.',
'The persistent2–5km acceptance limitation is substantive:63,624/764,286 accepted(8.3246%);700,662 rejected. Most requests are below common Lbase, making the sensitivity adjustment negative. The result is consistent with the chosen formula and action support, not proof of a calibrated willingness-to-pay mechanism.'],['passenger_pipeline','md3_f05','action_mask','md3_f04'],[('Complete distance outcomes','run_distance_summary.csv',['category','requests','accepted','rejected','assigned','unmatched','revenue','acceptance_rate','dispatch_rate']),('Exact action feasibility','action_feasibility.csv',['category','range','action','factor','offered_price','feasible'])])
section('Destination popularity and feasible OD support',[
'Local destination probability is count(origin,destination)/sum_dest count(origin,dest), using January only. Global destination probability normalizes across origins. The revision supplies conditional destination likelihood to pricing instead of ranking destinations identically for every origin.',
'The displayed origins are selected deterministically by lowest, median and highest January origin volume. Complete9572-pair probabilities are supplied. Feasible means empirically supported geography in this contract; water crossings and road-level reachability are not inferred from counts. Individual passenger distance is not revealed before arrival; January category-median distance is a quote-distance proxy.'],['md3_f07','od_support','context_distribution'])
section('Pricing DQN and operational mathematics',[
'Network:18→64(ReLU)→64(ReLU)→7(linear). Epsilon-greedy selection is restricted to feasible actions. Replay capacity100,000; batch64; warm-up1000; eight updates per slot; Adam learning rate0.001; gamma0.99; soft target tau0.005. Epsilon=max(0.1,1-0.005 floor(updates/10)). These are frozen project settings, not all mandatory master equations.',
'For recorded action a: y = r + gamma(1-done) max_valid a_prime Qtarget(s_next,a_prime). Loss = mean[(y-Qonline(s,a))²]/2. Target parameters = tau×online +(1-tau)×target. Gross fare is recognized only on successful assignment. Supported-context rewards feed pricing replay; fallback assigned fare is reconciled separately.',
'With n successful dispatches and prices p: mu_t=(1-alpha)mu_prev+alpha mean(p); sigma_t=(1-beta)sigma_prev+beta mean(|p-mu_prev|); F_t=(1-delta)F_prev+delta n/30minutes. H_t=(1-kappa)H_prev+kappa observed charging wait. Alpha=beta=delta=kappa=0.3. No-observation mean/deviation/wait retain previous estimates; zero-dispatch frequency decays. The deviation uses the previous mean, not the new mean.',
'Expected dispatch state uses F×30minutes. Arrival commitments and vehicle travel are processed in UTC. Updates after slot t cannot modify completed pricing decisions. Source smoothing guidance differs from the approved0.3 configuration and is explicitly documented.'],['dqn_architecture','slot_sequence'])
section('Private driver utility, EVs and federation',[
'U1=1-Phi((driver minimum fare-mu)/safeguarded sigma); U2=1-exp(-F×waiting tolerance); U3=1-exp(-Himax/safeguarded Hhat). Repositioning maximizes U1+U2 minus normalized movement cost; charging navigation uses its existing utility and safety branch. Himax=10minutes is PROJECT_CALIBRATION; planned5/10/20 sensitivity remains unexecuted.',
'Nine actions are STAY,N,NE,E,SE,S,SW,W,NW with explicit masks. The master uses a different illustrative numbering; no silent nine-to-five projection occurs. Travel consumes distance(km)×energy-per-km for EVs, with destination-to-station reserve checks. Non-EVs do not require battery/station reserve. UTC arrival guards preserve charging-state consistency.',
'Local routing network169→64→32→9 learns private utility labels with masked cross-entropy. Participating clients train only on eligible realized experience. Equal-client FedAvg averages updated client parameters; it is not sample-weighted here. New global probabilities enter subsequent origin-specific pricing states. The global network estimates private responses; it does not override private utility decisions.',
'5000vehicles comprise500EVs and4500non-EVs. The run records3,540,842 local optimizer updates and800 federation rounds. Current federation is NONPRIVATE: raw private preferences are not platform outputs, but no privacy accountant or end-to-end DP guarantee is demonstrated. Tests of20%/30% fleet composition are not penetration experiments.',
'Episode3–50 saved costs are79,397.458185 normalized reposition utility units and16.722718 charging utility units, not dollars. There are133 combined navigation/admission event records and no completed charging cycle recorded in that scope. Missing legacy counters are not zero-imputed.'],['federation','ev_states','routing_progression','ev_progression'])
section('Implementation progression and recovery history',[
'Available history begins with versioned implementation evidence, not an invented project inception date. October9 Record029 retained signed ratio calibration; October19 corrected the feet-versus-metres grid and activated142 true3km cells. October30–31 routing studies established central signal and federated protocol limitations. November7 V1, November14 V2 and November15 V3 successively revised sensitivity, weather and slot pricing contracts.',
'November17 master-alignment introduced successful-dispatch rewards, feasible OD identity, historical replay, weighted binned sensitivity, UTC/EWMA contracts and prospective non-learned routing. November18 online routing and deterministic recovery/coupling checks passed; corrected CNN remained inferior to historical average. November20 multi-episode orchestration established persistent learners with episode resets.',
'MD3 empirical work then introduced distance-conditioned trip sensitivities, P1–P99 masks and local popularity. The revised two-episode run completed32slots and256updates. The continuation inherited its exact Episode2 checkpoint, preserving learned state rather than restarting. Episodes1–35 cover first exposures;36–50 repeat first15 windows under MULTIPASS_TRAINING_EXPOSURE_V1.',
'PID90581 failed on NumPy int64 JSON reporting after uncommitted Episode3Slot1 evidence. Serialization was corrected without scientific changes and recovery resumed from exposure0032. A later DST source failure recovered from exposure0292(Episode19Slot4); uncommitted partitions were archived. Two source records with nonexistent civil drop-off times were explicitly excluded under an audited policy.',
'Final recovery is exposure0800, with rolling previous0796 and milestone pricing weights preserved. Detached launcher and caffeinate allowed independent execution.30GiB was warning-only; physical free-space and checkpoint allowance guards remained. Exact total wall-clock and interruption duration are not established by available slot metrics; do not infer them from directory dates.'],['data_boundaries'])
section('Original versus revised experiments',[
'On68,845 matched eligible requests, original learned pricing accepted18,218, assigned14,834 and produced USD326,987.20. Revised learned pricing accepted18,172, assigned17,281 and produced USD390,721.18. Accepted-unmatched fell3384→891. These compare methodology versions, not a non-learning benchmark.',
'Changes include distance sensitivity, masks, local popularity and implementation corrections, so the comparison does not isolate a causal action-space effect. The two-episode comparison cannot be treated as a controlled50-episode convergence experiment. Full frozen-policy comparisons remain pending.'],['two_episode_distance'],[('Original/revised two-episode evidence','two_episode_comparison.csv',None)])
section('Training results and convergence',[
'Supported learning reward USD12,447,158.90 plus fallback revenue USD79,279.49 reconciles to gross USD12,526,438.39. All50episodes are tabulated below; full800-slot evidence is supplied as CSV.39,652 exclusions comprise39,650 existing trip/geographic exclusions and2 audited civil-time exclusions. Unique source identities are not repeated training exposures.',
'15 matched episode pairs compare1vs36 through15vs50,240slots. Ordered eligible identities match exactly. Revenue rises USD3,290,918.38→4,059,192.28(+23.35%). Exploration, learned state and endogenous fleet conditions differ; this is descriptive within-training evidence, not independent policy evaluation.',
'Mean recorded slot loss42.3317, median21.2040, maximum1377.5949. Late Episode50 still contains a1196.2458 slot loss.46.67% of optimizer batches contain no positive reward; mean0.827 positive records per64.98.65% of supported contexts have zero reward. Completion and epsilon0.1 do not establish convergence.',
'All retained milestones2/10/20/30/40/50 were evaluated without updates on384 identical final-replay states,64per mask pattern. Model hashes remained unchanged. Episode40→50 greedy agreement61.71875%, mean absolute valid Q change0.91408. Some distance pools stabilize while others change. This corpus is late-training biased and cannot establish general policy stability.',
'CONVERGENCE_NOT_ESTABLISHED: reward/normalized outcomes change across passes; Bellman/gradient variability persists; fixed-state actions remain unstable. No numerical convergence threshold was invented.'],['md3_f06','training_loss','loss_distribution','exploration_replay','sparse_rewards','distance_actions','policy_stability','md3_f08'],[('All50episodes','run_episode_summary.csv',['episode','eligible','accepted','assigned','accepted_unmatched','gross_revenue','supported_reward']),('All15matched episode pairs','run_matched_windows.csv',['first_episode','repeat_episode','eligible_first','gross_revenue_first','gross_revenue_repeat','acceptance_rate_first','acceptance_rate_repeat']),('Fixed-state policy diagnostics','policy_distance_stability.csv',None)])
section('Requirements and limitations',[
'The inventory is extracted directly from both DOCX files, including table-cell paragraphs and output/checklist statements. Source page labels use cached Word lastRenderedPageBreak markers, not a newly rendered canonical pagination. Full source paragraphs remain available for auditing. Proposed examples are distinguished from executed settings.',
'MD3-F01–F05 andF07 have generated empirical evidence with limitations. F06 andF08 remain partial because controlled action-space convergence and compatible frozen-policy benchmarks have not run. Master1 full DP, EV penetration comparisons, protected test and road-feasibility claims remain unexecuted. Dataset duration summaries not present in reused evidence are explicitly missing.',
'Other limitations: below1.5km fallback, unvalidated economic floors, quote-distance proxy, assumed weather latency, incomplete continuous-weather sensitivity alignment, driver-price compatibility, historical-average forecasts, one EV share and one seed, normalized utility costs, sparse rewards and repeated exposure. Neither master is fully satisfied.',
'Recommended next single milestone: freeze a development-window policy-evaluation protocol and execute separately authorized matched frozen-policy benchmarks. Keep protected March17–31 evaluation sealed until protocol approval. Do not extend training or claim privacy from this report.'])
# Preserve actual recorded examples, never resample passengers.
examples=read(E/'two_episode_comparison_v3/data/episode01_slot01.csv').groupby('dispatch_outcome',sort=True).head(1)
examples=examples[['request_id','L','epsilon','P_base','L_base','P_raw','P_bounded','P_offer','accepted','dispatch_outcome','reward_contribution']]
assert np.allclose(examples.P_raw,examples.P_base+(examples.P_base/examples.epsilon)*(examples.L-examples.L_base)/examples.L_base)
examples.to_csv(O/'tables/worked_passenger_examples.csv',index=False)
for sec in sections:
 if sec['title']=='Passenger acceptance and price boundaries':
  sec['paragraphs'].append('Recorded example source3000000003073: L=2.02777344km, epsilon=0.8202089647, Praw=7.0699680746USD, offered35.9666666667USD; passenger rejects and reward is0. The source CSV retains accepted and unmatched examples as well. Values are recorded, not resampled.')
  sec['table_specs'].append(('Recorded passenger examples','worked_passenger_examples.csv',['request_id','L','epsilon','P_raw','P_offer','accepted','reward_contribution']))
 if sec['title']=='Original versus revised experiments':
  sec['table_specs']=[('Original/revised two-episode evidence','two_episode_comparison.csv',['experiment','requests','accepted','rejected','assigned','accepted_unmatched','revenue'])]
for sec in sections:
 if sec['title']=='Implementation progression and recovery history':sec['table_specs'].append(('Evidence-grounded implementation timeline','implementation_timeline.csv',['evidence_version_date','milestone','change_and_limitation']))
 if sec['title']=='Training results and convergence':sec['table_specs'].append(('Matched distance outcomes','matched_distance_summary.csv',['pass','category','requests','accepted','rejected','assigned','unmatched','revenue']))
order=[]
for sec in sections:
 for name in sec['images']:
  if name not in order:order.append(name)
figs=sorted(figs,key=lambda f:order.index(f['name']))
for i,f in enumerate(figs,1):f['id']=i
for file in ['src/pricing/distance_pricing.py','src/rl/distance_pricing_dqn.py','src/simulation/distance_pricing_runtime.py','src/simulation/master_operational_state.py','src/routing/operational_interface.py']:
 source(R/file)

# Build PDF and repository-equivalent Markdown from one editable source.
styles=getSampleStyleSheet();styles['Normal'].fontSize=9;styles['Normal'].leading=13;styles['Heading1'].fontSize=17;styles['Heading1'].leading=21;styles['Heading2'].fontSize=12
styles.add(styles['Normal'].clone('Caption'));styles['Caption'].fontSize=8;styles['Caption'].leading=11
styles.add(styles['Normal'].clone('Tiny'));styles['Tiny'].fontSize=7;styles['Tiny'].leading=9
page_map={};table_count=0
class Doc(SimpleDocTemplate):
 def afterFlowable(self,f):
  if hasattr(f,'review_key'):page_map[f.review_key]=self.page

def para(t,style='Normal'):return Paragraph(html.escape(str(t)).replace('\n','<br/>'),styles[style])
def pretty(v):
 if pd.isna(v):return 'Unavailable'
 if isinstance(v,(float,np.floating)):return f'{v:,.0f}' if float(v).is_integer() else f'{v:,.4f}'
 return str(v)
def data_table(df,title):
 global table_count
 table_count+=1;cap=para(f'Table {table_count}. {title}','Caption');cap.review_key='table:'+title
 widths=[(475/max(len(df.columns),1))]*len(df.columns)
 if 'original_requirement' in df:widths=[65,30,280,100]
 data=[[para(c.replace('_',' '),'Tiny') for c in df.columns]]+[[para(pretty(v),'Tiny') for v in row] for row in df.itertuples(index=False,name=None)]
 tb=Table(data,colWidths=widths,repeatRows=1,hAlign='LEFT');tb.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#E8F2F8')),('VALIGN',(0,0),(-1,-1),'TOP'),('BOTTOMPADDING',(0,0),(-1,-1),4),('GRID',(0,0),(-1,-1),.2,colors.HexColor('#CCCCCC'))]));return [cap,Spacer(1,5),tb,Spacer(1,10)]
def build():
 global table_count
 table_count=0;story=[]
 story += [Spacer(1,70),para('Privacy-Aware Pricing and Repositioning for Ride-Hailing Systems: A Hierarchical Reinforcement Learning Approach','Title'),Spacer(1,30),para('Implementation, Experimental Progress and 50-Episode Training Results','Heading2'),Spacer(1,15),para('Review date:29 November2026'),Spacer(1,25),para('Evidence-based research review. NONPRIVATE training; no independent final policy evaluation. Historical artifacts preserved.'),PageBreak()]
 story.append(para('Contents','Heading1'))
 for i,s in enumerate(sections,1):story.append(para(f'{i}. {s["title"]}  ·  {page_map.get(s["title"],"—")}'))
 story.extend([Spacer(1,12),para('Appendix: exact master requirement inventory and reproducibility','Heading2'),PageBreak(),para('List of figures','Heading1')])
 for f in figs:story.append(para(f'Figure {f["id"]}. {f["title"]} · page {page_map.get(f["name"],"—")}','Caption'))
 story.extend([PageBreak(),para('List of tables','Heading1')])
 for s in sections:
  for title,file,cols in s['table_specs']:story.append(para(f'{title} · page {page_map.get("table:"+title,"—")}','Caption'))
 story.append(para('MD1 and MD3 exact source requirements (Appendix A)','Caption'))
 story.append(PageBreak())
 embedded=set()
 for i,s in enumerate(sections,1):
  h=para(f'{i}. {s["title"]}','Heading1');h.review_key=s['title'];story.append(h)
  for t in s['paragraphs']:story.extend([para(t),Spacer(1,9)])
  for name in s['images']:
   if name in embedded:continue
   embedded.add(name);f=next(f for f in figs if f['name']==name);story.append(PageBreak());h=para(f'Figure {f["id"]}. {f["title"]}','Heading2');h.review_key=name;story.append(h)
   from PIL import Image as PILImage
   with PILImage.open(O/f['path']) as im:w,hh=im.size
   width=min(475,520*w/hh);height=width*hh/w
   story.extend([Image(str(O/f['path']),width=width,height=height),Spacer(1,7),para(f['caption'],'Caption'),para('Source: '+f['source'],'Caption')])
  for title,file,cols in s['table_specs']:
   df=pd.read_csv(O/'tables'/file)
   if file=='action_feasibility.csv':df=df[df['range']=='P01_P99']
   if cols:df=df[cols]
   story.append(PageBreak());story.extend(data_table(df,title))
  story.append(PageBreak())
 # Every generated figure must be embedded.
 assert embedded=={f['name'] for f in figs},({f['name'] for f in figs}-embedded)
 story.append(para('Appendix A. Master requirement inventory','Heading1'))
 story.append(para('Exact original requirements, cached source pages and evidence links are provided in tables/master_figure_table_inventory.csv. The following compact index includes every extracted requirement; completion labels are evidence scope, not a blanket compliance claim.'))
 for md in ['MD1','MD3']:
  b=inv[inv.master_document==md][['requirement_id','page','original_requirement','completion_status']].copy()
  story.extend(data_table(b,md+' exact source requirements'))
 story.extend([PageBreak(),para('Appendix B. Reproducibility and preservation','Heading1'),para('Regenerate with the command in README.md. build_review.py reads saved aggregate evidence and predictions only. policy_stability.py is the separately authorized bounded inference script; it is not invoked by the PDF build. Source fingerprints, model-hash equality, inventory and link checks accompany this PDF. No model, scientific implementation or historical result is rewritten. PDF pages are rendered and visually inspected before delivery.'),para('Sources: MASTER DOCUMENT1.docx; MASTER DOCUMENT3.docx; md3_fifty_episode_analysis; meeting_review_03; causal Softplus CNN training; src/pricing/distance_pricing.py; src/rl/distance_pricing_dqn.py; src/simulation/distance_pricing_runtime.py; src/simulation/master_operational_state.py; src/routing/operational_interface.py. Full paths and SHA256 appear in manifests/source_fingerprints.json.')])
 def footer(c,d):c.setFont('Helvetica',8);c.drawString(60,28,'Research progress review |29 November2026');c.drawRightString(535,28,str(d.page))
 Doc(str(O/'research_progress_review.pdf'),pagesize=(595,842),rightMargin=60,leftMargin=60,topMargin=48,bottomMargin=48,title='Research progress review',author='Research implementation').build(story,onFirstPage=footer,onLaterPages=footer)
build();build()
for ix,row in inv.iterrows():
 name=Path(row.figure_path).stem if row.figure_path else ''
 inv.at[ix,'pdf_page']=str(page_map.get(name,page_map.get(row.pdf_section,page_map['Requirements and limitations'])))
inv.to_csv(O/'tables/master_figure_table_inventory.csv',index=False)
md=['# Research progress review —29 November2026','[Download the complete PDF](research_progress_review.pdf) · [Exact master inventory](tables/master_figure_table_inventory.csv)','## Contents']
for i,s in enumerate(sections,1):md.append(f'{i}. [{s["title"]}](#{re.sub(r"[^a-z0-9 -]","",s["title"].lower()).replace(" ","-")})')
for s in sections:
 md+=['\n## '+s['title'],'\n\n'.join(s['paragraphs'])]
 for name in s['images']:
  f=next(x for x in figs if x['name']==name);md +=[f'![{f["title"]}]({f["path"]})',f'Figure {f["id"]}. {f["caption"]}']
 for title,file,cols in s['table_specs']:md.append(f'[{title}](tables/{file})')
md += ['## Reproduction','```sh','MPLCONFIGDIR=/private/tmp/md3-mpl /Users/prajwalhk/miniconda3/envs/ridehailing-phd/bin/python -B results_v2/publication/research_progress_review_2026_11_29/scripts/build_review.py','```','Dependencies: existing research Python environment plus ReportLab and PyMuPDF installed in isolated /private/tmp/md3_report_dependencies. No scientific environment packages were changed. Rebuild uses saved aggregates only; bounded inference is separately reproducible with scripts/policy_stability.py.','[All800slots](tables/run_slot_summary.csv) · [All50episodes](tables/run_episode_summary.csv) · [15matched comparisons](tables/run_matched_windows.csv) · [Inference validation](validation/policy_inference.json) · [Source fingerprints](manifests/source_fingerprints.json)','[Authoritative run README](../../pricing_dqn/2026-11-26_md3_episode03_ep50_continuation/README.md) · [Prior scientific analysis](../md3_fifty_episode_analysis/README.md)','## MD3 requirement coverage',markdown_table(inv[inv.requirement_id.str.match('MD3-F')][['requirement_id','figure_path','table_path','pdf_page','completion_status','limitation']])]
(O/'README.md').write_text('\n\n'.join(md))
(O/'research_progress_review_source.json').write_text(json.dumps(sections,indent=2))
(O/'manifests/figure_manifest.json').write_text(json.dumps(figs,indent=2));(O/'manifests/source_fingerprints.json').write_text(json.dumps(sources,indent=2));(O/'manifests/pdf_pages.json').write_text(json.dumps(page_map,indent=2))
(O/'validation/build_summary.json').write_text(json.dumps(dict(figures=len(figs),embedded_tables=table_count,requirements=len(inv),md1_requirements=int((inv.master_document=='MD1').sum()),pdf_bytes=(O/'research_progress_review.pdf').stat().st_size,convergence='CONVERGENCE_NOT_ESTABLISHED'),indent=2))
print(json.loads((O/'validation/build_summary.json').read_text()))

(O/'manifests/build_provenance.json').write_text(json.dumps(dict(git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=R,text=True).strip(),generation_date='2026-11-29',build_script_sha256=sha(Path(__file__)),command='MPLCONFIGDIR=/private/tmp/md3-mpl /Users/prajwalhk/miniconda3/envs/ridehailing-phd/bin/python -B '+str(Path(__file__).relative_to(R)),scientific_execution='NONE; separate saved fixed-state inference only'),indent=2))
