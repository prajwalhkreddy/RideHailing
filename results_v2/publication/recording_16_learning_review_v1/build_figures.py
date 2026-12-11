"""Figures from saved tables only; never imports models."""
from pathlib import Path
import os
os.environ.setdefault('MPLCONFIGDIR','/private/tmp/recording16_review_mpl')
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
B=Path(__file__).resolve().parent
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':150,'savefig.dpi':200})
C=['#2563a6','#d17328','#398465'];x=np.arange(3)
def finish(f,n):f.tight_layout();f.savefig(B/'figures'/n,bbox_inches='tight');plt.close(f)
t=pd.read_csv(B/'tables/training_fit.csv');d=pd.read_csv(B/'tables/corrected_development.csv');o=pd.read_csv(B/'tables/original_frozen_performance.csv')
f,ax=plt.subplots(1,2,figsize=(10,3.7))
for i,(arm,label) in enumerate([('FRESH_FEDAVG','FedAvg'),('CENTRAL','Central')]):
 a=t[t.arm==arm].sort_values('hop');q=d[(d.arm==arm)&(d.population=='DEV_PMIN_1')].sort_values('hop')
 ax[0].bar(x+(i-.5)*.34,a.accuracy*100,.34,label=label,color=C[i]);ax[1].bar(x+(i-.5)*.34,q.accuracy*100,.34,color=C[i])
for a,title in zip(ax,['Training fit: 192,000 rows / hop','Fixed homogeneous development: 7,384 contexts']):
 a.set_xticks(x,['1-hop','2-hop','3-hop']);a.set_ylim(0,100);a.set_ylabel('Action agreement (%)');a.set_title(title,fontsize=11)
ax[0].legend(frameon=False, loc='upper center', bbox_to_anchor=(.5, -.14), ncol=2);finish(f,'fit_vs_development.png')
f,ax=plt.subplots(1,2,figsize=(10,3.7))
for i,(arm,label) in enumerate([('FRESH_FEDAVG','FedAvg'),('CENTRAL','Central')]):
 q=d[(d.arm==arm)&(d.population=='DEV_PMIN_1')].sort_values('hop')
 ax[0].bar(x+(i-.5)*.34,q.masked_ce,.34,label=label,color=C[i]);ax[1].bar(x+(i-.5)*.34,q.p99_ce,.34,color=C[i])
for a,title in zip(ax,['Mean corrected CE','99th percentile corrected CE']):
 a.set_xticks(x,['1-hop','2-hop','3-hop']);a.set_ylabel('Nats');a.set_title(title)
ax[0].legend(frameon=False);finish(f,'corrected_ce.png')
f,ax=plt.subplots(figsize=(9,3.7));width=.25
for i,(label,values) in enumerate([('Train teacher STAY',[64.517708333,66.989583333,66.667708333]),('Train predicted STAY',[99.959895833]*3),('Original rollout predicted STAY',o.evaluation_stay*100)]):ax.bar(x+(i-1)*width,values,width,label=label,color=C[i])
ax.set_xticks(x,['1-hop','2-hop','3-hop']);ax.set_ylabel('Vehicle-example share (%)');ax.set_ylim(0,110);ax.legend(loc='upper center',bbox_to_anchor=(.5,1.23),ncol=3,fontsize=9,frameon=False);finish(f,'stay_dominance.png')
f,ax=plt.subplots(1,2,figsize=(10,3.7))
for i,(col,label) in enumerate([('evaluation_achieved_first_hop_u1','Immediate achieved'),('selected_target_u1','Selected target'),('evaluation_maximum_reachable_u1','Best reachable target')]):ax[0].plot(x,o[col],marker='o',color=C[i],label=label)
ax[1].plot(x,o.evaluation_one_hop_regret,marker='o',color=C[0],label='Immediate regret');ax[1].plot(x,o.evaluation_target_opportunity_regret,marker='o',color=C[1],label='Target regret')
for a in ax:a.set_xticks(x,['1-hop','2-hop','3-hop']);a.legend(frameon=False,fontsize=8);a.set_ylabel('Dimensionless U1 units')
ax[0].set_ylim(0,1.05);ax[0].set_title('Original frozen utility');ax[1].set_ylim(0,.3);ax[1].set_title('Regret: distinct comparators');finish(f,'utility_regret.png')
r=pd.read_csv(B/'tables/adam_reset_training.csv');rd=pd.read_csv(B/'tables/adam_reset_development.csv')
f,ax=plt.subplots(1,2,figsize=(10,3.7));ars=['ORIGINAL','FEDAVG_ADAM_RESET_PER_BROADCAST_V1']
for i,(arm,label) in enumerate(zip(ars,['Persistent Adam','Reset Adam'])):
 v=r[r.arm==arm].iloc[0];ax[0].bar(np.arange(3)+(i-.5)*.34,[v.accuracy*100,v.balanced_accuracy*100,v.nonstay_recall*100],.34,color=C[i],label=label)
 vals=[v.masked_ce]+[rd[(rd.arm==arm)&(rd.population==p)].iloc[0].masked_ce for p in ['DEV_PMIN_1','DEV_MIXTURE']]
 ax[1].bar(np.arange(3)+(i-.5)*.34,vals,.34,color=C[i])
ax[0].set_xticks(np.arange(3),['Accuracy','Balanced\naccuracy','Non-STAY\nrecall']);ax[0].set_ylabel('Percent');ax[0].set_ylim(0,75);ax[0].legend(frameon=False,fontsize=9);ax[0].set_title('Identical action confusion counts')
ax[1].set_xticks(np.arange(3),['Train','Dev 1x','Dev mix']);ax[1].set_ylabel('Mean CE (nats)');ax[1].set_title('Small probability-only improvement');finish(f,'adam_reset_negative.png')
p=pd.read_csv(B/'sources/prior_review/tables/preference_performance.csv');print('preference columns',p.columns.tolist())
