from pathlib import Path
import json,hashlib,importlib.util
import numpy as np,pandas as pd
p=Path('results_v2/routing_policy/recording_16_standalone_study/frozen_generalization_diagnosis_v1');spec=importlib.util.spec_from_file_location('audit',p/'analyze.py');a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)
t=pd.read_csv(p/'training_state_metrics.csv');d=pd.read_csv(p/'matched_development_metrics.csv');d=d[d.subset!='COMMON_STAY_SUPPORTED_GRID_TIME'];c=pd.read_csv(p/'preference_conflict_analysis.csv');details=[];margins=[];extra=[];invariants=[]
def quantile(x,w,q):
 order=np.argsort(x);x=x[order];w=w[order];return float(x[np.searchsorted(np.cumsum(w),q*w.sum(),side='left')])
for h in (1,2,3):
 for split,file in [('TRAIN',f'training_unique_outputs_hop{h}.csv'),('DEVELOPMENT',f'development_outputs_hop{h}.csv')]:
  f=pd.read_csv(p/file,dtype={'mask':str});m=np.array([[v=='1' for v in s] for s in f['mask']]);z=f[[f'logit_{i}' for i in range(9)]].to_numpy();prob=f[[f'p_{i}' for i in range(9)]].to_numpy();w=f['count'].to_numpy(float) if split=='TRAIN' else np.ones(len(f));stay=m[:,0];pred=prob.argmax(1);assert np.array_equal(pred==0,stay)
  marg=z[:,0]-np.max(np.where(m[:,1:],z[:,1:],-np.inf),axis=1);assert (marg[stay]>0).all()
  margins.append(dict(hop=h,split=split,N=float(w.sum()),stay_supported=float(w[stay].sum()),stay_prediction_when_supported=1.,minimum_stay_logit_margin=float(marg[stay].min()),median_stay_logit_margin=quantile(marg[stay],w[stay],.5),p10_stay_logit_margin=quantile(marg[stay],w[stay],.1),p90_stay_logit_margin=quantile(marg[stay],w[stay],.9),mean_stay_probability_when_selected=float(np.average(prob[stay,0],weights=w[stay])),minimum_stay_probability_when_selected=float(prob[stay,0].min()),maximum_stay_probability_when_selected=float(prob[stay,0].max())))
  if split=='DEVELOPMENT':
   yy=f[['label_p05','label_p10','label_p15']].to_numpy(int)
   for label,ys,ps,zs,ms,ws in [('PMIN_1.0',yy[:,1],prob,z,m,w),('MIXTURE',yy.ravel(),np.repeat(prob,3,0),np.repeat(z,3,0),np.repeat(m,3,0),np.tile([.5,.25,.25],len(f)))]:
    use=stay if label=='PMIN_1.0' else np.repeat(stay,3);met,*_=a.metric(ys[use],ps[use],zs[use],ms[use],ws[use]);extra.append(dict(hop=h,split=label,subset='COMMON_STAY_SUPPORTED_GRID_TIME',**met))
   for (sh,mask),part in f.groupby(['state_sha256','mask']):
    mass=np.zeros(9)
    for k,wgt in [('label_p05',.5),('label_p10',.25),('label_p15',.25)]:mass+=np.bincount(part[k],minlength=9)*wgt
    details.append(dict(hop=h,state_sha256=sh,mask=mask,contexts=len(part),distinct_labels=int((mass>0).sum()),majority_agreement=float(mass.max()/mass.sum()),**{f'label_mass_{i}':float(mass[i]) for i in range(9)}))
 old=pd.read_csv(p.parent/'action_support_v1/activation_v1/comparison_campaign_v1/comparison/comparison_summary.csv').set_index('hop').loc[h];new=t[t.hop==h].iloc[0];assert abs(new.accuracy-old.training_accuracy_final_checkpoint)<1e-12;assert abs(new.masked_ce-old.training_masked_ce_final_checkpoint)<1e-6
 invariants.append(dict(hop=h,previous_training_accuracy_reproduced=True,previous_training_ce_difference=float(new.masked_ce-old.training_masked_ce_final_checkpoint)))
pd.concat([d,pd.DataFrame(extra)]).to_csv(p/'matched_development_metrics.csv',index=False)
pd.DataFrame(margins).to_csv(p/'logit_margin_diagnostics.csv',index=False);pd.DataFrame(details).to_csv(p/'preference_conflict_groups.csv',index=False)
v=json.loads((p/'validation.json').read_text());v.update(stay_logit_strictly_greatest_whenever_supported=True,training_metric_reconciliation=invariants,matched_contexts_identical_across_hops=True)
frames=[pd.read_csv(p/f'development_outputs_hop{h}.csv',dtype={'mask':str}) for h in (1,2,3)]
for f in frames[1:]:assert frames[0][['timestamp','origin','mask']].equals(f[['timestamp','origin','mask']])
(p/'validation.json').write_text(json.dumps(v,indent=2)+'\n');print(pd.DataFrame(margins).to_string(index=False))
