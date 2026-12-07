"""Read-only scientific validation of saved MD3 draws; writes this evidence package only."""
from pathlib import Path
import json,hashlib,copy
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parents[3];O=Path(__file__).resolve().parent
M=R/'results_v2/publication/meeting_review_03'; C=R/'results_v2/pricing_dqn/2026-11-26_md3_episode03_ep50_continuation'
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
files={};checks={}
def source(p):
 p=Path(p);files[str(p.relative_to(R))]=sha(p);return p
def check(k,v):checks[k]=bool(v)
def js(p):return json.loads(source(p).read_text())
contract=js(M/'implementation_validation_v1/methodology_contract.json');run=js(C/'continuation_configuration.json')
check('experiment_contract_hash',sha(M/'implementation_validation_v1/methodology_contract.json')==run['revised_contract_sha256'])
for p in ['src/pricing/distance_pricing.py','src/simulation/distance_pricing_runtime.py','src/simulation/multi_episode_rng.py','src/simulation/distance_pricing_checkpoint.py']:
 check('source_'+p,sha(source(R/p))==run['sources'][p])
calpath=source(M/'data/trip_elasticity.parquet');check('calibration_hash',sha(calpath)==contract['source_hashes'][str(calpath.relative_to(R))])
fallback=js(R/'results_v2/simulation/2026-11-17_prospective_acceptance_v1/sampling_contract.json')
source(R/'src/pricing/prospective_binned_sampler.py');source(R/'src/pricing/slot_v3.py')
source(R/'notebooks/plan/masterdocument/FINAL_COMBINED_MASTER_DOCUMENT_NO_CONTENT_OMITTED.docx')
cal=pd.read_parquet(calpath,columns=['epsilon','category','weather_code','hour','pickup_timestamp','distance_km','r_P'],filters=[('split','==','calibration'),('positive','==',True)])
check('calibration_dates',((cal.pickup_timestamp>='2026-01-01')&(cal.pickup_timestamp<'2026-03-01')).all())
check('calibration_filters',np.isfinite(cal.epsilon).all() and cal.epsilon.gt(0).all() and cal.distance_km.ge(1.5).all() and cal.distance_km.lt(75).all() and cal.r_P.abs().ge(.05).all())
cal['T']=np.select([cal.hour<4,cal.hour<6,cal.hour<16],['T1','T2','T3'],default='T4')
mp={(r['raw_weather_code'],r['T_group']):r['time_specific_weather_group'] for r in fallback['grouping']['mapping']}
cal['intended_cluster']=[mp.get((int(w),t),'') for w,t in zip(cal.weather_code,cal['T'])]
# Exact observed implementation iterates d.T column labels = original row index, not d['T'].
# Use index iteration to avoid allocating a multi-million-row transpose.
cal['cluster']=[mp.get((int(w),t),'') for w,t in zip(cal.weather_code,cal.index)]
check('demonstrated_cluster_construction_defect',cal.cluster.eq('').all() and cal.intended_cluster.ne('').any())
intended_pools={}
pools={}
for c,g in cal.groupby('category'):
 pools[(int(c),'DISTANCE_POOLED')]=g.epsilon.to_numpy()
 for cl,h in g[g.intended_cluster!=''].groupby('intended_cluster'):intended_pools[(int(c),cl)]=h.epsilon.to_numpy()
 for t,h in g.groupby('T'):pools[(int(c),t+'_POOLED')]=h.epsilon.to_numpy()
 for w,h in g[g['T']=='T1'].groupby('weather_code'):pools[(int(c),'RAW_'+str(int(w)))]=h.epsilon.to_numpy()
 for cl,h in g[g.cluster!=''].groupby('cluster'):pools[(int(c),cl)]=h.epsilon.to_numpy()
index=pd.read_csv(source(R/'results_v2/publication/md3_fifty_episode_analysis/tables/passenger_partition_index.csv'))
cols=['request_id','slot','L','epsilon','weather_code','T_group','sensitivity_condition','fallback_level','calibration_distance_supported','sensitivity_version','sensitivity_hash','P_base','L_base','P_raw','P_max','P_offer','accepted','dispatch_outcome','reward_contribution']
parts=[];partition_ok=True
for r in index.itertuples():
 p=R/r.path
 partition_ok &= sha(p)==r.sha256
 d=pd.read_csv(p,usecols=cols) if p.suffix=='.csv' else pd.read_parquet(p,columns=cols)
 partition_ok &= len(d)==r.rows
 d['episode']=r.episode;d['slot_index']=r.slot;parts.append(d)
 # Fingerprints already committed in the index; avoid duplicating 800-row inventory.
a=pd.concat(parts,ignore_index=True);del parts
check('800_partition_hashes_counts',partition_ok and len(index)==800)
check('total_saved_draws',len(a)==2067097)
check('unique_exposure_request',not a.duplicated(['episode','slot_index','request_id']).any())
a['cat']=np.searchsorted([2,5,10,20,45,75],a.L,side='right');a.loc[a.L==75,'cat']=5
a['supported']=a.L.ge(1.5)&a.L.le(75)
local=pd.to_datetime(a.slot,utc=True).dt.tz_convert('America/New_York');hour=local.dt.hour
check('protected_dates',local.max()<pd.Timestamp('2026-03-17',tz='America/New_York'))
check('time_labels',np.array_equal(np.select([hour<4,hour<6,hour<16],['T1','T2','T3'],default='T4'),a.T_group))
check('support_flags',np.array_equal(a.supported,a.calibration_distance_supported))
check('positive_finite',np.isfinite(a.epsilon).all() and a.epsilon.gt(0).all())
check('sampler_version',a.sensitivity_version.eq('JAN_FEB_OBSERVED_TRIP_DISTANCE_EMPIRICAL_V1').all())
check('supported_hash',a.loc[a.supported,'sensitivity_hash'].eq(sha(calpath)).all())
def select(c,w,t,supported):
 cl=mp.get((int(w),t),'');opts=([cl] if cl else [])+(['RAW_'+str(int(w))] if t=='T1' else [])+[t+'_POOLED']
 if supported:
  opts+=['DISTANCE_POOLED']
  for sid in opts:
   if len(pools.get((c,sid),[]))>=5000:return f'{c}:{sid}',sid,pools[(c,sid)],None
 else:
  opts+=['GLOBAL']
  for sid in opts:
   if fallback['support_counts'].get(sid,0)>=5000:
    p=fallback['conditions'][sid];return sid,'OUTSIDE_DISTANCE_SUPPORT',np.array(p['values']),np.array(p['probabilities'])
 return None,None,np.array([]),None
cache={}
def distribution(c,sid,v,w):
 key=(c,sid)
 if key not in cache:
  u,inv=np.unique(v,return_inverse=True);mass=np.bincount(inv,weights=w if w is not None else np.ones(len(v))).astype(float);mass/=mass.sum();cache[key]=(u,mass,np.cumsum(mass))
 return cache[key]
def stat(u,p):
 mu=float(u@p);q=u[np.minimum(np.searchsorted(np.cumsum(p),[.1,.25,.5,.75,.9]),len(u)-1)]
 return dict(mean=mu,SD=float(np.sqrt((u-mu)**2@p)),P10=q[0],P25=q[1],P50=q[2],P75=q[3],P90=q[4],minimum=u[0],maximum=u[-1])
keys=['cat','weather_code','T_group','supported'];groups=list(a.groupby(keys,sort=True));m=len(groups)
inventory=[];comparisons=[];bins=[];support=[];accept=[];ecdf=[];figure_groups=[]
for j,((c,w,t,supported),g) in enumerate(groups):
 gid=f'd{c}_w{int(w)}_{t}_'+('trip' if supported else 'binned_fallback')
 sid,level,v,weight=select(c,w,t,supported)
 intended_sid=sid
 cl=mp.get((int(w),t),'')
 if supported and cl and len(intended_pools.get((c,cl),[]))>=5000:intended_sid=f'{c}:{cl}'
 identity=g.sensitivity_condition.eq(sid).all() and g.fallback_level.astype(str).eq(str(level)).all()
 u,p,cp=distribution(c,sid,v,weight);check('normalization_'+gid,np.isclose(p.sum(),1) and (p>=0).all())
 gv=g.epsilon.to_numpy();ix=np.searchsorted(u,gv);hi=np.minimum(ix,len(u)-1);lo=np.maximum(ix-1,0);near=np.where(np.abs(u[hi]-gv)<np.abs(u[lo]-gv),hi,lo);error=np.abs(gv-u[near]);member=error<=1e-12*np.maximum(1,np.abs(gv))
 # Only canonicalize decimal round-trip differences for atom/ECDF comparisons; raw moments retained below.
 canon=np.where(member,u[near],gv);gu,gn=np.unique(canon,return_counts=True);gp=gn/len(gv)
 es=stat(u,p);gs=stat(np.sort(gv),np.full(len(gv),1/len(gv)))
 # stat accepts normalized probabilities; use exact generated sorted observations.
 points=np.union1d(u,gu);ef=np.r_[0.,cp][np.searchsorted(u,points,side='right')];gf=np.r_[0.,np.cumsum(gp)][np.searchsorted(gu,points,side='right')];D=float(np.max(np.abs(ef-gf)))
 envelope=float(np.sqrt(np.log(2*m/.05)/(2*len(gv))))
 represented=len(v) if supported else fallback['conditions'][sid]['represented_requests']
 base=dict(intended_selected_pool=intended_sid,cluster_rule_discrepancy=intended_sid!=sid,group_id=gid,distance_category=int(c),raw_weather_code=int(w),time_group=t,supported_distance=bool(supported),selected_pool=sid,selected_fallback=level,empirical_unit='trip_proxy_observation' if supported else 'request_weighted_half_km_bin_estimate',empirical_N=represented,empirical_atoms=len(u),generated_N=len(g),independent_validation_N=0)
 inventory.append({**base,'key_matches':bool(identity),'sampling_rule':'uniform per original trip; repeated values retain multiplicity' if supported else 'request_count/sum(request_counts) per bin','generation_period':'March1–15 training exposures; repeated windows'})
 comparisons.append({**base,**{'empirical_'+k:val for k,val in es.items()},**{'generated_'+k:val for k,val in gs.items()},'ECDF_sup_distance':D,'proposed_simultaneous_DKW95':envelope,'within_proposed_envelope':D<=envelope,'mean_standard_error_iid':es['SD']/np.sqrt(len(g)),'criterion_status':'PROPOSED_NOT_APPROVED; IID assumption not independently certified'})
 cuts=np.unique(u[np.minimum(np.searchsorted(cp,np.arange(.1,1,.1)),len(u)-1)])
 edges=np.r_[-np.inf,cuts,np.inf];ep=np.histogram(u,edges,weights=p)[0];gc=np.histogram(canon,edges)[0];gg=gc/len(g)
 for k in range(len(ep)):bins.append(dict(group_id=gid,bin_index=k,lower=edges[k],upper=edges[k+1],empirical_probability=ep[k],generated_count=int(gc[k]),generated_probability=gg[k],deviation=gg[k]-ep[k],bin_semantics='calibration quantile edges; [lower,upper); last closed',generated_N=len(g)))
 sample=np.unique(np.r_[np.linspace(0,len(points)-1,min(201,len(points))).astype(int),np.argmax(np.abs(ef-gf))])
 for q in sample:ecdf.append(dict(group_id=gid,epsilon=points[q],empirical_ECDF=ef[q],generated_ECDF=gf[q]))
 support.append({**base,'nonmember_N':int((~member).sum()),'max_decimal_roundtrip_difference':float(error.max()),'outside_support_N':int(((gv<u[0]-1e-12)|(gv>u[-1]+1e-12)).sum()),'below_empirical_P10_pct':100*float((gv<es['P10']).mean()),'above_empirical_P90_pct':100*float((gv>es['P90']).mean()),'raw_weather_specific_calibration_N':int(((cal.category==c)&(cal.weather_code==w)&(cal['T']==t)).sum()) if supported else None,'no_extra_truncation':True})
 raw=g.P_base+(g.P_base/g.epsilon)*(g.L-g.L_base)/g.L_base
 floor=.01 if c<5 else (2.9 if c==5 else -np.inf);bound=np.maximum(raw,floor);margin=g.P_offer-bound
 accept.append({**base,'accepted_N':int(g.accepted.sum()),'rejected_N':int((~g.accepted).sum()),'acceptance_pct':100*g.accepted.mean(),'assigned_N':int(g.dispatch_outcome.eq('ACCEPTED_AND_ASSIGNED').sum()),'raw_ceiling_mean':raw.mean(),'bounded_ceiling_mean':bound.mean(),'bounded_ceiling_P10':bound.quantile(.1),'bounded_ceiling_P50':bound.quantile(.5),'bounded_ceiling_P90':bound.quantile(.9),'rejection_margin_mean':margin.mean(),'rejected_margin_mean':margin[g.accepted.eq(False)].mean(),'floor_raised_N':int((bound>raw).sum()),'floor_acceptance_changes':int(((g.P_offer<=raw)!=(g.P_offer<=bound)).sum()),'ceiling_formula_matches':bool(np.allclose(raw,g.P_raw)&np.allclose(bound,g.P_max)),'acceptance_matches':bool(np.array_equal(g.P_offer<=bound,g.accepted))})
 check('group_identity_'+gid,identity);check('support_membership_'+gid,member.all())
# Inventory calibration weather/time cells that generated no draws; no fake failure.
observed={(int(c),int(w),t) for c,w,t,s in [x[0] for x in groups] if s}
for (c,w,t),g in cal.groupby(['category','weather_code','T']):
 if (int(c),int(w),t) not in observed:
  sid,level,v,ww=select(int(c),int(w),t,True)
  inventory.append(dict(group_id=f'd{c}_w{int(w)}_{t}_unobserved',distance_category=int(c),raw_weather_code=int(w),time_group=t,supported_distance=True,selected_pool=sid,selected_fallback=level,empirical_unit='trip_proxy_observation',empirical_N=len(v),generated_N=0,independent_validation_N=0,key_matches=None,sampling_rule='no saved generated evidence; no rejection on arbitrary N',generation_period='not observed'))
for name,data in [('conditional_group_inventory',inventory),('empirical_generated_comparison',comparisons),('pmf_deviation_summary',bins),('support_and_fallback_report',support),('acceptance_implications',accept),('ecdf_plot_data',ecdf)]:pd.DataFrame(data).to_csv(O/(name+'.csv'),index=False)
comp=pd.DataFrame(comparisons);bs=pd.DataFrame(bins);ec=pd.DataFrame(ecdf)
# Show the largest supported group and largest discrepancy, using exactly saved table values.
chosen=list(dict.fromkeys([comp.loc[comp.generated_N.idxmax(),'group_id'],comp.loc[comp.ECDF_sup_distance.idxmax(),'group_id']]))
for n,gid in enumerate(chosen,1):
 f=bs[bs.group_id==gid];e=ec[ec.group_id==gid];fig,axs=plt.subplots(1,2,figsize=(10,3.5));x=np.arange(len(f));axs[0].bar(x-.18,f.empirical_probability,.36,label='Calibration empirical');axs[0].bar(x+.18,f.generated_probability,.36,label='Saved MD3 draws');axs[0].set_xlabel('Calibration-quantile bin index');axs[0].set_ylabel('Probability mass');axs[0].legend(fontsize=8);axs[1].step(e.epsilon,e.empirical_ECDF,where='post',label='Calibration empirical');axs[1].step(e.epsilon,e.generated_ECDF,where='post',label='Saved MD3 draws');axs[1].set_xscale('log');axs[1].set_xlabel('Positive elasticity (log scale)');axs[1].set_ylabel('ECDF');axs[1].legend(fontsize=8);fig.suptitle(gid+' (ECDF displayed at selected points; statistic uses all atoms)');fig.tight_layout();path=O/f'figures/group_{n}.png';fig.savefig(path,dpi=150);plt.close(fig);figure_groups.append(dict(path=str(path.relative_to(O)),group_id=gid,table='pmf_deviation_summary.csv;ecdf_plot_data.csv',selection='largest N / largest ECDF distance, descriptive'))
# Deterministic RNG preservation on index fixtures only: no historical passenger resampling.
rng=np.random.default_rng(43);state=copy.deepcopy(rng.bit_generator.state);x=rng.integers(100,size=10);rng.bit_generator.state=state;check('rng_fixture_restore',np.array_equal(x,rng.integers(100,size=10)))
check('generated_group_reconciliation',int(comp.generated_N.sum())==len(a));check('PMF_normalization',np.allclose(bs.groupby('group_id').empirical_probability.sum(),1)&np.allclose(bs.groupby('group_id').generated_probability.sum(),1));check('acceptance_formula',all(x['ceiling_formula_matches'] and x['acceptance_matches'] for x in accept))
check('moments_fixture',np.isclose(stat(np.array([1.,3.]),np.array([.5,.5]))['SD'],1))
check('deterministic_statistics',stat(np.array([1.,3.]),np.array([.5,.5]))==stat(np.array([1.,3.]),np.array([.5,.5])))
summary=dict(source_hashes=files,partition_index_sha256=sha(R/'results_v2/publication/md3_fifty_episode_analysis/tables/passenger_partition_index.csv'),calibration_N=len(cal),generated_N=len(a),generated_groups=len(comp),unobserved_calibration_cells=len(inventory)-len(comp),supported_draw_N=int(a.supported.sum()),fallback_draw_N=int((~a.supported).sum()),groups_outside_proposed_envelope=int((~comp.within_proposed_envelope).sum()),maximum_ECDF_distance=float(comp.ECDF_sup_distance.max()),cluster_discrepancy_groups=int(comp.cluster_rule_discrepancy.sum()),cluster_discrepancy_draws=int(comp.loc[comp.cluster_rule_discrepancy,'generated_N'].sum()),checks=checks,passed=sum(checks.values()),failed=sum(not v for v in checks.values()),rng='PCG64/default_rng seed43 from runtime seed42+1; checkpoint saves both primary/fallback states; continuation preserves streams; fixture restoration only tested here',independent_validation=False,criterion='Proposed family-wise alpha=.05 DKW bound sqrt(log(2G/.05)/(2n)), conditional IID reference; not approved acceptance threshold; repeated exposures and checkpoint reuse constrain interpretation',training=False,simulation=False)
(O/'provenance.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n');(O/'figure_source_manifest.json').write_text(json.dumps(figure_groups,indent=2)+'\n')
print(json.dumps({k:v for k,v in summary.items() if k not in ['source_hashes','checks']},indent=2));print('FAILED',[k for k,v in checks.items() if not v])
