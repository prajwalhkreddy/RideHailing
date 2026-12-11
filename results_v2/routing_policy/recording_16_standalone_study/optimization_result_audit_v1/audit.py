"""Read persisted arrays/CSV/receipts only. No scientific module or model import."""
from pathlib import Path
from collections import Counter, defaultdict
import hashlib, json, gzip, ast, sys
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[3]
SRC = OUT.parent / 'optimization_isolation_v1'
OLD = OUT.parent / 'frozen_generalization_diagnosis_v1'
RUN = OUT.parent / 'action_support_v1/activation_v1/comparison_campaign_v1'
checks = []
hashes = {}
def check(name, condition):
    if not condition:
        raise AssertionError(name)
    checks.append(name)
def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(1024*1024), b''): h.update(b)
    return h.hexdigest()
def bind(p, expected=None):
    p = Path(p)
    if not p.is_absolute(): p = ROOT / p
    v = sha(p)
    if expected is not None: check('sha256:' + str(p.relative_to(ROOT)), v == expected)
    hashes[str(p.relative_to(ROOT))] = v
    return v
def readj(p):
    bind(p)
    return json.loads(Path(p).read_text())
def csv(p, **kw):
    bind(p)
    return pd.read_csv(p, **kw)
def writej(name, value):
    (OUT/name).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
def fingerprint(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True, allow_nan=False, separators=(',', ':')).encode()).hexdigest()
def keys(x, m):
    return [(hashlib.sha256(row.tobytes()).hexdigest(), ''.join(map(str, mask.astype(int)))) for row,mask in zip(x,m)]
def ceiling(ks, labels, weights):
    mass = defaultdict(lambda: np.zeros(9))
    for k,y,w in zip(ks,labels,weights): mass[k][int(y)] += w
    return dict(exact_state_mask_groups=len(mass), conflicting_groups=sum(np.count_nonzero(v)>1 for v in mass.values()),
                ceiling=sum(v.max() for v in mass.values()) / sum(weights))
def weighted_quantile(x,w,q):
    ix=np.argsort(x); return float(x[ix[np.searchsorted(np.cumsum(w[ix]), q*w.sum(), side='left')]])

contract=readj(SRC/'frozen_experiment_contract.json')
bind(SRC/'study.py', contract['worker_sha256'])
bind(SRC/'source_identity.json', contract['source_identity_sha256'])
identity=readj(SRC/'source_identity.json')
for p,v in identity['hashes'].items(): bind(p,v)
for p,v in contract['input_hashes'].items(): bind(SRC/p,v)
final=readj(SRC/'final_validation.json')
check('study identity', fingerprint(contract)==final['identity'])
for p,v in final['artifacts'].items(): bind(SRC/p,v)
print('Verified source, cached-input and published-artifact hashes.', flush=True)
summary=csv(SRC/'training_comparison.csv')
conf=csv(SRC/'confusion_matrices.csv')
prior=csv(OLD/'preference_conflict_analysis.csv').set_index('hop')
pop=[]; ceilings=[]; ce_rows=[]; mechanism=[]; norms=[]; configurations=[]; initializations=[]
presentation_counts=np.zeros(192,dtype=int)
for r in range(63,192): presentation_counts[r-63:r+1] += 1
check('exact presentation budget', int(presentation_counts.sum()*1000)==8256000)
probe=np.array(contract['probe_indices'])
check('fixed probe identity', np.array_equal(probe,np.arange(0,192000,384)))
for h in (1,2,3):
    cfg=readj(RUN/f'hop{h}/frozen_configuration.json'); configurations.append(cfg)
    check(f'h{h} support identity', cfg['action_support_fingerprint']==contract['action_support_fingerprint'])
    x,y,m,dx,dy,dm=[np.load(SRC/f'inputs/hop{h}_{k}.npy', mmap_mode='r') for k in ('x','y','m','devx','devy','devm')]
    check(f'h{h} shape', x.shape==(192,1000,{1:18,2:50,3:98}[h]) and y.shape==(192,1000) and m.shape==(192,1000,9))
    # Direct original-record identity/order/label/mask comparison, without regeneration.
    for j,t in enumerate(cfg['training_times']):
        f=RUN/f'hop{h}/partitions/round_{j+1:04d}.json.gz'
        rows=json.loads(gzip.decompress(f.read_bytes()))['restricted_decisions']
        check(f'h{h} slot{j+1} original rows', len(rows)==1000 and [r['vehicle_id'] for r in rows]==list(range(1000)))
        check(f'h{h} slot{j+1} exact tensors', np.array_equal(x[j],np.asarray([r['normalized_state'] for r in rows],np.float32)) and np.array_equal(y[j],[r['learning_label'] for r in rows]) and np.array_equal(m[j],[r['valid_action_mask'] for r in rows]))
        check(f'h{h} slot{j+1} metadata', all(r['valid_action_mask']==r['utility_evaluable_action_mask'] and r['timestamp']==t and r['preference']==cfg['Pbase'] for r in rows))
    x=x.reshape(-1,x.shape[-1]); y=y.ravel(); m=m.reshape(-1,9)
    check(f'h{h} finite public features and valid teachers', np.isfinite(x).all() and ((x>=0)&(x<=1)).all() and m[np.arange(len(y)),y].all() and m.any(1).all())
    ks=keys(x,m); dks=keys(dx,dm)
    tr=csv(OLD/f'training_unique_outputs_hop{h}.csv',dtype={'mask':str})
    de=csv(OLD/f'development_outputs_hop{h}.csv',dtype={'mask':str})
    counts=Counter((k[0],k[1],int(a)) for k,a in zip(ks,y))
    saved={(r.state_sha256,r.mask,r.teacher):r.count for r in tr.itertuples()}
    check(f'h{h} exact duplicate multiplicities', counts==saved)
    check(f'h{h} development bytes/masks/labels', dks==list(zip(de.state_sha256,de['mask'])) and np.array_equal(dy,de[['label_p05','label_p10','label_p15']].values))
    check(f'h{h} development teacher validity', all(dm[np.arange(len(dm)),dy[:,j]].all() for j in range(3)))
    population_defs=[('TRAIN',ks,y,np.ones(len(y))),('TRAIN_PROBE_500',[ks[i] for i in probe],y[probe],np.ones(len(probe))),('DEV_PMIN_1',dks,dy[:,1],np.ones(len(dy))),('DEV_MIXTURE',[k for k in dks for _ in range(3)],dy.ravel(),np.tile([.5,.25,.25],len(dy)))]
    for name,k,a,w in population_defs:
        c=ceiling(k,a,w)
        prev=float(prior.loc[h,'public_only_empirical_agreement_ceiling']) if name=='DEV_MIXTURE' else None
        if prev is not None: check(f'h{h} original mixture ceiling', abs(c['ceiling']-prev)<1e-12)
        cs=summary[(summary.hop==h)&(summary.arm=='CENTRAL')&(summary.population==name)]
        ca=float(cs.iloc[0].accuracy) if len(cs) else None
        if ca is not None: check(f'h{h} {name} no ceiling contradiction', ca<=c['ceiling']+1e-12)
        ceilings.append(dict(hop=h,population=name,rows=len(a),weighted_N=float(w.sum()),**c,previous_same_population_ceiling=prev,central_accuracy=ca,group_key='exact normalized float32 state bytes + exact nine-action mask',preference_weights='0.50/0.25/0.25 at Pmin/Pbase=0.5/1/1.5' if name=='DEV_MIXTURE' else 'homogeneous Pmin/Pbase=1'))
        pop.append(dict(hop=h,population=name,rows=len(a),weighted_N=float(w.sum()),unique_inputs=c['exact_state_mask_groups'],teacher_stay_mass=float(w[a==0].sum()),invalid_teachers=0,empty_masks=0,source='original saved rows in slot/client order' if name.startswith('TRAIN') else 'saved fixed development contexts',evaluation_weight='unit per original row' if name!='DEV_MIXTURE' else '0.50/0.25/0.25 per context',training_presentation_min=int(presentation_counts.min()) if name=='TRAIN' else None,training_presentation_max=int(presentation_counts.max()) if name=='TRAIN' else None))
    # Exact original saved-probability diagnostics only; never impute these to new arms.
    for name, frame, yy, ww in [('TRAIN',tr,tr.teacher.values,tr['count'].values.astype(float)),('DEV_PMIN_1',de,dy[:,1],np.ones(len(dy))),('DEV_MIXTURE',de,dy.ravel(),np.tile([.5,.25,.25],len(dy)))]:
        pp=frame[[f'p_{i}' for i in range(9)]].values
        mm=np.array([[c=='1' for c in s] for s in frame['mask']])
        check(f'h{h} {name} saved probabilities', np.isfinite(pp).all() and (pp>=0).all() and np.allclose(pp.sum(1),1,atol=2e-7,rtol=0) and (pp[~mm]==0).all())
        if name=='DEV_MIXTURE': pp=np.repeat(pp,3,axis=0)
        py=pp[np.arange(len(yy)),yy]; check(f'h{h} {name} positive teacher probabilities', (py>0).all())
        loss=-np.log(py); pred=pp.argmax(1)
        reported=summary[(summary.hop==h)&(summary.arm=='ORIGINAL')&(summary.population==name)].iloc[0]
        check(f'h{h} {name} CE reproduction', abs(float(np.average(loss,weights=ww))-reported.masked_ce)<1e-12)
        for a in [None,*range(9)]:
            use=np.ones(len(yy),bool) if a is None else yy==a
            w=ww[use]; l=loss[use]; wrong=use&(pred!=yy)
            ce_rows.append(dict(hop=h,arm='ORIGINAL',population=name,teacher_class='ALL' if a is None else a,N=float(w.sum()),mean_ce=float(np.average(l,weights=w)),median_ce=weighted_quantile(l,w,.5),p90_ce=weighted_quantile(l,w,.9),p95_ce=weighted_quantile(l,w,.95),p99_ce=weighted_quantile(l,w,.99),max_ce=float(l.max()),fraction_ce_above_5=float(np.average(l>5,weights=w)),fraction_ce_above_10=float(np.average(l>10,weights=w)),wrong_prediction_mean_confidence=float(np.average(pp.max(1)[wrong],weights=ww[wrong])) if wrong.any() else None,availability='EXACT_FROM_SAVED_PROBABILITIES; inverse-CDF weighted quantiles'))
    for arm in ('CENTRAL','FRESH_FEDAVG'):
        folder=SRC/f'hop{h}_{arm.lower()}'
        done=readj(folder/'complete.json'); init=readj(folder/'initialization.json'); initializations.append(dict(hop=h,arm=arm,**init))
        check(f'h{h} {arm} identity', done['identity']==fingerprint(dict(study=final['identity'],hop=h,arm=arm)))
        for p,v in done['artifacts'].items(): bind(folder/p,v)
        receipt=readj(folder/'checkpoints/current.json')
        check(f'h{h} {arm} checkpoint receipt', receipt==done['checkpoint'] and receipt['slot']==192)
        bind(folder/'checkpoints'/receipt['file'],receipt['sha256'])
        slots=csv(folder/'slot_metrics.csv'); active=slots[slots.updates_in_slot>0]
        check(f'h{h} {arm} exact budgets', len(slots)==192 and len(active)==129 and (active.updates_in_slot==1000).all() and int(slots.updates_in_slot.sum())==129000 and done['presentations']==8256000)
        check(f'h{h} {arm} finite online diagnostics', np.isfinite(active[['mean_batch_ce','mean_gradient_l2','probe_ce','global_parameter_change_l2','mean_local_or_batch_change_l2']]).all().all())
        stored=csv(folder/'metrics.csv')
        combined=summary[(summary.hop==h)&(summary.arm==arm)]
        check(f'h{h} {arm} combined metrics preserve arm export', np.allclose(stored.select_dtypes('number').values,combined.select_dtypes('number').values,rtol=0,atol=1e-12,equal_nan=True))
        check(f'h{h} {arm} rounds', int(slots.iloc[-1].aggregation_round)==(129 if arm=='FRESH_FEDAVG' else 0))
        if arm=='FRESH_FEDAVG': check(f'h{h} all-client participation', (active.participating_clients==1000).all())
        ratio=active.global_parameter_change_l2/active.mean_local_or_batch_change_l2
        norms.append(dict(hop=h,arm=arm,active_slots=129,first_online_batch_ce=float(active.iloc[0].mean_batch_ce),last_online_batch_ce=float(active.iloc[-1].mean_batch_ce),mean_global_change_l2=float(active.global_parameter_change_l2.mean()),mean_local_or_batch_change_l2=float(active.mean_local_or_batch_change_l2.mean()),median_global_to_mean_step_ratio=float(ratio.median()),min_global_to_mean_step_ratio=float(ratio.min()),max_global_to_mean_step_ratio=float(ratio.max()),mean_gradient_l2=float(active.mean_gradient_l2.mean())))
        norms[-1].update(first_probe_ce=float(active.iloc[0].probe_ce),last_probe_ce=float(active.iloc[-1].probe_ce),probe_ce_min=float(active.probe_ce.min()),probe_ce_max=float(active.probe_ce.max()),nonfinite_active_diagnostics=0)
        for r in summary[(summary.hop==h)&(summary.arm==arm)].itertuples():
            finite=np.isfinite(r.masked_ce); err=1-r.accuracy
            ce_rows.append(dict(hop=h,arm=arm,population=r.population,teacher_class='ALL',N=r.N,mean_ce=r.masked_ce,availability='AGGREGATES_ONLY; new per-example probabilities/logits not persisted',incorrect_mean_ce_lower_bound=max(0,(r.masked_ce-r.prediction_entropy)/err) if finite else None,incorrect_total_ce_share_lower_bound=max(0,1-r.prediction_entropy/r.masked_ce) if finite else None,incorrect_mean_confidence_lower_bound=float(np.exp(-r.prediction_entropy/err)),numerically_finite=bool(finite)))
    check(f'h{h} identical fresh initialization', initializations[-1]['weight_hash']==initializations[-2]['weight_hash'] and initializations[-1]['seed']==initializations[-2]['seed']==42)
    print(f'Hop {h}: original row order/multiplicities, ceilings and arm receipts verified.', flush=True)

for h in (2,3):
    for key in ['training_times','evaluation_times','bundle_sha256','normalization_bounds','normalization_fit_end','source_hashes']:
        check(f'h{h} matched {key}',configurations[h-1][key]==configurations[0][key])
for r in summary.itertuples():
    c=conf[(conf.hop==r.hop)&(conf.arm==r.arm)&(conf.population==r.population)].pivot(index='teacher',columns='predicted',values='count').values
    check(f'confusion {r.hop} {r.arm} {r.population}', abs(c.sum()-r.N)<1e-8 and abs(np.trace(c)/c.sum()-r.accuracy)<1e-12 and abs(np.mean(np.diag(c)[c.sum(1)>0]/c.sum(1)[c.sum(1)>0])-r.balanced_accuracy)<1e-12 and abs(np.diag(c)[1:].sum()/c.sum(1)[1:].sum()-r.nonstay_recall)<1e-12)
    expected=next(v['ceiling'] for v in ceilings if v['hop']==r.hop and v['population']==r.population)
    summary.loc[(summary.hop==r.hop)&(summary.arm==r.arm)&(summary.population==r.population),'public_only_empirical_ceiling']=expected

# Exercise the *actual* saved reporting function in isolation, importing no model code.
tree=ast.parse((SRC/'study.py').read_text())
node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='metrics')
ns={'np':np}; exec(compile(ast.Module(body=[node],type_ignores=[]),'persisted_metrics_function','exec'),ns)
with np.errstate(divide='ignore'):
    example=ns['metrics'](np.array([1]),np.array([[1,0,0,0,0,0,0,0,0]],dtype=np.float32))[0]
check('actual reporting function reproduces nonfinite CE', np.isinf(example['masked_ce']))
check('float64 tiny floor becomes float32 zero', np.maximum(np.array([0],np.float32),np.finfo(float).tiny)[0]==0)
stable_ce=float(np.logaddexp(0.,-120.)+120.)
check('stable scalar logit CE demonstration', stable_ce==120.)
check('weighted ceiling fixture', ceiling([('x','m')]*3,[0,1,1],[.5,.25,.25])['ceiling']==.5)
check('weighted quantile fixture', weighted_quantile(np.array([1.,3.]),np.array([3.,1.]),.5)==1.)

pd.DataFrame(pop).to_csv(OUT/'population_reconciliation.csv',index=False)
pd.DataFrame(ceilings).to_csv(OUT/'agreement_ceiling_reconciliation.csv',index=False)
pd.DataFrame(ce_rows).to_csv(OUT/'cross_entropy_diagnostics.csv',index=False)
summary['study_identity']=final['identity']
summary['action_support_fingerprint']=contract['action_support_fingerprint']
summary.to_csv(OUT/'verified_comparison.csv',index=False)
conf.to_csv(OUT/'verified_confusion_matrices.csv',index=False)
pd.DataFrame(norms).to_csv(OUT/'update_norm_summary.csv',index=False)
gradients=csv(SRC/'classwise_gradients.csv')
gradients.to_csv(OUT/'class_gradient_probe_evidence.csv',index=False)
for h in (1,2,3):
    a=gradients[(gradients.hop==h)&(gradients.arm=='CENTRAL')&(gradients.stage=='INITIAL')].sort_values('label')
    b=gradients[(gradients.hop==h)&(gradients.arm=='FRESH_FEDAVG')&(gradients.stage=='INITIAL')].sort_values('label')
    check(f'h{h} identical initial class gradient probes', np.array_equal(a.select_dtypes('number').values,b.select_dtypes('number').values))
mechanism=[
 ('initialization','VERIFIED','Matched fresh seed42 and identical initial weight hashes within each hop; input dimensions differ between hops.','initialization.json; learning.py:9-20','Original training trajectory initialization is inherited; final weights hash-bound.'),
 ('local weight broadcast','VERIFIED','Every participating local model starts from the same current global weights each round.','learning.py:41-43','Not a sequential global gradient step.'),
 ('Adam state persistence','VERIFIED','Per-client Adam iteration and moment variables persist across broadcasts; central uses one persistent optimizer.','learning.py:42,55; study.py:100-111','Possible interaction between retained moments and rebased weights; causality untested.'),
 ('memory and order','VERIFIED','One saved example/client/slot; capacity1000; latest64 in chronological order; ascending1000 client IDs; no shuffle.','learning.py:35-40; study.py:93-100','Adjacent windows overlap63/64; boundary examples receive fewer presentations.'),
 ('participation and cadence','VERIFIED','63 warmup slots; slots64-192 all1000 clients take exactly one Adam update;129000 updates and8256000 presentations.','slot_metrics.csv; frozen_experiment_contract.json','129 federated global updates versus129000 centralized sequential parameter steps.'),
 ('aggregation','VERIFIED','Equal-client arithmetic mean of local parameters, float64 accumulation then float32 global weights.','learning.py:51-59','No sample weighting, DP, gradient clipping or label weighting introduced.'),
 ('update norms','DESCRIPTIVE','Global delta is smaller than mean local delta; measured ratios exported separately.','update_norm_summary.csv','Supports differing local directions/magnitudes; vectors/cosines and causal contribution not persisted. Central ratio is not geometrically comparable.'),
 ('class gradients','LIMITED_EVIDENCE','Initial/final logit-space CE and gradient norms on first32 examples of each class.','class_gradient_probe_evidence.csv; study.py:182-190','Not class-population CE or per-round client gradients. Cannot establish systematic class-gradient cancellation.'),
 ('availability timing','VERIFIED_SOURCE','Round result available_from_slot=slot_rounds+1; isolation evaluates post-update global model without a physical rollout.','learning.py:60; study.py:76-104','No observed routing feedback or vehicle actions in this fitting control.'),
 ('collapse','VERIFIED','Fresh FedAvg reproduces original near-all-STAY accuracy and probability aggregate metrics; central fits movement labels substantially better.','verified_comparison.csv','Not proof that parameter averaging alone is responsible.'),
 ('CE reporting','CONFIRMED_REPORTING_DEFECT','float32 probability underflow and ineffective float64 tiny floor produce infinite development CE in all central arms.','study.py:124-127; learning.py:21-24','True finite logit-space CE and new-arm per-example tails cannot be recovered without separately authorized inference.'),
]
pd.DataFrame(mechanism,columns=['mechanism','evidence_status','finding','source_reference','limitation']).to_csv(OUT/'federated_mechanism_inventory.csv',index=False)
nonfinite=summary[(summary.arm!='MAJORITY_STAY')&~np.isfinite(summary.masked_ce)][['hop','arm','population']].to_dict('records')
check('six central nonfinite development summaries', len(nonfinite)==6 and all(v['arm']=='CENTRAL' for v in nonfinite))
validation=dict(status='AUDIT_COMPLETE_WITH_REPORTING_DEFECT_AND_MISSING_PER_EXAMPLE_EVIDENCE',population_consistency='PASS',agreement_ceiling_reconciliation='PASS',confusion_reconciliation='PASS',new_arm_development_CE_finiteness='FAIL',new_arm_CE_tails='UNAVAILABLE_NOT_ESTIMATED',checks_passed=len(checks),checks=checks,nonfinite_CE_rows=nonfinite,numeric_fixture=dict(numpy_version=np.__version__,actual_metrics_function_float32_zero_teacher_CE='positive infinity',stable_logit_example_CE=stable_ce),optimizer_updates_executed=0,model_inference_calls=0,simulations=0,protected_labels_accessed=False,scientific_source_modified=False)
writej('validation.json',validation)
writej('provenance.json',dict(audit_version='RECORDING16_OPTIMIZATION_RESULT_AUDIT_V1',study_identity=final['identity'],support_contract=contract['action_support_contract'],support_fingerprint=contract['action_support_fingerprint'],verified_source_hashes=hashes,published_artifacts_verified=len(final['artifacts']),original_partition_files_verified=576,original_rows_compared=576000,initialization_identities=initializations,configuration=dict(training_start=configurations[0]['training_times'][0],training_end=configurations[0]['training_times'][-1],original_evaluation_start=configurations[0]['evaluation_times'][0],original_evaluation_end=configurations[0]['evaluation_times'][-1],diagnostic_development='February16-28; four local clocks/day;142 origins;7384 contexts',normalization_bounds=configurations[0]['normalization_bounds'],normalization_fit_end=configurations[0]['normalization_fit_end']),example_presentations_by_training_slot=presentation_counts.tolist(),probe_unique_vehicle_ids=int(len(np.unique(probe%1000))),probe_is_resubstitution=True,python=sys.version,numpy=np.__version__,pandas=pd.__version__))
print(json.dumps(dict(checks_passed=len(checks),nonfinite_CE_rows=len(nonfinite),ceilings=ceilings,norms=norms),indent=2))
