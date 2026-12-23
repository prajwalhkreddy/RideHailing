"""Saved-output comparison only: no model loading, updates or inference."""
from pathlib import Path
import csv,gzip,hashlib,json,sys
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.recording18_36d_campaign import OUT as CAMPAIGN,E7,BASE,MEMBERSHIP,development_contexts,read,js,table
from src.routing_study.recording18_multihop import sha,verify_sources,HISTORICAL
from src.routing_study.recording18_multihop_evaluation import GROUPS,utility_responses
from src.routing_study.matched_routing import matched_metrics,common_support,selected_teacher_utility,VERSION
from src.routing_study.core import ACTIONS,u1
from src.routing_study.distribution_validation import masked_log_softmax

OUT=ROOT/'results_v2/routing_policy/recording_18_18d_36d_matched_comparison_v1'
EXPECTED='236d1d09ac01a3eede38ea7a17fb596969c2c796201a7af71a75f3207bd320e0'


def validate_sources():
    hashes=read(CAMPAIGN/'source_preservation.json')['hashes'].copy()
    hashes.update(read(E7/'source_identity.json')['hashes'])
    for directory in (E7,CAMPAIGN):
        f=read(directory/'final_validation.json')
        if f['status']!=('COMPLETE' if directory==E7 else 'COMPLETE_VALIDATED'):raise ValueError('Not complete')
        if f['optimizer_updates']!=500000 or f['presentations']!=32000000:raise ValueError('Training counters')
        if f.get('rounds',f.get('completed_rounds'))!=500:raise ValueError('Round count')
        for name,h in f['artifacts'].items():
            p=ROOT/name if name.startswith('results_v2/') else directory/name
            hashes[str(p.relative_to(ROOT))]=h
        for name in ('final_validation.json','development_outputs.npz','response_distributions.csv','training_history.csv','checkpoints/current.json'):
            hashes[str((directory/name).relative_to(ROOT))]=sha(directory/name)
        cp=directory/'checkpoints'/f['checkpoint']['file'];hashes[str(cp.relative_to(ROOT))]=f['checkpoint']['sha256']
    c=read(CAMPAIGN/'approved_contract.json');ec=read(E7/'frozen_experiment_contract.json')
    if c['fingerprint']!=EXPECTED or c['action_order']!=ec['actions'] or c['action_order']!=list(ACTIONS):
        raise ValueError('Scientific identity/action order')
    for key in ('clients','batch_size','learning_rate','seed'):
        if c[key]!=ec[key]:raise ValueError('Unmatched training '+key)
    verify_sources(ROOT,hashes)
    return hashes,c


def training_diagnostics(hashes):
    rows=[];summary=[]
    frames={name:pd.read_csv(path/'training_history.csv') for name,path in [('E7_18D',E7),('APPROVED_36D',CAMPAIGN)]}
    for n in range(1,501):
        sequences=[]
        for arm,path in [('E7_18D',E7),('APPROVED_36D',CAMPAIGN)]:
            p=path/'rounds'/f'round_{n:04d}.json.gz'
            hashes[str(p.relative_to(ROOT))]=sha(p)
            d=json.loads(gzip.decompress(p.read_bytes()));clients=d['clients'];r=d['record']
            if r['round']!=n or r['optimizer_updates']!=1000*n or r['presentations']!=64000*n:raise ValueError('Round counters')
            if [v['client_id'] for v in clients]!=list(range(1000)):raise ValueError('Client identity')
            loss=np.array([v['local_ce'] for v in clients]);grad=np.array([v['gradient_l2'] for v in clients])
            if not np.isfinite(loss).all() or not np.isfinite(grad).all():raise ValueError('Nonfinite saved training evidence')
            np.testing.assert_allclose([loss.mean(),loss.std()], [r['mean_local_ce'],r['std_local_ce']],atol=1e-14,rtol=1e-14)
            hist=frames[arm].iloc[n-1]
            np.testing.assert_allclose([hist.mean_local_ce,hist.std_local_ce],[loss.mean(),loss.std()],atol=1e-14,rtol=1e-14)
            rows.append(dict(arm=arm,round=n,mean_local_ce=float(loss.mean()),std_local_ce=float(loss.std()),
                minimum_client_ce=float(loss.min()),maximum_client_ce=float(loss.max()),
                median_client_ce=float(np.median(loss)),p95_client_ce=float(np.quantile(loss,.95)),
                mean_gradient_l2=float(grad.mean()),maximum_gradient_l2=float(grad.max()),
                optimizer_updates=r['optimizer_updates'],presentations=r['presentations']))
            sequences.append(np.asarray(d['batch_indices']))
        np.testing.assert_array_equal(*sequences)
    data=pd.DataFrame(rows)
    for arm,frame in data.groupby('arm',sort=False):
        late=frame.tail(50);early=frame.head(50)
        summary.append(dict(arm=arm,rounds=500,first_ce=float(frame.iloc[0].mean_local_ce),final_ce=float(frame.iloc[-1].mean_local_ce),
            late50_mean_ce=float(late.mean_local_ce.mean()),late50_sd_ce=float(late.mean_local_ce.std(ddof=0)),
            late50_ce_slope=float(np.polyfit(late['round'],late.mean_local_ce,1)[0]),
            final_client_ce_sd=float(frame.iloc[-1].std_local_ce),late50_mean_client_ce_sd=float(late.std_local_ce.mean()),
            early50_mean_max_gradient=float(early.maximum_gradient_l2.mean()),late50_mean_max_gradient=float(late.maximum_gradient_l2.mean()),
            maximum_observed_gradient=float(frame.maximum_gradient_l2.max()),
            late50_max_gradient_slope=float(np.polyfit(late['round'],late.maximum_gradient_l2,1)[0])))
    table(OUT/'per_round_training_diagnostics.csv',rows);table(OUT/'training_diagnostics.csv',summary)
    old=read(CAMPAIGN/'late_round_stability.json');new=next(v for v in summary if v['arm']=='APPROVED_36D')
    np.testing.assert_allclose(old['linear_slope_per_round'],new['late50_ce_slope'],rtol=1e-12)
    return summary


def run():
    if OUT.exists():raise ValueError('Versioned comparison already exists; preserve it')
    hashes,c=validate_sources();OUT.mkdir(mode=0o700)
    contexts,ids,times,dev=development_contexts()
    outputs={}
    for arm,path in [('E7_18D',E7),('APPROVED_36D',CAMPAIGN)]:
        with np.load(path/'development_outputs.npz',allow_pickle=False) as f:outputs[arm]={k:f[k] for k in f.files}
    np.testing.assert_array_equal(outputs['E7_18D']['labels'],dev['y'])
    np.testing.assert_array_equal(outputs['E7_18D']['masks'],dev['masks'])
    np.testing.assert_array_equal(outputs['APPROVED_36D']['times'],dev['times'])
    masks={k:v['masks'] for k,v in outputs.items()};logits={k:v['logits'] for k,v in outputs.items()}
    differences=np.flatnonzero(np.any(masks['E7_18D']!=masks['APPROVED_36D'],axis=1))
    for arm in outputs:
        np.testing.assert_allclose(np.exp(masked_log_softmax(logits[arm],masks[arm])),outputs[arm]['probabilities'],atol=1e-15,rtol=1e-12)
    # Recompute mathematical utilities on saved raw observations only. No model
    # or teacher-population fitting; saved response distributions remain primary.
    utilities=np.zeros((7384,3,9));opportunity=np.zeros((7384,3,9));labels2=[]
    for j,context in enumerate(contexts):
        np.testing.assert_array_equal(context['physical_raw'],dev['raw'][j])
        raw=utility_responses(context,rule=HISTORICAL);labels2.append(raw['labels']);opportunity[j]=raw['target']
        for g,mult in enumerate((.5,1.,1.5)):
            for a in np.flatnonzero(dev['masks'][j]):utilities[j,g,a]=u1(mult*c['Pbase'],*dev['raw'][j,a],sigma_floor=1e-6)
        np.testing.assert_array_equal(utilities[j],raw['immediate'])
    labels2=np.asarray(labels2);saved={k:pd.read_csv(p/'response_distributions.csv') for k,p in [('one_hop',E7),('two_hop',CAMPAIGN)]}
    metric_rows=[];class_rows=[];confusions=[];util_rows=[];secondary_notes=[];q_by_group={}
    for group,weights in GROUPS.items():
        teachers={};w=np.array(weights);u=np.einsum('g,nga->na',w,utilities);target=np.einsum('g,nga->na',w,opportunity)
        teacher1_u=selected_teacher_utility(dev['y'],utilities,w)
        teacher2_u=selected_teacher_utility(labels2,utilities,w)
        teacher2_target=selected_teacher_utility(labels2,opportunity,w)
        for name,data in saved.items():
            frame=data[data.group==group].reset_index(drop=True)
            stampcol='timestamp' if name=='one_hop' else 'timestamp_utc'
            if frame[stampcol].tolist()!=times or frame.origin.tolist()!=dev['origins'].tolist():raise ValueError('Context identity/order mismatch')
            if name=='one_hop' and frame.context.tolist()!=list(range(7384)):raise ValueError('E7 context ordering')
            if name=='two_hop' and frame.context_id.tolist()!=ids:raise ValueError('36D context ordering')
            q=frame[[f'empirical_{a}' for a in range(9)]].to_numpy();teachers[name]=q
            y=dev['y'] if name=='one_hop' else labels2;expected=np.zeros_like(q)
            for j in range(len(q)):np.add.at(expected[j],y[j],w)
            np.testing.assert_array_equal(q,expected)
            np.testing.assert_array_equal(frame[[f'response_count_{a}' for a in range(9)]].to_numpy(),q*1000)
            if name=='one_hop':np.testing.assert_allclose(teacher1_u,frame.teacher_mean_u1,atol=1e-14,rtol=1e-13)
            else:
                np.testing.assert_allclose(teacher2_u,frame.teacher_firsthop_u1,atol=1e-14,rtol=1e-13)
                np.testing.assert_allclose(teacher2_target,frame.teacher_target_u1,atol=1e-14,rtol=1e-13)
            own='E7_18D' if name=='one_hop' else 'APPROVED_36D'
            np.testing.assert_allclose(frame[[f'predicted_{a}' for a in range(9)]].to_numpy(),outputs[own]['probabilities'],rtol=1e-12,atol=1e-15)
        q_by_group[group]=teachers
        if len(differences):
            second=common_support(logits,teachers,masks);keep=second['kept'];mm=second['mask'];zz=second['logits'];qq=second['teachers']
            scope=second['label'];uu=u[keep];tt=target[keep]
            teacher1_u=selected_teacher_utility(dev['y'][keep],utilities[keep],w,support=mm)
            teacher2_u=selected_teacher_utility(labels2[keep],utilities[keep],w,support=mm)
            teacher2_target=selected_teacher_utility(labels2[keep],opportunity[keep],w,support=mm)
            secondary_notes.append(dict(group=group,contexts=int(keep.sum()),omitted=second['omitted_contexts'],
                retained_mass={k:float(v.mean()) for k,v in second['retained_teacher_mass'].items()}))
        else:keep=np.ones(7384,bool);mm=masks['E7_18D'];zz=logits;qq=teachers;scope='PRIMARY_IDENTICAL_NATIVE_SUPPORT';uu=u;tt=target
        for teacher,q in qq.items():
            for arm,z in zz.items():
                metrics,cm,precision,recall=matched_metrics(z,q,mm,uu)
                row=dict(group=group,teacher=teacher,policy=arm,support_scope=scope,**metrics);metric_rows.append(row)
                for a in range(9):
                    class_rows.append(dict(group=group,teacher=teacher,policy=arm,action=ACTIONS[a],precision=float(precision[a]),recall=float(recall[a]),
                        teacher_mass=float(cm.sum(1)[a]),prediction_count=float(cm.sum(0)[a])))
                    for b in range(9):confusions.append(dict(group=group,teacher=teacher,policy=arm,actual=a,predicted=b,equal_context_mass=float(cm[a,b])))
        for arm,z in zz.items():
            p=np.exp(masked_log_softmax(z,mm));greedy=p.argmax(1)
            own=saved['one_hop' if arm=='E7_18D' else 'two_hop'];own=own[own.group==group]
            expected=float((p*uu).sum(1).mean());greedy_u=float(uu[np.arange(len(uu)),greedy].mean())
            if not len(differences):
                suffix='' if arm=='E7_18D' else '_immediate'
                col='policy_expected_u1' if arm=='E7_18D' else 'policy_expected_immediate_u1'
                np.testing.assert_allclose(expected,float(own[col].mean()),rtol=1e-13,atol=1e-14)
            util_rows.append(dict(group=group,policy=arm,contexts=len(uu),support_scope=scope,
                expected_immediate_u1=expected,greedy_immediate_u1=greedy_u,
                policy_expected_twohop_target_opportunity=float((p*tt).sum(1).mean()),
                policy_greedy_twohop_target_opportunity=float(tt[np.arange(len(tt)),greedy].mean()),
                onehop_teacher_selected_firsthop=float(teacher1_u.mean()),
                twohop_teacher_selected_firsthop=float(teacher2_u.mean()),
                twohop_teacher_target_u1=float(teacher2_target.mean())))
    # Reconcile physical action/path records without inferring actual movement.
    move=pd.read_csv(CAMPAIGN/'movement_paths.csv');support=pd.read_csv(CAMPAIGN/'support_diagnostics.csv')
    if len(move)!=7384*3 or support.context.tolist()!=list(range(7384)):raise ValueError('Saved movement/support population')
    for j,context in enumerate(contexts):
        rows=move[move.context==j]
        np.testing.assert_array_equal(rows.teacher_action.to_numpy(),labels2[j])
        for r in rows.itertuples():
            if context['layout'][r.teacher_action]['grid']!=r.first_hop:raise ValueError('Nonphysical saved first hop')
        if support.iloc[j].evaluable_actions!=int(masks['APPROVED_36D'][j].sum()):raise ValueError('Saved support counts')
    table(OUT/'matched_distribution_metrics.csv',metric_rows);table(OUT/'per_action_metrics.csv',class_rows)
    table(OUT/'matched_confusion.csv',confusions);table(OUT/'matched_utility.csv',util_rows)
    table(OUT/'mask_reconciliation.csv',[dict(context=i,timestamp=times[i],origin=int(dev['origins'][i]),
        E7_mask=''.join(map(lambda b:str(int(b)),masks['E7_18D'][i])),
        twohop_mask=''.join(map(lambda b:str(int(b)),masks['APPROVED_36D'][i])),equal=bool(np.array_equal(masks['E7_18D'][i],masks['APPROVED_36D'][i]))) for i in range(7384)])
    diagnostics=training_diagnostics(hashes)
    compatibility=dict(status='PASS',contexts=7384,identical_timestamps_origins_order=True,action_order=list(ACTIONS),
        identical_native_masks=len(differences)==0,mask_difference_contexts=differences.tolist(),secondary_conditioning=secondary_notes,
        preferences=dict(GROUPS),same_raw_immediate_utility=True,same_sampling_all500_rounds=True,
        source_scientific_fingerprints=dict(E7=read(E7/'final_validation.json')['identity'],twohop=EXPECTED),
        teacher_response_distributions_differ=True,estimand='Equal public contexts within each teacher/policy pairing',
        heldout='Single frozen round500 February evaluation; no intermediate heldout trajectory available',
        model_inference=False,protected_label_access=False)
    js(OUT/'estimand_compatibility.json',compatibility)
    metric=pd.DataFrame(metric_rows);util=pd.DataFrame(util_rows)
    delta=[]
    for group in GROUPS:
        a=util[(util.group==group)&(util.policy=='E7_18D')].iloc[0];b=util[(util.group==group)&(util.policy=='APPROVED_36D')].iloc[0]
        delta.append(dict(group=group,expected_immediate_delta_36D_minus_E7=float(b.expected_immediate_u1-a.expected_immediate_u1),
            greedy_immediate_delta_36D_minus_E7=float(b.greedy_immediate_u1-a.greedy_immediate_u1)))
    table(OUT/'utility_differences.csv',delta)
    md='# Matched E7 18D / approved 36D routing comparison\n\n'
    md+='Saved outputs only; no retraining, model loading or inference. Both runs completed 500 rounds, 500,000 updates and 32,000,000 presentations. All 7,384 February contexts, UTC timestamps, origins, nine action indices, preference weights and native masks match. All 500 minibatch sequences match.\n\n'
    md+='[Compatibility](estimand_compatibility.json) · [Matched metrics](matched_distribution_metrics.csv) · [Per-action precision/recall](per_action_metrics.csv) · [Confusion](matched_confusion.csv) · [Utility](matched_utility.csv) · [Utility differences](utility_differences.csv) · [Training diagnostics](training_diagnostics.csv) · [Per-round diagnostics](per_round_training_diagnostics.csv) · [Mask reconciliation](mask_reconciliation.csv)\n\n'
    md+='| Group | Teacher q | E7 KL | 36D KL | E7 accuracy | 36D accuracy |\n|---|---|---:|---:|---:|---:|\n'
    for group in GROUPS:
        for teacher in ('one_hop','two_hop'):
            sub=metric[(metric.group==group)&(metric.teacher==teacher)].set_index('policy');a=sub.loc['E7_18D'];b=sub.loc['APPROVED_36D']
            md+=f'| {group} | {teacher} | {a.kl_q_p:.6f} | {b.kl_q_p:.6f} | {a.accuracy:.4%} | {b.accuracy:.4%} |\n'
    md+='\nKL/CE are nats; U1 is dimensionless. Classification uses fractional teacher mass for MIXED, preserving 500/250/250 weights. Balanced accuracy averages recall over represented teacher classes. Both policies are evaluated against each unchanged teacher q.\n\n'
    md+='| Group | Expected immediate U1 delta, 36D − E7 | Greedy immediate U1 delta |\n|---|---:|---:|\n'
    for d in delta:md+=f"| {d['group']} | {d['expected_immediate_delta_36D_minus_E7']:+.6f} | {d['greedy_immediate_delta_36D_minus_E7']:+.6f} |\n"
    md+='\nTarget opportunity, selected teacher first-hop utility and learned-policy immediate utility are separate columns. Expanded teacher destinations can offer higher target opportunity while the first executed hop has lower U1. Both original policies have zero infeasible greedy actions; there is no demonstrated improvement over already valid physical feasibility. These are offline action/path checks, not observed vehicle movements.\n\n'
    md+='The original cross-experiment KL numbers used different q and, for MIXED, different response entropy; they do not establish a matched improvement. The paired table above is authoritative. Immediate utility reductions persist under the same raw U1 and physical support if the corresponding deltas are negative. No closed-loop superiority or satisfaction claim follows.\n\n'
    for d in diagnostics:md+=f"- {d['arm']}: final local CE {d['final_ce']:.6f}; last-50 mean {d['late50_mean_ce']:.6f}, SD {d['late50_sd_ce']:.6f}, slope {d['late50_ce_slope']:+.8f}/round; final client-loss SD {d['final_client_ce_sd']:.6f}; late maximum-gradient mean {d['late50_mean_max_gradient']:.6f}.\n"
    md+='\nLoss and gradient changes are descriptive. Local pre-update losses use client-weighted January minibatches; held-out losses use equal February public contexts and distinct teachers. A gap alone is not proof of an optimization defect. There is only one saved final held-out checkpoint evaluation per arm, so useful convergence or a held-out trend is not established. Different input sizes also require different initial weight tensors. Expanded observations and teacher candidates are jointly changed.\n'
    (OUT/'README.md').write_text(md)
    verify_sources(ROOT,hashes)
    js(OUT/'source_preservation.json',dict(status='PASS',source_hashes=hashes,verified_files=len(hashes),old_weights_loaded=False))
    js(OUT/'provenance.json',dict(version=VERSION,source_hashes=hashes,new_code_sha256={str(Path(__file__).relative_to(ROOT)):sha(__file__),
        'src/routing_study/matched_routing.py':sha(ROOT/'src/routing_study/matched_routing.py')}))
    js(OUT/'analysis_validation.json',dict(status='PASS',contexts=7384,pairings=16,mask_mismatches=len(differences),
        immediate_utility_reconciled=True,source_preservation=True,inference_performed=False))
    print(json.dumps(dict(status='COMPARISON_ANALYSIS_PASS',mask_mismatches=len(differences),utility_deltas=delta,training=diagnostics)),flush=True)


if __name__=='__main__':run()
