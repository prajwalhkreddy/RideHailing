"""Read saved Recording18 outputs only. No model imports, fitting or inference."""
from pathlib import Path
import hashlib
import itertools
import json
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.routing_study.distribution_validation import masked_log_softmax, distribution_metrics, summarize

BASE = ROOT / 'results_v2/routing_policy'
INPUT = BASE / 'recording_18_18d_36d_54d_matched_comparison_v1'
OUT = ROOT / 'results_v2/publication/recording_18_three_hop_comparison_v1'
ARMS = {
    '18D': BASE / 'recording_17_eq19_routing_v1/e7_normalized_capacity_128_64_v1',
    '36D': BASE / 'recording_18_multihop_36d_campaign_v1',
    '54D': BASE / 'recording_18_multihop_54d_campaign_v1',
}
GROUPS = ('H05', 'H10', 'H15', 'MIXED')
PAIRS = (('18D', '36D'), ('18D', '54D'), ('36D', '54D'))
TOL = 2e-12  # Decimal CSV round-trip + float64 summation; never a fitting tolerance.


def read(path):
    return json.loads(path.read_text())


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def frame(path):
    return pd.read_csv(path, float_precision='round_trip')


def save_table(name, rows):
    df = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    df.to_csv(OUT / 'tables' / name, index=False)
    return df


def classification(q, p):
    """Fractional private-response confusion; never argmax the mixed teacher."""
    q, p = np.asarray(q, float), np.asarray(p, float)
    if q.shape != p.shape or q.ndim != 2 or q.shape[1] != 9 or not len(q):
        raise ValueError('Expected paired N by nine distributions')
    for x in (q, p):
        if not np.isfinite(x).all() or (x < 0).any() or not np.allclose(x.sum(1), 1, atol=TOL, rtol=0):
            raise ValueError('Invalid probability distribution')
    greedy = p.argmax(1)
    cm = np.stack([np.bincount(greedy, weights=q[:, a], minlength=9) for a in range(9)])
    actual = cm.sum(1)
    recall = np.divide(cm.diagonal(), actual, out=np.zeros(9), where=actual > 0)
    result = dict(accuracy=float(np.trace(cm) / len(q)),
                  balanced_accuracy=float(recall[actual > 0].mean()),
                  nonstay_recall=float(cm.diagonal()[1:].sum() / actual[1:].sum()) if actual[1:].sum() else 0.,
                  greedy_stay_fraction=float((greedy == 0).mean()))
    return result, cm


def paired_days(before, after, times, origins):
    """After-minus-before within exact contexts; descriptive NY calendar blocks."""
    a, b = np.asarray(before, float), np.asarray(after, float)
    t = pd.DatetimeIndex(pd.to_datetime(times, utc=True))
    if a.ndim != 1 or a.shape != b.shape or len(t) != len(a) or len(origins) != len(a):
        raise ValueError('Unmatched paired population')
    if not len(a) or not np.isfinite(a).all() or not np.isfinite(b).all() or t.isna().any():
        raise ValueError('Missing or nonfinite paired observations')
    keys = pd.MultiIndex.from_arrays([t, origins])
    if keys.has_duplicates:
        raise ValueError('Duplicate timestamp/origin context')
    d = pd.DataFrame({'local_day': t.tz_convert('America/New_York').strftime('%Y-%m-%d'), 'delta': b-a})
    daily = d.groupby('local_day', sort=True).agg(contexts=('delta', 'size'), delta=('delta', 'mean')).reset_index()
    x = daily.delta.to_numpy()
    summary = dict(contexts=len(a), days=len(x), equal_context_delta=float((b-a).mean()),
                   day_balanced_delta=float(x.mean()), day_sd=float(x.std(ddof=1)) if len(x)>1 else None,
                   day_min=float(x.min()), day_q25=float(np.quantile(x, .25)),
                   day_median=float(np.median(x)), day_q75=float(np.quantile(x, .75)), day_max=float(x.max()),
                   negative_days=int((x<0).sum()), zero_days=int((x==0).sum()), positive_days=int((x>0).sum()))
    return summary, daily


def teacher_gap(target, firsthop):
    target, firsthop = np.asarray(target, float), np.asarray(firsthop, float)
    if target.shape != firsthop.shape or not np.isfinite(target).all() or not np.isfinite(firsthop).all():
        raise ValueError('Invalid paired teacher utilities')
    if (target < -TOL).any() or (target > 1+TOL).any() or (firsthop < -TOL).any() or (firsthop > 1+TOL).any():
        raise ValueError('U1 outside probability scale')
    # A path's first hop can be outside the represented target candidates. Do not clip negative gaps.
    return target-firsthop


def main():
    for directory in (OUT, OUT/'tables', OUT/'figures'):
        directory.mkdir(parents=True, exist_ok=True)
    sources = {}

    def track(p, expected=None):
        actual = sha(p)
        if expected is not None and actual != expected:
            raise ValueError(f'Source fingerprint mismatch: {p}')
        sources[str(p.relative_to(ROOT))] = actual
        return p

    final = read(track(INPUT/'final_validation.json'))
    assert final['status']=='MATCHED_COMPARISON_VALIDATED' and final['policy_teacher_group_pairs']==36
    for f, h in final['artifacts'].items(): track(INPUT/f, h)
    prov = read(INPUT/'provenance.json')
    for f, h in prov['source_hashes'].items(): track(ROOT/f, h)
    conditioning = read(INPUT/'support_conditioning.json')
    assert conditioning == {'mask_difference_contexts': 0, 'secondary': []}
    masks_table = frame(INPUT/'mask_reconciliation.csv')
    assert len(masks_table)==7384 and not masks_table.different.any()
    expected = frame(INPUT/'matched_distribution_metrics.csv')
    assert len(expected)==36 and not expected.duplicated(['group','policy','teacher']).any()
    expected = expected.set_index(['group','policy','teacher'])
    expected_utility = frame(INPUT/'matched_immediate_utility.csv').set_index(['group','policy'])
    populations, models, histories, identities, training = {}, {}, {}, [], []
    ref_keys = None
    for arm, folder in ARMS.items():
        manifest = read(track(folder/'final_validation.json'))
        assert manifest['status'] in ('COMPLETE','COMPLETE_VALIDATED')
        assert manifest.get('rounds',manifest.get('completed_rounds'))==500
        assert manifest['optimizer_updates']==500000 and manifest['presentations']==32000000
        checkpoint = read(track(folder/'checkpoints/current.json'))
        track(folder/'checkpoints'/checkpoint['file'], checkpoint['sha256'])
        f = 'frozen_experiment_contract.json' if arm=='18D' else 'approved_contract.json'
        contract = read(track(folder/f))
        spec = contract.get('specification', contract)
        identities.append(dict(policy=arm, identity=manifest.get('identity',manifest.get('scientific_fingerprint')),
                               checkpoint_sha256=checkpoint['sha256'], parameters={'18D':11273,'36D':13577,'54D':15881}[arm],
                               seed=spec.get('seed',spec.get('intended_campaign_seed')), clients=spec['clients'], rounds=500, updates=500000, presentations=32000000,
                               privacy=spec['privacy'], batch_size=spec['batch_size'], learning_rate=spec['learning_rate']))
        # Bind source code fingerprints without importing/executing learners.
        for path,h in {**spec.get('execution_source_hashes',{}),**contract.get('execution_source_hashes',{})}.items():
            if path.startswith(('src/','scripts/')): track(ROOT/path,h)
        responses = frame(folder/'response_distributions.csv')
        with np.load(folder/'development_outputs.npz',allow_pickle=False) as a:
            models[arm] = {k:a[k].copy() for k in ('logits','masks')}
            models[arm]['p'] = a['probabilities'].copy()
        model=models[arm]
        lp=masked_log_softmax(model['logits'],model['masks']);model['lp']=lp
        np.testing.assert_allclose(np.exp(lp),model['p'],rtol=0,atol=TOL)
        assert model['masks'].shape==(7384,9)
        populations[arm]={}
        for group in GROUPS:
            r=responses[responses.group==group].copy()
            if arm=='18D': r=r.sort_values('context')
            r=r.reset_index(drop=True)
            ts=pd.to_datetime(r['timestamp' if arm=='18D' else 'timestamp_utc'],utc=True)
            origins=r.origin.to_numpy()
            keys=list(zip(ts.astype(str),origins))
            assert len(r)==7384 and len(set(keys))==7384
            if ref_keys is None: ref_keys=keys
            assert keys==ref_keys
            p=r[[f'predicted_{i}' for i in range(9)]].to_numpy()
            q=r[[f'empirical_{i}' for i in range(9)]].to_numpy()
            np.testing.assert_allclose(p,model['p'],rtol=0,atol=TOL)
            np.testing.assert_allclose(r[[f'response_count_{i}' for i in range(9)]].to_numpy()/r.responses.to_numpy()[:,None],q,rtol=0,atol=TOL)
            assert (q[~model['masks']]==0).all()
            def col(a,b): return r[a if arm=='18D' else b].to_numpy()
            populations[arm][group]=dict(q=q, times=ts, origins=origins,
                expected=col('policy_expected_u1','policy_expected_immediate_u1'),
                greedy=col('policy_greedy_u1','policy_greedy_immediate_u1'),
                target=col('teacher_mean_u1','teacher_target_u1'),
                firsthop=col('teacher_mean_u1','teacher_firsthop_u1'),
                target_expected=col('policy_expected_u1','policy_expected_target_opportunity_u1'),
                target_greedy=col('policy_greedy_u1','policy_greedy_target_opportunity_u1'))
        for field in ('q','expected','greedy','target','firsthop','target_expected','target_greedy'):
            weighted=sum(w*populations[arm][g][field] for w,g in zip((.5,.25,.25),GROUPS[:3]))
            np.testing.assert_allclose(weighted,populations[arm]['MIXED'][field],rtol=0,atol=TOL)
        h=frame(track(folder/'training_history.csv'));histories[arm]=h
        assert len(h)==500 and np.array_equal(h['round'],np.arange(1,501))
        assert (h.participants==1000).all() and h.optimizer_updates.iloc[-1]==500000
        late=h.tail(50)
        training.append(dict(policy=arm, rounds=500, first_ce=h.mean_local_ce.iloc[0],final_ce=h.mean_local_ce.iloc[-1],
            late50_mean_ce=late.mean_local_ce.mean(),late50_sd_ce=late.mean_local_ce.std(ddof=0),
            late50_slope=np.polyfit(np.arange(50),late.mean_local_ce,1)[0],
            final_client_ce_sd=h.std_local_ce.iloc[-1], late50_mean_client_ce_sd=late.std_local_ce.mean()))
        if arm!='18D': track(folder/'late_round_stability.json')
    for arm in ARMS:
        np.testing.assert_array_equal(models['18D']['masks'],models[arm]['masks'])
    dates=populations['18D']['MIXED']['times']
    assert set(dates.dt.tz_convert('America/New_York').dt.month)=={2}
    assert dates.min()==pd.Timestamp('2026-02-16T05:00:00Z')
    distribution,confusion,utility,gaps,reconcile=[],[],[],[],[]
    paired,daily=[],[]
    percontext={}
    for group in GROUPS:
        for teacher,policy in itertools.product(ARMS,repeat=2):
            q=populations[teacher][group]['q'];m=models[policy]
            values=distribution_metrics(q,m['lp'],m['masks'])
            stats=summarize(q,m['lp'],m['masks'])
            cls,cm=classification(q,m['p']);stats.update(cls)
            old=expected.loc[(group,policy,teacher)]
            errors=[]
            for key,val in stats.items():
                if key in old.index:
                    np.testing.assert_allclose(val,old[key],atol=TOL,rtol=0);errors.append(abs(val-old[key]))
            distribution.append(dict(group=group,policy=policy,teacher=teacher,**stats))
            reconcile.append(dict(group=group,policy=policy,teacher=teacher,metrics_checked=len(errors),max_absolute_error=max(errors),status='PASS'))
            confusion.extend(dict(group=group,policy=policy,teacher=teacher,actual_action=a,predicted_action=b,context_mass=cm[a,b]) for a in range(9) for b in range(9))
            percontext[(group,teacher,policy)]=values['kl_q_p']
        for policy in ARMS:
            r=populations[policy][group];old=expected_utility.loc[(group,policy)]
            for k in ('expected','greedy'):
                np.testing.assert_allclose(r[k].mean(),old[f'{k}_immediate_u1'],rtol=0,atol=TOL)
            utility.append(dict(group=group,policy=policy,contexts=7384,expected_immediate_u1=r['expected'].mean(),greedy_immediate_u1=r['greedy'].mean()))
            gap=teacher_gap(r['target'],r['firsthop'])
            gaps.append(dict(group=group,policy=policy,contexts=7384,teacher_target_u1=r['target'].mean(),teacher_firsthop_u1=r['firsthop'].mean(),
                target_minus_firsthop_u1=gap.mean(),negative_gap_contexts=int((gap < -TOL).sum()),
                policy_expected_target_opportunity_u1=r['target_expected'].mean(),policy_greedy_target_opportunity_u1=r['target_greedy'].mean()))
        for before,after in PAIRS:
            r=populations[before][group]
            measures=[(f'{kind}_immediate_u1','NONE',r[kind],populations[after][group][kind]) for kind in ('expected','greedy')]
            measures += [('kl_q_p',teacher,percontext[(group,teacher,before)],percontext[(group,teacher,after)]) for teacher in ARMS]
            for metric,teacher,a,b in measures:
                s,d=paired_days(a,b,r['times'],r['origins'])
                identity=dict(group=group,before=before,after=after,metric=metric,teacher=teacher)
                paired.append(dict(**identity,**s))
                daily.extend(dict(**identity,**row) for row in d.to_dict('records'))
    old=frame(INPUT/'preserved_18d_36d_findings.csv').set_index('group')
    for g in GROUPS:
        for kind in ('expected','greedy'):
            delta=populations['36D'][g][kind].mean()-populations['18D'][g][kind].mean()
            np.testing.assert_allclose(delta,old.loc[g,f'{kind}_delta'],atol=TOL,rtol=0)
    tables={}
    for name,rows in [('matched_distribution_metrics',distribution),('matched_immediate_utility',utility),('teacher_opportunity_gap',gaps),
                      ('metric_reconciliation',reconcile),('matched_confusion',confusion),('paired_difference_summary',paired),('paired_daily_differences',daily),('experiment_identity',identities)]:
        tables[name]=save_table(name+'.csv',rows)
    previous=BASE/'recording_18_18d_36d_matched_comparison_v1/training_diagnostics.csv'
    td=frame(track(previous))
    for row in training:
        arm=row['policy']
        if arm!='54D':
            oldrow=td.iloc[0 if arm=='18D' else 1]
            row.update(late50_mean_max_gradient=oldrow.late50_mean_max_gradient,
                       maximum_gradient_scope='ALL_500_ROUNDS',maximum_gradient=oldrow.maximum_observed_gradient)
        else:
            oldrow=read(ARMS[arm]/'late_round_stability.json')
            row.update(late50_mean_max_gradient=oldrow['mean_maximum_client_gradient'],
                       maximum_gradient_scope='ROUNDS_451_500_ONLY',maximum_gradient=oldrow['maximum_client_gradient'])
    tables['training_diagnostics']=save_table('training_diagnostics.csv',training)
    save_table('raw_training_curves.csv',pd.concat([h[['round','mean_local_ce','std_local_ce']].assign(policy=a) for a,h in histories.items()],ignore_index=True))
    # Metadata-only availability check, not a selected travel-time model or a rollout.
    bundle=BASE/'recording_16_standalone_study/action_support_v1/activation_v1'
    bm=read(track(bundle/'bundle_manifest.json'))
    track(bundle/'approved_contract.json')
    with np.load(track(bundle/'fixed_inputs_source_verified.npz'),allow_pickle=False) as z:
        tt=pd.DatetimeIndex(pd.to_datetime(z['times'].astype(str),utc=True))
        cc=pd.DatetimeIndex(pd.to_datetime(z['observation_cutoffs'].astype(str),utc=True))
        stats=z['statistics'];assert (cc<=tt).all()
        local=tt.tz_convert('America/New_York')
        assert set(local.month)=={1,2}  # March1 UTC boundary is still February28 NYC.
        unique=pd.DatetimeIndex(dates.unique());avail=[]
        for minutes in (0,30,60,90):
            present=unique+pd.Timedelta(minutes=minutes)
            idx=tt.get_indexer(present);ok=idx>=0
            avail.append(dict(elapsed_minutes=minutes,decision_times=len(unique),available_times=int(ok.sum()),missing_times=int((~ok).sum()),
                available_grid_pairs=int(np.isfinite(stats[idx[ok]]).all(2).sum()),total_grid_pairs=int(ok.sum()*142)))
    save_table('future_price_availability.csv',avail)
    norm=BASE/'recording_17_eq19_routing_v1/normalization_bounds.json';track(norm)
    for f in ('src/routing_study/distribution_validation.py','src/routing_study/matched_routing.py'):
        track(ROOT/f)
    write_json(OUT/'causal_source_availability.json',dict(bundle_rows=len(tt),grids=142,
        first_utc=tt.min().isoformat(),last_utc=tt.max().isoformat(),first_local=local.min().isoformat(),last_local=local.max().isoformat(),
        cutoff_never_after_snapshot=True,window_minutes=bm['window_minutes'],statistic=bm['statistic'],
        availability_offsets_minutes='0/30/60/90 are timestamp-coverage diagnostics ONLY; no edge duration approved',
        future_prices_not_available_to_current_decision=True,source_latency='Assumed completed-trip availability; not verified operational publication latency'))
    make_figures(tables,histories)
    write_json(OUT/'provenance.json',dict(version='RECORDING18_THREE_HOP_READONLY_CONSOLIDATION_V1',
        source_hashes=sources,source_package=str(INPUT.relative_to(ROOT)),
        analysis_script='scripts/consolidate_recording18_threehop.py',analysis_script_sha256=sha(Path(__file__)),
        numerical_tolerance_absolute=TOL,aggregation='Equal public contexts; mixed preferences 0.5/0.25/0.25',
        temporal_description='NY calendar-day means, empirical quartiles/range/SD; no confidence interval, p value or resampling',
        training=False,inference=False,rollouts=False,new_labels=False,protected_data_access=False,
        preservation_scope='All consumed artifacts, three final checkpoints, referenced execution code; no replay of campaign tests or validation'))
    changed=[p for p,h in sources.items() if sha(ROOT/p)!=h]
    assert not changed
    write_json(OUT/'calculation_validation.json',dict(status='PASS',source_hashes_verified=len(sources),
        checkpoint_hashes_verified=3,matched_comparisons=36,utility_rows=12,teacher_gap_rows=12,
        contexts_per_comparison=7384,days=13,contexts_per_day=568,common_action_mask=True,
        numerical_reconciliation_max_error=max(r['max_absolute_error'] for r in reconcile),
        paired_summaries=len(paired),day_summaries=len(daily),source_preservation=True,
        previous_18d_36d_findings_preserved=True,campaign_validation_repeated=False))
    print(json.dumps(read(OUT/'calculation_validation.json')))


def make_figures(tables,histories):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    colors=['#166a96','#df8b20','#7b4b91']
    def finish(fig,name):
        fig.savefig(OUT/'figures'/f'{name}.png',dpi=180,bbox_inches='tight')
        plt.close(fig)
    d=tables['matched_distribution_metrics']
    fig,axes=plt.subplots(2,2,figsize=(10,8),layout='constrained')
    for g,ax in zip(GROUPS,axes.flat):
        values=d[d.group==g].pivot(index='policy',columns='teacher',values='kl_q_p').loc[list(ARMS),list(ARMS)].to_numpy()
        im=ax.imshow(values,vmin=d.kl_q_p.min(),vmax=d.kl_q_p.max(),cmap='YlGnBu')
        for i,j in itertools.product(range(3),repeat=2):
            ax.text(j,i,f'{values[i,j]:.4f}',ha='center',va='center',color='white' if values[i,j]>1.75 else 'black')
        ax.set(xticks=range(3),xticklabels=list(ARMS),yticks=range(3),yticklabels=list(ARMS),xlabel='Fixed teacher',ylabel='Policy',title=g)
    fig.colorbar(im,ax=axes,label='KL(q || p), nats — lower is better',shrink=.8)
    fig.suptitle('All 36 matched distribution comparisons · 7,384 contexts each')
    finish(fig,'matched_kl')
    fig,axes=plt.subplots(1,2,figsize=(11,4.5),layout='constrained')
    u=tables['matched_immediate_utility']
    for ax,metric,title in zip(axes,('expected_immediate_u1','greedy_immediate_u1'),('Policy-expected immediate U1','Policy-greedy immediate U1')):
        for a,c in zip(ARMS,colors):
            vals=u[u.policy==a].set_index('group').loc[list(GROUPS),metric]
            ax.plot(GROUPS,vals,'o-',label=a,color=c)
        ax.set(title=title,ylabel='Modeled U1 (probability scale)',ylim=(.48,1));ax.grid(alpha=.2);ax.legend()
    finish(fig,'immediate_utility')
    g=tables['teacher_opportunity_gap'];fig,axes=plt.subplots(2,2,figsize=(10,7),layout='constrained')
    for group,ax in zip(GROUPS,axes.flat):
        r=g[g.group==group].set_index('policy').loc[list(ARMS)]
        ax.plot(list(ARMS),r.teacher_target_u1,'o-',label='Native teacher destination',color='#166a96')
        ax.plot(list(ARMS),r.teacher_firsthop_u1,'s--',label='Same teacher: first hop',color='#b6572a')
        ax.set(title=group,ylabel='Modeled U1',ylim=(.65,1.02));ax.grid(alpha=.2)
    axes[0,0].legend(fontsize=8);fig.suptitle('Static destination opportunity is not first-hop achievement')
    finish(fig,'teacher_horizon_gap')
    fig,axes=plt.subplots(1,2,figsize=(11,4.5),layout='constrained')
    for a,c in zip(ARMS,colors):
        h=histories[a]
        axes[0].plot(h['round'],h.mean_local_ce,label=a,color=c,lw=1)
        axes[1].plot(h['round'],h.std_local_ce,label=a,color=c,lw=1)
    axes[0].set(ylabel='Mean client-local Eq. (19) CE (nats)',title='Raw loss: no smoothing')
    axes[1].set(ylabel='Across-client CE SD (nats)',title='Client heterogeneity')
    for ax in axes:ax.set_xlabel('Actual FedAvg round');ax.legend();ax.grid(alpha=.2)
    finish(fig,'raw_learning_curves')
    p=tables['paired_daily_differences'];fig,axes=plt.subplots(1,2,figsize=(11,4.5),layout='constrained')
    for ax,metric in zip(axes,('expected_immediate_u1','greedy_immediate_u1')):
        for (before,after),c in zip(PAIRS,colors):
            r=p[(p.group=='MIXED')&(p.metric==metric)&(p.before==before)&(p.after==after)]
            ax.plot(pd.to_datetime(r.local_day).dt.day,r.delta,'o-',label=f'{after} minus {before}',color=c)
        ax.axhline(0,color='black',lw=.8);ax.set(xlabel='February local calendar day',ylabel='Paired mean U1 difference',title=metric.replace('_',' '))
        ax.legend(fontsize=8);ax.grid(alpha=.2)
    fig.suptitle('Descriptive temporal variation · one trained seed per arm')
    finish(fig,'paired_daily_utility')


if __name__=='__main__':
    main()
