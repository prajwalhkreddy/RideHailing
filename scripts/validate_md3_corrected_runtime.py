"""Four-slot, zero-update matched sampler acceptance. Never a training runner."""
import os
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
import sys, json, copy, gc, tempfile, time, traceback
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from scripts.validate_distance_pricing import setup, CAL
from scripts.run_distance_two_episode import digest
from scripts.run_full_od_development import initialize_experiment_rng, hash_value
from src.pricing.distance_pricing import (DistanceSensitivity, SENSITIVITY_ARTIFACT,
    sensitivity_identity, sha, masks, ceiling, category)
from src.simulation.distance_pricing_runtime import DistancePricingRuntime
from src.simulation.distance_pricing_checkpoint import save, load, boundary, SOURCES
from src.routing.online_provenance import OnlineHierarchy, VERSION, validate
from src.simulation.information_cutoff import validate_manifest

OUT = Path('results_v2/passenger_sensitivity/md3_corrected_runtime_acceptance')
START = pd.Timestamp('2026-03-12T04:00Z')
END = START + pd.Timedelta(hours=2)

def native(x):
    if isinstance(x, dict): return {str(k): native(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)): return [native(v) for v in x]
    if isinstance(x, np.ndarray): return native(x.tolist())
    if isinstance(x, np.generic): return native(x.item())
    return x

def write(name, value):
    (OUT/name).write_text(json.dumps(native(value), indent=2, allow_nan=False)+'\n')

def historical_control(s):
    """Reconstruct the verified old empty-cluster behavior; keep ordered pools/RNG."""
    s.pools = {k:v for k,v in s.pools.items() if '_G' not in k[1]}
    s.VERSION = 'JAN_FEB_OBSERVED_TRIP_DISTANCE_EMPIRICAL_V1'
    s.calibration_hash = sha(s.path)
    return s

def expected_pool(s, row):
    c = category(row['L']); T = row['T_group']; code = int(row['weather_code'])
    cluster = s.mapping.get((code,T),{}).get('time_specific_weather_group','')
    if row['L'] < 1.5 or c == 6:
        sid, _, _ = s.fallback.select(code, pd.Timestamp(row['slot']).tz_convert('America/New_York').tz_localize(None))
        return cluster, sid, 'OUTSIDE_DISTANCE_SUPPORT', np.asarray(s.fallback.calibration['conditions'][sid]['values'])
    choices = ([cluster] if cluster else []) + (['RAW_'+str(code)] if T=='T1' else []) + [T+'_POOLED','DISTANCE_POOLED']
    for sid in choices:
        pool = s.pools.get((c,sid), [])
        if len(pool)>=5000:
            reason = 'QUALIFIED_CLUSTER' if sid==cluster else ('SPARSE_CLUSTER' if cluster and (c,cluster) in s.pools else 'NO_CLUSTER_IN_ARM')
            return cluster, f'{c}:{sid}', reason, pool
    raise AssertionError('No eligible pool')

def validate_rows(s, rows):
    action_masks=masks()
    for r in rows:
        cluster, sid, reason, pool = expected_pool(s,r)
        assert sid == r['sensitivity_condition'], ('wrong pool', sid, r['sensitivity_condition'])
        assert np.isfinite(r['epsilon']) and r['epsilon']>0 and r['epsilon'] in pool
        assert r['sensitivity_version']==s.VERSION
        assert r['sensitivity_hash']==(s.calibration_hash if r['calibration_distance_supported'] else s.fallback.calibration_hash)
        assert np.isclose(r['P_offer'], r['factor']*r['P_base'], rtol=0, atol=1e-10)
        raw=r['P_base']+(r['P_base']/r['epsilon'])*((r['L']-s.contract['L_base'])/s.contract['L_base'])
        c=category(r['L']); bounded=max(raw,[.01,.01,.01,.01,.01,2.9][c]) if c<6 else raw
        assert r['P_raw']==raw and r['P_max']==bounded
        assert r['accepted']==(r['P_offer']<=bounded)
        if r['selected_action'] is not None:
            assert action_masks[r['distance_category'],r['selected_action']]
        assigned = r['dispatch_outcome']=='ACCEPTED_AND_ASSIGNED'
        assert assigned == (r['accepted'] and r['eligible_candidate_count']>0)
        assert r['reward_contribution']==(r['P_offer'] if assigned else 0.)
        assert START<=pd.Timestamp(r['slot'])<END
        r['expected_cluster']=cluster; r['expected_pool']=sid; r['pool_selection_reason']=reason

def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT/'configuration.json').exists(): raise FileExistsError('Preserve prior attempt; no automatic rerun')
    inputs, info, decision = setup()
    c=json.loads(Path('results_v2/pricing_dqn/2026-11-20_multi_episode_orchestration/routing_initialization.json').read_text())
    c.update(version=VERSION, experiment_start=str(START), experience_end_exclusive=str(END),
             activation='Fresh four-slot corrected-sampler acceptance; all updates disabled')
    c['source_sha256']={p:sha(p) for p in c['source_sha256']}
    validate(c); write('routing_initialization.json',c)
    info['artifacts']['routing']=dict(kind='FRESH_ONLINE',path=str((OUT/'routing_initialization.json').resolve()),sha256=sha(OUT/'routing_initialization.json'),methodology_version=VERSION)
    validate_manifest(info); write('information_contract.json',info)
    artifact=json.loads(SENSITIVITY_ARTIFACT.read_text())
    assert len(artifact['pools'])==105
    restored={k:v for k,v in artifact['pools'].items() if '_G' in k}
    assert len(restored)==11 and sum(k.endswith(':T1_G1') and v['N']>=5000 for k,v in restored.items())==5
    write('configuration.json',dict(start_utc=str(START),end_exclusive_utc=str(END),local_interval='2026-03-12 00:00–02:00 America/New_York',slots=4,
        selection_criterion='Reuse March12 acceptance window: T1 codes 1/3 exercise restored T1_G1; selected before arm outcomes',
        weather=inputs['realized_weather'],fleet=5000,EV=500,seed=42,primary_sampler_seed=43,fallback_sampler_seed=43,
        pricing_updates=0,routing_updates=0,privacy='NONPRIVATE',routing='FRESH_UNTRAINED_GLOBAL',pricing_architecture=[18,64,64,7],
        action_masks=masks(),sensitivity=sensitivity_identity(),restored_pools=11,total_pools=105,support_rule=5000,
        protected_period_access=False,weather_availability='ASSUMED_120_MINUTE_PERSISTENCE',
        limitation='Development-informed methodology; realized weather conditions sensitivity. No operational availability or causal performance claim.',
        rng_ownership='Primary and distance fallback own independent PCG64(seed43); global and DQN seed42. Same seed is not paired epsilon across different pools.',
        sources={p:sha(p) for p in SOURCES+[__file__]},calibration_sources={str(SENSITIVITY_ARTIFACT):sha(SENSITIVITY_ARTIFACT),artifact['source_path']:artifact['source_sha256']} if 'source_path' in artifact else {str(SENSITIVITY_ARTIFACT):sha(SENSITIVITY_ARTIFACT)}))
    return inputs,info,decision,c

def make(env, historical=False):
    inputs,info,decision,c=env
    initialize_experiment_rng(42)
    r=DistancePricingRuntime(start=START,routing_checkpoint=info['artifacts']['routing']['path'],research_routing=True,
        information_contract=info,seed=42,utc_inputs=copy.deepcopy(inputs),od_support=json.loads(Path(info['artifacts']['od_support']['path']).read_text()),
        sensitivity_contract=CAL,fallback_contract={'version':'VALID_UNSEEN_OD_REFERENCE_PRICE_V1','factor':1.},ev_share=.1,
        driver_hierarchy=OnlineHierarchy(c,updates_enabled=False),decision_weather=copy.deepcopy(decision))
    if historical: historical_control(r.provider)
    return r

def step(r):
    began=time.perf_counter(); rows=r.run_slot(); boundary(r)
    validate_rows(r.provider, rows)
    # Audit enrichment is analysis-only and not part of the runtime checkpoint.
    assert r.learner.training_steps==0 and not r.engine.driver_hierarchy._locals
    assert r.engine.driver_hierarchy.global_version==0
    assert len(r.engine.fleet.vehicles)==5000 and sum(v.is_ev for v in r.engine.fleet.vehicles)==500
    assert all(np.isfinite(v.energy_level) and 0<=v.energy_level<=r.engine.energy.battery_capacity_kwh for v in r.engine.fleet.vehicles)
    assert np.isclose(sum(x['reward_contribution'] for x in rows),r.system_revenue,rtol=1e-12,atol=1e-8)
    assert all(np.isfinite(s).all() and np.isclose(s[3:12].sum(),1,atol=1e-6) and (s[3:12]>=0).all() for s in r.states.values())
    assert r.engine.timestamp==START+pd.Timedelta(minutes=30*r.slots)
    return rows,dict(slot=r.slots,requests=len(rows),accepted=sum(x['accepted'] for x in rows),assigned=sum(x['dispatch_outcome']=='ACCEPTED_AND_ASSIGNED' for x in rows),
        revenue=r.system_revenue,supported_reward=r.environment_reward,fallback_reward=r.system_revenue-r.environment_reward,
        replay=len(r.learner.replay),charging_events=len(r.engine.charging_events),pricing_updates=0,routing_updates=0,seconds=time.perf_counter()-began)

def summaries(r,arm):
    a=pd.DataFrame(r.audit)
    # Enrich audit independently; r.run_slot returns rows also retained by runtime.
    validate_rows(r.provider,a.to_dict('records'))
    a['expected_cluster']=[expected_pool(r.provider,x)[0] for x in a.to_dict('records')]
    a['pool_selection_reason']=[expected_pool(r.provider,x)[2] for x in a.to_dict('records')]
    a.groupby(['distance_category','weather_code','T_group','expected_cluster','sensitivity_condition','fallback_level','pool_selection_reason'],dropna=False).size().rename('N').to_csv(OUT/f'{arm}_pool_selection.csv')
    a.groupby(['fallback_level','is_fallback'],dropna=False).size().rename('N').to_csv(OUT/f'{arm}_fallback_summary.csv')
    comparisons=[]
    for (cat,sid),g in a.groupby(['distance_category','sensitivity_condition']):
        row=g.iloc[0].to_dict(); pool=np.asarray(expected_pool(r.provider,row)[3]); mean=pool.mean(); sd=pool.std()
        if not row['calibration_distance_supported']:
            p=r.provider.fallback.calibration['conditions'][sid]; w=np.asarray(p['probabilities']);mean=np.dot(pool,w);sd=np.sqrt(np.dot((pool-mean)**2,w))
        comparisons.append(dict(category=cat,pool=sid,N=len(g),empirical_mean=mean,empirical_SD=sd,generated_mean=g.epsilon.mean(),generated_SD=g.epsilon.std(ddof=0),mean_ceiling=g.P_max.mean(),mean_raw=g.P_raw.mean()))
    pd.DataFrame(comparisons).to_csv(OUT/f'{arm}_distribution_comparison.csv',index=False)
    pd.DataFrame(r.demand_audit).to_csv(OUT/f'{arm}_request_reconciliation.csv',index=False)
    return dict(requests=len(a),accepted=int(a.accepted.sum()),rejected=int((~a.accepted).sum()),assigned=int(a.dispatch_outcome.eq('ACCEPTED_AND_ASSIGNED').sum()),revenue=float(a.reward_contribution.sum()),epsilon_mean=float(a.epsilon.mean()),epsilon_SD=float(a.epsilon.std(ddof=0)),mean_ceiling=float(a.P_max.mean()),selected_pools=a.fallback_level.value_counts().to_dict(),floor_changes=int(a.acceptance_changed_by_floor.sum()))

def main():
    env=prepare(); metrics=[]; comparisons={}; check={}; populations={}; initial={}
    with tempfile.TemporaryDirectory(prefix='md3_cluster_acceptance_') as tmp:
        for arm in ['corrected','historical','repeat']:
            r=make(env,historical=arm=='historical'); initial[arm]=digest(r)
            check[arm]=[]; populations[arm]=[]
            for i in range(4):
                rows,m=step(r); check[arm].append(digest(r)); populations[arm].append(r.demand_audit[-1])
                if arm!='repeat': metrics.append(dict(arm=arm,**m))
                if arm=='corrected' and i==1: save(r,Path(tmp)/'checkpoint')
                if arm=='repeat': assert check[arm][-1]==check['corrected'][i], ('repeat mismatch',i+1)
                pd.DataFrame(metrics).to_csv(OUT/'slot_metrics.csv',index=False)
                print(json.dumps(dict(arm=arm,slot=i+1,requests=m['requests'],seconds=round(m['seconds'],2))),flush=True)
            if arm!='repeat': comparisons[arm]=summaries(r,arm)
            del r;gc.collect()
        assert initial['corrected']==initial['historical']==initial['repeat'],'Unmatched initialization'
        assert populations['corrected']==populations['historical']==populations['repeat'],'Unmatched request populations'
        r=load(Path(tmp)/'checkpoint');assert digest(r)==check['corrected'][1], 'Restored slot2 mismatch'
        assert r.provider.calibration_hash==sensitivity_identity()['artifact_sha256']
        for i in range(2,4):
            step(r);assert digest(r)==check['corrected'][i],('resume mismatch',i+1)
            print('resume matched '+str(i+1),flush=True)
        write('reproducibility.json',dict(status='PASS',independent_repeat=True,checkpoint_resume=True,all_rng_domains=True,initial=initial,slot_digests=check,temporary_checkpoint_removed=True))
    write('matched_arm_comparison.json',comparisons)
    write('validation.json',dict(status='PASS',slots_per_arm=4,optimizer_updates=0,request_populations_equal=True,invariants_passed=True,wrong_pool_draws=0,out_of_support_draws=0,repeat_exact=True,resume_exact=True,historical_artifacts_modified=False))

if __name__=='__main__':
    try: main()
    except Exception:
        OUT.mkdir(parents=True,exist_ok=True)
        write('blocker.json',dict(status='BLOCKED',traceback=traceback.format_exc()))
        raise
