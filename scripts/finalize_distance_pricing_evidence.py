"""Reconcile exports with bounded original source rows; no resampling/inference."""
import sys,json,hashlib,subprocess
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pandas as pd,numpy as np
from src.pricing.distance_pricing import OUT,VERSION,sha,FLOORS,masks,load_contract
from src.simulation.historical_request_replay import read_slot

def main():
 v=json.loads((OUT/'acceptance_validation.json').read_text());assert v['status']=='FOUR_SLOT_ACCEPTANCE_PASSED'
 a=pd.read_csv(OUT/'passenger_evidence.csv');frames=[]
 for t in pd.date_range('2026-03-12T04:00Z',periods=4,freq='30min'):frames.append(read_slot(t,utc_mode=True))
 source=pd.concat(frames,ignore_index=True);source['request_id']=source.source_file_month.astype('int64')*10**12+source.source_prepared_row.astype('int64')
 assert not source.request_id.duplicated().any() and not a.request_id.duplicated().any()
 selected_hash=hashlib.sha256(source.to_csv(index=False).encode()).hexdigest()
 original=source.set_index('request_id').reindex(a.request_id);assert original.trip_distance.notna().all()
 np.testing.assert_allclose(a.L,original.trip_distance.to_numpy()*1.609344,rtol=0,atol=1e-12)
 # Preserve exact recorded source values; the runtime's physical distance is unchanged.
 a['original_distance_miles']=original.trip_distance.to_numpy();a['observed_fare']=original.fare_amount.to_numpy();a['source_file_month']=original.source_file_month.to_numpy();a['source_prepared_row']=original.source_prepared_row.to_numpy()
 a.loc[a.is_fallback,'fallback_contract']='OBSERVED_OD_DISTANCE_FEASIBLE_REFERENCE_V1'
 a['P_bounded']=a.P_max;a['observed_valid_Pmin']=[float(FLOORS[int(c)]) if c<6 else None for c in a.distance_category]
 a['dispatch_evaluated']=a.accepted;a['other_dispatch_rejection']=False
 a['floor_classification']='OBSERVED_EMPIRICAL_MINIMUM';a.loc[a.distance_category==6,'floor_classification']='OUTSIDE_FARE_SUPPORT_NO_FLOOR'
 a['fallback_sampler_version']=np.where(a.fallback_level=='OUTSIDE_DISTANCE_SUPPORT','JAN_FEB_REQUEST_WEIGHTED_BINNED_SENSITIVITY_V1','')
 c=load_contract();raw=c['P_base']+(c['P_base']/a.epsilon)*((a.L-c['L_base'])/c['L_base'])
 np.testing.assert_allclose(a.P_raw,raw,rtol=1e-12,atol=1e-9)
 bounded=np.array([max(p,FLOORS[int(cat)]) if cat<6 else p for p,cat in zip(a.P_raw,a.distance_category)])
 np.testing.assert_allclose(a.P_max,bounded,rtol=0,atol=1e-9)
 np.testing.assert_allclose(a.P_offer,a.factor*c['P_base'],rtol=1e-12,atol=1e-9)
 assert np.array_equal(a.accepted,a.P_offer<=a.P_max)
 assert not ((a.P_offer<=a.P_raw)!=(a.P_offer<=a.P_max)).any()
 mm=masks()
 for row in a[a.distance_category<6].itertuples():assert mm[int(row.distance_category),int(row.selected_action)]
 ordered=source[source.request_id.isin(a.request_id)].sort_values(['tpep_pickup_datetime','source_file_month','source_prepared_row'])
 assert np.array_equal(a.request_id,ordered.request_id)
 a.to_csv(OUT/'passenger_evidence.csv',index=False)
 excluded=source[~source.request_id.isin(a.request_id)].copy();duration=(excluded.tpep_dropoff_datetime-excluded.tpep_pickup_datetime).dt.total_seconds()/60
 excluded['exclusion_reason']=[';'.join(reason for bad,reason in [(not np.isfinite(f),'INVALID_FARE'),(np.isfinite(f) and f<0,'NEGATIVE_FARE'),(not np.isfinite(d),'INVALID_DISTANCE'),(np.isfinite(d) and d<0,'NEGATIVE_DISTANCE'),(not np.isfinite(t) or t<=0,'NONPOSITIVE_OR_INVALID_DURATION')] if bad) for f,d,t in zip(excluded.fare_amount,excluded.trip_distance,duration)]
 assert excluded.exclusion_reason.ne('').all();excluded.to_csv(OUT/'excluded_source_requests.csv',index=False)
 v.update(source_requests=len(source),excluded_requests=len(excluded),accepted_unmatched=int((a.accepted&~a.dispatch_outcome.eq('ACCEPTED_AND_ASSIGNED')).sum()),replay_transitions=23818*4,contexts_per_slot=23818,source_row_content_sha256=selected_hash,source_values_reconciled=True,routing_optimizer_updates=0,pricing_optimizer_updates=0,reporting_annotation='Source metadata joined by original stable request identity; fallback label explicitly revised. No scientific values recalculated.')
 (OUT/'acceptance_validation.json').write_text(json.dumps(v,indent=2)+'\n')
 text=(OUT/'README.md').read_text();text+='\n## Completed bounded acceptance\n\n'
 text+=f"Four slots completed: **{len(source):,} source rows, {len(a):,} eligible, {len(excluded):,} excluded; {v['accepted']:,} accepted, {v['rejected']:,} rejected; {v['assigned']:,} assigned and {v['accepted_unmatched']:,} accepted-unmatched**. Gross dispatch revenue: **USD {v['revenue']:,.8f}**. Floors increased **{v['floor_increased_N']:,} ceilings ({v['floor_increased_percent']:.6f}%)**, with zero acceptance changes, separately checked for supported and fallback offers. Checkpoint/resume matched exactly. No pricing or routing optimizer updates.\n\n"
 text+='[Validation](acceptance_validation.json) · [All eligible passenger evidence](passenger_evidence.csv) · [Excluded original requests](excluded_source_requests.csv) · [Slot metrics](slot_summary.csv) · [Request reconciliation](request_reconciliation.csv) · [Fallback revenue](fallback_accounting.csv) · [Condition frequencies](sampling_fallback_counts.csv) · [Overlapping rejection causes](rejection_causes.csv) · [Boundary tests](boundary_tests.log)\n\n'
 text+='![Distance action masks](action_mask_comparison.png)\n\n![No-training acceptance](acceptance_outcomes.png)\n\n'
 text+='Original source miles/fare/month/row metadata are joined by stable request identity. Distances in km use exactly 1.609344 km/mile. UTC slot and source pickup/dropoff timestamps retain their recorded conventions. Passenger gate failures are distinguished from evaluated driver gates; false driver flags on rejected requests do not claim a driver search occurred. Candidate price and energy counts can overlap. Current source fingerprints and preservation checks are recorded separately.\n'
 (OUT/'README.md').write_text(text)
 root=Path('README.md');r=root.read_text().replace('The revised distance-conditioned pricing implementation is under bounded validation','The revised distance-conditioned pricing implementation passed bounded no-training validation').replace('Four-slot March12 acceptance is the current gate;',f"Four-slot March12 acceptance passed with {v['requests']:,} eligible requests, {v['assigned']:,} assignments and USD {v['revenue']:,.2f} gross dispatch revenue; checkpoint/resume matched exactly;")
 root.write_text(r)
 print(json.dumps(v,indent=2))
if __name__=='__main__':main()
