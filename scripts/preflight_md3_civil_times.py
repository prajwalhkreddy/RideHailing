"""Timestamp-only approved-window preflight, without simulation or evaluation reads."""
from pathlib import Path
import sys,json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pandas as pd
from src.simulation.historical_request_replay import SOURCE
from src.simulation.civil_timestamp_policy import filter_source,VERSION
from src.simulation.continuation_storage import file_hash,atomic_json
OUT=Path('results_v2/pricing_dqn/2026-11-26_md3_episode03_ep50_continuation/civil_time_policy')
def main():
 OUT.mkdir(exist_ok=True)
 cols=['tpep_pickup_datetime','tpep_dropoff_datetime','source_file_month','source_prepared_row']
 f=pd.read_parquet(SOURCE,columns=cols,filters=[[('tpep_pickup_datetime','>=',pd.Timestamp('2026-03-01')),('tpep_pickup_datetime','<',pd.Timestamp('2026-03-06'))],[('tpep_pickup_datetime','>=',pd.Timestamp('2026-03-07 02:00')),('tpep_pickup_datetime','<',pd.Timestamp('2026-03-12 17:00'))]])
 valid,audit=filter_source(f)
 schedule=pd.read_csv(OUT.parent/'episode_schedule.csv');events=[];fingerprint=file_hash(SOURCE)
 for row in audit:
  pickup=pd.Timestamp(row['original_pickup']);matches=[]
  for ep in schedule.itertuples():
   for k in range(16):
    seq=(ep.episode-1)*16+k
    if seq<292:continue
    a=pd.Timestamp(ep.utc_start)+pd.Timedelta(minutes=k*30);b=a+pd.Timedelta(minutes=30)
    lo=a.tz_convert('America/New_York').tz_localize(None);hi=b.tz_convert('America/New_York').tz_localize(None)
    if lo<=pickup<hi:matches.append((ep.episode,k+1,seq))
  row.update(source_dataset=str(SOURCE),source_sha256=fingerprint,remaining_exposure_count=len(matches))
  for ep,slot,seq in matches:events.append(dict(row,episode=ep,slot=slot,exposure_sequence=seq))
 assert all(x['remaining_exposure_count']>0 for x in audit)
 atomic_json(OUT/'unique_invalid_sources.json',audit);atomic_json(OUT/'excluded_exposures.json',events)
 atomic_json(OUT/'policy_manifest.json',dict(version=VERSION,source_dataset=str(SOURCE),source_sha256=fingerprint,unique_source_rows_scanned=len(f),unique_invalid_source_records=len(audit),invalid_exposures=len(events),unique_valid_timestamp_rows=len(valid),affected_windows=sorted(set(x['episode'] for x in events)),reason_counts={k:sum(k in x['exclusion_reasons'] for x in audit) for k in sorted({v for x in audit for v in x['exclusion_reasons']})},eligibility_precedence='invalid civil timestamp first; existing numeric/duration exclusions only among resolved rows',approved_by='Explicit user decision 2026-11-27',source_intervals_local=['2026-03-01 00:00 to 2026-03-06 00:00','2026-03-07 02:00 to 2026-03-12 17:00'],reserved_evaluation_read=False))
 print(json.dumps(dict(scanned=len(f),unique_invalid=len(audit),excluded_exposures=len(events))))
if __name__=='__main__':main()
