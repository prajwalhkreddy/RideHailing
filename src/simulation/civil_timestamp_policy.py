"""Approved source-only invalid civil-time exclusions; never repair instants."""
import pandas as pd
import numpy as np
VERSION='AUDITED_INVALID_CIVIL_TIMESTAMP_EXCLUSION_V1'
ZONE='America/New_York'
FIELDS=('tpep_pickup_datetime','tpep_dropoff_datetime')

def convert(values,field):
    result=pd.Series(pd.NaT,index=values.index,dtype='datetime64[ns, UTC]');errors={}
    def batch(v):
        dates=pd.to_datetime(v)
        if dates.isna().any():raise ValueError('Missing source timestamp')
        return dates.dt.tz_localize(ZONE,ambiguous='raise',nonexistent='raise').dt.tz_convert('UTC') if dates.dt.tz is None else dates.dt.tz_convert('UTC')
    try:return batch(values),errors
    except (ValueError,TypeError):pass
    # Partition failed batches by original date; valid days remain vectorized.
    groups={}
    for i,v in values.items():groups.setdefault(str(v)[:10],[]).append(i)
    for ids in groups.values():
        try:result.loc[ids]=batch(values.loc[ids]);continue
        except (ValueError,TypeError):pass
        for i in ids:
            try:
                t=pd.Timestamp(values.loc[i])
                if pd.isna(t):raise ValueError('Missing source timestamp')
                result.loc[i]=t.tz_localize(ZONE,ambiguous='raise',nonexistent='raise').tz_convert('UTC') if t.tz is None else t.tz_convert('UTC')
            except (ValueError,TypeError) as e:
                text=str(e).lower();kind='NONEXISTENT' if 'nonexistent' in text else 'AMBIGUOUS' if 'ambiguous' in text or 'infer dst' in text else 'UNRESOLVED'
                errors[i]=kind+'_'+('PICKUP' if field==FIELDS[0] else 'DROPOFF')+'_CIVIL_TIME'
    return result,errors

def filter_source(frame):
    f=frame.copy().reset_index(drop=True);errors={};audit=[]
    for name in FIELDS:
        f[name],bad=convert(f[name],name)
        for i,reason in bad.items():errors.setdefault(i,[]).append((name,reason))
    for i,issues in sorted(errors.items()):
        row=frame.iloc[i];month=float(row.source_file_month);position=float(row.source_prepared_row)
        if not np.isfinite([month,position]).all() or month!=int(month) or position!=int(position):raise ValueError('Invalid exclusion source identity')
        audit.append(dict(source_trip_id=int(month)*10**12+int(position),source_file_month=int(month),source_prepared_row=int(position),original_pickup=str(row[FIELDS[0]]),original_dropoff=str(row[FIELDS[1]]),timezone=ZONE,affected_fields=[x[0] for x in issues],exclusion_reasons=[x[1] for x in issues],temporal_policy=VERSION))
    return f.drop(index=list(errors)).reset_index(drop=True),audit
