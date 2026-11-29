"""Run-owned atomic publication, bounded retention and physical-space guards."""
import json,os,shutil,hashlib,fcntl,warnings
from pathlib import Path
import math
import numpy as np
GIB=1024**3

def json_native(value):
    """Strict numeric reporting conversion; never stringify scientific values."""
    if isinstance(value,np.ndarray):
        if value.dtype.kind not in 'biuf':raise TypeError('Unsupported array dtype: '+str(value.dtype))
        return json_native(value.tolist())
    if isinstance(value,(np.bool_,np.integer,np.floating)):
        native=value.item()
        if isinstance(native,np.generic):raise TypeError('Unsupported NumPy scalar precision')
        return json_native(native)
    if value is None or isinstance(value,(str,bool,int)):return value
    if isinstance(value,float):
        if not math.isfinite(value):raise ValueError('Nonfinite reporting value')
        return value
    if isinstance(value,dict):
        if any(not isinstance(k,str) for k in value):raise TypeError('Reporting keys must be strings')
        return {k:json_native(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [json_native(v) for v in value]
    raise TypeError('Unsupported reporting type: '+type(value).__name__)

def report_json(value):return json.dumps(json_native(value),allow_nan=False)


def atomic_json(path,value):
    path=Path(path);temp=path.with_name('.'+path.name+'.tmp')
    text=report_json(value)
    with temp.open('w') as f:
        f.write(text);f.write('\n');f.flush();os.fsync(f.fileno())
    os.replace(temp,path)
    fd=os.open(path.parent,os.O_RDONLY)
    try:os.fsync(fd)
    finally:os.close(fd)

def size(path):return sum(p.stat().st_size for p in Path(path).rglob('*') if p.is_file() and not p.is_symlink())
def check_space(path,required=0,*,initial=False,allocation=0,free=None):
    free=shutil.disk_usage(path).free if free is None else free
    if allocation>30*GIB:warnings.warn('Experiment exceeds soft 30 GiB target; continuing',RuntimeWarning)
    if free<max(75*GIB if initial else 50*GIB,50*GIB+required):raise RuntimeError('Insufficient physical reserve for next atomic checkpoint')
    return free

def lock(path):
    f=Path(path).open('a+')
    try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:f.close();raise RuntimeError('Another continuation process owns this run')
    return f

def file_hash(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
    return h.hexdigest()

def verify(path):
    path=Path(path);m=json.loads((path/'manifest.json').read_text())
    for name,h in m['components'].items():
        f=(path/name).resolve()
        if not f.is_relative_to(path.resolve()) or file_hash(f)!=h:raise ValueError('Invalid replacement checkpoint')

def publish(runtime,root,writer):
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    index=root/'recovery.json';old=json.loads(index.read_text()) if index.exists() else {}
    # Never silently clear an interrupted writer.
    if list(root.glob('.distance_*')):raise RuntimeError('Interrupted checkpoint staging requires inspection')
    required=max(12*GIB,int(size(root/old['current'])*1.5)) if old else 12*GIB
    check_space(root,required,allocation=size(root))
    name=f'exposure_{runtime.engine.driver_hierarchy.round:04d}'
    target=root/name
    if target.exists():raise FileExistsError('Recovery generation already exists')
    writer(runtime,target);verify(target)
    check_space(root,allocation=size(root))
    cursor=dict(episode=runtime.episode_offset//16+1,slot=runtime.slots,round=runtime.engine.driver_hierarchy.round)
    atomic_json(index,dict(current=name,previous=old.get('current'),cursor=cursor))
    retired=old.get('previous')
    if retired:
        path=(root/retired).resolve()
        if path.parent!=root.resolve() or not retired.startswith('exposure_') or retired in [name,old.get('current')]:raise ValueError('Unsafe generation retirement')
        shutil.rmtree(path)
    return target
