"""Restricted local checkpoints, immutable generations and atomic current pointer."""
import os,json,gzip,hashlib,fcntl
from pathlib import Path
import numpy as np

def encode(x):
 if isinstance(x,np.ndarray):return {'__array__':x.tolist(),'dtype':x.dtype.str}
 if isinstance(x,dict):return {'__dict__':[[encode(k),encode(v)] for k,v in x.items()]}
 if isinstance(x,(list,tuple)):return [encode(q) for q in x]
 if isinstance(x,np.generic):return x.item()
 if x is None or isinstance(x,(int,float,bool,str)):return x
 raise TypeError(type(x).__name__)
def decode(x):
 if isinstance(x,list):return [decode(q) for q in x]
 if isinstance(x,dict):
  if '__array__' in x:return np.asarray(x['__array__'],dtype=x['dtype'])
  if '__dict__' in x:return {decode(k):decode(v) for k,v in x['__dict__']}
 return x

def atomic(path,data):
 path=Path(path);tmp=path.with_suffix(path.suffix+'.tmp')
 with open(tmp,'wb') as f:os.chmod(tmp,0o600);f.write(data);f.flush();os.fsync(f.fileno())
 os.replace(tmp,path)
 fd=os.open(path.parent,os.O_RDONLY)
 try:os.fsync(fd)
 finally:os.close(fd)

def save(directory,identity,state,evidence):
 d=Path(directory);d.mkdir(parents=True,exist_ok=True,mode=0o700)
 step=state['learner']['slot_rounds'];file=d/f'round_{step:04d}.json.gz'
 payload=gzip.compress(json.dumps(encode(dict(identity=identity,state=state,evidence=evidence)),allow_nan=False,separators=(',',':')).encode(),mtime=0)
 if file.exists() and file.read_bytes()!=payload:raise ValueError('Conflicting immutable checkpoint generation')
 atomic(file,payload);receipt=dict(file=file.name,sha256=hashlib.sha256(payload).hexdigest(),round=step,identity=identity)
 atomic(d/'current.json',json.dumps(receipt,sort_keys=True).encode())
 # Only after durable pointer, retain current and previous generation.
 for p in d.glob('round_*.json.gz'):
  if int(p.stem.split('_')[1].split('.')[0])<step-1:p.unlink()
 return receipt

def load(directory,identity):
 d=Path(directory);m=json.loads((d/'current.json').read_text())
 if m['identity']!=identity:raise ValueError('Incompatible checkpoint identity')
 name=m['file']
 if Path(name).name!=name:raise ValueError('Invalid checkpoint path')
 payload=(d/name).read_bytes()
 if hashlib.sha256(payload).hexdigest()!=m['sha256']:raise ValueError('Checkpoint corruption')
 value=decode(json.loads(gzip.decompress(payload)))
 if value['identity']!=identity:raise ValueError('Checkpoint provenance mismatch')
 return value

class Ownership:
 def __init__(self,path):self.path=Path(path);self.file=None
 def __enter__(self):
  self.path.parent.mkdir(parents=True,exist_ok=True);self.file=self.path.open('a+')
  try:fcntl.flock(self.file,fcntl.LOCK_EX|fcntl.LOCK_NB)
  except BlockingIOError:self.file.close();raise RuntimeError('Existing worker owns this run')
  self.file.seek(0);self.file.truncate();self.file.write(str(os.getpid()));self.file.flush();return self
 def __exit__(self,*args):self.file.close()
