"""Two-slot corrected-calibration no-update paired fixture and one-slot resume."""
import os
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL','2')
import sys,copy,json,gc,time,tempfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pandas as pd
from scripts import validate_md3_corrected_runtime as prior
from src.simulation.diagnostic_capture import DiagnosticCapture,packed,file_hash
from src.simulation.distance_pricing_checkpoint import save,load,SOURCES
from src.pricing.distance_pricing import sha
from src.routing.online_provenance import validate
from src.simulation.information_cutoff import validate_manifest
OUT=Path('results_v2/simulation/corrected_md3_observability_contract/integration_run_003')
def write(name,x):
 p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(packed(x))
def scientific_components(cp,manifest):
 import zipfile,io,h5py,hashlib
 result={}
 for name,h in manifest['components'].items():
  if not name.endswith('.keras'):result[name]=h;continue
  # Archive timestamps/name metadata are not tensor state. Hash every saved tensor,
  # including optimizer tensors; preserve raw container hashes separately.
  values={}
  with zipfile.ZipFile(cp/name) as z:
   with h5py.File(io.BytesIO(z.read('model.weights.h5')),'r') as f:
    def visit(n,obj):
     if isinstance(obj,h5py.Dataset):
      a=obj[()];values[n]=dict(shape=list(a.shape),dtype=str(a.dtype),sha256=hashlib.sha256(a.tobytes()).hexdigest())
    f.visititems(visit)
  result[name]=__import__('hashlib').sha256(packed(values)).hexdigest()
 return result

def main():
 if OUT.exists():raise FileExistsError('Preserve validation attempt; explicit version required')
 OUT.mkdir()
 inputs,info,decision=prior.setup()
 c=json.loads(Path('results_v2/passenger_sensitivity/md3_corrected_runtime_acceptance/routing_initialization.json').read_text())
 c['source_sha256']={p:sha(p) for p in c['source_sha256']};c['activation']='Two-slot no-update observability fixture';validate(c)
 write('routing_initialization.json',c)
 info['artifacts']['routing']=dict(kind='FRESH_ONLINE',path=str((OUT/'routing_initialization.json').resolve()),sha256=sha(OUT/'routing_initialization.json'),methodology_version=prior.VERSION);validate_manifest(info)
 write('information_contract.json',info);env=(inputs,info,decision,c)
 results={};checkpoints={};times={}
 # Checkpoints are temporary; manifests and component hashes retained as evidence.
 with tempfile.TemporaryDirectory(prefix='md3_observer_') as td:
  for arm in ['off','on']:
   r=prior.make(env);results[arm]=[];checkpoints[arm]=[];times[arm]=[]
   capture=DiagnosticCapture(r,OUT/'partitions',run_id='OBSERVABILITY_FIXTURE_V1') if arm=='on' else None
   for i in range(2):
    start=time.perf_counter();r.run_slot();prior.boundary(r);results[arm].append(prior.digest(r));cp=Path(td)/f'{arm}{i+1}'
    save(r,cp);manifest=json.loads((cp/'manifest.json').read_text());checkpoints[arm].append(scientific_components(cp,manifest));times[arm].append(time.perf_counter()-start)
    write(f'{arm}_slot{i+1}_checkpoint_manifest.json',manifest)
    write('partial_comparison.json',dict(digests=results,scientific_checkpoint_components=checkpoints))
    print(json.dumps(dict(arm=arm,slot=i+1,requests=r.demand_audit[-1]['eligible_rows'],seconds=round(times[arm][-1],2))),flush=True)
   del r;gc.collect()
  assert results['on']==results['off'],'Scientific digest mismatch'
  assert checkpoints['on']==checkpoints['off'],'Authoritative component hashes mismatch'
  # Simulate interruption after slot1 commit, then continue an independent evidence branch.
  import shutil
  shutil.copytree(OUT/'partitions',OUT/'resume_partitions')
  # Slot2 is copied to quarantine, not silently accepted ahead of the restored pointer.
  os.rename(OUT/'resume_partitions'/'000002',OUT/'resume_partitions'/'.quarantine_unexecuted_000002')
  r=load(Path(td)/'on1');capture=DiagnosticCapture(r,OUT/'resume_partitions',run_id='OBSERVABILITY_FIXTURE_V1',checkpoint=Path(td)/'on1')
  assert prior.digest(r)==results['on'][0]
  r.run_slot();assert prior.digest(r)==results['on'][1]
  save(r,Path(td)/'resumed2')
  for n in ['public.json','private_candidates.json']:
   assert file_hash(OUT/'partitions'/'000002'/n)==file_hash(OUT/'resume_partitions'/'000002'/n),n
  # Binding/complete manifests deliberately contain different checkpoint paths.
  write('validation.json',dict(status='PASS',slots_per_arm=2,resume_reexecuted_slots=1,scientific_digests=results,checkpoint_scientific_components_equal=True,keras_container_hashes_excluded_from_scientific_equality=True,diagnostic_payload_resume_equal=True,optimizer_updates=0,timings=times,sources={p:sha(p) for p in SOURCES+['src/simulation/diagnostic_capture.py',__file__]},protected_period_access=False))
if __name__=='__main__':
 try:main()
 except Exception:
  import traceback
  write('failure.json',dict(traceback=traceback.format_exc()));raise
