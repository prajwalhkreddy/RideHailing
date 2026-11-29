"""One detached macOS continuation, one liveness check, no monitoring."""
import json,os,subprocess,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.simulation.continuation_storage import lock,atomic_json,check_space,file_hash
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results_v2/pricing_dqn/2026-11-26_md3_episode03_ep50_continuation'
if __name__=='__main__':
 os.chdir(ROOT)
 held=lock(OUT/'launch.lock')
 if (OUT/'completion.json').exists():raise RuntimeError('Already complete')
 prior=OUT/'launch.json'
 if prior.exists():
  pid=json.loads(prior.read_text())['training_pid']
  try:os.kill(pid,0)
  except ProcessLookupError:pass
  else:raise RuntimeError('Recorded process still exists; refusing duplicate')
 test=lock(OUT/'continuation.lock');test.close()
 for name in ['runtime_preflight.json','recovery_validation.json']:
  if json.loads((OUT/name).read_text())['status']!='PASS':raise RuntimeError('Preflight not passed')
 configuration=json.loads((OUT/'continuation_configuration.json').read_text())
 for name,expected in configuration['continuation_source_sha256'].items():
  if file_hash(ROOT/name)!=expected:raise RuntimeError('Changed validated continuation source: '+name)
 if 'OK' not in (OUT/'continuation_tests.log').read_text():raise RuntimeError('Focused tests did not pass')
 free=check_space(OUT,initial=True)
 env=dict(os.environ,MPLCONFIGDIR='/private/tmp/md3-mpl',PYTHONUNBUFFERED='1')
 cmd=['/usr/bin/nohup',sys.executable,'-B','scripts/continue_md3_training.py','--resume']
 with (OUT/'execution.log').open('ab',buffering=0) as log:
  proc=subprocess.Popen(cmd,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,cwd=ROOT,env=env,start_new_session=True)
  wake=subprocess.Popen(['/usr/bin/caffeinate','-i','-w',str(proc.pid)],stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=log,start_new_session=True)
 time.sleep(1)
 if proc.poll() is not None:raise RuntimeError('Detached process exited at launch; inspect execution.log')
 index=json.loads((ROOT/'models/pricing_dqn/md3_episode03_ep50_seed42/recovery.json').read_text());cursor=index['cursor']
 result=dict(status='LAUNCHED_RESTORING',training_pid=proc.pid,caffeinate_pid=wake.pid,session_id=os.getsid(proc.pid),command=cmd,free_bytes=free,log=str(OUT/'execution.log'),resume_from=f"Episode {cursor['episode']} slot {cursor['slot']}",resume_checkpoint=index['current'],target_episode=50)
 atomic_json(prior,result)
 print(json.dumps(result,indent=2))
