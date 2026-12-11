"""Preflight or launch exactly one detached standalone worker; never auto-approve."""
import argparse,json,os,subprocess,sys
from pathlib import Path
from src.routing_study.runner import preflight,run
from src.routing_study.checkpoint import Ownership,atomic

def main():
 p=argparse.ArgumentParser();p.add_argument('command',choices=['preflight','launch','worker']);p.add_argument('--config',required=True);p.add_argument('--output');p.add_argument('--resume',action='store_true');a=p.parse_args()
 c=json.loads(Path(a.config).read_text());identity=preflight(c)
 if a.command=='preflight':print(json.dumps(dict(status='READY',identity=identity)));return
 if not a.output:p.error('--output required')
 if a.command=='worker':run(a.config,a.output,a.resume);return
 out=Path(a.output);out.mkdir(parents=True,exist_ok=True,mode=0o700)
 with Ownership(out/'launcher.lock'):
  # Check OS ownership, not stale PID/status text; worker obtains its own persistent lock.
  with Ownership(out/'worker.lock'):pass
  marker=out/'launch.json'
  if marker.exists():
   old=json.loads(marker.read_text())
   try:os.kill(old['pid'],0)
   except ProcessLookupError:pass
   else:raise RuntimeError('Recorded process still alive; do not duplicate')
  cmd=[sys.executable,'-m','scripts.recording16_routing_study','worker','--config',str(Path(a.config).resolve()),'--output',str(out.resolve())]+(['--resume'] if a.resume else [])
  with (out/'execution.log').open('ab') as log:
   child=subprocess.Popen(cmd,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True,close_fds=True)
  sleep_pid=None
  if sys.platform=='darwin':sleep_pid=subprocess.Popen(['/usr/bin/caffeinate','-i','-w',str(child.pid)],stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,start_new_session=True).pid
  result=dict(pid=child.pid,caffeinate_pid=sleep_pid,identity=identity,log=str(out/'execution.log'),status=str(out/'status.json'),startup='PROCESS_SPAWNED; worker independently preflights; not completion')
  atomic(marker,json.dumps(result).encode());print(json.dumps(result))
if __name__=='__main__':main()
