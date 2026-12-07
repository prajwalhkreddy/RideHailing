"""Bounded orchestration tests; no real runtime or optimizer is instantiated."""
import json,os,subprocess,sys,tempfile,time,unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch
from src.review import md3_unattended as u
from src.simulation.continuation_storage import atomic_json,lock

class Controller:
 class ReviewComplete(ValueError):pass
 def __init__(self):self.advances=0;self.training=0;self.fresh_calls=0
 def fresh(self,*a):self.fresh_calls+=1;return NS(slots=0)
 def advance(self,r,f,s):
  if s.roles()['sequence']!=16:raise ValueError('Only 1->2')
  self.advances+=1;return NS(slots=0)
 def train_slot(self,r,s):
  n=s.roles()['sequence']+1
  if n>32:raise AssertionError('Episode3')
  r.slots+=1;self.training+=1;atomic_json(s.root/'roles.json',{'sequence':n})
class Store:
 def __init__(self,run,n):
  self.root=run/'scientific';self.root.mkdir();atomic_json(self.root/'roles.json',{'sequence':n});self.restored=0
 def roles(self):return u.read(self.root/'roles.json')
 def recover(self):self.restored+=1;return NS(slots=(self.roles()['sequence']-1)%16+1)
 def complete(self):assert self.roles()['sequence']==32

class Lifecycle(unittest.TestCase):
 def test_exact_horizon_and_restart(self):
  for n in [0,15,16,31,32]:
   with self.subTest(n=n),tempfile.TemporaryDirectory() as t,patch('builtins.print'):
    run=Path(t);s=Store(run,n);c=Controller()
    u.status(run,'PREFLIGHT');u.worker_loop(c,s,None,None,run,resume=n>0)
    self.assertEqual(s.roles()['sequence'],32);self.assertEqual(c.training,32-n)
    self.assertEqual(c.advances,int(n<=16));self.assertEqual(c.fresh_calls,int(n==0))
 def test_status_authoritative_atomic_and_numeric(self):
  import numpy as np
  with tempfile.TemporaryDirectory() as t,patch('builtins.print'):
   run=Path(t);s=Store(run,2)
   u.status(run,'RUNNING',committed_slots=99,metric=np.int64(7))
   self.assertEqual(u.read(run/'run_status.json')['committed_slots'],2)
   with patch('src.simulation.continuation_storage.os.replace',side_effect=OSError('crash')):
    with self.assertRaises(OSError):u.status(run,'FAILED')
   self.assertEqual(u.read(run/'run_status.json')['state'],'RUNNING')
 def test_export_failure_and_retry_no_training(self):
  with tempfile.TemporaryDirectory() as t,patch('builtins.print'):
   run=Path(t);Store(run,32);u.status(run,'PREFLIGHT')
   def fail(*a):raise OSError('injected report interruption')
   self.assertFalse(u.finish_export(run,fail)['REVIEW_READY'])
   self.assertTrue(u.read(run/'run_status.json')['TRAINING_COMPLETE'])
   self.assertEqual(u.read(run/'run_status.json')['state'],'REVIEW_INCOMPLETE')
   u.finish_export(run,lambda *a:dict(REVIEW_READY=True,package='fixture',visual_qa='fixture'))
   self.assertEqual(u.read(run/'run_status.json')['state'],'REVIEW_READY')
 def test_command_identity(self):
  cmd=u.command('/private/tmp/fixture','nonce',resume=True)
  self.assertEqual(cmd[0],str(u.PYTHON));self.assertEqual(cmd[2],str(u.ROOT/'scripts/md3_two_episode_worker.py'))
  self.assertIn(u.IDENTITY,cmd);self.assertIn('--resume',cmd)
  self.assertNotIn('continue_md3_training.py',' '.join(cmd))
 def test_duplicate_lock(self):
  with tempfile.TemporaryDirectory() as t:
   a=lock(Path(t)/'owner')
   with self.assertRaises(RuntimeError):lock(Path(t)/'owner')
   a.close()
 def test_detached_child_survives_parent_and_inherits_lock(self):
  # Real process/session test, but child only writes fixture markers; no model imports.
  with tempfile.TemporaryDirectory() as t:
   p=Path(t);script=p/'child.py'
   script.write_text("import os,time,json,sys\nfrom pathlib import Path\np=Path(sys.argv[1]);(p/'started').write_text(json.dumps({'pid':os.getpid(),'sid':os.getsid(0),'ppid':os.getppid()}));time.sleep(2);(p/'done').write_text('fixture only')\n")
   parent="""import os,sys,subprocess,fcntl
from pathlib import Path
p=Path(sys.argv[1]);f=(p/'owner').open('a+');fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
c=subprocess.Popen([sys.executable,str(p/'child.py'),str(p)],stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,start_new_session=True,pass_fds=(f.fileno(),));(p/'pid').write_text(str(c.pid))
"""
   subprocess.run([sys.executable,'-c',parent,t],check=True,timeout=10)
   time.sleep(.5)
   child=json.loads((p/'started').read_text());self.assertEqual(child['pid'],child['sid'])
   os.kill(child['pid'],0)
   with self.assertRaises(RuntimeError):lock(p/'owner')
   time.sleep(2)
   self.assertEqual((p/'done').read_text(),'fixture only')
 def test_no_launch_without_explicit_identity(self):
  r=subprocess.run([sys.executable,'scripts/launch_md3_two_episode_unattended.py'],capture_output=True,env=dict(os.environ,PYTHONPATH=str(u.ROOT)))
  self.assertNotEqual(r.returncode,0);self.assertIn(b'--launch',r.stderr)

class LauncherPath(unittest.TestCase):
 def test_actual_launch_path_fixture_only_and_duplicate(self):
  with tempfile.TemporaryDirectory() as t,patch('builtins.print'):
   base=Path(t).resolve();run=base/'unattended_run_fixture';child=base/'fixture_child.py'
   child.write_text("import os,sys,time\nfrom pathlib import Path\np=Path(sys.argv[1]);(p/'fixture_started').write_text(str(os.getsid(0)));time.sleep(2.5);(p/'fixture_done').write_text('NO TRAINING')\n")
   with patch.object(u,'BASE',base),patch.object(u,'preflight',return_value={'fixture':'NO_TRAINING'}),patch.object(u,'command',side_effect=lambda run,token,resume=False:[sys.executable,str(child),str(run)]):
    result=u.launch(run)
    self.assertEqual(int((run/'fixture_started').read_text()),result['pid'])
    self.assertTrue(u.read(run/'startup_validation.json')['checked_once'])
    with self.assertRaises(RuntimeError):u.launch(base/'unattended_run_duplicate')
    time.sleep(2)
    self.assertEqual((run/'fixture_done').read_text(),'NO TRAINING')


class RecoveryAdmission(unittest.TestCase):
 def test_published_first_checkpoint_without_pointer(self):
  from src.simulation.continuation_storage import file_hash
  with tempfile.TemporaryDirectory() as t:
   run=Path(t);root=run/'scientific';root.mkdir()
   with self.assertRaises(ValueError):u.resume_admission(run)
   atomic_json(root/'transaction.json',dict(previous_sequence=0,sequence=1,checkpoint='exposure_0001'))
   cp=root/'exposure_0001';cp.mkdir();(cp/'state').write_text('fixture')
   atomic_json(cp/'manifest.json',dict(components={'state':file_hash(cp/'state')}))
   u.resume_admission(run)
   (cp/'state').write_text('corrupt')
   with self.assertRaises(ValueError):u.resume_admission(run)
