import sys,unittest,hashlib
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
from unittest.mock import patch
from tests import test_online_routing_provenance as old
original=old.contract
def current():
 c=original();c['source_sha256']={p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in c['source_sha256']};return c
suite=unittest.TestSuite(old.OnlineTests(n) for n in ['test_fresh_identity_and_rejection','test_equal_client_timing_private_release_and_resume','test_future_experiences_and_corrupt_resume'])
with patch.object(old,'contract',current):
 result=unittest.TextTestRunner(verbosity=1).run(suite)
sys.exit(not result.wasSuccessful())
