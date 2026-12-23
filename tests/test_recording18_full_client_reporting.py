import tempfile
import unittest
from pathlib import Path
from scripts.finalize_recording18_54d_full_client import publish, linked_paths
from src.routing_study.recording18_multihop import verify_sources


class ReportingTests(unittest.TestCase):
    def test_final_manifest_self_reference_written_then_validated(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);(p/'README.md').write_text('[Result](final_validation.json) · [Data](data.csv)')
            (p/'data.csv').write_text('value\n1\n')
            result=publish(p,dict(status='PASS'))
            self.assertEqual(result['linked_files'],2)
            linked_paths(p);verify_sources(p,result['artifacts'])
            with self.assertRaisesRegex(ValueError,'Preserve'):publish(p,dict(status='PASS'))

    def test_missing_nonfinal_link_fails_before_publication(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);(p/'README.md').write_text('[Missing](unknown.csv) · [Final](final_validation.json)')
            with self.assertRaisesRegex(ValueError,'Missing'):publish(p,dict(status='PASS'))
            self.assertFalse((p/'final_validation.json').exists())

    def test_reported_artifact_mutation_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);(p/'README.md').write_text('[Data](data.csv)');(p/'data.csv').write_text('value\n1\n')
            result=publish(p,dict(status='PASS'))
            (p/'data.csv').write_text('value\n2\n')
            with self.assertRaisesRegex(ValueError,'fingerprint'):verify_sources(p,result['artifacts'])


if __name__=='__main__':unittest.main()
