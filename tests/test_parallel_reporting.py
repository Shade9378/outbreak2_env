"""Live-run metadata remains JSON-safe and samples survive report errors."""
from pathlib import Path
import json
import tempfile
import unittest
import numpy as np
from tools.train_parallel import write_run_report


class ParallelReportingTests(unittest.TestCase):
    def test_numpy_action_count_does_not_lose_completed_run_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            write_run_report(root,dict(status='complete',stage_transfer=dict(target_actions=np.int64(7))),
                [dict(private_bytes=np.int64(123),values=np.array([1.,2.]))])
            report=json.loads((root/'result.json').read_text());samples=json.loads((root/'resources.json').read_text())
            self.assertEqual(report['stage_transfer']['target_actions'],7)
            self.assertEqual(samples[0],dict(private_bytes=123,values=[1.,2.]))
            self.assertFalse((root/'result.json.tmp').exists())
    def test_resource_samples_and_previous_report_survive_invalid_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'result.json').write_text('{"status":"previous"}')
            with self.assertRaises(TypeError):write_run_report(root,dict(invalid=object()),[dict(private_bytes=456)])
            self.assertEqual(json.loads((root/'resources.json').read_text()),[dict(private_bytes=456)])
            self.assertEqual(json.loads((root/'result.json').read_text())['status'],'previous')


if __name__=='__main__':unittest.main()
