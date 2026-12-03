from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tools.storage_guard import GIB,ResourceLimitError,StorageGuard


class StorageGuardTests(unittest.TestCase):
    def test_growth_baseline_and_process_peak_are_reported_on_stop(self):
        with tempfile.TemporaryDirectory() as temp:
            guard=StorageGuard(temp)
            memory=lambda value:dict(commit_limit=value,physical_available=4*GIB,commit_available=8*GIB)
            with patch('tools.storage_guard.shutil.disk_usage',return_value=SimpleNamespace(free=20*GIB)),patch(
                    'tools.storage_guard.windows_memory',side_effect=[memory(32*GIB),memory(33*GIB)]),patch(
                    'tools.storage_guard.process_memory',side_effect=[dict(pid=1,private_bytes=100,rss_bytes=50),dict(pid=1,private_bytes=200,rss_bytes=80)]):
                guard.check(force=True)
                with self.assertRaises(ResourceLimitError):guard.check(force=True)
            report=guard.report()
            self.assertEqual(report['baseline_commit_limit_bytes'],32*GIB)
            self.assertEqual(report['commit_limit_growth_bytes'],GIB)
            self.assertEqual(report['peak_process_private_bytes'],200)

    def test_requested_larger_allowance_keeps_a_real_commit_floor(self):
        with tempfile.TemporaryDirectory() as temp:
            guard=StorageGuard(temp,max_commit_growth=2*GIB,min_commit_headroom=256*1024**2)
            memory=lambda limit,free:dict(commit_limit=limit,physical_available=4*GIB,commit_available=free)
            with patch('tools.storage_guard.shutil.disk_usage',return_value=SimpleNamespace(free=20*GIB)),patch(
                    'tools.storage_guard.windows_memory',side_effect=[memory(32*GIB,GIB),memory(33*GIB,300*1024**2),memory(33*GIB,200*1024**2)]):
                guard.check(force=True);guard.check(force=True)
                with self.assertRaisesRegex(ResourceLimitError,'memory headroom'):guard.check(force=True)

    def test_system_reserve_blocks_start_even_with_large_output_drive(self):
        with tempfile.TemporaryDirectory() as temp:
            guard=StorageGuard(Path(temp)/'new')
            with patch('tools.storage_guard.windows_memory',return_value=None),patch(
                    'tools.storage_guard.shutil.disk_usage',side_effect=[SimpleNamespace(free=20*GIB),SimpleNamespace(free=4*GIB)]):
                with self.assertRaisesRegex(ResourceLimitError,'reserve'):guard.check(force=True)
            self.assertFalse((Path(temp)/'new').exists())

    def test_output_reserve_blocks_even_with_large_system_drive(self):
        with tempfile.TemporaryDirectory() as temp:
            guard=StorageGuard(temp)
            with patch('tools.storage_guard.windows_memory',return_value=None),patch(
                    'tools.storage_guard.shutil.disk_usage',side_effect=[SimpleNamespace(free=GIB),SimpleNamespace(free=20*GIB)]):
                with self.assertRaisesRegex(ResourceLimitError,'reserve'):guard.check(force=True)

    def test_commit_expansion_stops_without_changing_windows(self):
        with tempfile.TemporaryDirectory() as temp:
            guard=StorageGuard(temp)
            memory=lambda limit:dict(commit_limit=limit,physical_available=4*GIB,commit_available=8*GIB)
            with patch('tools.storage_guard.shutil.disk_usage',return_value=SimpleNamespace(free=20*GIB)),patch(
                    'tools.storage_guard.windows_memory',side_effect=[memory(32*GIB),memory(33*GIB)]):
                guard.check(force=True)
                with self.assertRaisesRegex(ResourceLimitError,'commit limit expanded'):guard.check(force=True)

    def test_unavailable_drive_stops_instead_of_silently_continuing(self):
        with tempfile.TemporaryDirectory() as temp:
            guard=StorageGuard(temp)
            with patch('tools.storage_guard.shutil.disk_usage',side_effect=OSError('drive disconnected')):
                with self.assertRaisesRegex(ResourceLimitError,'monitor unavailable'):guard.check(force=True)

    def test_low_available_memory_stops_before_more_training(self):
        with tempfile.TemporaryDirectory() as temp:
            guard=StorageGuard(temp)
            memory=dict(commit_limit=32*GIB,physical_available=128*1024**2,commit_available=8*GIB)
            with patch('tools.storage_guard.shutil.disk_usage',return_value=SimpleNamespace(free=20*GIB)),patch(
                    'tools.storage_guard.windows_memory',return_value=memory):
                with self.assertRaisesRegex(ResourceLimitError,'memory headroom'):guard.check(force=True)

    def test_checks_are_periodic_and_storage_failure_is_a_safe_stop(self):
        with tempfile.TemporaryDirectory() as temp:
            guard=StorageGuard(temp)
            with patch('tools.storage_guard.time.monotonic',side_effect=[0,1,3]),patch(
                    'tools.storage_guard.windows_memory',return_value=None),patch(
                    'tools.storage_guard.shutil.disk_usage',side_effect=[SimpleNamespace(free=20*GIB),SimpleNamespace(free=20*GIB),OSError('drive disconnected')]) as disk:
                guard.check();guard.check()
                self.assertEqual(disk.call_count,2)
                with self.assertRaisesRegex(ResourceLimitError,'monitor unavailable'):guard.check()

    def test_log_budget_counts_encoded_bytes(self):
        with tempfile.TemporaryDirectory() as temp:
            guard=StorageGuard(temp,max_log_bytes=4)
            guard.account_log('\u00e9')
            with self.assertRaisesRegex(ResourceLimitError,'log budget'):guard.account_log('\u00e9')
            self.assertEqual(guard.report()['logged_bytes'],4)

    def test_unresolved_destination_change_stops(self):
        with tempfile.TemporaryDirectory() as temp:
            guard=StorageGuard(temp)
            guard.resolved_anchor=Path(temp)/'different-destination'
            with self.assertRaisesRegex(ResourceLimitError,'destination changed'):guard.check(force=True)
