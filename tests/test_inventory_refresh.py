import unittest
from types import SimpleNamespace
from src.environment.telemetry_backend import TelemetryBackend
from tools.ui_context import ui_context


class InventoryRefreshTests(unittest.TestCase):
    def test_targeted_read_resolves_torn_submenu_without_replacing_other_state(self):
        first=dict(ui_kind=1,ui_kind_start=1,ui_active=1,ui_active_start=1,ui_submenu=1,ui_submenu_start=0,health=1234)
        second=dict(ui_kind=1,ui_kind_start=1,ui_active=1,ui_active_start=1,ui_submenu=0,ui_submenu_start=0)
        calls=[]
        def read(fields):calls.append(fields);return dict(first if len(calls)==1 else second)
        backend=TelemetryBackend.__new__(TelemetryBackend)
        backend.client=SimpleNamespace(read=read);backend.fields=[];backend.config={}
        backend.encoder=SimpleNamespace(scenario={'rooms':{}});backend._snapshot=lambda values:values
        result=backend.read()
        self.assertEqual(result['health'],1234);self.assertEqual(len(calls[1]),6)
        self.assertIs(ui_context(result)['submenu'],False)

    def test_unsupported_submenu_is_recorded_without_guessing_nonzero_means_open(self):
        sample=dict(ui_kind=1,ui_kind_start=1,ui_active=1,ui_active_start=1,ui_submenu=2,ui_submenu_start=2)
        ui=ui_context(sample)
        self.assertIsNone(ui['submenu']);self.assertEqual(ui['submenu_raw'],2)
        self.assertEqual(ui['submenu_reason'],'unsupported_or_missing')
