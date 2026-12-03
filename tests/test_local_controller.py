import ctypes
import os
from pathlib import Path
import struct
import threading
import time
import unittest
import uuid
import json
import subprocess
import sys
import tempfile


@unittest.skipUnless(os.name=='nt' and Path('derived/pcsx2_input_isolated/xinput1_3.dll').exists(),'Built Windows local adapter required')
class LocalControllerTests(unittest.TestCase):
    def test_transient_publication_cannot_release_input_and_stalled_writer_faults(self):
        with tempfile.TemporaryDirectory() as directory:
            result=subprocess.run([sys.executable,'tools/probe_publication_race.py','--output',str(Path(directory)/'probe')],
                text=True,capture_output=True,timeout=10)
            self.assertEqual(result.returncode,0,result.stderr)
            report=json.loads(result.stdout)
            self.assertTrue(report['held_state_preserved'])
            self.assertTrue(report['explicit_release_works'])
            self.assertTrue(report['stalled_writer_returns_neutral'])
            self.assertTrue(report['stalled_writer_reports_fault'])
            self.assertFalse(report['system_controller_created'])

    def test_private_buttons_watchdog_and_system_xinput_isolation(self):
        from src.environment.local_controller import LocalController,Buttons
        from src.environment.virtual_controller import State
        name='Local\\PCSX_RL_'+uuid.uuid4().hex
        before=os.environ.get('PCSX_RL_LOCAL_PAD');os.environ['PCSX_RL_LOCAL_PAD']=name
        local=ctypes.WinDLL(str(Path('derived/pcsx2_input_isolated/xinput1_3.dll').resolve()))
        system=ctypes.WinDLL(str(Path(os.environ['SystemRoot'])/'System32/xinput1_4.dll'))
        def states():
            result=[]
            for i in range(4):
                value=State();code=system.XInputGetState(i,ctypes.byref(value))
                # failed reads has no pad state, and cold driver errors can differ
                result.append((code==0,bytes(value.pad) if code==0 else None))
            return result
        initial=states();stop=threading.Event();controller=None
        def consume():
            value=State()
            while not stop.wait(.002):local.XInputGetState(0,ctypes.byref(value))
        thread=threading.Thread(target=consume,daemon=True);thread.start()
        try:
            controller=LocalController(dict(name=name,consumer_pid=os.getpid()))
            controller.pad.press_button(Buttons.XUSB_GAMEPAD_A)
            controller.pad.press_button(Buttons.XUSB_GAMEPAD_DPAD_RIGHT)
            controller.pad.update();time.sleep(.02)
            value=State();self.assertEqual(local.XInputGetState(0,ctypes.byref(value)),0)
            self.assertEqual(value.pad.buttons,4096+8)
            self.assertEqual(struct.unpack_from('<I',controller.memory,36)[0],os.getpid())
            self.assertEqual(states(),initial)
            controller.stopped.set();controller.thread.join(timeout=1)
            time.sleep(.55)
            expired=State();local.XInputGetState(0,ctypes.byref(expired))
            self.assertEqual(expired.pad.buttons,0)
            controller.close();controller=None
            value=State();local.XInputGetState(0,ctypes.byref(value))
            self.assertEqual(value.pad.buttons,0)
            self.assertEqual(states(),initial)
        finally:
            if controller:controller.close()
            stop.set();thread.join(timeout=1)
            if before is None:os.environ.pop('PCSX_RL_LOCAL_PAD',None)
            else:os.environ['PCSX_RL_LOCAL_PAD']=before
