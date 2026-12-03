"""Audit local setup and optional virtual-pad loopback without a running emulator."""
import argparse
import configparser
import ctypes
from ctypes import wintypes
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import time

import numpy as np

from src.environment.actions import apply, TANK_DIRECTIONS
from src.environment.pcsx2_backend import PineClient, XboxController, verify_state_hash


class Gamepad(ctypes.Structure):
    _fields_ = [('buttons', wintypes.WORD), ('left_trigger', ctypes.c_ubyte),
                ('right_trigger', ctypes.c_ubyte), ('lx', ctypes.c_short),
                ('ly', ctypes.c_short), ('rx', ctypes.c_short), ('ry', ctypes.c_short)]


class State(ctypes.Structure):
    _fields_ = [('packet', wintypes.DWORD), ('pad', Gamepad)]


def reader():
    dll = ctypes.WinDLL('xinput1_4.dll')
    fn = dll.XInputGetState
    fn.argtypes = [wintypes.DWORD, ctypes.POINTER(State)]
    fn.restype = wintypes.DWORD
    def read(index):
        state = State()
        if fn(index, ctypes.byref(state)) != 0:
            return None
        return {name: int(getattr(state.pad, name)) for name, _ in Gamepad._fields_}
    return read


def loopback():
    read = reader()
    before = {i for i in range(4) if read(i) is not None}
    if len(before) == 4:
        raise RuntimeError('No free XInput slot for an isolated virtual-pad check')
    controller = XboxController()
    results = []
    index = None
    try:
        from vgamepad.win import vigem_client as client_api, vigem_commons as constants
        deadline = time.monotonic() + 4
        while time.monotonic() < deadline:
            candidate = wintypes.ULONG()
            code = client_api.vigem_target_x360_get_user_index(controller.pad._busp, controller.pad._devicep, ctypes.byref(candidate))
            if code == constants.VIGEM_ERRORS.VIGEM_ERROR_NONE and candidate.value not in before and read(candidate.value) is not None:
                index = candidate.value
                break
            time.sleep(.05)
        if index is None:
            raise RuntimeError('Could not uniquely identify the created XInput device')
        controller.release()
        time.sleep(.5)
        startup = read(index)
        apply(controller, np.array([0,1,0,0,0,0,0,0,0]), 'tank')
        time.sleep(.05)
        controller.release()
        time.sleep(.05)
        after_prime = read(index)
        direction_bits = {'UP': 1, 'DOWN': 2, 'LEFT': 4, 'RIGHT': 8}
        cases = []
        for n, names in enumerate(TANK_DIRECTIONS):
            cases.append((f'tank_direction_{n}', 'tank', [n] + [0]*8,
                          {'buttons': sum(direction_bits[d] for d in names)}))
        for n, mask in enumerate((0x1000, 0x4000, 0x2000, 0x8000, 0x100, 0x200, 0, 0)):
            action = [0]*9
            action[n+1] = 1
            expected = {'buttons': mask}
            if n >= 6:
                expected['left_trigger' if n == 6 else 'right_trigger'] = 255
            cases.append((f'button_{n}', 'tank', action, expected))
        cases.extend([
            ('modern_right', 'modern', [1, 0]+[0]*8, {'lx': 32767}),
            ('modern_up', 'modern', [0, -1]+[0]*8, {'ly': 32767}),
            ('modern_down', 'modern', [0, 1]+[0]*8, {'ly': -32768}),
            ('simultaneous_quickturn_channels', 'tank', [2, 0, 0, 1, 0, 0, 0, 0, 0], {'buttons': 0x2002}),
        ])
        zero = {name: 0 for name, _ in Gamepad._fields_}
        for name, mode, action, expected in cases:
            apply(controller, np.asarray(action), mode)
            wanted = dict(zero, **expected)
            deadline = time.monotonic() + .5
            while True:
                observed = read(index)
                matches = observed is not None and all(abs(observed[k]-v) <= (1 if k in ('lx','ly') else 0) for k,v in wanted.items())
                if matches or time.monotonic() >= deadline:
                    break
                time.sleep(.01)
            controller.release()
            deadline = time.monotonic() + .5
            while read(index) != zero and time.monotonic() < deadline:
                time.sleep(.01)
            results.append(dict(name=name, passed=matches, expected=wanted, observed=observed,
                                neutral_after_release=read(index) == zero))
    finally:
        controller.close()
    return dict(index=index, startup_read=startup,
                startup_neutral_verified=startup is not None and all(v == 0 for v in startup.values()),
                neutral_after_test_pulse=after_prime, cases=results,
                passed=bool(results) and all(c['passed'] and c['neutral_after_release'] for c in results),
                proves='host virtual-pad output only; not PCSX2 consumption or game semantics')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, default=Path('data/env_config.local.json'))
    p.add_argument('--pcsx2-ini', type=Path, required=True)
    p.add_argument('--controller-loopback', action='store_true')
    p.add_argument('--output', type=Path, default=Path('derived/local_interface_validation.json'))
    a = p.parse_args()
    config = json.loads(a.config.read_text(encoding='utf-8'))
    report = dict(recorded_utc=datetime.now(timezone.utc).isoformat(), game_inputs_sent=False,
                  save_loaded=False, memory_written=False, gameplay_verified=False)
    processes = subprocess.run(['powershell', '-NoProfile', '-Command',
        '@(Get-Process pcsx2* -ErrorAction SilentlyContinue | Select-Object -ExpandProperty ProcessName) | ConvertTo-Json -Compress'],
        capture_output=True, text=True, timeout=10, check=True)
    active = json.loads(processes.stdout) if processes.stdout.strip() else []
    report['pcsx2_processes'] = active
    client = None
    try:
        client = PineClient(config.get('port', 28011), timeout=1)
        report['pine'] = dict(available=True, game_id=client.game_id())
    except (OSError, RuntimeError) as exc:
        report['pine'] = dict(available=False, error=str(exc))
    finally:
        if client:
            client.close()
    verify_state_hash(config['reset'])
    report['reset_file_hash_matches'] = True
    ini = configparser.ConfigParser(interpolation=None, strict=False)
    ini.optionxform = str
    raw = a.pcsx2_ini.read_bytes()
    ini.read_string(raw.decode('utf-8-sig'))
    report['pcsx2_ini'] = dict(path=str(a.pcsx2_ini), sha256=hashlib.sha256(raw).hexdigest(),
                             pad1=dict(ini['Pad1']), input_sources=dict(ini['InputSources']) if ini.has_section('InputSources') else {})
    report['binding_assessment'] = 'Saved Pad1 bindings require live device-identity and game-consumption verification'
    if a.controller_loopback:
        if active or report['pine']['available']:
            raise RuntimeError('Close PCSX2 before isolated host loopback; no game inputs will be sent')
        try:
            report['controller_loopback'] = loopback()
        except Exception as exc:
            report['controller_loopback'] = dict(passed=False, error=f'{type(exc).__name__}: {exc}')
            if isinstance(exc, AssertionError):
                from vgamepad.win import vigem_client as client_api, vigem_commons as constants
                from vgamepad.win.virtual_gamepad import VBUS
                target = client_api.vigem_target_x360_alloc()
                attached = False
                try:
                    code = client_api.vigem_target_add(VBUS.get_busp(), target)
                    attached = bool(client_api.vigem_target_is_attached(target))
                    report['controller_loopback']['target_add_result'] = constants.VIGEM_ERRORS(code).name
                    report['controller_loopback']['diagnostic_target_attached'] = attached
                finally:
                    if attached:
                        client_api.vigem_target_remove(VBUS.get_busp(), target)
                    client_api.vigem_target_free(target)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    display = {k:v for k,v in report.items() if k != 'pcsx2_ini'}
    if display.get('controller_loopback', {}).get('cases'):
        display['controller_loopback'] = {k:v for k,v in report['controller_loopback'].items() if k != 'cases'}
        display['controller_loopback']['case_count'] = len(report['controller_loopback']['cases'])
        display['controller_loopback']['failed_cases'] = [c for c in report['controller_loopback']['cases'] if not c['passed'] or not c['neutral_after_release']]
    print(json.dumps(display, indent=2))


if __name__ == '__main__':
    main()
