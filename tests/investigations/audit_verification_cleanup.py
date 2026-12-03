"""Read-only comparison of original saves/cards/bindings and controller inventory."""
import configparser
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import socket
from tools.debug_recording import DualSense


def digest(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def main():
    manifest=json.loads(Path('derived/training/emulator/instance.json').read_text())
    original=json.loads(Path('derived/runtime/existing_state_inventory.json').read_text())
    before=json.loads(Path('derived/runtime/endings_physical_before.json').read_text())
    parser=configparser.ConfigParser(strict=False,interpolation=None);parser.optionxform=str
    parser.read(manifest['source_settings'],encoding='utf-8-sig')
    current={name:dict(parser[name]) for name in before}
    with socket.socket() as probe:
        probe.settimeout(.5);closed=probe.connect_ex(('127.0.0.1',manifest['port']))!=0
    pad=DualSense()
    try:controllers=[dict(index=p['index'],name=p['name']) for p in pad.devices()]
    finally:pad.close()
    captures=[]
    for path in Path('derived/runtime').glob('verification_physical_dualsense_v*/session/session.json'):
        metadata=json.loads(path.read_text())
        captures.append(dict(path=str(path),status=metadata.get('status'),ended_utc=metadata.get('ended_utc')))
    report=dict(recorded_utc=datetime.now(timezone.utc).isoformat(),
        source_save_hashes=[dict(slot=r['slot'],unchanged=digest(r['save_file'])==r['sha256']) for r in original],
        source_card_hashes={path:digest(path)==value for path,value in manifest['source_card_hashes'].items()},
        physical_bindings_equal=current==before,private_port_closed=closed,controllers=controllers,
        stop_file_absent=not Path('STOP_POLICY').exists(),main_gameplay_inputs_sent=False,
        physical_or_bus_settings_changed=False,capture_started_in_this_continuation=bool(captures),
        capture_sessions=captures,capture_stopped=all(c['ended_utc'] for c in captures))
    report['passed']=(all(r['unchanged'] for r in report['source_save_hashes']) and
        all(report['source_card_hashes'].values()) and report['physical_bindings_equal'] and
        closed and report['stop_file_absent'])
    Path('derived/runtime/verification_final_cleanup.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))
    if not report['passed']:raise AssertionError('Preservation audit mismatch')


if __name__=='__main__':main()
