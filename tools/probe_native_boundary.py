"""Verify that the private input-poll gate stops clocks without blocking PINE."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import torch
from src.environment.navigation_setup import NavigationSetupBackend
from tools.storage_guard import StorageGuard
from tools.train_session import configure_speed,start_instance,stop_instance


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False);guard=StorageGuard(args.output);guard.check(force=True)
    manifest=json.loads(Path('derived/training/emulator/instance.json').read_text())
    ini=Path(manifest['application_data_path'])/'inis/PCSX2.ini';before=ini.read_bytes()
    hashes={k:hashlib.sha256(Path(manifest[k]).read_bytes()).hexdigest() for k in ('source_save','source_settings')}
    saved=torch.load('derived/training/restaurant_entry_20261128/training/candidate_00000260.pt',map_location='cpu',weights_only=True)
    report=dict(status='running',cases=[])
    try:
        for speed in (1,10):
            process=backend=None
            try:
                process=start_instance(manifest,unlimited=configure_speed(manifest,speed))
                config=json.loads(Path(manifest['environment_config']).read_text())
                config['navigation_setup']=copy.deepcopy(saved['configuration']['environment']['navigation_setup'])
                backend=NavigationSetupBackend(config);backend.reset();pad=backend.controller
                first=pad.set_boundary(True);a=backend.input_clock();time.sleep(.15);b=backend.input_clock()
                if a['tick']!=b['tick'] or a['ui_tick']!=b['ui_tick']:raise RuntimeError('Input poll did not stop emulation')
                phases=[]
                for _ in range(4):
                    guard.check();packet=backend.apply_timed(np.zeros(9,np.int64),4);timing=pad.boundary_wait()
                    if timing['packet']!=packet or timing['end_ui']-timing['start_ui']!=8:raise RuntimeError('Native gate tick budget mismatch')
                    phases.append(timing);backend.read();backend.release();pad.boundary_wait()
                report['cases'].append(dict(speed=speed,stopped_clock=a,after_wait=b,phases=phases))
                print(json.dumps(report['cases'][-1]),flush=True)
            finally:
                if backend:backend.close()
                if process:stop_instance(process)
        report['status']='complete'
    except BaseException as exc:report.update(status='failed',error=f'{type(exc).__name__}: {exc}');raise
    finally:
        ini.write_bytes(before);report['source_unchanged']={k:hashlib.sha256(Path(manifest[k]).read_bytes()).hexdigest()==v for k,v in hashes.items()}
        (args.output/'result.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()
