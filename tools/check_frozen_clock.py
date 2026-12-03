"""Verify bounded private-emulator clock control and watchdog recovery."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
from tools.cleanrl_env import make_factory
from tools.train_session import start_instance,stop_instance,configure_speed
from tools.storage_guard import StorageGuard


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path)
    p.add_argument('--crash-child');a=p.parse_args()
    if a.crash_child:
        from src.environment.process_clock import ProcessClock
        clock=ProcessClock(json.loads(a.crash_child));clock.freeze();print('frozen',flush=True);os._exit(23)
    if not a.output:p.error('Output required')
    guard=StorageGuard(a.output);guard.check(force=True);a.output.mkdir(parents=True,exist_ok=False)
    manifest=json.loads(Path('derived/training/emulator/instance.json').read_text())
    before={k:hashlib.sha256(Path(manifest[k]).read_bytes()).hexdigest() for k in ('source_settings','source_save')}
    process=env=None;report={'status':'running'}
    try:
        process=start_instance(manifest,unlimited=configure_speed(manifest,100))
        config=json.loads(Path(manifest['environment_config']).read_text())
        config['interaction_clock']='private_process_boundary_v1'
        config['learning_objective']=dict(gamma=.99,reference_updates=30,potential_scale=0.,event_potential=False)
        env=make_factory(config,action_set='semantic',encoder='map_state_v1')()
        obs,info=env.reset();report['initial_objective_events']=info['diagnostics']['objective_events'];report['held_intervals']=[]
        report['initial_position']=env.unwrapped._last.observation['player'][:3].tolist()
        for delay in (1.,2.,5.):
            guard.check(force=True);time.sleep(delay)
            _,_,term,trunc,info=env.step(np.int64(0))
            elapsed=info['total_elapsed_updates'];report['held_intervals'].append(dict(wall_seconds=delay,action_counter_units=elapsed))
            if term or trunc or elapsed>30:raise RuntimeError('Private frozen clock leaked gameplay during hold')
        env.clock.resume();time.sleep(.5);env.clock.freeze()
        _,_,_,_,info=env.step(np.int64(0));report['unfrozen_control_counter_units']=info['total_elapsed_updates']
        if report['unfrozen_control_counter_units']<30:raise RuntimeError('Unfrozen control did not distinguish clock intervention')
        env.clock.close()
        command=[sys.executable,str(Path('tools/project.py').resolve()),'tools.check_frozen_clock','--crash-child',json.dumps(config['owned_process'])]
        child=subprocess.run(command,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,timeout=30,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
        if child.returncode!=23 or 'frozen' not in child.stdout:raise RuntimeError('Crash child did not reach the intended frozen state: '+child.stderr)
        from src.environment.pcsx2_backend import Field
        began=time.monotonic()
        report['counter_after_child_crash']=env.unwrapped.backend.client.read([Field('tick',0x830D08,'f32')])['tick']
        report['recovery_read_seconds']=time.monotonic()-began
        report['status']='complete';guard.check(force=True)
    except BaseException as exc:
        report.update(status='failed',error=f'{type(exc).__name__}: {exc}');raise
    finally:
        if env:env.close()
        if process:stop_instance(process)
        report['source_unchanged']={k:hashlib.sha256(Path(manifest[k]).read_bytes()).hexdigest()==v for k,v in before.items()}
        report['storage_guard']=guard.report();(a.output/'clock.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))


if __name__=='__main__':main()
