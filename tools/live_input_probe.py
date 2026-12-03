"""Bounded interactive input probe with neutral timeout and unchanged save file."""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import queue
import sys
import threading
import time
import numpy as np
from src.environment.telemetry_backend import TelemetryBackend
from src.environment.pcsx2_backend import verify_state_hash
from src.environment.outbreak_env import OutbreakEnv


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--live',action='store_true')
    p.add_argument('--config',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--seconds',type=float,default=300)
    a=p.parse_args()
    if not a.live:p.error('Explicit --live required for controller/reset probing')
    if not 1<=a.seconds<=600:raise ValueError('Probe duration must be1..600 seconds')
    config=json.loads(a.config.read_text(encoding='utf-8'))
    backend=None;env=None;started=time.monotonic();commands=queue.Queue()
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('x',encoding='utf-8') as log:
        def emit(value):
            row=dict(recorded_utc=datetime.now(timezone.utc).isoformat(),**value)
            line=json.dumps(row,allow_nan=False)
            log.write(line+'\n');log.flush();print(line,flush=True)
        def incoming():
            for line in sys.stdin:commands.put(line)
            commands.put('quit')
        try:
            backend=TelemetryBackend(config)
            backend.release()
            env=OutbreakEnv(backend,**config.get('env',{}))
            def snapshot():
                values=backend.client.read(backend.fields)
                names=('tick','position_a','position_height','position_b','heading','health','action_category',
                    'action_id','action_phase','door_interaction_variant','door_traversal_mode',
                    'resource_scenario','resource_room','resource_variant','aim_angle')
                return {k:values.get(k) for k in names}
            emit(dict(event='ready',slot=config['reset']['slot'],input_neutral=True,snapshot=snapshot()))
            threading.Thread(target=incoming,daemon=True).start()
            while time.monotonic()-started<a.seconds:
                try:line=commands.get(timeout=.25).strip()
                except queue.Empty:continue
                if line=='quit':break
                if line=='read':emit(dict(event='read',snapshot=snapshot()));continue
                if line=='reset':
                    env.reset();emit(dict(event='reset',snapshot=snapshot()));continue
                command=json.loads(line)
                if command.get('command')!='action':raise ValueError('Unknown probe command')
                action=np.asarray(command['action'],np.int64)
                hold=command.get('updates',4)
                if not isinstance(hold,int) or not 1<=hold<=30:raise ValueError('Action hold must be1..30 counter units')
                before=snapshot();env.updates_per_action=hold
                if env._last is not None and not env._needs_reset:env.synchronize()
                t=time.monotonic();_,reward,term,trunc,info=env.step(action)
                emit(dict(event='action',action=action.tolist(),requested_updates=hold,seconds=time.monotonic()-t,
                    before=before,after=snapshot(),terminated=term,truncated=trunc,info=info))
        except BaseException as exc:
            emit(dict(event='failed',error=f'{type(exc).__name__}: {exc}'))
            raise
        finally:
            if env:env.close()
            elif backend:backend.close()
            verify_state_hash(config['reset'])
            emit(dict(event='closed',save_file_unchanged=True))


if __name__=='__main__':main()
