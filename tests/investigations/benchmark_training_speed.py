"""Measure private-emulator speed and basic counter-driven input timing."""
import json
from pathlib import Path
import time
import numpy as np
from tools.train_session import configure_speed,start_instance,stop_instance
from src.environment.telemetry_backend import TelemetryBackend
from src.environment.outbreak_env import OutbreakEnv
from src.environment.pcsx2_backend import Field


def main():
    path=Path('derived/training/emulator/instance.json');manifest=json.loads(path.read_text())
    reports=[]
    try:
        for speed in (1,4,100):
            process=start_instance(manifest,unlimited=configure_speed(manifest,speed))
            env=None
            try:
                config=json.loads(Path(manifest['environment_config']).read_text())
                backend=TelemetryBackend(config)
                env=OutbreakEnv(backend,**dict(config['env'],reward_mode='zero'))
                env.reset();field=[Field('tick',0x830D08,'f32')]
                start=backend.client.read(field)['tick'];began=time.monotonic()
                time.sleep(2)
                finish=backend.client.read(field)['tick'];duration=time.monotonic()-began
                env.reset();env.updates_per_action=12;actions=[]
                for direction in (3,4,3,4):
                    heading=backend.client.read([Field('h',0x4C5EA2,'i16')])['h']
                    _,_,term,trunc,info=env.step(np.array([direction,0,0,0,0,0,0,0,0]))
                    after=backend.client.read([Field('h',0x4C5EA2,'i16')])['h']
                    actions.append(dict(direction=direction,heading_delta=(after-heading+32768)%65536-32768,elapsed=info['elapsed_updates'],overshoot=info['action_overshoot'],terminated=term,truncated=trunc))
                report=dict(requested_speed=speed,counter_units_per_second=(finish-start)/duration,actions=actions,input_backend=config['input_backend'],reset_slot=config['reset']['slot'],pid=process.pid)
                reports.append(report);print(json.dumps(report),flush=True)
            finally:
                if env:env.close()
                stop_instance(process)
    finally:
        configure_speed(manifest,1)
        Path('derived/runtime/local_input_speed_benchmark.json').write_text(json.dumps(reports,indent=2)+'\n')


if __name__=='__main__':main()
