import argparse
from datetime import datetime,timezone
import json
from pathlib import Path

import numpy as np

from src.environment.outbreak_env import OutbreakEnv
from src.environment.telemetry_backend import TelemetryBackend
from tools.train_session import start_instance,stop_instance


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--live',action='store_true')
    p.add_argument('--instance',type=Path,default=Path('derived/training/emulator/instance.json'))
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if not a.live:p.error('--live required; loads the private save and sends owned virtual inputs')
    if a.output.exists():p.error('Output already exists')
    manifest=json.loads(a.instance.read_text());config=json.loads(Path(manifest['environment_config']).read_text())
    config.update(raw_menu_buttons=True,exclude_raw_pause=False)
    process=start_instance(manifest);env=None;rows=[];error=None
    try:
        backend=TelemetryBackend(config);env=OutbreakEnv(backend,**config['env'])
        _,info=env.reset()
        if info['diagnostics']['ui']['kind']!=0:raise RuntimeError('Raw menu test requires gameplay reset')
        for name,index,expected in (('inventory_open',9,1),('inventory_close',9,0),('pause_open',10,4),('pause_close',10,0)):
            env.updates_per_action=2;env.step(np.zeros(11,dtype=np.int64))
            action=np.zeros(11,dtype=np.int64);action[index]=1
            env.updates_per_action=6;_,_,term,trunc,press=env.step(action)
            if term or trunc:raise RuntimeError('Raw menu press unexpectedly ended/truncated episode')
            env.updates_per_action=24;_,_,term,trunc,info=env.step(np.zeros(11,dtype=np.int64))
            rows.append(dict(name=name,action=action.tolist(),press=press,after=info))
            if term or trunc or info['diagnostics']['ui'].get('kind')!=expected:
                raise RuntimeError(f'Raw menu transition not observed: {name}')
        env.reset()
    except BaseException as exc:
        error=f'{type(exc).__name__}: {exc}'
        raise
    finally:
        try:
            if env:env.close()
        finally:
            stop_instance(process)
            a.output.parent.mkdir(parents=True,exist_ok=True)
            report=dict(recorded_utc=datetime.now(timezone.utc).isoformat(),status='failed' if error else 'passed',
                        error=error,events=rows,physical_device_settings_changed=False)
            with a.output.open('x',encoding='utf-8') as stream:json.dump(report,stream,indent=2)
            print(json.dumps(dict(status=report['status'],events=len(rows),error=error)))


if __name__=='__main__':main()
