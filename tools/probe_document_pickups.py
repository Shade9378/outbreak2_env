"""Private-instance file-trigger census and bounded causal pickup checks, never training."""
import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import time
import numpy as np
import torch
from src.environment.document_pickups import DocumentWhitelist
from src.environment.pcsx2_backend import Field
from tools.bounded_log import navigation_pose
from tools.cleanrl_env import make_factory
from tools.storage_guard import StorageGuard
from tools.train_session import configure_speed,start_instance,stop_instance


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--interactions',action='store_true');a=p.parse_args()
    guard=StorageGuard(a.output);guard.check(force=True);a.output.mkdir(parents=True,exist_ok=False)
    manifest=json.loads(Path('derived/training/emulator/instance.json').read_text())
    source={key:hashlib.sha256(Path(manifest[key]).read_bytes()).hexdigest() for key in ('source_save','source_settings')}
    process=env=None;result=dict(status='running',training=False,resets=[]);started=time.monotonic()
    try:
        process=start_instance(manifest,unlimited=configure_speed(manifest,1))
        config=json.loads(Path(manifest['environment_config']).read_text())
        saved=torch.load('derived/training/v4_continuation_20261128/training/last.pt',map_location='cpu',weights_only=True)
        for key in ('pose_only','navigation_door_only','semantic_timing','interaction_clock','navigation_feedback'):
            config[key]=copy.deepcopy(saved['configuration']['environment'][key])
        config.pop('learning_objective',None)
        config['navigation_setup']=dict(version='private_navigation_ablation_v1',documents='joseph_only')
        env=make_factory(config,action_set='semantic')();backend=env.unwrapped.backend;client=backend.client
        def active(fn):
            guard.check();env.clock.resume()
            try:return fn()
            finally:env.clock.freeze()
        def flags():
            return active(lambda:client.read([Field('files',0x4DA160,'u32'),Field('events',0x3D4EFC,'u32')]))
        for index in range(3):
            obs,info=env.reset()
            header,rows=active(backend.documents.read)
            result['resets'].append(dict(index=index,room=header['room'],files=rows,flags=flags(),
                setup=info['diagnostics']['navigation_setup']))
            print(json.dumps(result['resets'][-1]),flush=True)
        if a.interactions:
            origin=active(lambda:client.read([Field('a',0x4C5E48,'f32'),Field('b',0x4C5E50,'f32')]))
            def step(action):
                nonlocal obs,info
                if time.monotonic()-started>600 or Path('STOP_POLICY').exists():raise TimeoutError('File probe budget')
                guard.check();obs,_,term,trunc,info=env.step(np.int64(action))
                if term or trunc or info['diagnostics']['player_health']!=2000:raise RuntimeError('File probe health/outcome guard')
            def goto(target,tolerance=70):
                for _ in range(160):
                    pose=navigation_pose(obs,env.interface);point=(origin['a']+1000*pose[0],origin['b']+1000*pose[2])
                    dx,dz=target[0]-point[0],target[1]-point[1]
                    if math.hypot(dx,dz)<tolerance:return
                    error=(math.atan2(dx,dz)-math.atan2(pose[3],pose[4])+math.pi)%(2*math.pi)-math.pi
                    step((2 if error>0 else 3) if abs(error)>.2 else 1)
                raise RuntimeError('Scripted probe approach stalled')
            goto((12000,12200),150);goto((12000,13400),150);goto((12700,14200),150)
            goto((13150,14700),80)
            for _ in range(24):
                step(4)
                if info['diagnostics']['room']==1:break
                step(2)
            if info['diagnostics']['room']!=1:raise RuntimeError('File probe did not enter restaurant')
            header,rows=active(backend.documents.read);result['restaurant_files_before']=rows
            notebook=next(row for row in rows if row['payload']==2)
            points=active(lambda:client.read([Field(str(i),notebook['address']+i*4,'u32') for i in range(8)]))
            points={key:value if value<0x80000000 else value-0x100000000 for key,value in points.items()}
            center=(sum(points[str(i)] for i in (0,2,4,6))/4,sum(points[str(i)] for i in (1,3,5,7))/4)
            result['notebook_region_center']=center;result['flags_before_notebook']=flags()
            goto(center,55)
            for _ in range(24):
                step(4)
                current=flags()
                if current['files']&4:
                    result['flags_after_notebook']=current;break
                step(2)
            else:raise RuntimeError('Notebook did not become collectible')
            result['notebook_pickup_verified']=bool(result['flags_after_notebook']['files']&4 and
                result['flags_after_notebook']['events']&128 and not result['flags_before_notebook']['files']&4)
            if not result['notebook_pickup_verified']:raise RuntimeError('Notebook identity check failed')
        result['status']='complete'
    except BaseException as exc:
        result.update(status='failed',error=f'{type(exc).__name__}: {exc}');raise
    finally:
        if env is not None:env.close()
        if process is not None:stop_instance(process)
        result['source_unchanged']={key:hashlib.sha256(Path(manifest[key]).read_bytes()).hexdigest()==value for key,value in source.items()}
        (a.output/'result.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':main()
