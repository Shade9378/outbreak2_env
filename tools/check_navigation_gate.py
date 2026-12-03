"""Build and verify a nearby-location task from an observed safe movement."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import numpy as np
from tools.cleanrl_env import make_factory
from tools.train_session import start_instance,stop_instance,configure_speed
from tools.storage_guard import StorageGuard


def position(env):
    obs=env.unwrapped._last.observation
    return [float(obs['player'][0])*10000,float(obs['player'][2])*10000]


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    guard=StorageGuard(a.output);guard.check(force=True);a.output.mkdir(parents=True,exist_ok=False)
    manifest=json.loads(Path('derived/training/emulator/instance.json').read_text());process=env=None;report={'status':'running'}
    hashes={k:hashlib.sha256(Path(manifest[k]).read_bytes()).hexdigest() for k in ('source_settings','source_save')}
    try:
        process=start_instance(manifest,unlimited=configure_speed(manifest,100))
        config=json.loads(Path(manifest['environment_config']).read_text());config['interaction_clock']='private_process_boundary_v1'
        config['learning_objective']=dict(gamma=.99,reference_updates=30,potential_scale=0.,event_potential=False)
        env=make_factory(config,action_set='semantic',encoder='map_state_v1')();_,info=env.reset();start=position(env)
        trajectory=[]
        for i in range(12):
            guard.check();_,_,term,trunc,info=env.step(np.int64(5));point=position(env)
            trajectory.append(dict(position=point,counter=info['game_counter']))
            if term or trunc:raise RuntimeError('Calibration movement ended the game')
            if math.dist(start,point)>=200:break
        else:raise RuntimeError('No short reachable forward target found; no calibration task fabricated')
        room=env.unwrapped._last.observation['room'];rid='%03d%02d%02d'%tuple(round(float(v)*1000) for v in room)
        task=dict(kind='reach_location',room=rid,position=point,radius=60,horizon=64,distance_scale=300)
        report.update(start=start,probe=trajectory,task=task)
        (a.output/'task.json').write_text(json.dumps(task,indent=2)+'\n');env.close();env=None
        config['learning_objective'].update(task=task,potential_scale=.25)
        env=make_factory(config,action_set='semantic',encoder='map_state_v1')();env.reset();validation=[]
        for i in range(16):
            _,reward,term,trunc,info=env.step(np.int64(5))
            validation.append(dict(position=position(env),reward=reward,task_success=info['task_success'],reward_terms=info['reward_terms']))
            if term or trunc:break
        if not info.get('task_success') or info.get('success'):raise RuntimeError('Nearby-location replay did not produce distinct task success')
        report.update(status='complete',replay=validation,game_clear=info['success']);guard.check(force=True)
    except BaseException as exc:report.update(status='failed',error=f'{type(exc).__name__}: {exc}');raise
    finally:
        if env:env.close()
        if process:stop_instance(process)
        report['source_unchanged']={k:hashlib.sha256(Path(manifest[k]).read_bytes()).hexdigest()==v for k,v in hashes.items()}
        (a.output/'navigation.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))


if __name__=='__main__':main()
