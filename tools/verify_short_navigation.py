"""Check a short straight target without providing trajectories to a learner."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np
from tools.cleanrl_env import make_factory
from tools.storage_guard import StorageGuard
from tools.train_session import start_instance,stop_instance,configure_speed


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--task',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();guard=StorageGuard(a.output);guard.check(force=True);a.output.mkdir(parents=True,exist_ok=False)
    manifest=json.loads(Path('derived/training/emulator/instance.json').read_text());task=json.loads(a.task.read_text())
    hashes={k:hashlib.sha256(Path(manifest[k]).read_bytes()).hexdigest() for k in ('source_settings','source_save')}
    process=env=None;rows=[];status='running';error=None;began=time.monotonic()
    try:
        process=start_instance(manifest,unlimited=configure_speed(manifest,100))
        config=json.loads(Path(manifest['environment_config']).read_text())
        config.update(pose_only=True,navigation_door_only=True,interaction_clock='private_process_boundary_v1')
        config['learning_objective']=dict(gamma=.95,reference_updates=30,potential_scale=0.,task=task,navigation_reward='distance_cost_v1',navigation_cost_per_second=.001)
        env=make_factory(config,action_set='semantic',encoder='legacy')()
        for trial in range(3):
            _,info=env.reset();start=info['game_counter']
            for step in range(12):
                guard.check()
                if time.monotonic()-began>120:raise TimeoutError('Short-target verification limit')
                _,reward,term,trunc,info=env.step(np.int64(1))
                rows.append(dict(trial=trial,step=step+1,distance=info['task_distance'],reward=reward,health=info['diagnostics']['player_health'],task_success=info['task_success']))
                if info['diagnostics']['player_health']!=2000:raise RuntimeError('Short route was not damage-free')
                if term or trunc:
                    if not info['task_success']:raise RuntimeError('Short target not verified reachable')
                    rows[-1]['game_seconds']=(info['game_counter']-start)/30;break
            else:raise RuntimeError('Forward-only calibration did not reach short target')
        status='complete'
    except BaseException as exc:status='failed';error=f'{type(exc).__name__}: {exc}';raise
    finally:
        if env:env.close()
        if process:stop_instance(process)
        result=dict(status=status,error=error,scripted_calibration=True,used_for_training=False,task=task,rows=rows,
            source_unchanged={k:hashlib.sha256(Path(manifest[k]).read_bytes()).hexdigest()==v for k,v in hashes.items()})
        (a.output/'verification.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))


if __name__=='__main__':main()
