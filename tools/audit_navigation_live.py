"""Bounded private-input calibration without learning or game-memory writes."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import time
import numpy as np
from src.environment.pcsx2_backend import Field
from tools.cleanrl_env import make_factory
from tools.storage_guard import StorageGuard
from tools.train_session import start_instance,stop_instance,configure_speed


def pose(env):
    p=env.unwrapped._last.observation['player']
    return dict(position=[float(p[i])*10000 for i in (0,1,2)],heading=float(p[5])*32768)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--cycles',type=int,choices=(1,2,3),default=1)
    p.add_argument('--forward-updates',type=int,choices=(4,8,12,16))
    p.add_argument('--navigation-reward',choices=('potential_v1','distance_cost_v1'))
    a=p.parse_args();guard=StorageGuard(a.output);guard.check(force=True);a.output.mkdir(parents=True,exist_ok=False)
    manifest=json.loads(Path('derived/training/emulator/instance.json').read_text())
    hashes={k:hashlib.sha256(Path(manifest[k]).read_bytes()).hexdigest() for k in ('source_settings','source_save')}
    rows=[];published=[];process=env=None;started=time.monotonic();status='running';error=None
    try:
        for schedule,speed in enumerate((1,100)*a.cycles):
            process=start_instance(manifest,unlimited=configure_speed(manifest,speed))
            for duration in (4,16):
                config=json.loads(Path(manifest['environment_config']).read_text())
                config.update(pose_only=True,navigation_door_only=True,interaction_clock='private_process_boundary_v1',semantic_timing=dict(move=duration))
                config['semantic_timing']['forward']=a.forward_updates or duration
                config.pop('learning_objective',None)
                if a.navigation_reward:
                    config['learning_objective']=dict(gamma=.999,reference_updates=30,potential_scale=0. if a.navigation_reward=='distance_cost_v1' else .5,
                        task=json.loads(Path('data/tasks/restaurant_door.json').read_text()),navigation_reward=a.navigation_reward,navigation_cost_per_second=.001)
                env=make_factory(config,action_set='semantic',encoder='legacy')()
                backend=env.unwrapped.backend;original=backend.apply;published=[]
                def traced(action):
                    original(action)
                    stamp=backend.client.read([Field('tick',0x830D08,'f32'),Field('ui_tick',0x300974,'u32')])
                    published.append(stamp)
                backend.apply=traced
                for action in range(5):
                    obs,info=env.reset()
                    reset_proof=info.get('diagnostics',{}).get('reset_reload')
                    for repeat in range(3):
                        guard.check()
                        if time.monotonic()-started>180:raise TimeoutError('Calibration wall budget reached')
                        before=pose(env);begin=env.unwrapped._last.tick;published.clear()
                        after_obs,reward,term,trunc,info=env.step(np.int64(action));after=pose(env)
                        row=dict(cycle=schedule//2,speed=speed,duration=duration,forward_duration=a.forward_updates or duration,action=action,repeat=repeat,reset_proof=reset_proof,before=before,after=after,
                            observation_before=obs.tolist(),observation_after=after_obs.tolist(),reward=reward,start_tick=begin,end_tick=info['game_counter'],
                            published_clocks=list(published),info=info,position_delta=math.dist(before['position'],after['position']),
                            heading_delta=(after['heading']-before['heading']+32768)%65536-32768)
                        rows.append(row);obs=after_obs
                        if term or trunc:raise RuntimeError('Unexpected episode end during calibration')
                        if info['diagnostics']['player_health']<1800:raise RuntimeError('Calibration health guard reached')
                env.close();env=None
            stop_instance(process);process=None
        status='complete'
    except BaseException as exc:status='failed';error=f'{type(exc).__name__}: {exc}';raise
    finally:
        failure_context=dict(last_snapshot_tick=env.unwrapped._last.tick,published_clocks=published) if env and env.unwrapped._last else None
        if env:env.close()
        if process:stop_instance(process)
        report=dict(status=status,error=error,failure_context=failure_context,training=False,instrumentation='one lightweight counter read after each input publication; no game-consumption acknowledgement',
            rows=rows,wall_seconds=time.monotonic()-started,source_unchanged={k:hashlib.sha256(Path(manifest[k]).read_bytes()).hexdigest()==v for k,v in hashes.items()})
        (a.output/'calibration.json').write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps({k:v for k,v in report.items() if k!='rows'}))


if __name__=='__main__':main()
