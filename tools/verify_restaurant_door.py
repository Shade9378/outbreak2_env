"""Verify the restaurant entrance target using bounded private-instance steering."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import time
import numpy as np
from src.environment.cleanrl_adapter import CleanRLActionEnv
from tools.cleanrl_env import make_factory
from tools.storage_guard import StorageGuard
from tools.train_session import start_instance,stop_instance,configure_speed


def actor(env):
    state=env.unwrapped._last.observation
    return [float(state['player'][0])*10000,float(state['player'][2])*10000],float(state['player'][5])*32768


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    guard=StorageGuard(a.output);guard.check(force=True);a.output.mkdir(parents=True,exist_ok=False)
    scenario=json.loads(Path('derived/wild_things_scenario.json').read_text())
    door=next(d for d in scenario['rooms']['0400300']['doors'] if d.get('candidate_target_room')=='0400100')
    polygon=door['polygon_xz'];center=[sum(v[i] for v in polygon)/len(polygon) for i in range(2)]
    task=dict(kind='reach_location',name='reach_restaurant_door',room='0400300',position=center,radius=180,
        horizon=512,distance_scale=4000,door_index=door['field_0x30_raw'],door_target_room='0400100',
        success_definition='Reach entrance approach within 180 world units; opening/crossing is not required')
    manifest=json.loads(Path('derived/training/emulator/instance.json').read_text());env=process=None
    hashes={k:hashlib.sha256(Path(manifest[k]).read_bytes()).hexdigest() for k in ('source_settings','source_save')}
    report=dict(status='running',task=task,scripted_controller=True,learned_policy=False,trajectory=[]);began=time.monotonic()
    try:
        process=start_instance(manifest,unlimited=configure_speed(manifest,100))
        config=json.loads(Path(manifest['environment_config']).read_text());config['interaction_clock']='private_process_boundary_v1'
        config['learning_objective']=dict(gamma=1.,reference_updates=30,potential_scale=.25,event_potential=False,task=task)
        env=make_factory(config,action_set='raw',encoder='map_state_v1')();_,info=env.reset();report['start']=actor(env)[0]
        waypoints=[[12000,12200],[12000,13400],[12700,14200],center];stalls=0;previous=None;success=False
        for target in waypoints:
            for _ in range(140):
                guard.check();point,heading=actor(env);distance=math.dist(point,target)
                if target!=center and distance<160:break
                if time.monotonic()-began>120 or info['diagnostics']['player_health']<500:raise RuntimeError('Door verification health/time guard reached')
                desired=math.atan2(target[0]-point[0],target[1]-point[1])*65536/math.tau
                error=(desired-heading+32768)%65536-32768;turn=abs(error)>1800
                direction=(3 if error>0 else 4) if turn else 1
                updates=min(4,max(1,int(abs(error)/1000))) if turn else min(24,max(4,int(distance/12)))
                env.unwrapped.updates_per_action=updates
                action=CleanRLActionEnv.encode_tank(np.array([direction,0,0,int(not turn),0,0,0,0,0],np.int64))
                _,reward,term,trunc,info=env.step(np.int64(action));after=actor(env)[0]
                report['trajectory'].append(dict(position=after,heading=actor(env)[1],direction=direction,updates=updates,
                    goal_distance=math.dist(after,center),health=info['diagnostics']['player_health'],reward=reward))
                if previous is not None and not turn:stalls=stalls+1 if math.dist(after,previous)<5 else 0
                previous=after
                if stalls>=8:raise RuntimeError('Door approach stalled; target not declared reachable')
                if info.get('task_success'):success=True;break
                if term or trunc:raise RuntimeError('Verification episode ended before door approach')
            if success:break
        if not success:raise RuntimeError('Scripted route did not reach the restaurant door')
        report.update(status='complete',final_position=actor(env)[0],final_distance=math.dist(actor(env)[0],center),game_clear=info['success'])
        (a.output/'task.json').write_text(json.dumps(task,indent=2)+'\n')
    except BaseException as exc:report.update(status='failed',error=f'{type(exc).__name__}: {exc}');raise
    finally:
        if env:env.close()
        if process:stop_instance(process)
        report['wall_seconds']=time.monotonic()-began
        report['source_unchanged']={k:hashlib.sha256(Path(manifest[k]).read_bytes()).hexdigest()==v for k,v in hashes.items()}
        (a.output/'verification.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items() if k!='trajectory'}))


if __name__=='__main__':main()
