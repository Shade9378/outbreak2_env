"""Collect exact semantic-action demonstrations from bounded scripted steering."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import time
import numpy as np
from tools.cleanrl_env import make_factory
from tools.storage_guard import StorageGuard
from tools.train_session import start_instance,stop_instance,configure_speed


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--task',type=Path,required=True);p.add_argument('--episodes',type=int,default=3)
    p.add_argument('--recovery-perturbations',action='store_true');a=p.parse_args()
    guard=StorageGuard(a.output);guard.check(force=True);a.output.mkdir(parents=True,exist_ok=False)
    task=json.loads(a.task.read_text());manifest=json.loads(Path('derived/training/emulator/instance.json').read_text())
    hashes={k:hashlib.sha256(Path(manifest[k]).read_bytes()).hexdigest() for k in ('source_settings','source_save')}
    env=process=None;observations=[];next_observations=[];actions=[];terminals=[];episode_ids=[];summaries=[];status='running';error=None
    try:
        process=start_instance(manifest,unlimited=configure_speed(manifest,100))
        config=json.loads(Path(manifest['environment_config']).read_text());config['interaction_clock']='private_process_boundary_v1'
        config['learning_objective']=dict(gamma=.999,reference_updates=30,potential_scale=.5,event_potential=False,task=task)
        env=make_factory(config,action_set='semantic',encoder='map_state_v1')()
        for episode in range(a.episodes):
            obs,info=env.reset();waypoints=[[12000,12200],[12000,13400],[12700,14200],task['position']];index=0;begin=time.monotonic();stalls=0
            perturbed=set()
            if a.recovery_perturbations:
                for _ in range(episode%4):
                    obs,_,term,trunc,info=env.step(np.int64(3 if episode%2 else 4))
                    if term or trunc:raise RuntimeError('Initial perturbation ended the episode')
            for step in range(400):
                guard.check();state=env.unwrapped._last.observation
                if not all(state['player_valid'][i] for i in (0,2,5)) or not state['room_valid'][0]:
                    obs,_,term,trunc,info=env.step(np.int64(0))
                    if term or trunc:raise RuntimeError('Teacher could not recover a coherent pose')
                    continue
                point=[float(state['player'][0])*10000,float(state['player'][2])*10000];heading=float(state['player'][5])*32768
                if time.monotonic()-begin>120 or info['diagnostics']['player_health']<500:raise RuntimeError('Demonstration health/time guard')
                while index<len(waypoints)-1 and math.dist(point,waypoints[index])<180:index+=1
                if a.recovery_perturbations and index and index not in perturbed:
                    perturbed.add(index)
                    for _ in range(1+episode%3):
                        obs,_,term,trunc,info=env.step(np.int64(3 if (episode+index)%2 else 4))
                        if term or trunc:raise RuntimeError('Recovery perturbation ended the episode')
                    continue
                target=waypoints[index];desired=math.atan2(target[0]-point[0],target[1]-point[1])*65536/math.tau
                error_angle=(desired-heading+32768)%65536-32768
                if abs(error_angle)>2500:action=3 if error_angle>0 else 4
                elif abs(error_angle)>700:action=6 if error_angle>0 else 7
                else:action=5
                new,reward,term,trunc,info=env.step(np.int64(action));after=env.unwrapped._last.observation
                newpoint=[float(after['player'][0])*10000,float(after['player'][2])*10000]
                observations.append(obs.copy());next_observations.append(new.copy());actions.append(action);episode_ids.append(episode);terminals.append(float(term))
                obs=new;stalls=stalls+1 if action in (5,6,7) and math.dist(point,newpoint)<2 else 0
                if stalls>24:raise RuntimeError('Semantic teacher stalled; no successful dataset claimed')
                if term or trunc:
                    if not info.get('task_success'):raise RuntimeError('Teacher failed the actual door objective')
                    summaries.append(dict(episode=episode,steps=step+1,task_success=True,health=info['diagnostics']['player_health'],final_distance=info['task_distance']))
                    break
            else:raise RuntimeError('Semantic teacher reached its decision limit')
        np.savez_compressed(a.output/'demonstrations.npz',observations=np.stack(observations),next_observations=np.stack(next_observations),
            actions=np.asarray(actions,np.int64),terminals=np.asarray(terminals,np.float32),episode_ids=np.asarray(episode_ids,np.int64))
        status='complete'
    except BaseException as exc:status='failed';error=f'{type(exc).__name__}: {exc}';raise
    finally:
        interface=env.interface if env else None
        if env:env.close()
        if process:stop_instance(process)
        report=dict(schema='outbreak.semantic_demonstrations.v1',status=status,error=error,scripted_teacher=True,learned_policy=False,
            interface=interface,task=task,recovery_perturbations=a.recovery_perturbations,samples=len(actions),episodes=summaries,action_counts={str(v):actions.count(v) for v in sorted(set(actions))},
            dataset_purpose='Behavior cloning only; perturbation/recovery-wait actions are omitted, so rows need not be consecutive. Stored next_observations are actual step results',
            source_unchanged={k:hashlib.sha256(Path(manifest[k]).read_bytes()).hexdigest()==v for k,v in hashes.items()})
        (a.output/'demonstrations.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items() if k!='interface'}))


if __name__=='__main__':main()
