"""Frozen-policy entry diagnostic with explicitly labeled partial reset ablation."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import time
from types import SimpleNamespace
import numpy as np
import torch
from tools.bounded_log import BoundedLog,diagnostic_event,navigation_pose
from tools.cleanrl_env import make_factory
from tools.cleanrl_models import make_agent
from tools.cleanrl_runtime import upstream_module
from tools.storage_guard import StorageGuard
from tools.train_session import configure_speed,start_instance,stop_instance


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--episodes',type=int,default=3);a=p.parse_args()
    if not 1<=a.episodes<=3:raise ValueError('Bounded diagnostic requires 1..3 episodes')
    guard=StorageGuard(a.output);guard.check(force=True);a.output.mkdir(parents=True,exist_ok=False)
    checkpoint=Path('derived/training/v4_continuation_20261128/training/last.pt')
    saved=torch.load(checkpoint,map_location='cpu',weights_only=True);torch.set_num_threads(1)
    if torch.version.cuda is not None:raise RuntimeError('CPU-only profile required')
    manifest=json.loads(Path('derived/training/emulator/instance.json').read_text())
    hashes={key:hashlib.sha256(Path(manifest[key]).read_bytes()).hexdigest() for key in ('source_save','source_settings')}
    result=dict(status='running',training=False,episodes=[],
        caveat='Human zombies and pooled pickups suppressed; other scripted readable documents not yet removed')
    process=env=log=None;started=time.monotonic()
    try:
        process=start_instance(manifest,unlimited=configure_speed(manifest,1))
        config=json.loads(Path(manifest['environment_config']).read_text())
        for key in ('pose_only','navigation_door_only','semantic_timing','interaction_clock','navigation_feedback','learning_objective'):
            config[key]=copy.deepcopy(saved['configuration']['environment'][key])
        config['learning_objective']['task']=json.loads(Path('data/tasks/restaurant_entry.json').read_text())
        config['navigation_setup']=dict(version='private_navigation_ablation_v1')
        env=make_factory(config,action_set='semantic')()
        expected=copy.deepcopy(saved['interface']);actual=copy.deepcopy(env.interface)
        for description in (expected,actual):
            description.pop('learning_objective',None);description.pop('navigation_setup',None)
        if actual!=expected:raise RuntimeError('Frozen-policy input/action contract changed')
        agent=make_agent(upstream_module(False).Agent,SimpleNamespace(single_observation_space=env.observation_space,
            single_action_space=env.action_space),env.interface);agent.load_state_dict(saved['agent']);agent.eval()
        log=BoundedLog(a.output/'steps.jsonl',4*1024**2,2);torch.manual_seed(20261202)
        for trial in range(a.episodes):
            obs,info=env.reset();begin=info['game_counter'];interactions=0;seen_traversal=False;hp_min=2000
            for step in range(1,513):
                guard.check()
                if Path('STOP_POLICY').exists() or time.monotonic()-started>900:raise TimeoutError('Diagnostic stop budget')
                with torch.inference_mode():action=int(torch.distributions.Categorical(logits=agent.actor(torch.tensor(obs[None]))).sample())
                interactions+=action==4
                obs,reward,term,trunc,info=env.step(np.int64(action));d=info['diagnostics']
                hp_min=min(hp_min,d['player_health'])
                seen_traversal|=d.get('control_blocked') is True or bool(info.get('traversal_wait_updates',0))
                if d['player_health']!=2000:raise RuntimeError('Damage invalidated the enemy-free diagnostic')
                row=diagnostic_event(dict(kind='policy_step',trial=trial,step=step,action=action,reward=reward,
                    terminated=term,truncated=trunc,info=info,navigation_pose=navigation_pose(obs,env.interface)))
                log.write(json.dumps(row,separators=(',',':'))+'\n');log.flush()
                if term or trunc or info['game_counter']-begin>=5400:break
            row=dict(trial=trial,decisions=step,entered=bool(info['task_success']),room=d.get('room'),
                interact_actions=interactions,observed_traversal=seen_traversal,min_health=hp_min,
                final_health=d['player_health'],closest=info['task_best_distance'])
            result['episodes'].append(row);print(json.dumps(row),flush=True)
            (a.output/'result.json').write_text(json.dumps(result,indent=2)+'\n')
        result['status']='complete'
    except BaseException as exc:
        result.update(status='stopped',error=f'{type(exc).__name__}: {exc}');raise
    finally:
        if env is not None:env.close()
        if log is not None:log.close()
        if process is not None:stop_instance(process)
        result['source_unchanged']={key:hashlib.sha256(Path(manifest[key]).read_bytes()).hexdigest()==value for key,value in hashes.items()}
        result['wall_seconds']=time.monotonic()-started
        (a.output/'result.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':main()
