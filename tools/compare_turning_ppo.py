"""Bounded scratch PPO comparison with independently hashed turning recipes."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import time
from tools.cleanrl_env import make_factory
from tools.cleanrl_runtime import Runtime
from tools.storage_guard import StorageGuard
from tools.train_door_transfer import DoorRuntime
from tools.train_session import configure_speed, start_instance, stop_instance


class ScratchRuntime(DoorRuntime):
    agent = Runtime.agent


def learning_settings(preset=None):
    if preset is None:
        return dict(gamma=.95,reference_updates=30,potential_scale=0.,
            task=json.loads(Path('data/tasks/restaurant_door.json').read_text()),
            navigation_reward='distance_cost_v1',navigation_cost_per_second=.001),dict(gamma=.95,gae_lambda=.97)
    data=json.loads(preset.read_text())
    objective=data['learning_objective'];ppo=data['ppo']
    if data.get('observation_preset') not in (None,'pose_action_feedback_v1'):
        raise ValueError('Unknown navigation observation preset')
    if data.get('schema')!='outbreak.navigation_learning_preset.v1' or not {'gamma','gae_lambda'}<=set(ppo) or set(ppo)-{'gamma','gae_lambda','clip_vloss'}:
        raise ValueError('Invalid navigation learning preset')
    if objective.get('task')!=json.loads(Path('data/tasks/restaurant_door.json').read_text()):
        raise ValueError('Preset must preserve the exact restaurant task')
    if ppo['gamma']!=objective.get('gamma') or not all(math.isfinite(ppo[k]) and 0<ppo[k]<=1 for k in ('gamma','gae_lambda')):
        raise ValueError('Preset gamma/trace mismatch or invalid value')
    if 'clip_vloss' in ppo and not isinstance(ppo['clip_vloss'],bool):raise ValueError('clip_vloss must be boolean')
    if objective.get('reference_updates')!=30:raise ValueError('Preset must use game seconds')
    return objective,ppo


def train(output, turn, steps, preset=None, device='cuda'):
    objective,ppo=learning_settings(preset)
    guard=StorageGuard(output);guard.check(force=True)
    output.mkdir(parents=True,exist_ok=False)
    manifest=json.loads(Path('derived/training/emulator/instance.json').read_text())
    original={key:hashlib.sha256(Path(manifest[key]).read_bytes()).hexdigest()
              for key in ('source_settings','source_save')}
    process=None
    result=dict(status='running',scratch=True,demonstrations=False,turn_updates=turn)
    try:
        if Path('STOP_POLICY').exists():raise RuntimeError('Operator stop marker present')
        process=start_instance(manifest,unlimited=configure_speed(manifest,1))
        config=json.loads(Path(manifest['environment_config']).read_text())
        if config['reset']['slot']!=3 or config.get('input_backend')!='local_shared' or config['port']!=28111:
            raise ValueError('Require owned local input, save3 and private PINE28111')
        config.update(pose_only=True,navigation_door_only=True,
                      interaction_clock='private_process_boundary_v1',
                      semantic_timing=dict(forward=12,move=4,turn=turn))
        config['navigation_feedback']=bool(preset and json.loads(preset.read_text()).get('observation_preset')=='pose_action_feedback_v1')
        config['learning_objective']=objective
        deadline=time.monotonic()+1200
        factory=make_factory(config,action_set='semantic',encoder='legacy',
            stop_requested=lambda:Path('STOP_POLICY').exists() or time.monotonic()>=deadline)
        runtime=ScratchRuntime(factory,output/'training',
            dict(total_timesteps=steps,num_steps=128,num_minibatches=4,update_epochs=4,
                 learning_rate=.0003,gamma=ppo['gamma'],gae_lambda=ppo['gae_lambda'],ent_coef=.002,
                 anneal_lr=False,seed=1,target_kl=None,clip_vloss=ppo.get('clip_vloss',True)),device=device,actor_source=None,
            max_seconds=1200,stop_file=Path('STOP_POLICY'),checkpoint_updates=0,checkpoint_keep=1,
            run_config=dict(environment=config,action_set='semantic',observation_mode='state',history=4,
                            initialization='fresh upstream stock PPO; no demonstrations',optimization_diagnostics=True))
        summary=runtime.run()
        result.update(status=summary['status'],training={key:summary[key] for key in
            ('steps_this_run','updates_this_run','wall_seconds','resource_stop_reason')},
            task_goals=sum(row['task_success'] for row in summary['episodes']),
            episodes=len(summary['episodes']))
        if summary['status']!='complete':raise RuntimeError('Incomplete training; do not rank partial budgets')
    except BaseException as exc:
        result.update(status='failed',error=f'{type(exc).__name__}: {exc}');raise
    finally:
        if process is not None:
            stop_instance(process)
            result['private_process_stopped']=process.poll() is not None
        result['source_unchanged']={key:hashlib.sha256(Path(manifest[key]).read_bytes()).hexdigest()==digest
                                    for key,digest in original.items()}
        result['storage_guard']=guard.report()
        (output/'result.json').write_text(json.dumps(result,indent=2)+'\n')
        print(json.dumps({key:value for key,value in result.items() if key!='storage_guard'}),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--steps',type=int,default=2048)
    parser.add_argument('--train-turn',type=int,choices=(4,8))
    parser.add_argument('--learning-preset',type=Path)
    parser.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    args=parser.parse_args()
    if args.steps<128 or args.steps>4096 or args.steps%128:parser.error('Use128..4096 in multiples of128')
    if args.train_turn is not None:
        train(args.output,args.train_turn,args.steps,args.learning_preset,args.device);return
    learning_settings(args.learning_preset)
    guard=StorageGuard(args.output);guard.check(force=True)
    args.output.mkdir(parents=True,exist_ok=False)
    result=dict(status='running',arms=[],steps_per_arm=args.steps,seed=1,
        learning_preset=str(args.learning_preset) if args.learning_preset else None,
        rule='Compare final checkpoints only; no selection from evaluation',
        evaluation='2 trials/method/arm,45 game seconds or512 decisions,seed20261128',
        limitation='One training seed; equal decisions differ in game-time exposure; pilot, not convergence proof')
    try:
        for turn in (4,8):
            arm=args.output/f'turn{turn}';guard.check(force=True)
            command=[sys.executable,str(Path(__file__).with_name('project.py')),
                'tools.compare_turning_ppo','--output',str(arm),'--steps',str(args.steps),
                '--train-turn',str(turn)]
            command.extend(['--device',args.device])
            if args.learning_preset:command.extend(['--learning-preset',str(args.learning_preset)])
            subprocess.run(command,check=True)
            subprocess.run([sys.executable,str(Path(__file__).with_name('project.py')),
                'tools.compare_live_policies','--checkpoint',str(arm/'training/last.pt'),
                '--output',str(arm/'evaluation'),'--episodes','2','--max-decisions','512',
                '--max-game-units','1350','--max-seconds','600','--speed','1',
                '--ppo-mode','both','--seed','20261128'],check=True)
            data=json.loads((arm/'evaluation/evaluation.json').read_text())
            if data['status']!='complete':raise RuntimeError('Incomplete evaluation')
            result['arms'].append(dict(turn_updates=turn,training=json.loads((arm/'result.json').read_text()),
                                       evaluation=data['aggregate']))
            (args.output/'comparison.json').write_text(json.dumps(result,indent=2)+'\n')
        result['status']='complete'
    except BaseException as exc:
        result.update(status='failed',error=f'{type(exc).__name__}: {exc}');raise
    finally:
        (args.output/'comparison.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':main()
