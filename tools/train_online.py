"""Launch pinned upstream CleanRL PPO with Outbreak environment adapters."""
import argparse
import json
from pathlib import Path
import time
from tools.cleanrl_env import make_factory,validate_config
from tools.cleanrl_runtime import Runtime


def main():
    p=argparse.ArgumentParser(description=__doc__)
    kind=p.add_mutually_exclusive_group(required=True)
    kind.add_argument('--synthetic',action='store_true');kind.add_argument('--live',action='store_true')
    p.add_argument('--config',type=Path);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--device',choices=['auto','cpu','cuda'],default='auto')
    p.add_argument('--mode',choices=['tank','modern'],default='tank',help='Synthetic raw-control mode; live mode uses config')
    p.add_argument('--action-set',choices=['raw','semantic'],default='raw')
    p.add_argument('--observation-mode',choices=['state','visual','hybrid'])
    p.add_argument('--vision',action='store_true',help='Legacy alias for hybrid observations')
    p.add_argument('--history',type=int,default=4);p.add_argument('--game-window',type=int)
    p.add_argument('--steps',type=int,default=4096);p.add_argument('--rollout-steps',type=int,default=128)
    p.add_argument('--epochs',type=int,default=4);p.add_argument('--num-minibatches',type=int,default=4)
    p.add_argument('--learning-rate',type=float,default=2.5e-4);p.add_argument('--gamma',type=float,default=.99)
    p.add_argument('--gae-lambda',type=float,default=.95);p.add_argument('--entropy-coefficient',type=float,default=.01)
    p.add_argument('--target-kl',type=float,default=.03);p.add_argument('--seed',type=int,default=1)
    p.add_argument('--disable-target-kl',action='store_true')
    p.add_argument('--max-seconds',type=float,default=3600);p.add_argument('--max-episode-steps',type=int)
    p.add_argument('--stop-file',type=Path,default=Path('STOP_POLICY'));p.add_argument('--resume',type=Path)
    p.add_argument('--zero-reward-smoke',action='store_true')
    p.add_argument('--reward-mode',choices=['game_score','outcome'])
    p.add_argument('--raw-menu-buttons',action='store_true')
    p.add_argument('--exclude-raw-pause',action='store_true')
    p.add_argument('--full-step-logging',action='store_true',help='Keep verbose diagnostics in the rotating log')
    p.add_argument('--checkpoint-seconds',type=float,default=300)
    p.add_argument('--checkpoint-updates',type=int,default=8)
    p.add_argument('--checkpoint-keep',type=int,default=3)
    p.add_argument('--encoder',choices=['legacy','map_state_v1'],default='map_state_v1')
    p.add_argument('--asynchronous',action='store_true')
    p.add_argument('--discount-mode',choices=['decision','game_time'],default='game_time')
    p.add_argument('--objective-potential',type=float,default=0.)
    p.add_argument('--verified-objectives',type=Path)
    p.add_argument('--navigation-task',type=Path)
    p.add_argument('--navigation-reward',choices=['potential_v1','distance_cost_v1'])
    p.add_argument('--no-anneal-lr',action='store_true')
    p.add_argument('--pose-only',action='store_true')
    restricted=p.add_mutually_exclusive_group()
    restricted.add_argument('--movement-only',action='store_true')
    restricted.add_argument('--navigation-door-only',action='store_true')
    a=p.parse_args()
    if a.reward_mode and not a.live:p.error('--reward-mode requires live gameplay')
    if a.raw_menu_buttons and a.action_set!='raw':p.error('--raw-menu-buttons requires raw actions')
    if a.vision and a.observation_mode=='state':p.error('--vision conflicts with state-only input')
    if a.navigation_task and not a.navigation_reward:p.error('Choose --navigation-reward explicitly: distance_cost_v1 adds dense task cost; potential_v1 is the historical sparse-goal shaping')
    if a.navigation_reward and not a.navigation_task:p.error('--navigation-reward requires --navigation-task')
    a.observation_mode=a.observation_mode or ('hybrid' if a.vision else 'state')
    if a.output.exists():p.error('Output directory already exists')
    if a.stop_file.exists():p.error('Stop file already exists')
    if a.history<1 or a.epochs<1:p.error('Positive history/epochs required')
    if a.rollout_steps<2 or a.steps<1:p.error('Positive steps and rollout-steps>=2 required')
    requested_steps=a.steps
    a.steps=((a.steps+a.rollout_steps-1)//a.rollout_steps)*a.rollout_steps
    if a.steps!=requested_steps:
        print(f'Requested {requested_steps} decisions; rounding up to {a.steps} for complete rollouts of {a.rollout_steps}')
    if a.synthetic:
        config=dict(action_mode=a.mode,control_type='A',raw_menu_buttons=a.raw_menu_buttons,exclude_raw_pause=a.exclude_raw_pause)
    else:
        if not a.config:p.error('--config required for live input')
        config=json.loads(a.config.read_text(encoding='utf-8'))
        if a.reward_mode:config['env']=dict(config.get('env',{}),reward_mode=a.reward_mode)
        if a.raw_menu_buttons:config['raw_menu_buttons']=True
        if a.exclude_raw_pause:config['exclude_raw_pause']=True
        validate_config(config,a.action_set)
        if config.get('env',{}).get('reward_mode','zero')=='zero':
            if not a.zero_reward_smoke or a.steps>128:p.error('Task learning needs verified rewards; explicit zero-reward smoke is limited to128 decisions')
        if a.max_episode_steps is not None:
            if a.max_episode_steps<1:p.error('Positive episode horizon required')
            config['env']['max_steps']=a.max_episode_steps
    if a.pose_only:config['pose_only']=True
    if a.movement_only:config['movement_only']=True
    if a.navigation_door_only:config['navigation_door_only']=True
    deadline=time.monotonic()+a.max_seconds
    if not a.synthetic:
        if not a.asynchronous:
            if not config.get('owned_process'):p.error('Frozen interaction requires the owned train_session launcher')
            config['interaction_clock']='private_process_boundary_v1'
        if a.discount_mode=='game_time':
            config['learning_objective']=dict(gamma=a.gamma,reference_updates=30,potential_scale=a.objective_potential,
                event_potential=a.objective_potential>0 and not a.navigation_task)
            if a.navigation_task:config['learning_objective']['task']=json.loads(a.navigation_task.read_text())
            elif a.objective_potential>0:
                if not a.verified_objectives:p.error('Event shaping needs --verified-objectives; use sparse outcome until meanings are verified')
                config['learning_objective']['verified_objectives']=json.loads(a.verified_objectives.read_text())
            if a.navigation_reward=='distance_cost_v1':config['learning_objective'].update(navigation_reward=a.navigation_reward,navigation_cost_per_second=.001)
        elif a.objective_potential or a.navigation_task:p.error('Potential/task rewards require game-time discounting')
    factory=make_factory(config,synthetic=a.synthetic,action_set=a.action_set,observation_mode=a.observation_mode,
        history=a.history,game_window=a.game_window,stop_requested=lambda:a.stop_file.exists() or time.monotonic()>=deadline,
        encoder='legacy' if a.synthetic else a.encoder)
    overrides=dict(total_timesteps=a.steps,num_steps=a.rollout_steps,update_epochs=a.epochs,num_minibatches=a.num_minibatches,
        learning_rate=a.learning_rate,gamma=a.gamma,gae_lambda=a.gae_lambda,ent_coef=a.entropy_coefficient,
        target_kl=None if a.disable_target_kl else a.target_kl,seed=a.seed,anneal_lr=not a.no_anneal_lr,env_id='OutbreakFile2-v3')
    runtime=Runtime(factory,a.output,overrides,continuous=config.get('action_mode','tank')=='modern' and a.action_set=='raw',
        device=a.device,resume=a.resume,stop_file=a.stop_file,max_seconds=a.max_seconds,synthetic=a.synthetic,
        full_step_logging=a.full_step_logging,checkpoint_seconds=a.checkpoint_seconds,
        checkpoint_updates=a.checkpoint_updates,checkpoint_keep=a.checkpoint_keep,
        run_config=dict(environment=config,action_set=a.action_set,observation_mode=a.observation_mode,history=a.history,
                        requested_steps=requested_steps,effective_steps=a.steps,
                        full_step_logging=a.full_step_logging,checkpoint_seconds=a.checkpoint_seconds,
                        checkpoint_updates=a.checkpoint_updates,checkpoint_keep=a.checkpoint_keep,
                        resume_checkpoint=str(a.resume) if a.resume else None))
    print(json.dumps(runtime.run(),indent=2))


if __name__=='__main__':main()
