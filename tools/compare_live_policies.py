"""Paired slot-reset PPO versus uniform-random evaluation with bounded logs."""
import argparse
import copy
import csv
import hashlib
import json
from pathlib import Path
import statistics
import time
from types import SimpleNamespace
import numpy as np
import torch
from tools.bounded_log import BoundedLog,diagnostic_event,navigation_pose
from tools.cleanrl_env import make_factory
from tools.cleanrl_runtime import upstream_module,source
from tools.storage_guard import StorageGuard
from tools.train_session import configure_speed,start_instance,stop_instance


def aggregate(rows):
    result={}
    for method in sorted({r['method'] for r in rows}):
        group=[r for r in rows if r['method']==method]
        if not group:continue
        result[method]=dict(episodes=len(group),successes=sum(r['success'] for r in group),
            failures=sum(r['failure'] for r in group),censored=sum(r['truncated'] for r in group),
            mean_return=statistics.mean(r['return'] for r in group),
            mean_survival_game_seconds=statistics.mean(r['game_seconds'] for r in group),
            median_survival_game_seconds=statistics.median(r['game_seconds'] for r in group),
            mean_decisions=statistics.mean(r['decisions'] for r in group))
        result[method]['task_successes']=sum(r.get('task_success',False) for r in group)
        result[method]['mean_elapsed_game_seconds']=statistics.mean(r['game_seconds'] for r in group)
    return result


def evaluation_methods(prefix,mode,screening=False):
    if screening:return [prefix+'_argmax']
    return [prefix+'_sample',prefix+'_argmax','random'] if mode=='both' else [prefix+'_'+mode,'random']


def evaluation_task(checkpoint, path=None):
    settings=copy.deepcopy(checkpoint['configuration']);interface=copy.deepcopy(checkpoint['interface'])
    if path is not None:
        objective=settings['environment'].get('learning_objective',{})
        if not objective.get('task') or not interface.get('learning_objective',{}).get('task'):
            raise ValueError('Task transfer requires a saved explicit navigation objective')
        task=json.loads(path.read_text())
        if task.get('kind')!='reach_location':raise ValueError('Evaluation transfer requires reach_location')
        objective['task']=task;interface['learning_objective']['task']=copy.deepcopy(task)
    return settings,interface


def write_report(path,status,error,protocol,rows):
    lines=[f'PPO / RANDOM COMPARISON: {status}',f'Error: {error}',
        'Single training seed and checkpoint; bounded timing; budget censoring is not death.',
        'No claim of improvement follows from training execution alone.',json.dumps(protocol,indent=2),'',
        'Per-policy measurements:',json.dumps(aggregate(rows),indent=2),'',
        'Per-episode measurements:',json.dumps(rows,indent=2)]
    Path(path).write_text('\n'.join(lines)+'\n',encoding='utf-8')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--instance',type=Path,default=Path('derived/training/emulator/instance.json'))
    parser.add_argument('--episodes',type=int,default=10);parser.add_argument('--max-decisions',type=int,default=6000)
    parser.add_argument('--max-game-units',type=int,default=18000);parser.add_argument('--seed',type=int,default=20261124)
    parser.add_argument('--max-seconds',type=float,default=7200);parser.add_argument('--speed',type=float,default=100)
    parser.add_argument('--ppo-mode',choices=['sample','argmax','both'],default='both')
    parser.add_argument('--policy-weights',choices=['checkpoint','initial'],default='checkpoint')
    parser.add_argument('--navigation-task',type=Path)
    parser.add_argument('--screening',action='store_true')
    a=parser.parse_args()
    if min(a.episodes,a.max_decisions,a.max_game_units,a.max_seconds)<=0:parser.error('Positive budgets required')
    if a.screening and (a.episodes!=1 or a.ppo_mode!='argmax'):parser.error('Screening requires one argmax trial')
    if a.output.exists():parser.error('Output already exists')
    guard=StorageGuard(a.output);guard.check(force=True)
    if Path('STOP_POLICY').exists():raise RuntimeError('Operator stop marker present')
    checkpoint=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
    if not all(torch.isfinite(v).all() for v in checkpoint['agent'].values()):raise ValueError('Nonfinite checkpoint parameters')
    settings,expected_interface=evaluation_task(checkpoint,a.navigation_task)
    if settings['action_set']!='semantic' or settings['observation_mode']!='state':raise ValueError('This comparison requires semantic/state checkpoint')
    _,script,commit=source(False)
    if (script,commit)!=(checkpoint['upstream_script'],checkpoint['upstream_commit']):raise ValueError('Upstream revision mismatch')
    manifest=json.loads(a.instance.read_text());process=None;env=None;log=None;rows=[]
    originals={k:hashlib.sha256(Path(manifest[k]).read_bytes()).hexdigest() for k in ('source_settings','source_save')}
    started=time.monotonic();status='running';error=None
    a.output.mkdir(parents=True)
    protocol=dict(episodes_per_method=a.episodes,max_decisions_per_episode=a.max_decisions,
        max_game_counter_units=a.max_game_units,game_counter_units_per_second=30,reset_slot=3,
        random_seed=a.seed,ppo_policy=a.ppo_mode,baseline='none; checkpoint screening only' if a.screening else 'uniform over the same semantic action space',
        screening=a.screening,
        policy_weights=a.policy_weights,initialization_seed=checkpoint['arguments']['seed'],
        actor_warm_start=settings.get('actor_warm_start'),
        trial_order='rotating condition order',emulator_rng_seeded=False,
        speed_requested=a.speed,wall_budget_seconds=a.max_seconds,
        checkpoint_sha256=hashlib.sha256(a.checkpoint.read_bytes()).hexdigest(),
        censoring='Budget-truncated elapsed durations are lower bounds, not measured death times',
        interaction_clock=checkpoint['interface'].get('interaction_clock','asynchronous'),
        learning_objective=settings['environment'].get('learning_objective'),
        source_learning_objective=checkpoint['configuration']['environment'].get('learning_objective'),
        task_override=str(a.navigation_task) if a.navigation_task else None,
        timing_limitation='Boundaries can have small counter overshoot; this is not exact frame stepping')
    try:
        process=start_instance(manifest,unlimited=configure_speed(manifest,a.speed))
        config=json.loads(Path(manifest['environment_config']).read_text())
        if config['reset']['slot']!=3 or config.get('input_backend')!='local_shared':raise ValueError('Require private local input and slot3')
        config['env']=dict(config['env'],reward_mode=settings['environment']['env']['reward_mode'])
        for key in ('learning_objective','interaction_clock','pose_only','movement_only','navigation_door_only','semantic_timing','navigation_feedback','navigation_setup','notebook_gate'):
            if key in settings['environment']:config[key]=settings['environment'][key]
        env=make_factory(config,action_set='semantic',observation_mode='state',history=settings['history'],
            encoder=checkpoint['interface'].get('encoder','legacy'),
            stop_requested=lambda:Path('STOP_POLICY').exists() or time.monotonic()-started>=a.max_seconds)()
        if env.interface!=expected_interface:raise ValueError('Policy interface mismatch')
        torch.set_num_threads(1)
        from tools.cleanrl_models import make_agent
        torch.manual_seed(checkpoint['arguments']['seed'])
        agent=make_agent(upstream_module(False).Agent,SimpleNamespace(single_observation_space=env.observation_space,single_action_space=env.action_space),env.interface)
        if a.policy_weights=='checkpoint':agent.load_state_dict(checkpoint['agent'])
        agent.eval();weight_hash=hashlib.sha256()
        for parameter in agent.parameters():weight_hash.update(parameter.detach().cpu().numpy().tobytes())
        protocol['effective_actor_sha256']=weight_hash.hexdigest()
        del checkpoint
        rng=np.random.default_rng(a.seed)
        torch.manual_seed(a.seed)
        log=BoundedLog(a.output/'steps.jsonl',4*1024**2,4)
        for trial in range(a.episodes):
            prefix='initial' if a.policy_weights=='initial' else 'ppo'
            methods=evaluation_methods(prefix,a.ppo_mode,a.screening)
            offset=trial%len(methods);methods=methods[offset:]+methods[:offset]
            for method in methods:
                guard.check(force=True)
                observation,info=env.reset(seed=a.seed+trial);begin=info['game_counter']
                total=0.;terminated=truncated=False
                reason='decision_budget'
                for decision in range(1,a.max_decisions+1):
                    guard.check()
                    if Path('STOP_POLICY').exists() or time.monotonic()-started>=a.max_seconds:raise TimeoutError('Evaluation operator/wall limit')
                    if method=='random':action=np.int64(rng.integers(env.action_space.n))
                    else:
                        with torch.no_grad():
                            logits=agent.actor(torch.as_tensor(observation[None],dtype=torch.float32))
                            action=np.int64((torch.distributions.Categorical(logits=logits).sample() if method.endswith('_sample') else logits.argmax(1)).item())
                    observation,reward,terminated,truncated,info=env.step(action);total+=reward
                    row=diagnostic_event(dict(kind='policy_step',method=method,trial=trial,step=decision,action=int(action),reward=float(reward),terminated=terminated,truncated=truncated,info=info))
                    if env.interface.get('pose_only'):row['navigation_pose']=navigation_pose(observation,env.interface)
                    text=json.dumps(row,separators=(',',':'),allow_nan=False)+'\n';log.write(text);log.flush();guard.account_log(text,log.retained_bytes)
                    if terminated or truncated:
                        reason=info.get('truncation_reason') or ('calibration_task_success' if info.get('task_success') else 'game_outcome');break
                    if info['game_counter']-begin>=a.max_game_units:
                        truncated=True;reason='game_counter_budget';break
                if not terminated:truncated=True
                d=info.get('diagnostics',{})
                row=dict(method=method,trial=trial,decisions=decision,return_=total,
                    success=bool(info.get('success')),failure=bool(info.get('failure')),
                    truncated=truncated,reason=reason,game_seconds=(info['game_counter']-begin)/30,
                    terminal_player_health=d.get('player_health'),terminal_virus_raw=d.get('player_virus_raw'),
                    terminal_virus_percent=d.get('player_virus_percent'),
                    terminal_signals_verified=d.get('terminal_signals_verified',False))
                row['return']=row.pop('return_');rows.append(row)
                row['task_success']=bool(info.get('task_success'))
                row['best_distance']=info.get('task_best_distance')
                (a.output/'evaluation.json').write_text(json.dumps(dict(status='running',protocol=protocol,episodes=rows,aggregate=aggregate(rows)),indent=2)+'\n')
                print(json.dumps(row),flush=True)
        status='complete'
    except BaseException as exc:
        status='stopped' if isinstance(exc,KeyboardInterrupt) else 'failed';error=f'{type(exc).__name__}: {exc}';raise
    finally:
        try:
            if env:env.close()
        finally:
            if process:stop_instance(process)
            if log:log.close()
            (a.output/'evaluation.json').write_text(json.dumps(dict(status=status,error=error,protocol=protocol,
                episodes=rows,aggregate=aggregate(rows),wall_seconds=time.monotonic()-started,storage_guard=guard.report(),
                source_unchanged={k:hashlib.sha256(Path(manifest[k]).read_bytes()).hexdigest()==v for k,v in originals.items()}),indent=2)+'\n')
            write_report(a.output/'comparison.txt',status,error,protocol,rows)
            write_report('documentation/ppo_comparison_latest.txt',status,error,protocol,rows)
            curves=[];cursor=a.checkpoint.parent;seen=set()
            while cursor.resolve() not in seen and len(seen)<32:
                seen.add(cursor.resolve());curve=cursor/'episodes.jsonl'
                if curve.exists():curves.append(curve)
                config_path=cursor/'run_config.json'
                previous=json.loads(config_path.read_text()).get('resume_checkpoint') if config_path.exists() else None
                if not previous:break
                cursor=Path(previous).parent
            with (a.output/'training_curve.csv').open('w',newline='') as destination:
                writer=csv.DictWriter(destination,fieldnames=['source_run','end_step','return','decisions','game_seconds','health','virus_percent','failure','success','task_success'])
                writer.writeheader()
                for curve in reversed(curves):
                  with curve.open() as source_log:
                    for line in source_log:
                        episode=json.loads(line);start=episode.get('episode_start_counter');end=episode.get('game_counter')
                        writer.writerow(dict(source_run=str(curve.parent),end_step=episode['end_step'],**{'return':episode['return_']},decisions=episode['steps'],
                            game_seconds=(end-start)/30 if start is not None and end is not None else None,
                            health=episode['player_health'],virus_percent=episode['player_virus_percent'],failure=episode['failure'],success=episode['success'],task_success=episode.get('task_success',False)))


if __name__=='__main__':main()
