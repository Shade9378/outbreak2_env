"""Bounded live policy evaluation; requires --live and verified controls/reset."""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import time


def checkpoint_action_config(config,settings):
    config=dict(config);recorded=settings.get('environment',{})
    for key in ('raw_menu_buttons','exclude_raw_pause'):config[key]=recorded.get(key,False)
    for key in ('learning_objective','interaction_clock'):
        if key in recorded:config[key]=recorded[key]
    return config


def run(env,policy,output,*,episodes=1,max_seconds=1800,stop_file=None):
    output=Path(output)
    try:output.mkdir(parents=True,exist_ok=False)
    except BaseException:
        env.close();raise
    summaries=[];started=time.monotonic()
    try:
        with (output/'steps.jsonl').open('w',encoding='utf-8') as log:
            for episode in range(episodes):
                if time.monotonic()-started>=max_seconds or stop_file and Path(stop_file).exists():break
                policy.reset();obs,info=env.reset();total=0.;steps=0;episode_start=time.monotonic()
                while True:
                    if time.monotonic()-started>=max_seconds or stop_file and Path(stop_file).exists():
                        summaries.append(dict(episode=episode,return_=total,steps=steps,success=False,failure=False,
                            truncated=True,reason='operator_or_wall_limit',wall_seconds=time.monotonic()-episode_start));break
                    action=policy.act(obs);obs,reward,terminated,truncated,info=env.step(action)
                    total+=reward;steps+=1
                    log.write(json.dumps(dict(episode=episode,step=steps,action=action.tolist(),reward=reward,
                        terminated=terminated,truncated=truncated,info=info),allow_nan=False)+'\n');log.flush()
                    if terminated or truncated:
                        verified=bool(info.get('diagnostics',{}).get('terminal_signals_verified'))
                        summaries.append(dict(episode=episode,return_=total,steps=steps,success=info['success'],
                            failure=info['failure'],truncated=truncated,reason=info.get('truncation_reason'),
                            terminal_signals_verified=verified,
                            wall_seconds=time.monotonic()-episode_start));break
    except KeyboardInterrupt:
        summaries.append(dict(interrupted=True))
    except Exception as exc:
        summaries.append(dict(error=type(exc).__name__,message=str(exc)))
        raise
    finally:
        try:env.close()
        finally:
            completed=[s for s in summaries if 'success' in s]
            measurable=[s for s in completed if s.get('terminal_signals_verified') and bool(s.get('success'))!=bool(s.get('failure'))]
            report=dict(episodes=summaries,completed_episodes=len(completed),
                outcome_evaluable_episodes=len(measurable),
                success_rate=sum(s['success'] for s in measurable)/len(measurable) if measurable else None,
                ended_utc=datetime.now(timezone.utc).isoformat())
            (output/'evaluation.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    return report


def main():
    p=argparse.ArgumentParser(description='Evaluate a pinned CleanRL checkpoint with its recorded observation encoder')
    p.add_argument('--checkpoint',required=True);p.add_argument('--config')
    p.add_argument('--output',required=True);p.add_argument('--live',action='store_true');p.add_argument('--synthetic',action='store_true')
    p.add_argument('--device',choices=['auto','cpu','cuda'],default='auto')
    p.add_argument('--episodes',type=int,default=1);p.add_argument('--max-seconds',type=float,default=1800)
    p.add_argument('--stop-file',default='STOP_POLICY');p.add_argument('--game-window',type=int)
    p.add_argument('--policy-mode',choices=['sample','argmax'],default='sample')
    a=p.parse_args()
    if a.live==a.synthetic:p.error('Select exactly one of --live or --synthetic')
    if a.episodes<1 or a.max_seconds<=0:p.error('Positive episode/wall limits required')
    if Path(a.output).exists():p.error('Output directory already exists')
    if Path(a.stop_file).exists():p.error('Stop file already exists')
    import numpy as np
    import torch
    from types import SimpleNamespace
    from tools.cleanrl_runtime import source,upstream_module
    from tools.cleanrl_env import make_factory
    checkpoint=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
    if checkpoint.get('format')!='outbreak.cleanrl.v1':p.error('Only CleanRL checkpoints supported; old custom checkpoints are incompatible')
    settings=checkpoint['configuration']
    config=dict(settings['environment']) if a.synthetic else json.loads(Path(a.config).read_text(encoding='utf-8')) if a.config else None
    if config is None:p.error('--config required for live evaluation')
    config=checkpoint_action_config(config,settings)
    continuous=checkpoint['upstream_script']=='ppo_continuous_action.py'
    _,name,commit=source(continuous)
    if (name,commit)!=(checkpoint['upstream_script'],checkpoint['upstream_commit']):p.error('CleanRL revision mismatch')
    if a.device=='cuda' and not torch.cuda.is_available():p.error('CUDA unavailable')
    device=torch.device('cuda' if a.device!='cpu' and torch.cuda.is_available() else 'cpu')
    deadline=time.monotonic()+a.max_seconds
    factory=make_factory(config,synthetic=a.synthetic,action_set=settings['action_set'],observation_mode=settings['observation_mode'],
        history=settings['history'],game_window=a.game_window,stop_requested=lambda:Path(a.stop_file).exists() or time.monotonic()>=deadline,
        encoder=checkpoint['interface'].get('encoder','legacy'))
    env=factory()
    try:
        if env.interface!=checkpoint['interface']:raise ValueError('Checkpoint action/observation interface mismatch')
        from tools.cleanrl_models import make_agent
        agent=make_agent(upstream_module(continuous).Agent,SimpleNamespace(single_observation_space=env.observation_space,single_action_space=env.action_space),env.interface).to(device)
        agent.load_state_dict(checkpoint['agent']);agent.eval()
        def act(observation):
            with torch.no_grad():
                x=torch.as_tensor(observation[None],dtype=torch.float32,device=device)
                if continuous:
                    return (agent.actor_mean(x) if a.policy_mode=='argmax' else agent.get_action_and_value(x)[0])[0].cpu().numpy()
                logits=agent.actor(x)
                return np.int64((logits.argmax(1) if a.policy_mode=='argmax' else torch.distributions.Categorical(logits=logits).sample()).item())
        policy=SimpleNamespace(reset=lambda:None,act=act)
        print(json.dumps(run(env,policy,a.output,episodes=a.episodes,max_seconds=a.max_seconds,stop_file=a.stop_file),indent=2))
    finally:env.close()


if __name__=='__main__':main()
