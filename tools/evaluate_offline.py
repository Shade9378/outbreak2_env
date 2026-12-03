"""Evaluate a d3rlpy policy through the existing guarded environment adapters."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
from tools.cleanrl_env import make_factory
from src.data_pipeline.offline_dataset import sha256


def validate_interface(saved,actual):
    for key in ('observation_mode','history','features','state_schema','pixels','action_encoding','action_count'):
        if saved.get(key)!=actual.get(key):raise ValueError('Policy/environment interface mismatch: '+key)


def validate_reward(saved,config,algorithm):
    if algorithm=='bc':return
    expected=saved.get('reward',dict(mode='outcome'));env=config.get('env',{})
    if expected['mode']!=env.get('reward_mode','zero'):
        raise ValueError('Offline/environment reward objective mismatch')
    if expected['mode']=='game_score' and expected.get('score_scale')!=env.get('score_scale',1.):
        raise ValueError('Offline/environment score scale mismatch')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    kind=p.add_mutually_exclusive_group(required=True)
    kind.add_argument('--synthetic',action='store_true');kind.add_argument('--live',action='store_true')
    p.add_argument('--run',type=Path,required=True);p.add_argument('--config',type=Path)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--game-window',type=int)
    p.add_argument('--steps',type=int,default=128);p.add_argument('--max-seconds',type=float,default=300)
    p.add_argument('--stop-file',type=Path,default=Path('STOP_POLICY'))
    args=p.parse_args()
    if args.steps<1 or not np.isfinite(args.max_seconds) or args.max_seconds<=0:p.error('Positive steps/time limit required')
    if args.output.exists() or args.stop_file.exists():p.error('Output or stop file already exists')
    run=json.loads((args.run/'run.json').read_text())
    if run.get('status') not in ('completed','stopped') or not run.get('reload_verified') or run.get('updates',0)<1:
        p.error('A trained and reload-verified run required')
    saved=run['interface']
    if sha256(args.run/'model.d3')!=run.get('model_sha256'):p.error('Policy model hash mismatch')
    config=(json.loads(args.config.read_text()) if args.config else {})
    if args.live and not args.config:p.error('--config required for live evaluation')
    if args.synthetic:
        config=dict(action_mode=saved['action_mode'],control_type='A',raw_menu_buttons=saved['raw_menu_buttons'],
                    exclude_raw_pause=saved['exclude_raw_pause'])
    elif config.get('action_mode','tank')!=saved['action_mode']:
        p.error('Recorded action mode differs from live bindings')
    if args.live:validate_reward(saved,config,run['algorithm'])
    deadline=time.monotonic()+args.max_seconds
    stop=lambda:args.stop_file.exists() or time.monotonic()>=deadline
    import d3rlpy
    import torch
    torch.set_num_threads(2)
    policy=d3rlpy.load_learnable(str(args.run/'model.d3'),device='cpu:0')
    factory=make_factory(config,synthetic=args.synthetic,action_set='raw',observation_mode=saved['observation_mode'],
                         history=saved['history'],game_window=args.game_window,stop_requested=stop)
    env=None;rows=[];episodes=[];report=dict(status='failed',steps=0,synthetic=args.synthetic,
        model_sha256=run['model_sha256'],run_manifest_sha256=sha256(args.run/'run.json'),
        interface=saved,algorithm=run['algorithm'],environment_reward=config.get('env',{}).get('reward_mode','synthetic'))
    args.output.mkdir(parents=True)
    try:
        env=factory();validate_interface(saved,env.interface)
        if saved.get('action_shape') and tuple(saved['action_shape'])!=env.action_space.shape:
            raise ValueError('Continuous action shape differs')
        obs,info=env.reset();total=0.
        for step in range(args.steps):
            if stop():report['status']='stopped';break
            action=policy.predict(obs[None])[0]
            if not np.isfinite(action).all():raise ValueError('Nonfinite policy action')
            if saved['action_count'] is None:action=np.clip(action,-1,1).astype(np.float32)
            else:action=int(action)
            obs,reward,terminated,truncated,info=env.step(action);total+=reward
            rows.append(dict(step=step+1,action=np.asarray(action).tolist(),reward=float(reward),
                             terminated=bool(terminated),truncated=bool(truncated),info=info))
            report['steps']=step+1
            if terminated or truncated:
                episodes.append(dict(return_=total,success=info.get('success'),failure=info.get('failure'),
                                     truncation_reason=info.get('truncation_reason')))
                if step+1<args.steps and not stop():obs,info=env.reset();total=0.
        else:report['status']='completed'
    except BaseException as exc:
        report.update(error=f'{type(exc).__name__}: {exc}');raise
    finally:
        if env:env.close()
        report['episodes']=episodes
        (args.output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
        from tools.cleanrl_runtime import json_default
        with (args.output/'transitions.jsonl').open('w') as stream:
            for row in rows:stream.write(json.dumps(row,default=json_default)+'\n')
        print(json.dumps(report),flush=True)


if __name__=='__main__':main()
