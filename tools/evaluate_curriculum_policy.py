"""Frozen checkpoint checks with unchanged observations and explicit timing metadata."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import time
from types import SimpleNamespace
import numpy as np
import torch
from tools.cleanrl_env import make_factory
from tools.cleanrl_models import make_agent
from tools.cleanrl_runtime import upstream_module
from tools.storage_guard import StorageGuard
from tools.train_session import configure_speed,start_instance,stop_instance
from tools.bounded_log import navigation_pose


def compatible(previous,current,*,native_boundary=False):
    from tools.interface_compatibility import normalized_bearing_fingerprint
    previous=normalized_bearing_fingerprint(previous,current)
    metadata={'action_catalog','action_execution'}|({'interaction_clock'} if native_boundary else set())
    if {k:v for k,v in previous.items() if k not in metadata}!={k:v for k,v in current.items() if k not in metadata}:
        raise ValueError('Frozen evaluation observation/objective layout changed')
    if previous['action_catalog']['actions']!=current['action_catalog']['actions']:
        raise ValueError('Frozen evaluation button recipes changed')


def main():
    p=argparse.ArgumentParser();p.add_argument('--checkpoints',type=Path,nargs='+',required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--episodes',type=int,default=3)
    p.add_argument('--speed',type=float,default=10);p.add_argument('--seed',type=int,default=20261130)
    p.add_argument('--mode',choices=('sample','argmax'),default='sample');p.add_argument('--max-seconds',type=float,default=1800)
    p.add_argument('--trace',action='store_true')
    boundary=p.add_mutually_exclusive_group();boundary.add_argument('--native-boundary',action='store_true');boundary.add_argument('--legacy-boundary',action='store_true')
    p.add_argument('--fixed-actions',type=int,nargs='+');p.add_argument('--decision-limit',type=int)
    p.add_argument('--lean-sampler',action='store_true');p.add_argument('--native-batch',action='store_true');p.add_argument('--profile',action='store_true')
    p.add_argument('--stop-file',type=Path,default=Path('STOP_CURRICULUM'));a=p.parse_args()
    if not 1<=a.episodes<=20 or not 1<=len(a.checkpoints)<=5:p.error('Use 1..20 episodes and 1..5 retained checkpoints')
    if a.decision_limit is not None and not 1<=a.decision_limit<=512:p.error('Diagnostic limit must be 1..512 decisions')
    torch.set_num_threads(1)
    if torch.version.cuda is not None:raise RuntimeError('CPU-only runtime required')
    guard=StorageGuard(a.output);guard.check(force=True);a.output.mkdir(parents=True,exist_ok=False)
    manifest=json.loads(Path('derived/training/emulator/instance.json').read_text())
    settings=Path(manifest['application_data_path'])/'inis/PCSX2.ini';before=settings.read_bytes()
    sources={key:hashlib.sha256(Path(manifest[key]).read_bytes()).hexdigest() for key in ('source_save','source_settings')}
    report=dict(status='running',training=False,mode='fixed_sequence' if a.fixed_actions else a.mode,seed=a.seed,requested_speed=a.speed,
        native_boundary=a.native_boundary,fixed_actions=a.fixed_actions,decision_limit=a.decision_limit,episodes_per_checkpoint=a.episodes,cases=[])
    process=env=trace=None;started=time.monotonic()
    try:
        process=start_instance(manifest,unlimited=configure_speed(manifest,a.speed))
        for path in a.checkpoints:
            digest=hashlib.sha256(path.read_bytes()).hexdigest();saved=torch.load(path,map_location='cpu',weights_only=True)
            config=json.loads(Path(manifest['environment_config']).read_text())
            for key in ('pose_only','navigation_door_only','semantic_timing','interaction_clock','navigation_feedback','navigation_setup','learning_objective','notebook_gate','pickup_action_limit','notebook_target_bearing'):
                if key in saved['configuration']['environment']:config[key]=copy.deepcopy(saved['configuration']['environment'][key])
                else:config.pop(key,None)
            config['env']=copy.deepcopy(saved['configuration']['environment']['env'])
            if a.native_boundary:config['input_boundary']='native_poll_gate_v1'
            if a.lean_sampler:config['lean_navigation']=True
            if a.native_batch:config['native_batch']=True
            if a.legacy_boundary:config.pop('input_boundary',None)
            if config['reset']['slot']!=3:raise ValueError('Frozen comparison requires protected save state 3')
            env=make_factory(config,action_set='semantic',encoder='legacy',stop_requested=a.stop_file.exists)()
            counters=None
            if a.profile:
                from tools.sampler_profile import attach
                counters=attach(env)
            report['native_boundary']=config.get('input_boundary')=='native_poll_gate_v1'
            compatible(saved['interface'],env.interface,native_boundary=report['native_boundary'])
            model=make_agent(upstream_module().Agent,SimpleNamespace(single_observation_space=env.observation_space,
                single_action_space=env.action_space),env.interface)
            model.load_state_dict(saved['agent']);model.eval()
            case=dict(checkpoint=str(path),sha256=digest,episodes=[],execution_metadata_updated=saved['interface']!=env.interface)
            case['sampler']=dict(lean=bool(config.get('lean_navigation')),native_batch=bool(config.get('native_batch')),snapshot_fields=len(env.unwrapped.backend.fields))
            report['cases'].append(case)
            if a.trace:
                trace=(a.output/f'trace_{len(report["cases"])-1:02d}.jsonl').open('x')
                case['trace']=str(Path(trace.name));case['interface']=env.interface
            for trial in range(a.episodes):
                torch.manual_seed(a.seed+trial);obs,info=env.reset();minimum=info['diagnostics']['player_health']
                previous_counters=dict(counters) if counters is not None else None
                trial_started=time.monotonic();initial_pose=navigation_pose(obs,env.interface);initial_counter=info['game_counter']
                counts=[0]*env.action_space.n;elapsed=total_reward=0.;interrupted=native_phases=duration_errors=stalled_forwards=0
                if trace:trace.write(json.dumps(dict(kind='reset',trial=trial,seed=a.seed+trial,observation=obs.tolist(),pose=initial_pose,game_counter=initial_counter))+'\n')
                for step in range(1,(a.decision_limit or config['learning_objective']['task']['horizon'])+1):
                    guard.check()
                    if a.stop_file.exists() or time.monotonic()-started>a.max_seconds:raise TimeoutError('Frozen evaluation stop/budget')
                    with torch.inference_mode():
                        logits=model.actor(torch.as_tensor(obs[None],dtype=torch.float32))
                        action=int(logits.argmax(-1).item()) if a.mode=='argmax' else int(torch.distributions.Categorical(logits=logits).sample().item())
                        if a.fixed_actions:action=a.fixed_actions[(step-1)%len(a.fixed_actions)]
                    before_obs=obs.copy();before_pose=navigation_pose(obs,env.interface)
                    obs,reward,term,trunc,info=env.step(np.int64(action));minimum=min(minimum,info['diagnostics']['player_health'])
                    pose=navigation_pose(obs,env.interface);phases=info.get('semantic_phases',[])
                    counts[action]+=1;elapsed+=info.get('total_elapsed_updates',0);total_reward+=reward
                    interrupted+=int(any(p.get('input_interrupted') for p in phases))
                    native=[p for p in phases if p.get('input_applied') and p.get('native_input_timer') and not p.get('input_interrupted')]
                    native_phases+=len(native);duration_errors+=sum(p.get('input_hold_ui_ticks')!=2*p['updates'] for p in native)
                    moved=float(np.linalg.norm(np.asarray(pose[:3])-before_pose[:3])*1000)
                    stalled_forwards+=int(action==1 and moved<.5)
                    if trace:
                        trace.write(json.dumps(dict(kind='step',trial=trial,seed=a.seed+trial,step=step,action=action,
                            observation=before_obs.tolist(),next_pose=pose,logits=logits[0].tolist(),reward=reward,
                            elapsed_updates=info.get('total_elapsed_updates'),game_counter=info.get('game_counter'),
                            room=info['diagnostics']['room'],control_blocked=info['diagnostics'].get('control_blocked'),
                            phases=phases,task_distance=info.get('task_distance'),reward_terms=info.get('reward_terms'),
                            success=bool(info.get('task_success')),terminated=term,truncated=trunc))+'\n')
                    if minimum!=2000:raise RuntimeError('Damage during enemy-free evaluation')
                    if term or trunc:break
                row=dict(trial=trial,seed=a.seed+trial,success=bool(info.get('task_success')),decisions=step,
                    final_room=info['diagnostics']['room'],minimum_health=minimum,milestones=info.get('notebook_task',{}).get('milestones'),
                    wall_seconds=time.monotonic()-trial_started,elapsed_updates=elapsed,initial_pose=initial_pose,
                    counter_delta=info['game_counter']-initial_counter,action_counts=counts,episode_return=total_reward,
                    interrupted_actions=interrupted,native_phases=native_phases,raw_native_duration_deviations=duration_errors,
                    stalled_forward_actions=stalled_forwards,best_distance=info.get('task_best_distance'))
                case['episodes'].append(row);print(json.dumps(dict(checkpoint=str(path),**row)),flush=True)
                if counters is not None:
                    from tools.sampler_profile import difference
                    row['profile']=difference(counters,previous_counters)
                backend=env.unwrapped.backend
                row['batch_totals']={key:getattr(backend,key,0) for key in ('batch_attempts','batch_phases','batch_handoffs')}
                if trace:trace.flush()
                (a.output/'evaluation.json').write_text(json.dumps(report,indent=2)+'\n')
            case['successes']=sum(row['success'] for row in case['episodes'])
            case['checkpoint_unchanged']=hashlib.sha256(path.read_bytes()).hexdigest()==digest
            if not case['checkpoint_unchanged']:raise RuntimeError('Evaluation checkpoint changed')
            env.close();env=None
            if trace:trace.close();trace=None
        report['status']='complete'
    except BaseException as exc:report.update(status='failed',error=f'{type(exc).__name__}: {exc}');raise
    finally:
        if trace:trace.close()
        try:
            if env:env.close()
        finally:
            if process:stop_instance(process);report['private_process_stopped']=process.poll() is not None
            settings.write_bytes(before)
        report.update(wall_seconds=time.monotonic()-started,resources=guard.report(),
            source_unchanged={key:hashlib.sha256(Path(manifest[key]).read_bytes()).hexdigest()==value for key,value in sources.items()})
        (a.output/'evaluation.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()
