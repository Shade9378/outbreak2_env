"""Bounded PPO curriculum chunks preserving the selected learned policy."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import torch
from tools.cleanrl_env import make_factory
from tools.train_notebook_gate import migrate,NotebookRuntime,MilestoneMonitor
from tools.cleanrl_models import make_agent
from tools.cleanrl_runtime import upstream_module
from tools.train_restaurant_entry import EntryRuntime
from tools.entry_progress import EntryProgressMonitor
from tools.storage_guard import StorageGuard
from tools.train_session import configure_speed,start_instance,stop_instance


def transfer(saved,config,interface,spaces,digest):
    from tools.interface_compatibility import normalized_bearing_fingerprint
    old=normalized_bearing_fingerprint(saved['interface'],interface);new_goal=config['learning_objective']['task'].get('success_mode')
    clock_migration=(config.get('input_boundary')=='native_poll_gate_v1' and interface.get('interaction_clock')=='native_poll_gate_v1'
        and old.get('interaction_clock') in ('private_process_boundary_v1','native_poll_gate_v1'))
    old_goal=saved['configuration']['environment']['learning_objective']['task'].get('success_mode')
    context_expansion=old_goal=='room_entry' and new_goal=='notebook_pickup' and old['action_count']==interface['action_count']==5
    bearing=interface.get('notebook_bearing',{}).get('version')=='target_bearing_v1' and config.get('notebook_target_bearing') is True
    if 'notebook_bearing' in interface and not bearing:raise ValueError('Unrequested or unknown target bearing interface')
    bearing_expansion=bearing and not old.get('notebook_bearing') and old_goal==new_goal=='notebook_pickup'
    if bearing_expansion and saved['configuration']['environment']['learning_objective']!=config['learning_objective']:
        raise ValueError('Changed reward within the same curriculum stage')
    action_expansion=old_goal=='notebook_pickup' and new_goal in ('restaurant_exit','zoo_entry') and old['action_count']==5 and interface['action_count']==7
    if context_expansion or action_expansion or bearing_expansion:
        metadata={'action_catalog','action_execution','learning_objective','notebook_pickup_actions','frozen_pickup_prefix'}
        if clock_migration:metadata.add('interaction_clock')
        if context_expansion:metadata|={'notebook_context','notebook_feedback_sha256'}
        if action_expansion:metadata.add('action_count')
        if bearing:metadata.add('notebook_bearing')
        if {k:v for k,v in old.items() if k not in metadata}!={k:v for k,v in interface.items() if k not in metadata}:
            raise ValueError('Shared curriculum observation layout changed: '+str([k for k in set(old)|set(interface) if k not in metadata and old.get(k)!=interface.get(k)]))
        if context_expansion and interface.get('notebook_context',{}).get('features')!=16:raise ValueError('Require explicit sixteen-value task context')
        if action_expansion and old.get('notebook_pickup_actions')!='navigation_interact_only_v1':raise ValueError('Require mastered pickup action contract')
        if context_expansion and saved['agent']['actor.0.weight'].shape[1]!=72:raise ValueError('Entry context must contain 72 inputs')
        if action_expansion and saved['agent']['actor.0.weight'].shape[1]!=(90 if bearing else 88):raise ValueError('Pickup context width does not match target bearing contract')
        if old['action_catalog']['actions'][:5]!=interface['action_catalog']['actions'][:5]:raise ValueError('Shared navigation button recipes changed')
        target=make_agent(upstream_module().Agent,spaces,interface).state_dict()
        for key,value in saved['agent'].items():
            if (context_expansion or bearing_expansion) and key in ('actor.0.weight','critic.0.weight'):
                expected=90 if bearing else 88
                old_width=72 if context_expansion else 88
                if value.shape[1]!=old_width or target[key].shape!=(value.shape[0],expected):raise ValueError('Unexpected context width')
                target[key].zero_();target[key][:,:old_width]=value
            elif action_expansion and key=='actor.4.weight':target[key].zero_();target[key][:5]=value
            elif action_expansion and key=='actor.4.bias':target[key].fill_(-2.);target[key][:5]=value
            elif target[key].shape==value.shape:target[key]=value.clone()
            else:raise ValueError('Unsupported curriculum tensor shape '+key)
        result=copy.deepcopy(saved);result['agent']=target;result['interface']=copy.deepcopy(interface);result['optimizer']['state']={}
        result['configuration']=dict(copy.deepcopy(saved['configuration']),environment=copy.deepcopy(config),
            staged_transfer=dict(source_sha256=digest,previous_goal=old_goal,next_goal=new_goal,
                clock_migration=dict(previous=old.get('interaction_clock'),current=interface.get('interaction_clock')) if clock_migration else None,
                actor='Preserve shared tensors and original five logits; zero new context columns or new action rows',
                bearing_expansion=bool(bearing),
                optimizer='Reset moments for expanded tensors and changed objective'))
        return result
    if old['action_count']==5 and interface['action_count']==7:
        if new_goal!='notebook_pickup':raise ValueError('Entry skill may only advance to notebook pickup')
        return migrate(saved,config,interface,spaces,digest)
    ignored={'action_catalog','action_execution','learning_objective'}
    if clock_migration:ignored.add('interaction_clock')
    if {k:v for k,v in old.items() if k not in ignored}!={k:v for k,v in interface.items() if k not in ignored}:
        raise ValueError('Curriculum observation/action layout changed')
    if old['action_catalog']['actions']!=interface['action_catalog']['actions']:raise ValueError('Curriculum button recipes changed')
    advancing=(old_goal,new_goal) in {('notebook_pickup','restaurant_exit'),('notebook_pickup','zoo_entry'),('restaurant_exit','zoo_entry'),('zoo_entry','restaurant_exit')}
    if old_goal!=new_goal and not advancing:raise ValueError('Unsupported curriculum stage transition')
    if not advancing and saved['configuration']['environment']['learning_objective']!=config['learning_objective']:
        raise ValueError('Changed reward within the same curriculum stage')
    result=copy.deepcopy(saved);result['interface']=copy.deepcopy(interface)
    result['configuration']=dict(copy.deepcopy(saved['configuration']),environment=copy.deepcopy(config),
        staged_transfer=dict(source_sha256=digest,previous_goal=old_goal,next_goal=new_goal,
            actor='Preserved learned tensors; never random reinitialization',optimizer='Reset for changed terminal objective' if advancing else 'Preserved'))
    if advancing:result['optimizer']['state']={}
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--stage',choices=('entry','pickup','exit','zoo'),required=True);p.add_argument('--speed',type=float,default=10)
    p.add_argument('--episodes',type=int,default=10);p.add_argument('--max-seconds',type=float,default=3600)
    p.add_argument('--lean-sampler',action='store_true');p.add_argument('--native-batch',action='store_true')
    p.add_argument('--target-bearing',action='store_true');p.add_argument('--prepare-only',action='store_true');a=p.parse_args()
    if not 1<=a.episodes<=10:p.error('Use at most ten episodes per monitored curriculum chunk')
    if a.prepare_only and a.stage!='pickup':p.error('Prepare-only supports the pickup stage')
    if torch.version.cuda is not None:raise RuntimeError('CPU-only runtime required')
    guard=StorageGuard(a.output);guard.check(force=True);saved=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
    digest=hashlib.sha256(a.checkpoint.read_bytes()).hexdigest()
    manifest=json.loads(Path('derived/training/emulator/instance.json').read_text())
    source={key:hashlib.sha256(Path(manifest[key]).read_bytes()).hexdigest() for key in ('source_save','source_settings')}
    a.output.mkdir(parents=True,exist_ok=False);process=probe=runtime=None
    report=dict(status='preparing',stage=a.stage,source_checkpoint=str(a.checkpoint),source_sha256=digest,
        actor_reinitialized=False,requested_speed=a.speed,episode_target=a.episodes,demonstrations=False)
    try:
        if Path('STOP_POLICY').exists() or Path('STOP_CURRICULUM').exists():raise RuntimeError('Operator stop marker present')
        process=start_instance(manifest,unlimited=configure_speed(manifest,a.speed))
        config=json.loads(Path(manifest['environment_config']).read_text())
        for key in ('pose_only','navigation_door_only','semantic_timing','interaction_clock','navigation_feedback','navigation_setup','learning_objective'):
            config[key]=copy.deepcopy(saved['configuration']['environment'][key])
        if a.lean_sampler:config['lean_navigation']=True
        if a.native_batch:config['native_batch']=True
        if a.target_bearing or saved['configuration']['environment'].get('notebook_target_bearing'):
            config['notebook_target_bearing']=True
        if config['reset']['slot']!=3:raise ValueError('Curriculum requires protected save state 3')
        if a.stage=='zoo' and saved['configuration']['environment']['learning_objective']['task'].get('success_mode')!='restaurant_exit':raise ValueError('Train restaurant-exit stage before the gate')
        if a.stage=='entry':
            config.pop('notebook_gate',None)
            config.pop('pickup_action_limit',None)
            if config['learning_objective']['task'].get('success_mode')!='room_entry':raise ValueError('Entry checkpoint required')
            config['env']['reward_mode']=saved['configuration']['environment']['env']['reward_mode']
        else:
            config['notebook_gate']=True;config['env']['reward_mode']='zero'
            config['pickup_action_limit']=a.stage=='pickup'
            task={'pickup':'notebook_pickup','exit':'notebook_restaurant_exit','zoo':'notebook_zoo_entry'}[a.stage]
            config['learning_objective']=dict(gamma=.995,reward_scale=100,task=json.loads(Path('data/tasks',task+'.json').read_text()))
        factory=make_factory(config,action_set='semantic',encoder='legacy',stop_requested=lambda:Path('STOP_POLICY').exists() or Path('STOP_CURRICULUM').exists())
        probe=factory();spaces=SimpleNamespace(single_observation_space=probe.observation_space,single_action_space=probe.action_space)
        seed=transfer(saved,config,probe.interface,spaces,digest)
        report['sampler']=dict(lean=bool(config.get('lean_navigation')),native_batch=bool(config.get('native_batch')),
            snapshot_fields=len(probe.unwrapped.backend.fields),input_boundary=config.get('input_boundary'),
            observation_values=probe.observation_space.shape[0],target_bearing=bool(config.get('notebook_target_bearing')))
        probe.close();probe=None
        seed['arguments']['learning_rate']=.0001;seed['arguments']['target_kl']=.02
        for group in seed['optimizer']['param_groups']:group['lr']=.0001
        seed['configuration']['curriculum_optimizer']=dict(learning_rate=.0001,target_kl=.02,
            reason='Conservative fine-tuning of the retained skill; other PPO settings preserved')
        seed_path=a.output/'seed.pt';torch.save(seed,seed_path)
        if a.prepare_only:
            preserved=all(torch.equal(seed['agent'][key][:,:value.shape[1]],value) if key in ('actor.0.weight','critic.0.weight')
                else torch.equal(seed['agent'][key],value) for key,value in saved['agent'].items())
            if not preserved:raise RuntimeError('Prepared pickup seed changed existing learned tensors')
            report.update(status='prepared',seed_checkpoint=str(seed_path),existing_tensors_preserved=True,
                policy_decisions=0,optimizer_updates=0)
            return
        settings=copy.deepcopy(seed['configuration']);settings['resume_checkpoint']=str(seed_path)
        settings['curriculum_chunk']=dict(stage=a.stage,episode_target=a.episodes,
            initialization='Continue selected learned actor; explicit task/timing transfer recorded in seed')
        names=('num_steps','num_minibatches','update_epochs','learning_rate','gamma','gae_lambda','ent_coef','anneal_lr',
            'seed','target_kl','clip_vloss','clip_coef','norm_adv','vf_coef','max_grad_norm')
        overrides={key:seed['arguments'][key] for key in names}
        overrides['total_timesteps']=a.episodes*config['learning_objective']['task']['horizon']
        runtime_class=EntryRuntime if a.stage=='entry' else NotebookRuntime
        runtime=runtime_class(factory,a.output/'training',overrides,device='cpu',resume=seed_path,actor_source=None,
            max_seconds=a.max_seconds,stop_file=Path('STOP_POLICY'),checkpoint_updates=4,checkpoint_keep=3,run_config=settings)
        runtime.process_id=process.pid
        runtime.monitor=EntryProgressMonitor(a.episodes) if a.stage=='entry' else MilestoneMonitor(a.episodes)
        summary=runtime.run()
        rows=runtime.episodes
        report.update(status=summary['status'],episodes=len(rows),successes=sum(row['task_success'] for row in rows),
            restore_verified=getattr(runtime,'restore_verified',False),stop_reason=getattr(runtime,'monitor_stop_reason',None),
            training={key:summary[key] for key in ('steps_this_run','updates_this_run','resource_stop_reason','wall_seconds')})
    except BaseException as exc:report.update(status='failed',error=f'{type(exc).__name__}: {exc}');raise
    finally:
        try:
            if probe:probe.close()
        finally:
            if process:stop_instance(process);report['private_process_stopped']=process.poll() is not None
        report['source_unchanged']={key:hashlib.sha256(Path(manifest[key]).read_bytes()).hexdigest()==value for key,value in source.items()}
        report['checkpoint_source_unchanged']=hashlib.sha256(a.checkpoint.read_bytes()).hexdigest()==digest
        (a.output/'result.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)


if __name__=='__main__':main()
