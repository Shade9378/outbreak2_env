"""Guarded curriculum continuation with explicit expanded-interface migration."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import torch
from tools.cleanrl_env import make_factory
from tools.cleanrl_runtime import upstream_module
from tools.cleanrl_models import make_agent
from tools.continue_v4_monitored import MonitoredRuntime
from tools.storage_guard import StorageGuard
from tools.train_session import configure_speed,start_instance,stop_instance


def migrate(saved,config,interface,spaces,source_hash):
    old=saved['interface']
    if saved['configuration']['environment'].get('learning_objective',{}).get('task',{}).get('success_mode')!='room_entry':
        raise ValueError('Require actual restaurant-entry curriculum weights')
    if old.get('action_count')!=5 or not old.get('navigation_feedback') or saved['agent']['actor.0.weight'].shape[1]!=72:
        raise ValueError('Require verified five-action restaurant-entry checkpoint')
    if interface.get('action_count')!=7 or not interface.get('notebook_context'):
        raise ValueError('Require explicit seven-action notebook interface')
    model=make_agent(upstream_module().Agent,spaces,interface)
    state=model.state_dict()
    for key,value in saved['agent'].items():
        if key in ('actor.0.weight','critic.0.weight'):
            if state[key].shape!=(value.shape[0],88):raise ValueError('Unexpected context expansion')
            state[key].zero_();state[key][:,:72]=value
        elif key=='actor.4.weight':
            state[key].zero_();state[key][:5]=value
        elif key=='actor.4.bias':
            state[key].fill_(-2.);state[key][:5]=value
        elif state[key].shape==value.shape:state[key]=value.clone()
        else:raise ValueError('Unsupported transfer tensor '+key)
    result=copy.deepcopy(saved);result['agent']=state;result['interface']=copy.deepcopy(interface)
    result['optimizer']['state']={}
    result['configuration']=dict(copy.deepcopy(saved['configuration']),environment=copy.deepcopy(config),
        curriculum_transfer=dict(source_sha256=source_hash,previous_interface=old,
            method='Preserve learned 72-input/five-action tensors; zero new input columns and action rows; new action biases -2',
            optimizer='Reset Adam moments because observation/action shapes and reward task changed',demonstrations=False))
    return result


def continue_stage(saved,config,interface,source_hash):
    previous=saved['interface']
    if previous.get('action_count')!=7 or not previous.get('notebook_context') or saved['agent']['actor.0.weight'].shape[1]!=88:
        raise ValueError('Require existing seven-action notebook checkpoint')
    if saved['configuration']['environment']['learning_objective']!=config['learning_objective']:
        raise ValueError('Notebook reward objective changed')
    ignored={'action_catalog','action_execution'}
    if {k:v for k,v in previous.items() if k not in ignored}!={k:v for k,v in interface.items() if k not in ignored}:
        raise ValueError('Notebook observation/action layout changed')
    if previous['action_catalog']['actions']!=interface['action_catalog']['actions']:
        raise ValueError('Notebook action IDs or button recipes changed')
    result=copy.deepcopy(saved);result['interface']=copy.deepcopy(interface)
    result['configuration']=dict(copy.deepcopy(saved['configuration']),environment=copy.deepcopy(config),
        execution_migration=dict(source_sha256=source_hash,previous_interface=previous,
            reason='Verified native timing, neutral settling, cancelled-input and bounded UI recovery fixes',
            model='Preserve every learned tensor, Adam state, RNG and counters; no demonstrations'))
    return result


class MilestoneMonitor:
    def __init__(self,target=50):self.target=target;self.history=[];self.processed=0;self.best=None;self.flat=0
    def observe(self,rows):
        while len(rows)>=self.processed+10:
            group=rows[self.processed:self.processed+10]
            score=sum(len(row.get('milestones',[])) for row in group)
            improved=self.best is None or score>self.best
            self.flat=0 if improved else self.flat+1
            self.best=score if self.best is None else max(self.best,score);self.processed+=10
            self.history.append(dict(through_episode=self.processed,milestone_total=score,improved=improved,
                completed=sum(row['task_success'] for row in group),flat_windows=self.flat))
        if len(rows)>=self.target:return 'episode_target'
        if self.processed>=30 and self.flat>=2:return 'no_milestone_improvement'
        return None


class NotebookRuntime(MonitoredRuntime):
    def event(self,row):
        if row.get('kind')=='policy_step':
            d=row['info']['diagnostics']
            if d.get('player_health')!=2000:raise RuntimeError('Damage violates enemy-free curriculum')
            if d.get('navigation_setup',{}).get('scripted_document_whitelist_verified') is not True:
                raise RuntimeError('Reset notebook whitelist lost verification')
        super().event(row)

    def episode(self,info,origin):
        super().episode(info,origin)
        self.episodes[-1]['milestones']=info['notebook_task']['milestones']
        with (self.output/'milestone_episodes.jsonl').open('a') as stream:stream.write(json.dumps(self.episodes[-1])+'\n')


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    p.add_argument('--checkpoint',type=Path,default=Path('derived/training/restaurant_entry_20261128/training/last.pt'))
    p.add_argument('--proof',type=Path,required=True)
    p.add_argument('--speed',type=float,default=1);p.add_argument('--episodes',type=int,default=50)
    p.add_argument('--max-seconds',type=float,default=14400);a=p.parse_args()
    if not 30<=a.episodes<=50:p.error('Episode target must be 30..50')
    if torch.version.cuda is not None:raise RuntimeError('CPU-only dependency profile required')
    StorageGuard(a.output).check(force=True)
    proof=json.loads(a.proof.read_text())
    if proof.get('status')!='complete' or not all(proof.get(k) for k in ('read_exit_verified','recovery_verified','gate_verified','gate_control_recovered')):
        raise RuntimeError('Complete read/recovery/gate diagnostic proof required before training')
    if not all(proof.get('source_unchanged',{}).get(k) is True for k in ('source_save','source_settings')):
        raise RuntimeError('Diagnostic proof must preserve source save and settings')
    saved=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
    source_hash=hashlib.sha256(a.checkpoint.read_bytes()).hexdigest()
    manifest=json.loads(Path('derived/training/emulator/instance.json').read_text())
    hashes={k:hashlib.sha256(Path(manifest[k]).read_bytes()).hexdigest() for k in ('source_save','source_settings')}
    a.output.mkdir(parents=True,exist_ok=False);process=runtime=probe=None
    result=dict(status='preparing',target_episodes=a.episodes,requested_speed=a.speed,source_checkpoint=str(a.checkpoint),source_sha256=source_hash,
        demonstrations=False,proof=str(a.proof),proof_sha256=hashlib.sha256(a.proof.read_bytes()).hexdigest())
    try:
        if Path('STOP_POLICY').exists():raise RuntimeError('Operator stop marker present')
        process=start_instance(manifest,unlimited=configure_speed(manifest,a.speed))
        config=json.loads(Path(manifest['environment_config']).read_text())
        for key in ('pose_only','navigation_door_only','semantic_timing','interaction_clock','navigation_feedback','navigation_setup'):
            config[key]=copy.deepcopy(saved['configuration']['environment'][key])
        config['env']['reward_mode']='zero';config['notebook_gate']=True
        config['learning_objective']=dict(gamma=.995,reward_scale=100,
            task=json.loads(Path('data/tasks/notebook_gate.json').read_text()))
        factory=make_factory(config,action_set='semantic',encoder='legacy',stop_requested=lambda:Path('STOP_POLICY').exists())
        probe=factory()
        spaces=SimpleNamespace(single_observation_space=probe.observation_space,single_action_space=probe.action_space)
        continuing=saved['interface'].get('action_count')==7
        seed=continue_stage(saved,config,probe.interface,source_hash) if continuing else migrate(saved,config,probe.interface,spaces,source_hash)
        result['policy_reinitialized']=False;result['continuing_notebook_stage']=continuing
        probe.close();probe=None
        seed_path=a.output/'notebook_stage_seed.pt';torch.save(seed,seed_path)
        settings=copy.deepcopy(seed['configuration']);settings['resume_checkpoint']=str(seed_path)
        settings['stage_monitor']=dict(episodes=a.episodes,window=10,flat_windows=2,stop_on_error=True)
        names=('num_steps','num_minibatches','update_epochs','learning_rate','gamma','gae_lambda','ent_coef',
            'anneal_lr','seed','target_kl','clip_vloss','clip_coef','norm_adv','vf_coef','max_grad_norm')
        overrides={k:saved['arguments'][k] for k in names};overrides['total_timesteps']=a.episodes*config['learning_objective']['task']['horizon']
        runtime=NotebookRuntime(factory,a.output/'training',overrides,device='cpu',resume=seed_path,actor_source=None,
            max_seconds=a.max_seconds,stop_file=Path('STOP_POLICY'),checkpoint_updates=4,checkpoint_keep=3,run_config=settings)
        runtime.process_id=process.pid;runtime.monitor=MilestoneMonitor(a.episodes)
        summary=runtime.run()
        result.update(status=summary['status'],episodes=len(runtime.episodes),completed=sum(r['task_success'] for r in runtime.episodes),
            stop_reason=getattr(runtime,'monitor_stop_reason',None),restore_verified=getattr(runtime,'restore_verified',False),
            windows=runtime.monitor.history,training={k:summary[k] for k in ('steps_this_run','updates_this_run','resource_stop_reason','wall_seconds')})
    except BaseException as exc:
        result.update(status='failed',error=f'{type(exc).__name__}: {exc}')
        if runtime:result.update(episodes=len(runtime.episodes),completed=sum(r['task_success'] for r in runtime.episodes))
        raise
    finally:
        if probe:probe.close()
        if process:stop_instance(process);result['private_process_stopped']=process.poll() is not None
        result['source_unchanged']={k:hashlib.sha256(Path(manifest[k]).read_bytes()).hexdigest()==v for k,v in hashes.items()}
        result['checkpoint_source_unchanged']=hashlib.sha256(a.checkpoint.read_bytes()).hexdigest()==source_hash
        (a.output/'result.json').write_text(json.dumps(result,indent=2)+'\n')
        print(json.dumps(result),flush=True)


if __name__=='__main__':main()
