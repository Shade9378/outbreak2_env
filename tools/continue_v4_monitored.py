"""Continue V4 weights and Adam while monitoring objective progress at update boundaries."""
import argparse
import copy
import csv
import hashlib
import json
from pathlib import Path
import statistics
import time
import torch
from tools.cleanrl_env import make_factory
from tools.cleanrl_runtime import Runtime
from tools.resume_reward_credit import ProfileRuntime
from tools.storage_guard import StorageGuard
from tools.train_session import configure_speed,start_instance,stop_instance


def window_stats(rows):
    distances=[row['task_best_distance'] for row in rows]
    if any(value is None for value in distances):raise ValueError('Missing navigation distance')
    health=[row['player_health'] for row in rows if row['player_health'] is not None]
    return dict(episodes=len(rows),goals=sum(row['task_success'] for row in rows),
        median_distance=statistics.median(distances),q25_distance=statistics.quantiles(distances,n=4,method='inclusive')[0],
        best_distance=min(distances),median_health=statistics.median(health) if health else None)


class ProgressMonitor:
    def __init__(self,target=50):
        self.target=target;self.processed=0;self.reference=None;self.flat_windows=0;self.history=[]

    def observe(self,rows):
        while len(rows)>=self.processed+10:
            current=window_stats(rows[self.processed:self.processed+10]);self.processed+=10
            progress=self.reference is None
            if self.reference is not None:
                progress=(current['goals']>0 or current['median_distance']<self.reference['median_distance']-200
                    or current['q25_distance']<self.reference['q25_distance']-200
                    or current['best_distance']<self.reference['best_distance']-100)
            if progress:
                self.flat_windows=0
                self.reference=current if self.reference is None else {
                    key:min(current[key],self.reference[key]) if key.endswith('distance') else current[key] for key in current}
            else:self.flat_windows+=1
            self.history.append(dict(through_episode=self.processed,statistics=current,
                measured_navigation_progress=progress,flat_windows=self.flat_windows))
        if len(rows)>=self.target:return 'episode_target'
        if self.processed>=30 and self.flat_windows>=2:return 'no_measured_navigation_progress'
        return None


class MonitoredRuntime(ProfileRuntime):
    def check_stop(self):
        if self.synthetic:Runtime.check_stop(self)
        else:super().check_stop()

    def restore(self,agent,optimizer):
        super().restore(agent,optimizer)
        if not all(torch.equal(agent.state_dict()[key].cpu(),value.cpu()) for key,value in self.resume['agent'].items()):
            raise RuntimeError('Restored model differs from source checkpoint')
        loaded=optimizer.state_dict()['state'];saved=self.resume['optimizer']['state']
        if set(loaded)!=set(saved) or any(not torch.equal(loaded[key][field].cpu(),value.cpu())
                for key,fields in saved.items() for field,value in fields.items() if torch.is_tensor(value)):
            raise RuntimeError('Restored Adam tensors differ from source checkpoint')
        self.restore_verified=True

    def after_update(self,scope):
        super().after_update(scope)
        reason=self.monitor.observe(self.episodes)
        columns=['episode','end_step','return','steps','game_seconds','closest','goal','health','virus_percent']
        with (self.output/'learning_curve.csv').open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=columns);writer.writeheader()
            for index,row in enumerate(self.episodes,1):
                start=row.get('episode_start_counter');end=row.get('game_counter')
                writer.writerow(dict(episode=index,end_step=row['end_step'],**{'return':row['return_']},steps=row['steps'],
                    game_seconds=(end-start)/30 if start is not None and end is not None else None,
                    closest=row['task_best_distance'],goal=row['task_success'],health=row['player_health'],
                    virus_percent=row['player_virus_percent']))
        status=dict(episode_target=self.monitor.target,episodes=len(self.episodes),new_decisions=self.interactions-self.initial_step,
            new_updates=self.updates-self.initial_updates,goals=sum(row['task_success'] for row in self.episodes),
            windows=self.monitor.history,stop_reason=reason,restore_verified=getattr(self,'restore_verified',False))
        (self.output/'curve_status.json').write_text(json.dumps(status,indent=2)+'\n')
        if reason:
            self.monitor_stop_reason=reason;self.save(scope);self.stopped=True
            raise KeyboardInterrupt()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--episodes',type=int,default=50)
    args=parser.parse_args()
    if args.episodes<30 or args.episodes>50:parser.error('Use30..50 episodes with the declared plateau monitor')
    if torch.version.cuda is not None:raise RuntimeError('Use the CPU-only dependency profile')
    guard=StorageGuard(args.output);guard.check(force=True)
    saved=torch.load(args.checkpoint,map_location='cpu',weights_only=True)
    if not saved['configuration']['environment'].get('navigation_feedback'):raise ValueError('V4 checkpoint required')
    manifest=json.loads(Path('derived/training/emulator/instance.json').read_text())
    source={key:hashlib.sha256(Path(manifest[key]).read_bytes()).hexdigest() for key in ('source_settings','source_save')}
    digest=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    args.output.mkdir(parents=True,exist_ok=False)
    process=runtime=None
    result=dict(status='running',source_checkpoint=str(args.checkpoint),source_sha256=digest,
        additional_episode_target=args.episodes,policy_reinitialized=False,device='cpu',
        game_reset='protected save3 per episode; checkpoint does not contain emulator state')
    try:
        if Path('STOP_POLICY').exists():raise RuntimeError('Operator stop marker present')
        process=start_instance(manifest,unlimited=configure_speed(manifest,1))
        config=json.loads(Path(manifest['environment_config']).read_text())
        if config['reset']['slot']!=3 or config.get('input_backend')!='local_shared' or config['port']!=28111:
            raise ValueError('Require owned private local input and save3')
        settings=copy.deepcopy(saved['configuration'])
        for key in ('pose_only','navigation_door_only','semantic_timing','learning_objective','interaction_clock','navigation_feedback'):
            config[key]=copy.deepcopy(settings['environment'][key])
        config['env']['reward_mode']=settings['environment']['env']['reward_mode']
        settings.update(environment=config,resume_checkpoint=str(args.checkpoint),
            initialization='continue V4 model,critic,Adam and RNG; no reinitialization',
            monitor=dict(window=10,warmup_episodes=10,earliest_plateau_stop=30,flat_windows=2,
                median_or_q25_improvement=200,best_improvement=100,episode_target=args.episodes,
                caveat='Operational navigation-progress heuristic,not a statistical proof of no learning'))
        deadline=time.monotonic()+10800
        factory=make_factory(config,action_set='semantic',encoder='legacy',
            stop_requested=lambda:Path('STOP_POLICY').exists() or time.monotonic()>=deadline)
        keys=('num_steps','num_minibatches','update_epochs','learning_rate','gamma','gae_lambda','ent_coef',
              'anneal_lr','seed','target_kl','clip_vloss','clip_coef','norm_adv','vf_coef','max_grad_norm')
        overrides={key:saved['arguments'][key] for key in keys}
        overrides['total_timesteps']=args.episodes*config['learning_objective']['task']['horizon']
        runtime=MonitoredRuntime(factory,args.output/'training',overrides,device='cpu',resume=args.checkpoint,
            actor_source=None,max_seconds=10800,stop_file=Path('STOP_POLICY'),checkpoint_updates=4,checkpoint_keep=3,
            run_config=settings)
        runtime.process_id=process.pid;runtime.monitor=ProgressMonitor(args.episodes)
        summary=runtime.run()
        reason=getattr(runtime,'monitor_stop_reason',None)
        result.update(status='completed_episode_target' if reason=='episode_target' else
            'stopped_for_navigation_audit' if reason=='no_measured_navigation_progress' else summary['status'],
            monitor_stop_reason=reason,episodes=len(summary['episodes']),training={key:summary[key] for key in
                ('steps_this_run','updates_this_run','resource_stop_reason','wall_seconds','checkpoint_saved_step','checkpoint_saved_updates')},
            restore_verified=getattr(runtime,'restore_verified',False),monitor_windows=runtime.monitor.history)
    except BaseException as exc:
        result.update(status='failed',error=f'{type(exc).__name__}: {exc}');raise
    finally:
        if process is not None:stop_instance(process);result['private_process_stopped']=process.poll() is not None
        result['source_unchanged']={key:hashlib.sha256(Path(manifest[key]).read_bytes()).hexdigest()==value for key,value in source.items()}
        result['checkpoint_source_unchanged']=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()==digest
        result['launcher_guard']=guard.report()
        (args.output/'result.json').write_text(json.dumps(result,indent=2)+'\n')
        print(json.dumps({key:value for key,value in result.items() if key!='launcher_guard'}),flush=True)


if __name__=='__main__':main()
