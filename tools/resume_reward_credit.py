"""Continue the interrupted scratch policy on CPU with bounded memory profiling."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import time
import torch
import psutil
from tools.cleanrl_env import make_factory
from tools.storage_guard import StorageGuard
from tools.compare_turning_ppo import ScratchRuntime
from tools.train_session import configure_speed,start_instance,stop_instance


def remaining_training(saved,target=2048):
    batch=saved['arguments']['num_steps']
    used=saved['updates']*batch
    remaining=target-used
    if batch!=128 or remaining<=0 or remaining%batch:
        raise ValueError('Require remaining complete128-step rollouts')
    if saved['global_step']<used:raise ValueError('Invalid checkpoint counters')
    return dict(optimized_before=used,discarded_before=saved['global_step']-used,
                remaining=remaining,target_optimized=target,
                projected_live_total=saved['global_step']+remaining)


class ProfileRuntime(ScratchRuntime):
    def check_stop(self):
        super().check_stop()
        now=time.monotonic()
        if now-getattr(self,'profiled_at',-1e20)>=5:
            self.profiled_at=now
            owned=psutil.Process(self.process_id)
            row=dict(wall_seconds=now-self.started,step=self.interactions,
                     trainer=self.storage_guard.report(),
                     emulator=dict(pid=owned.pid,private_bytes=owned.memory_info().private))
            with (self.output/'memory_samples.jsonl').open('a') as stream:
                stream.write(json.dumps(row)+'\n')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    guard=StorageGuard(args.output);guard.check(force=True)
    saved=torch.load(args.checkpoint,map_location='cpu',weights_only=True)
    accounting=remaining_training(saved)
    manifest=json.loads(Path('derived/training/emulator/instance.json').read_text())
    source={key:hashlib.sha256(Path(manifest[key]).read_bytes()).hexdigest()
            for key in ('source_settings','source_save')}
    checkpoint_hash=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    args.output.mkdir(parents=True,exist_ok=False)
    process=None
    result=dict(status='running',device='cpu',torch_version=torch.__version__,torch_cuda_build=torch.version.cuda,accounting=accounting,
        source_checkpoint=str(args.checkpoint),source_sha256=checkpoint_hash,
        demonstrations=False,game_resume='reset protected save3; emulator state not in checkpoint')
    try:
        if Path('STOP_POLICY').exists():raise RuntimeError('Operator stop marker present')
        process=start_instance(manifest,unlimited=configure_speed(manifest,1))
        config=json.loads(Path(manifest['environment_config']).read_text())
        if config['reset']['slot']!=3 or config.get('input_backend')!='local_shared' or config['port']!=28111:
            raise ValueError('Require owned private local input and save3')
        settings=copy.deepcopy(saved['configuration'])
        for key in ('pose_only','navigation_door_only','semantic_timing','learning_objective','interaction_clock'):
            config[key]=copy.deepcopy(settings['environment'][key])
        config['navigation_feedback']=bool(settings['environment'].get('navigation_feedback',False))
        config['env']['reward_mode']=settings['environment']['env']['reward_mode']
        settings.update(environment=config,resume_checkpoint=str(args.checkpoint),
                        initialization='resume scratch PPO weights,Adam and RNG; game reset to save3')
        deadline=time.monotonic()+600
        factory=make_factory(config,action_set='semantic',encoder='legacy',
            stop_requested=lambda:Path('STOP_POLICY').exists() or time.monotonic()>=deadline)
        guard.check(force=True)
        names=('num_steps','num_minibatches','update_epochs','learning_rate','gamma','gae_lambda',
               'ent_coef','anneal_lr','seed','target_kl','clip_vloss','clip_coef','norm_adv','vf_coef','max_grad_norm')
        overrides={key:saved['arguments'][key] for key in names}
        overrides['total_timesteps']=accounting['remaining']
        runtime=ProfileRuntime(factory,args.output/'training',overrides,device='cpu',
            resume=args.checkpoint,actor_source=None,max_seconds=600,stop_file=Path('STOP_POLICY'),
            checkpoint_updates=1,checkpoint_keep=1,run_config=settings)
        runtime.process_id=process.pid
        summary=runtime.run()
        result.update(status=summary['status'],training={key:summary[key] for key in
            ('steps_this_run','updates_this_run','checkpoint_saved_step','checkpoint_saved_updates','resource_stop_reason','wall_seconds')})
        if summary['status']!='complete':raise RuntimeError('Continuation stopped; preserve partial label')
        if summary['checkpoint_saved_updates']*128!=accounting['target_optimized']:
            raise RuntimeError('Optimized training target not reached')
    except BaseException as exc:
        result.update(status='failed',error=f'{type(exc).__name__}: {exc}');raise
    finally:
        if process is not None:
            stop_instance(process);result['private_process_stopped']=process.poll() is not None
        result['source_unchanged']={key:hashlib.sha256(Path(manifest[key]).read_bytes()).hexdigest()==value
                                    for key,value in source.items()}
        result['checkpoint_source_unchanged']=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()==checkpoint_hash
        result['launcher_guard']=guard.report()
        (args.output/'result.json').write_text(json.dumps(result,indent=2)+'\n')
        print(json.dumps({key:value for key,value in result.items() if key!='launcher_guard'}),flush=True)


if __name__=='__main__':main()
