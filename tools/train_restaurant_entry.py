"""Continue the learned PPO state into an explicit, verified restaurant-entry curriculum."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import time
import torch
from tools.cleanrl_env import make_factory
from tools.continue_v4_monitored import MonitoredRuntime
from tools.entry_progress import EntryProgressMonitor
from tools.storage_guard import StorageGuard
from tools.train_session import configure_speed,start_instance,stop_instance


def migrate(saved,config,source_path,source_hash):
    previous=saved['configuration']['environment']
    old_task=previous['learning_objective']['task'];new_task=config['learning_objective']['task']
    if old_task.get('room')!='0400300' or new_task.get('room')!='0400300' or new_task.get('success_room')!='0400100' or new_task.get('success_mode')!='room_entry':
        raise ValueError('Only explicit restaurant entry curriculum transfer is supported')
    for key in ('position','radius','horizon','distance_scale'):
        if old_task.get(key)!=new_task.get(key):raise ValueError('Transfer changed task geometry or budget')
    for key in ('pose_only','navigation_door_only','semantic_timing','interaction_clock','navigation_feedback'):
        if previous.get(key)!=config.get(key):raise ValueError('Transfer changed policy contract: '+key)
    old_reward=copy.deepcopy(previous['learning_objective']);new_reward=copy.deepcopy(config['learning_objective'])
    old_reward.pop('task');new_reward.pop('task')
    if old_reward!=new_reward or previous['env']['reward_mode']!=config['env']['reward_mode']:
        raise ValueError('Transfer changed reward beyond declared terminal task')
    setup=config.get('navigation_setup',{})
    if setup.get('version')!='private_navigation_ablation_v1' or setup.get('documents')!='joseph_only' or not setup.get('document_evidence'):
        raise ValueError('Verified notebook-only reset setup is required')
    migrated=copy.deepcopy(saved)
    migrated['configuration']['environment']=copy.deepcopy(config)
    migrated['configuration']['curriculum_transfer']=dict(source_checkpoint=str(source_path),source_sha256=source_hash,
        previous_objective=previous['learning_objective'],next_objective=config['learning_objective'],
        reused='actor, critic, Adam, RNG and lifetime counters unchanged',
        seed_role='Unoptimized metadata migration; weights were trained on the previous proximity task')
    migrated['interface']['learning_objective']=copy.deepcopy(config['learning_objective'])
    migrated['interface']['navigation_setup']=copy.deepcopy(setup)
    return migrated


class EntryRuntime(MonitoredRuntime):
    def event(self,row):
        if row.get('kind')=='episode_reset':
            self.entry_interacts=0;self.entry_traversal=0
            if self.envs is not None:
                backend=self.envs.env.unwrapped.backend
                row=dict(row,navigation_setup=dict(generation=backend.setup_generation,
                    interventions=list(backend.setup_events[-1:]),documents=backend.document_status,
                    document_whitelist_verified=backend.document_verified))
        elif row.get('kind')=='policy_step':
            info=row['info'];d=info.get('diagnostics',{})
            if d.get('player_health')!=2000:raise RuntimeError('Damage invalidated enemy-free entry training')
            if not d.get('navigation_setup',{}).get('scripted_document_whitelist_verified'):
                raise RuntimeError('Notebook reset whitelist is not verified')
            self.entry_interacts+=int(row['action']==4)
            self.entry_traversal+=float(info.get('traversal_wait_updates',0))
        super().event(row)

    def episode(self,info,origin):
        super().episode(info,origin)
        row=dict(self.episodes[-1],interact_actions=self.entry_interacts,
            traversal_wait_updates=self.entry_traversal,final_room=info['diagnostics'].get('room'))
        with (self.output/'entry_episodes.jsonl').open('a') as stream:stream.write(json.dumps(row)+'\n')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--checkpoint',type=Path,default=Path('derived/training/v4_continuation_20261128/training/last.pt'))
    p.add_argument('--proof',type=Path,default=Path('derived/verification/document_whitelist_retry_20261128/result.json'))
    a=p.parse_args()
    if torch.version.cuda is not None:raise RuntimeError('CPU-only dependency profile required')
    guard=StorageGuard(a.output);guard.check(force=True)
    proof_raw=a.proof.read_bytes();proof=json.loads(proof_raw)
    if proof.get('status')!='complete' or not proof.get('notebook_pickup_verified') or len(proof.get('resets',[]))!=3 or not all(proof['source_unchanged'].values()):
        raise ValueError('Notebook pickup and repeated-reset proof required')
    saved=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
    source_hash=hashlib.sha256(a.checkpoint.read_bytes()).hexdigest()
    manifest=json.loads(Path('derived/training/emulator/instance.json').read_text())
    hashes={key:hashlib.sha256(Path(manifest[key]).read_bytes()).hexdigest() for key in ('source_save','source_settings')}
    a.output.mkdir(parents=True,exist_ok=False);process=runtime=None
    result=dict(status='preparing',source_checkpoint=str(a.checkpoint),source_sha256=source_hash,
        target_episodes=50,training_from_random_weights=False,success='Completed restaurant room entry only',
        proof_sha256=hashlib.sha256(proof_raw).hexdigest())
    try:
        if Path('STOP_POLICY').exists():raise RuntimeError('Operator stop marker present')
        process=start_instance(manifest,unlimited=configure_speed(manifest,1))
        config=json.loads(Path(manifest['environment_config']).read_text())
        for key in ('pose_only','navigation_door_only','semantic_timing','interaction_clock','navigation_feedback','learning_objective'):
            config[key]=copy.deepcopy(saved['configuration']['environment'][key])
        config['env']['reward_mode']=saved['configuration']['environment']['env']['reward_mode']
        config['learning_objective']['task']=json.loads(Path('data/tasks/restaurant_entry.json').read_text())
        config['navigation_setup']=dict(version='private_navigation_ablation_v1',documents='joseph_only',
            document_evidence=dict(path=str(a.proof.resolve()),sha256=result['proof_sha256']))
        migrated=migrate(saved,config,a.checkpoint,source_hash)
        seed=a.output/'entry_stage_seed.pt';torch.save(migrated,seed)
        settings=copy.deepcopy(migrated['configuration']);settings['resume_checkpoint']=str(seed)
        settings['entry_monitor']=dict(target_episodes=50,zero_entry_stop=20,window=10,
            flat_windows=2,faster_entry_factor=.8,proximity_does_not_count=True)
        factory=make_factory(config,action_set='semantic',encoder='legacy',
            stop_requested=lambda:Path('STOP_POLICY').exists())
        keys=('num_steps','num_minibatches','update_epochs','learning_rate','gamma','gae_lambda','ent_coef',
            'anneal_lr','seed','target_kl','clip_vloss','clip_coef','norm_adv','vf_coef','max_grad_norm')
        overrides={key:saved['arguments'][key] for key in keys};overrides['total_timesteps']=50*512
        runtime=EntryRuntime(factory,a.output/'training',overrides,device='cpu',resume=seed,actor_source=None,
            max_seconds=10800,stop_file=Path('STOP_POLICY'),checkpoint_updates=4,checkpoint_keep=3,run_config=settings)
        runtime.process_id=process.pid;runtime.monitor=EntryProgressMonitor(50)
        summary=runtime.run();reason=getattr(runtime,'monitor_stop_reason',None)
        result.update(status='episode_target' if reason=='episode_target' else 'early_stop' if reason else summary['status'],
            stop_reason=reason,episodes=len(runtime.episodes),entries=sum(row['task_success'] for row in runtime.episodes),
            training={key:summary[key] for key in ('steps_this_run','updates_this_run','wall_seconds','resource_stop_reason')},
            restore_verified=getattr(runtime,'restore_verified',False),windows=runtime.monitor.history)
    except BaseException as exc:
        result.update(status='failed',error=f'{type(exc).__name__}: {exc}');raise
    finally:
        if process is not None:stop_instance(process);result['private_process_stopped']=process.poll() is not None
        result['source_unchanged']={key:hashlib.sha256(Path(manifest[key]).read_bytes()).hexdigest()==value for key,value in hashes.items()}
        result['source_checkpoint_unchanged']=hashlib.sha256(a.checkpoint.read_bytes()).hexdigest()==source_hash
        (a.output/'result.json').write_text(json.dumps(result,indent=2)+'\n')
        print(json.dumps(result),flush=True)


if __name__=='__main__':main()
