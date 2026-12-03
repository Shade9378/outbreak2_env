"""Guarded private emulator workers feeding one pinned CleanRL PPO learner."""
import argparse
import copy
import json
import math
import os
from pathlib import Path
import socket
import threading
import time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import psutil
import torch
from tools.benchmark_parallel_sampler import Worker,clone_instance,digest,PROJECT
from tools.bounded_log import navigation_pose
from tools.cleanrl_runtime import Runtime,json_default
from tools.episode_budget import EpisodeBudgetMixin
from tools.frozen_pickup_prefix import policy_digest
from tools.storage_guard import StorageGuard,ResourceLimitError,windows_memory,GIB
from tools.train_session import stop_instance


class OwnedEnv:
    def __init__(self,worker):self.worker=worker;self.inner=worker.env;self.closed=False
    def __getattr__(self,name):return getattr(self.inner,name)
    def close(self):
        if self.closed:return
        self.closed=True
        try:self.worker.close()
        finally:self.worker.env=None


def route(envs,check,output,goal):
    from src.environment.pcsx2_backend import Field
    traces=[];latest=[];pool=ThreadPoolExecutor(max_workers=len(envs))
    try:
        reset=list(pool.map(lambda env:env.reset(),envs));obs,info=reset[0]
        origin=envs[0].unwrapped.backend.client.read([Field('a',0x4C5E48,'f32'),Field('b',0x4C5E50,'f32')])
        initial=[navigation_pose(row[0],env.interface) for row,env in zip(reset,envs)]
        if any(pose!=initial[0] for pose in initial):raise RuntimeError('Route reset poses differ')
        def step(action):
            nonlocal obs,info,latest
            check();rows=list(pool.map(lambda env:env.step(np.int64(action)),envs));latest=rows
            normalized=[dict(observation=row[0].tolist(),reward=float(row[1]),terminated=bool(row[2]),truncated=bool(row[3]),
                updates=row[4].get('total_elapsed_updates'),room=row[4]['diagnostics']['room'],
                health=row[4]['diagnostics']['player_health'],success=bool(row[4].get('task_success')),
                milestones=row[4].get('notebook_task',{}).get('milestones'),read_exit=row[4].get('document_read_exit_verified'),
                pose=navigation_pose(row[0],envs[0].interface),notebook_state=row[4]['diagnostics'].get('notebook_gate'),
                ui=row[4]['diagnostics'].get('ui')) for row in rows]
            if any(row!=normalized[0] for row in normalized):raise RuntimeError('Parallel route states or rewards differ')
            if any(row['health']!=2000 or row['truncated'] or row['terminated'] and not row['success'] for row in normalized):
                raise RuntimeError('Route outcome or health guard')
            traces.append(dict(action=action,**normalized[0]));obs,_,_,_,info=rows[0]
        def goto(target,tolerance=70):
            nonlocal obs,info
            for attempt in range(180):
                if info.get('task_success'):return
                pose=navigation_pose(obs,envs[0].interface)
                dx=target[0]-origin['a']-1000*pose[0];dz=target[1]-origin['b']-1000*pose[2]
                if math.hypot(dx,dz)<tolerance:return
                error=(math.atan2(dx,dz)-math.atan2(pose[3],pose[4])+math.pi)%(2*math.pi)-math.pi
                step((2 if error>0 else 3) if abs(error)>.26 else 1)
            raise RuntimeError('Route approach stalled')
        for target in ((12000,12200),(12000,13400),(12700,14200)):goto(target,80)
        goto((13190,14700),65)
        for attempt in range(24):
            step(4)
            if info['diagnostics']['room']==1:break
            step(2)
        if info['diagnostics']['room']!=1:raise RuntimeError('Restaurant entry failed')
        goto((14430,14470),55)
        for attempt in range(6):
            step(4)
            if info['diagnostics']['notebook_gate'].get('notebook_owned'):break
            step(2)
        for attempt in range(8):
            if info['diagnostics']['ui'].get('active') is True:break
            step(2);step(4)
        step(5)
        if not info.get('document_read_exit_verified'):raise RuntimeError('Notebook read/exit failed')
        step(5)
        if not info.get('document_read_exit_verified'):raise RuntimeError('Notebook recovery failed')
        goto((13270,14700),65)
        for attempt in range(24):
            step(4)
            if info['diagnostics']['room']==3:break
            step(2)
        if info['diagnostics']['room']!=3:raise RuntimeError('Restaurant exit failed')
        if goal=='exit':
            if not latest[0][2] or not info.get('task_success') or 'notebook_acquired' not in info.get('notebook_task',{}).get('milestones',[]):raise RuntimeError('Qualified restaurant exit did not terminate')
            return dict(decisions=len(traces),workers=len(envs),all_steps_exact=True,restaurant_exit=True,training=False)
        for target in ((12000,13400),(12000,12200),(11780,11200)):goto(target,80)
        goto((11720,10880),60)
        for attempt in range(16):
            step(4)
            if info.get('task_success') or info['diagnostics']['notebook_gate'].get('gate_solved'):break
            step(2)
        if goal=='gate':
            if not info['diagnostics']['notebook_gate'].get('gate_solved') or 'notebook_read_exit' not in info.get('notebook_task',{}).get('milestones',[]):
                raise RuntimeError('Notebook or gate prompt verification failed')
            previous=navigation_pose(obs,envs[0].interface)[3:5];step(2)
            if previous==navigation_pose(obs,envs[0].interface)[3:5]:raise RuntimeError('Control did not recover after gate prompt')
            return dict(decisions=len(traces),workers=len(envs),all_steps_exact=True,gate_unlocked=True,read_exit=True,
                control_recovered=True,zoo_entry=False,training=False)
        if not info.get('task_success') and info['diagnostics']['notebook_gate'].get('gate_solved'):

            goto((11350,10490),10)
            if not info.get('task_success'):step(4)
        if not info.get('task_success') or info['diagnostics']['room']!=4 or not latest[0][2]:raise RuntimeError('Zoo entry failed')
        return dict(decisions=len(traces),workers=len(envs),all_steps_exact=True,zoo_entry=True,training=False)
    finally:
        pool.shutdown(wait=True)
        (output/'route_trace.json').write_text(json.dumps(traces)+'\n')


def verify_autoreset(runtime,output,check):
    from tools.cleanrl_runtime import upstream_module
    from src.environment.pcsx2_backend import Field
    runtime.arguments(upstream_module().Args);vector=runtime.vector();trace=[]
    try:
        observations,_=vector.reset(seed=123);initial=observations.copy();obs=observations[0]
        origin=vector.env.unwrapped.backend.client.read([
            Field('a',0x4C5E48,'f32'),
            Field('b',0x4C5E50,'f32')])
        ended=None
        def step(action):
            nonlocal observations,obs,ended
            check();observations,rewards,terms,truncs,info=vector.step(np.full(vector.num_envs,action,np.int64));obs=observations[0]
            if not np.all(observations==observations[0]) or not np.all(rewards==rewards[0]):raise RuntimeError('Autoreset probe workers differ')
            trace.append(dict(action=action,rewards=rewards.tolist(),terminated=terms.tolist(),truncated=truncs.tolist()))
            if np.any(truncs):raise RuntimeError('Autoreset probe unexpectedly truncated')
            if np.any(terms):
                if not np.all(terms):raise RuntimeError('Expected identical probe endings')
                ended=info
        def goto(target,tolerance):
            for attempt in range(180):
                pose=navigation_pose(obs,vector.env.interface)
                dx=target[0]-origin['a']-1000*pose[0];dz=target[1]-origin['b']-1000*pose[2]
                if math.hypot(dx,dz)<tolerance:return
                error=(math.atan2(dx,dz)-math.atan2(pose[3],pose[4])+math.pi)%(2*math.pi)-math.pi
                step((2 if error>0 else 3) if abs(error)>.26 else 1)
                if ended:raise RuntimeError('Premature pickup termination')
            raise RuntimeError('Autoreset probe approach stalled')
        for target in ((12000,12200),(12000,13400),(12700,14200)):goto(target,80)
        goto((13190,14700),65)
        for attempt in range(24):
            step(4)
            if vector.lanes[0].env.unwrapped._last.diagnostics['room']==1:break
            step(2)
        goto((14430,14470),55)
        for attempt in range(6):
            step(4)
            if ended:break
            step(2)
        if not ended or not all(info['task_success'] for info in ended['final_info']):raise RuntimeError('Pickup ending not observed')
        if any(final is None or final.shape!=initial[i].shape or np.array_equal(final,initial[i]) for i,final in enumerate(ended['final_observation'])):
            raise RuntimeError('Terminal observations were lost or replaced by reset observations')
        if not np.array_equal(observations,initial):raise RuntimeError('Automatic reset did not restore original observation')
        terminal=ended;step(1)
        if ended is not terminal:raise RuntimeError('Unexpected immediate retermination')
        return dict(training=False,updates=0,workers=vector.num_envs,decisions=len(trace)*vector.num_envs,
            notebook_pickup_terminal=True,final_observations_preserved=True,
            exact_reset_observations=True,post_reset_step=True,episodes=runtime.episodes)
    finally:
        vector.close();runtime.log.close();runtime.metrics.close()
        (output/'autoreset_trace.json').write_text(json.dumps(trace)+'\n')

def write_run_report(output,report,samples):
    (output/'resources.json').write_text(json.dumps(samples,indent=2,default=json_default)+'\n')
    payload=json.dumps(report,indent=2,default=json_default)+'\n'
    temporary=output/'result.json.tmp';temporary.write_text(payload);temporary.replace(output/'result.json')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--workers',type=int,choices=(1,2,4),default=4)
    parser.add_argument('--low-memory',action='store_true')
    parser.add_argument('--no-render',action='store_true')
    parser.add_argument('--no-texture-preload',action='store_true')
    parser.add_argument('--frozen-pickup-prefix',type=Path)
    parser.add_argument('--unified-route',action='store_true')
    parser.add_argument('--exit-teacher',type=Path)
    parser.add_argument('--teacher-trials',type=int,default=4)
    parser.add_argument('--evaluation-episodes',type=int,default=8)
    parser.add_argument('--evaluation-seed',type=int,default=300000)
    parser.add_argument('--no-plateau-stop',action='store_true')
    parser.add_argument('--prefix-trials',type=int,default=2)
    parser.add_argument('--stage',choices=('exit','zoo'));parser.add_argument('--stage-proof',type=Path)
    parser.add_argument('--episodes',type=int);parser.add_argument('--decisions',type=int,default=4096);parser.add_argument('--speed',type=float,default=100)
    parser.add_argument('--device',choices=('cpu','cuda'),default='cpu');parser.add_argument('--max-seconds',type=float,default=1800)
    parser.add_argument('--stop-file',type=Path,default=PROJECT/'STOP_PARALLEL_TRAINING')
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument('--route-only',action='store_true')
    mode.add_argument('--verify-autoreset',action='store_true')
    mode.add_argument('--verify-frozen-prefix',action='store_true')
    mode.add_argument('--collect-unified-teachers',action='store_true')
    mode.add_argument('--evaluate-policy',action='store_true')
    parser.add_argument('--route-goal',choices=('gate','exit','zoo'),default='gate')
    a=parser.parse_args();output=a.output.resolve()
    torch.set_num_threads(1)
    if a.low_memory:
        if any(os.environ.get(name)!='1' for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS')):
            parser.error('Launch low-memory mode through tools/project.py so thread pools are limited before imports')
        torch.set_num_interop_threads(1)
    if not output.is_relative_to((PROJECT/'derived/verification').resolve()):parser.error('Use private verification storage')
    if output.exists() or a.stop_file.exists():parser.error('Output already exists or stop marker is present')
    if not 0<a.max_seconds<=86400:parser.error('Wall budget must be positive and at most 24 hours')
    if a.checkpoint.resolve().is_relative_to(output):parser.error('Checkpoint must be outside new output')
    saved=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
    if saved.get('format')!='outbreak.cleanrl.v1':parser.error('Require a pinned CleanRL checkpoint')
    config=copy.deepcopy(saved['configuration']['environment'])
    if not (config.get('lean_navigation') and config.get('native_batch') and config.get('input_boundary')=='native_poll_gate_v1'):
        parser.error('Require a verified lean native navigation checkpoint')
    config.pop('parallel_worker',None);config['port']=28111
    if a.no_render and not config.get('pose_only'):parser.error('No-render mode requires pose-only state observations')
    if a.no_texture_preload and not config.get('pose_only'):parser.error('Texture-preload test requires pose-only state observations')
    if a.stage:
        if a.route_only or a.verify_autoreset or not a.stage_proof:parser.error('Stage transfer needs a mechanical proof and training mode')
        old_goal=config['learning_objective']['task'].get('success_mode')
        if a.stage=='exit' and old_goal not in ('notebook_pickup','zoo_entry'):parser.error('Exit transfer requires pickup or final-stage weights')
        if a.stage=='zoo' and old_goal!='restaurant_exit':parser.error('Train restaurant-exit stage before the gate')
        config.pop('pickup_action_limit',None)
        task_name='notebook_restaurant_exit' if a.stage=='exit' else 'notebook_zoo_entry'
        config['learning_objective']['task']=json.loads((PROJECT/'data/tasks'/f'{task_name}.json').read_text())
        if a.unified_route or config.get('unified_route'):
            if (a.stage,old_goal) not in (('exit','notebook_pickup'),('zoo','restaurant_exit')) or a.frozen_pickup_prefix:
                parser.error('Unified transfer requires pickup-to-exit or exit-to-zoo without a frozen prefix')
            from tools.unified_route import configure
            config=configure(config)
        proof=json.loads(a.stage_proof.read_text())
        proof_config=json.loads((a.stage_proof.parent/'worker_0/environment.local.json').read_text())
        proof_key='restaurant_exit' if a.stage=='exit' else 'zoo_entry'
        if proof.get('status')!='complete' or not proof.get('route',{}).get(proof_key) or not proof.get('all_workers_stopped') or not all(proof['source_unchanged'].values()):
            parser.error('Stage transfer requires a completed safe same-stage proof')
        from tools.unified_route import proof_supports_task
        if not proof_supports_task(proof_config['learning_objective']['task'],config['learning_objective']['task']):parser.error('Mechanical proof has a different task or longer horizon')
    elif a.unified_route:
        if not config.get('unified_route') or a.frozen_pickup_prefix:parser.error('Unified continuation requires an existing unified checkpoint')
        from tools.unified_route import configure
        config=configure(config)
    if config.get('unified_route') and (config.get('frozen_pickup_prefix') or a.frozen_pickup_prefix):parser.error('Unified route cannot contain a frozen prefix')
    if a.frozen_pickup_prefix:
        if config['learning_objective']['task'].get('success_mode')!='restaurant_exit':parser.error('Frozen prefix is only for exit learning')
        config['frozen_pickup_prefix']=dict(version='same_episode_frozen_pickup_read_v1',checkpoint=str(a.frozen_pickup_prefix.resolve()),
            sha256=digest(a.frozen_pickup_prefix),max_steps=768,max_attempts=5,max_seconds=180,seed=100000)
    if a.verify_frozen_prefix and not config.get('frozen_pickup_prefix'):parser.error('Prefix verification needs a frozen pickup source')
    if a.collect_unified_teachers and (not config.get('frozen_pickup_prefix') or not a.exit_teacher):parser.error('Teacher collection needs explicit pickup prefix and exit teacher')
    if a.evaluate_policy and (not config.get('unified_route') or config.get('frozen_pickup_prefix') or a.stage):parser.error('Evaluate one saved unified actor without a teacher prefix or stage transfer')
    if not 1<=a.teacher_trials<=8 or not 1<=a.evaluation_episodes<=20:parser.error('Teacher trials must be 1..8 and evaluation episodes 1..20')
    if not 1<=a.prefix_trials<=3:parser.error('Use one to three prefix verification trials')
    from tools.training_resources import memory_profile,collection_arguments
    try:memory_policy=memory_profile(a.workers,a.low_memory)
    except ValueError as exc:parser.error(str(exc))
    arguments=collection_arguments(saved['arguments'],a.workers,a.low_memory)
    for key in ('batch_size','minibatch_size','num_iterations'):arguments.pop(key,None)
    if a.episodes is not None:
        if not 1<=a.episodes<=500 or a.route_only or a.verify_autoreset:parser.error('Use 1..500 training episodes')
        batch=arguments['num_steps']*a.workers
        ceiling=(a.episodes+a.workers)*config['learning_objective']['task']['horizon']
        a.decisions=((ceiling+batch-1)//batch)*batch
    arguments.update(total_timesteps=a.decisions,num_envs=a.workers)
    if a.decisions<1 or a.decisions%(arguments['num_steps']*a.workers):parser.error('Decisions must divide by rollout steps times workers')
    if a.route_only:
        config.pop('pickup_action_limit',None);config.pop('notebook_target_bearing',None)
        task_name='notebook_restaurant_exit' if a.route_goal=='exit' else 'notebook_zoo_entry'
        config['learning_objective']['task']=json.loads((PROJECT/'data/tasks'/f'{task_name}.json').read_text())
        if config.get('unified_route'):
            if config['unified_route']['version']=='single_policy_save3_to_zoo_v1' or a.route_goal=='exit':
                config['learning_objective']['task']['horizon']=config['unified_route']['horizon']
            from tools.unified_route import configure
            config=configure(config)
    guard=StorageGuard(output);guard.check(force=True);output.mkdir(parents=True)
    template=json.loads((PROJECT/'derived/training/emulator/instance.json').read_text())
    protected=[template['source_save'],template['source_settings'],template['environment_config'],
        str(Path(template['application_data_path'])/'inis/PCSX2.ini'),str(a.checkpoint),
        str(PROJECT/'src/environment/notebook_gate.py'),str(PROJECT/'src/environment/learning_objective.py')]
    protected.extend(template.get('source_card_hashes',{}))
    protected.extend(str(PROJECT/path) for path in ('src/environment/semantic_actions.py','src/environment/outbreak_env.py',
        'src/environment/telemetry_backend.py','src/environment/navigation_setup.py','tools/player_door_transition.py','tools/parallel_vector.py'))
    if config.get('unified_route'):protected.append(str(PROJECT/'tools/unified_route.py'))
    if a.low_memory:protected.extend(str(PROJECT/path) for path in ('tools/training_resources.py','tools/project.py'))
    if config.get('frozen_pickup_prefix'):protected.append(config['frozen_pickup_prefix']['checkpoint'])
    if a.exit_teacher:protected.append(str(a.exit_teacher))
    if a.collect_unified_teachers or a.evaluate_policy:protected.append(str(PROJECT/'tools/route_consolidation.py'))
    hashes={p:digest(p) for p in protected}
    (output/'source_hashes.json').write_text(json.dumps(hashes,indent=2)+'\n')
    workers=[];owned=[];prefixes=[];samples=[];failure=[];stop=threading.Event();finished=threading.Event();started=time.monotonic()
    report=dict(status='starting',workers=a.workers,requested_speed=a.speed,training=not (a.route_only or a.verify_autoreset or a.verify_frozen_prefix or a.collect_unified_teachers or a.evaluate_policy),
        unified_route=config.get('unified_route'),
        source_checkpoint=str(a.checkpoint),source_sha256=hashes[str(a.checkpoint)],input_channels_shared=False,
        architecture='Concurrent private emulators, synchronous on-policy batches, one CleanRL PPO learner')
    report['unified_route']=config.get('unified_route')
    report['memory_policy']=memory_policy
    report['cpu_thread_environment']={name:os.environ.get(name) for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS')}
    def check():
        guard.check()
        memory=windows_memory()
        if memory and memory['physical_available']<memory_policy['physical_reserve_gib']*GIB:raise ResourceLimitError(f"Physical RAM reserve: {memory_policy['physical_reserve_gib']} GiB")
        if failure:raise ResourceLimitError(failure[0])
        if a.stop_file.exists() or time.monotonic()-started>=a.max_seconds:stop.set();raise KeyboardInterrupt()
    def watch():
        while not finished.wait(1):
            try:
                check();private=psutil.Process().memory_info().private
                for worker in list(workers):
                    if worker.process and worker.process.poll() is None:
                        try:private+=psutil.Process(worker.process.pid).memory_info().private
                        except psutil.NoSuchProcess:pass
                samples.append(dict(seconds=time.monotonic()-started,private_bytes=private,memory=windows_memory()))
            except BaseException as exc:failure.append(type(exc).__name__+': '+str(exc));stop.set();return
    class GuardedRuntime(EpisodeBudgetMixin,Runtime):
        def check_stop(self):
            super().check_stop();check()
    def factory(worker):
        def boot():
            check()
            memory=windows_memory()
            if memory and memory['physical_available']<memory_policy['prelaunch_reserve_gib']*GIB:raise ResourceLimitError(f"Prelaunch RAM reserve: {memory_policy['prelaunch_reserve_gib']} GiB")
            prefix_spec=config.get('frozen_pickup_prefix')
            if prefix_spec:
                from tools.frozen_pickup_prefix import FrozenPickupPrefix,load_pickup_policy
                if digest(prefix_spec['checkpoint'])!=prefix_spec['sha256']:raise RuntimeError('Frozen prefix checkpoint changed')
                policy,interface=load_pickup_policy(prefix_spec['checkpoint'])
            worker.boot(a.speed,lambda:stop.is_set() or a.stop_file.exists() or time.monotonic()-started>=a.max_seconds)
            wrapper=OwnedEnv(worker);owned.append(wrapper)
            if config.get('unified_route'):
                from tools.unified_route import UnifiedRoute
                wrapper=UnifiedRoute(wrapper,goal=config['learning_objective']['task']['success_mode'])
            if prefix_spec:
                index=worker.manifest['parallel_worker']['index']
                wrapper=FrozenPickupPrefix(wrapper,policy,interface,prefix_spec['sha256'],output/f'prefix_{index}_{worker.process.pid}.jsonl',
                    seed=prefix_spec['seed']+index,stop_requested=lambda:stop.is_set() or a.stop_file.exists() or time.monotonic()-started>=a.max_seconds,
                    max_steps=prefix_spec['max_steps'],max_attempts=prefix_spec['max_attempts'],max_seconds=prefix_spec['max_seconds'])
                prefixes.append(wrapper)
            return wrapper
        return boot
    monitor=threading.Thread(target=watch,daemon=True);monitor.start()
    try:
        for index in range(a.workers):
            worker=Worker(clone_instance(template,config,output/f'worker_{index}',index));workers.append(worker)
            if a.no_render:
                from tools.training_resources import disable_private_rendering
                report.setdefault('private_renderers',[]).append(disable_private_rendering(worker.manifest))
            if a.no_texture_preload:
                from tools.training_resources import disable_private_texture_preloading
                report.setdefault('private_texture_settings',[]).append(disable_private_texture_preloading(worker.manifest))
        factories=[factory(worker) for worker in workers]
        if a.collect_unified_teachers:
            from tools.route_consolidation import load_route_policy,collect
            policy,teacher=load_route_policy(a.exit_teacher)
            envs=[fn() for fn in factories]
            report['teacher_collection']=collect(envs,policy,teacher['interface'],a.teacher_trials,output,check)
        elif a.evaluate_policy:
            from tools.route_consolidation import load_route_policy,evaluate
            policy,_=load_route_policy(a.checkpoint)
            envs=[fn() for fn in factories]
            report['policy_evaluation']=evaluate(envs,policy,a.evaluation_episodes,output,check,seed=a.evaluation_seed,
                horizon=config['learning_objective']['task']['horizon'])
        elif a.verify_frozen_prefix:
            envs=[fn() for fn in factories];verified=[]
            with ThreadPoolExecutor(max_workers=a.workers) as pool:
                for trial in range(a.prefix_trials):
                    rows=list(pool.map(lambda env:env.reset(),envs))
                    for index,(obs,info) in enumerate(rows):
                        if not info.get('frozen_prefix',{}).get('prefix_excluded_from_ppo') or info['diagnostics']['room']!=1:raise RuntimeError('Invalid prefix verification handoff')
                        goal=envs[index].get_wrapper_attr('begin_exit_learning').__self__
                        if goal.steps!=0:raise RuntimeError('Learner horizon includes prefix')
                        baseline=goal.previous;result=envs[index].step(np.int64(0))
                        if goal.steps!=1 or result[4]['reward_terms']['base']!=0:raise RuntimeError('First learner step contains prefix milestone reward')
                        envs[index].frozen();verified.append(dict(trial=trial,worker=index,prefix=info['frozen_prefix'],
                            first_learning_reward=float(result[1]),potential_baseline=baseline,learning_steps=goal.steps))
            report['prefix_verification']=dict(trials=a.prefix_trials,rows=verified,training=False,ppo_updates=0,passed=True)
        elif a.verify_autoreset:
            runtime=GuardedRuntime(factories[0],output/'protocol',arguments,device=a.device,env_factories=factories,
                stop_file=a.stop_file,max_seconds=a.max_seconds,run_config=dict(environment=config))
            report['autoreset']=verify_autoreset(runtime,output,check)
        elif a.route_only:
            envs=[fn() for fn in factories];report['route']=route(envs,check,output,a.route_goal)
        else:
            configuration=copy.deepcopy(saved['configuration']);configuration['environment']=config
            configuration['parallel_collection']=dict(workers=a.workers,on_policy_barrier=True,worker_seeds='seed + worker index',
                emulator_rng='Saved game RNG is reloaded; worker seeds do not diversify emulator RNG')
            resume_path=a.checkpoint
            if a.stage:
                from types import SimpleNamespace
                from tools.train_curriculum_chunk import transfer
                probe=factories[0]()
                seed=transfer(saved,config,probe.interface,SimpleNamespace(single_observation_space=probe.observation_space,
                    single_action_space=probe.action_space),hashes[str(a.checkpoint)])
                preserved=all(torch.equal(seed['agent'][key][:saved['interface']['action_count']],value) if key in ('actor.4.weight','actor.4.bias') else torch.equal(seed['agent'][key],value) for key,value in saved['agent'].items())
                if not preserved:raise RuntimeError('Stage transfer changed learned shared tensors')
                resume_path=output/'stage_seed.pt';torch.save(seed,resume_path)
                probe_pid=workers[0].process.pid;probe.close()
                report['transfer_probe']=dict(pid=probe_pid,stopped=workers[0].process.poll() is not None)
                configuration=copy.deepcopy(seed['configuration']);configuration['parallel_collection']=dict(workers=a.workers,on_policy_barrier=True)
                report['stage_transfer']=dict(stage=a.stage,mechanical_proof=str(a.stage_proof),shared_tensors_preserved=True,
                    source_observations=saved['agent']['actor.0.weight'].shape[1],target_observations=probe.observation_space.shape[0],
                    original_actions=int(saved['interface']['action_count']),target_actions=int(probe.action_space.n),optimizer_moments='Reset for expanded head and changed terminal objective',seed=str(resume_path))
            if a.low_memory:
                from tools.training_resources import collection_migration
                migration=collection_migration((seed if a.stage else saved)['arguments'],arguments)
                configuration['rollout_layout_migration']=migration;report['rollout_layout_migration']=migration
            runtime=GuardedRuntime(factories[0],output/'training',arguments,device=a.device,resume=resume_path,
                env_factories=factories,stop_file=a.stop_file,max_seconds=a.max_seconds,
                checkpoint_updates=1,checkpoint_keep=2,run_config=configuration)
            if a.episodes:runtime.configure_episode_budget(a.episodes,final_stage=config['learning_objective']['task'].get('success_mode')=='zoo_entry',plateau_stop=not a.no_plateau_stop)
            report['training_result']=runtime.run()
            report['curriculum']=getattr(runtime,'curriculum_progress',None)
            expected_stop=bool(report['curriculum'] and report['curriculum']['stop_reason'])
            if report['training_result']['status']!='complete' and not expected_stop:raise RuntimeError('Parallel training did not finish its decision budget')
        report['status']='complete'
    except BaseException as exc:report.update(status='failed',error=type(exc).__name__+': '+str(exc));raise
    finally:
        stop.set();finished.set();monitor.join(timeout=3);cleanup=[]
        for prefix in prefixes:
            try:prefix.close()
            except BaseException as exc:cleanup.append(type(exc).__name__+': '+str(exc))
        for env in owned:
            try:env.close()
            except BaseException as exc:cleanup.append(type(exc).__name__+': '+str(exc))
        for worker in workers:
            if worker.process:
                try:stop_instance(worker.process)
                except BaseException as exc:cleanup.append(type(exc).__name__+': '+str(exc))
        report.update(wall_seconds=time.monotonic()-started,resources=guard.report(),cleanup_errors=cleanup,
            source_unchanged={p:digest(p)==h for p,h in hashes.items()},
            owned_processes=[dict(pid=w.process.pid,exit_code=w.process.poll()) for w in workers if w.process],
            watchdog_failures=list(failure),all_workers_stopped=all(not w.process or w.process.poll() is not None for w in workers),
            stop_policy_retained=(PROJECT/'STOP_POLICY').exists(),peak_aggregate_private_bytes=max((s['private_bytes'] for s in samples),default=0))
        report['frozen_prefix_instances']=[dict(source_sha256=prefix.interface['frozen_pickup_prefix']['source_sha256'],
            unchanged=prefix.initial_policy_digest==policy_digest(prefix.policy),
            completed_prefixes=prefix.prefix_resets,closed=prefix.closed) for prefix in prefixes]
        report['ports_closed']=True
        for worker in workers:
            with socket.socket() as probe:
                probe.settimeout(.2)
                if probe.connect_ex(('127.0.0.1',worker.manifest['port']))==0:report['ports_closed']=False
        if cleanup or not report['all_workers_stopped'] or not report['ports_closed'] or not all(report['source_unchanged'].values()):report['status']='failed'
        write_run_report(output,report,samples)
        print(json.dumps(report,default=json_default),flush=True)
    if report['status']!='complete':raise RuntimeError('Parallel lifecycle verification failed')


if __name__=='__main__':main()
