"""Execute pinned CleanRL PPO with environment, logging and lifecycle hooks."""
import ast
from collections import deque
from dataclasses import fields
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import random
import shutil
import sys
import time
from types import SimpleNamespace
import numpy as np
import torch
from tools.storage_guard import StorageGuard,ResourceLimitError
from tools.bounded_log import BoundedLog,diagnostic_event,navigation_pose

ROOT=Path(__file__).resolve().parents[1]
UPSTREAM=ROOT/'third_party/cleanrl'


def source(continuous=False):
    metadata=json.loads((UPSTREAM/'UPSTREAM.json').read_text(encoding='utf-8'))
    name='ppo_continuous_action.py' if continuous else 'ppo.py'
    data=(UPSTREAM/name).read_bytes()
    if hashlib.sha256(data).hexdigest()!=metadata['files'][name]['sha256']:
        raise ValueError('Pinned CleanRL source hash mismatch')
    return data.decode('utf-8'),name,metadata['commit']


def upstream_module(continuous=False):
    _,name,_=source(continuous)
    key='_outbreak_cleanrl_'+name[:-3]
    if key not in sys.modules:
        spec=importlib.util.spec_from_file_location(key,UPSTREAM/name)
        module=importlib.util.module_from_spec(spec);sys.modules[key]=module
        spec.loader.exec_module(module)
    return sys.modules[key]


def executable(continuous=False):
    text,name,_=source(continuous)
    tree=ast.parse(text,filename=name)
    main=next(n for n in tree.body if isinstance(n,ast.If))
    seen=set()
    def statements(code):return ast.parse(code).body
    rewritten=[]
    for node in main.body:
        target=node.targets[0].id if isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name) else None
        if target=='args':
            node.value=ast.parse('_bridge.arguments(Args)',mode='eval').body;seen.add('args')
        elif target=='writer':
            node.value=ast.parse('_bridge.writer()',mode='eval').body;seen.add('writer')
        elif target=='envs':
            node.value=ast.parse('_bridge.vector()',mode='eval').body;seen.add('vector')
        elif target=='global_step':
            node.value=ast.parse('_bridge.initial_step',mode='eval').body
        elif target=='agent':
            node.value=ast.parse('_bridge.agent(Agent, envs).to(device)',mode='eval').body;seen.add('agent')
        rewritten.append(node)
        if target=='optimizer':
            rewritten.extend(statements('_bridge.restore(agent, optimizer)'));seen.add('restore')
        if isinstance(node,ast.For) and isinstance(node.target,ast.Name) and node.target.id=='iteration':
            body=[]
            for child in node.body:
                if isinstance(child,ast.With) and any(isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='advantages' for t in n.targets) for n in ast.walk(child)):
                    body.extend(statements('with torch.no_grad():\n    next_value = agent.get_value(next_obs).reshape(1, -1)\n    advantages, returns = _bridge.advantages(rewards, values, dones, next_value, next_done)'))
                    seen.add('advantages');continue
                if isinstance(child,ast.For) and isinstance(child.target,ast.Name) and child.target.id=='step':
                    body.extend(statements('next_obs, next_done = _bridge.before_rollout(agent, next_obs, next_done, iteration, device)'))
                    child.body=statements('_bridge.check_stop()')+child.body
                    inner=[]
                    for line in child.body:
                        inner.append(line)
                        if isinstance(line,ast.Assign) and isinstance(line.value,ast.Call) and isinstance(line.value.func,ast.Attribute) and line.value.func.attr=='step':
                            inner.extend(statements('reward = _bridge.bootstrap_truncations(agent, device, reward, terminations, truncations, infos)'))
                            seen.add('truncation')
                    child.body=inner
                body.append(child)
            node.body=body+statements('_bridge.after_update(locals())');seen.add('update')
    main.body=rewritten
    class GradientHook(ast.NodeTransformer):
        count=0

        def visit_Expr(self,node):
            call=node.value
            if (isinstance(call,ast.Call) and isinstance(call.func,ast.Attribute) and call.func.attr=='backward'
                    and isinstance(call.func.value,ast.Name) and call.func.value.id=='loss'):
                self.count+=1
                return [node]+statements('_bridge.optimization_diagnostics(locals())')
            return node

    class ThroughputHook(ast.NodeTransformer):
        def visit_BinOp(self,node):
            self.generic_visit(node)
            if isinstance(node.op,ast.Div) and isinstance(node.left,ast.Name) and node.left.id=='global_step':
                node.left=ast.parse('global_step - _bridge.initial_step',mode='eval').body
            return node
    tree=ThroughputHook().visit(tree)
    hook=GradientHook();tree=hook.visit(tree)
    if hook.count!=1:raise RuntimeError('Pinned CleanRL backward hook layout changed')
    if seen!={'args','writer','vector','restore','truncation','update','agent','advantages'}:
        raise RuntimeError('Pinned CleanRL lifecycle hook layout changed: '+str(seen))
    ast.fix_missing_locations(tree)
    return compile(tree,str(UPSTREAM/name),'exec')


def json_default(value):
    if isinstance(value,np.ndarray):return value.tolist()
    if isinstance(value,np.generic):return value.item()
    raise TypeError(type(value).__name__)


def reward_signature(configuration):
    env=(configuration or {}).get('environment',{}).get('env',{})
    mode=env.get('reward_mode')
    return (mode,env.get('score_scale',1.) if mode=='game_score' else None,(configuration or {}).get('environment',{}).get('learning_objective'))


class SingleEnvVector:
    def __init__(self,env,runtime):
        self.env=env;self.runtime=runtime;self.num_envs=1
        self.single_observation_space=env.observation_space;self.single_action_space=env.action_space
        self.episode_return=0.;self.episode_steps=0;self.closed=False
    def reset(self,seed=None):
        self.runtime.check_stop();obs,info=self.env.reset(seed=seed)
        self.episode_return=0.;self.episode_steps=0
        self.episode_start_counter=info.get('game_counter')
        self.health_trace=deque(maxlen=8)
        event=dict(kind='episode_reset',step=self.runtime.interactions,game_counter=info.get('game_counter'),
            reset_reload=info.get('diagnostics',{}).get('reset_reload'),seed_controls_emulator_rng=info.get('seed_controls_emulator_rng'),
            frozen_prefix=info.get('frozen_prefix'),learning_scope=info.get('learning_scope'))
        if self.env.interface.get('pose_only'):
            event['navigation_pose']=navigation_pose(obs,self.env.interface);self.current_navigation_pose=event['navigation_pose']
        if 'navigation_feedback' in info:event['navigation_feedback']=info['navigation_feedback']
        self.runtime.event(event)
        return obs[None],info
    def step(self,action):
        self.runtime.check_stop()
        try:obs,reward,term,trunc,info=self.env.step(action[0])
        except BaseException as exc:
            self.runtime.event(dict(kind='rejected_policy_step',step=self.runtime.interactions+1,action=action[0],
                error=f'{type(exc).__name__}: {exc}',info=getattr(exc,'transition_info',None)))
            raise
        if not np.isfinite(reward):raise ValueError('Nonfinite reward')
        self.runtime.interactions+=1;self.episode_return+=reward;self.episode_steps+=1
        self.runtime.transition_discounts.append(float(info.get('transition_discount',self.runtime.args.gamma)))
        self.runtime.transition_lambda_powers.append(float(info.get('elapsed_reference_units',1)))
        d=info.get('diagnostics',{})
        self.health_trace.append(dict(game_counter=info.get('game_counter'),player_health=d.get('player_health'),
            player_virus_raw=d.get('player_virus_raw'),player_virus_percent=d.get('player_virus_percent')))
        event=dict(kind='policy_step',step=self.runtime.interactions,action=action[0],reward=reward,
                   terminated=term,truncated=trunc,info=info)
        if self.env.interface.get('pose_only'):
            event['navigation_pose_before']=self.current_navigation_pose
            event['navigation_pose']=navigation_pose(obs,self.env.interface);self.current_navigation_pose=event['navigation_pose']
        self.runtime.event(event)
        extra={}
        if term or trunc:
            final=obs.copy();ending=dict(info,episode=dict(r=self.episode_return,l=self.episode_steps),
                episode_start_counter=self.episode_start_counter,terminal_health_trace=list(self.health_trace))
            self.runtime.episode(ending,'policy_step')
            obs,_=self.reset()
            obs=obs[0]
            extra=dict(final_info=[ending],final_observation=final)
        return obs[None],np.array([reward]),np.array([term]),np.array([trunc]),extra
    def close(self):
        if not self.closed:self.closed=True;self.env.close()


class Runtime:
    def __init__(self,factory,output,overrides,*,continuous=False,device='auto',resume=None,
                 stop_file=None,max_seconds=3600,synthetic=False,run_config=None,
                 full_step_logging=False,checkpoint_seconds=None,checkpoint_updates=0,checkpoint_keep=3,env_factories=None):
        if device not in ('auto','cpu','cuda'):raise ValueError('Device must be auto, cpu or cuda')
        torch.set_num_threads(1)
        self.storage_guard=None if synthetic else StorageGuard(output)
        if self.storage_guard:self.storage_guard.check(force=True)
        if device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
        self.factory=factory;self.env_factories=env_factories;self.output=Path(output);self.overrides=dict(overrides)
        self.continuous=continuous;self.cuda=device!='cpu' and torch.cuda.is_available()
        self.resume=torch.load(resume,map_location='cpu',weights_only=True) if resume else None
        if self.resume and self.resume.get('format')!='outbreak.cleanrl.v1':raise ValueError('Only CleanRL checkpoints can resume; custom-agent checkpoints are incompatible')
        if self.resume and reward_signature(self.resume.get('configuration'))!=reward_signature(run_config):
            raise ValueError('Checkpoint reward objective mismatch; start a separate run for a changed objective or score scale')
        self.stop_file=Path(stop_file) if stop_file else None
        if not np.isfinite(max_seconds) or max_seconds<=0:raise ValueError('Positive max_seconds required')
        self.max_seconds=max_seconds;self.started=time.monotonic();self.synthetic=synthetic
        self.initial_step=self.resume['global_step'] if self.resume else 0
        self.interactions=self.initial_step;self.updates=self.resume['updates'] if self.resume else 0
        self.initial_updates=self.updates;self.envs=None;self.summary_writer=None;self.episodes=[];self.gaps=0
        self.namespace={};self.stopped=False
        self.resource_stop_reason=None
        self.transition_discounts=[];self.transition_lambda_powers=[]
        self.episode_log_bytes=0
        self.last_saved_state=None;self.checkpoint_error=None
        self.full_step_logging=full_step_logging
        self.checkpoint_seconds=(0 if synthetic else 300) if checkpoint_seconds is None else checkpoint_seconds
        if not np.isfinite(self.checkpoint_seconds) or self.checkpoint_seconds<0:raise ValueError('Nonnegative checkpoint interval required')
        self.last_checkpoint_time=None
        if not isinstance(checkpoint_updates,int) or checkpoint_updates<0 or not isinstance(checkpoint_keep,int) or not 1<=checkpoint_keep<=10:
            raise ValueError('Checkpoint update interval must be nonnegative and retention must be1..10')
        self.checkpoint_updates=checkpoint_updates;self.checkpoint_keep=checkpoint_keep;self.candidates=[]
        self.output.mkdir(parents=True,exist_ok=False)
        self.log=BoundedLog(self.output/'steps.jsonl',4*1024**2,4)
        self.metrics=BoundedLog(self.output/'updates.jsonl',1024**2,2)
        self.run_config=run_config or {}
        if self.resume and self.resume.get('configuration',{}).get('actor_warm_start'):
            self.run_config['actor_warm_start']=self.resume['configuration']['actor_warm_start']

    def check_stop(self):
        if self.storage_guard:self.storage_guard.check()
        if time.monotonic()-self.started>=self.max_seconds or self.stop_file and self.stop_file.exists():
            self.stopped=True;raise KeyboardInterrupt()

    def arguments(self,cls):
        args=cls()
        allowed={f.name for f in fields(args)}
        if set(self.overrides)-allowed:raise ValueError('Unknown upstream arguments')
        for k,v in self.overrides.items():setattr(args,k,v)
        if not np.isfinite([args.learning_rate,args.gamma,args.gae_lambda,args.ent_coef]).all() or args.learning_rate<=0 or not 0<args.gamma<=1 or not 0<args.gae_lambda<=1 or args.ent_coef<0:
            raise ValueError('Invalid CleanRL learning-rate/discount/entropy setting')
        if args.update_epochs<1 or args.target_kl is not None and (not np.isfinite(args.target_kl) or args.target_kl<=0):
            raise ValueError('Invalid CleanRL epochs/KL setting')
        if not isinstance(args.clip_vloss,bool):raise ValueError('clip_vloss must be boolean')
        args.num_envs=len(self.env_factories) if self.env_factories else 1
        if not 1<=args.num_envs<=4:raise ValueError("Require one to four environment factories")
        args.cuda=self.cuda;args.track=False;args.capture_video=False
        if hasattr(args,'save_model'):args.save_model=False;args.upload_model=False
        if args.num_steps<2 or args.num_minibatches<1 or (args.num_steps*args.num_envs)%args.num_minibatches or args.num_steps*args.num_envs//args.num_minibatches<2:
            raise ValueError('Rollout must divide into minibatches of at least two samples')
        if args.total_timesteps<args.num_steps*args.num_envs or args.total_timesteps%(args.num_steps*args.num_envs):
            raise ValueError('Total timesteps must be a positive multiple of num_steps times num_envs')
        self.args=args
        return args

    def writer(self):
        from torch.utils.tensorboard import SummaryWriter
        self.summary_writer=SummaryWriter(str(self.output/'tensorboard'))
        return self.summary_writer

    def vector(self):
        if self.env_factories:
            from tools.parallel_vector import ParallelEnvVector
            self.envs=ParallelEnvVector(self.env_factories,self)
            env=self.envs.env
        else:
            env=self.factory()
            self.envs=SingleEnvVector(env,self)
        if self.resume and self.resume['interface']!=env.interface:
            from tools.interface_compatibility import inventory_refresh_compatible,bearing_refresh_compatible
            bearing_update=bearing_refresh_compatible(self.resume['interface'],env.interface)
            if not (inventory_refresh_compatible(self.resume['interface'],env.interface) or bearing_update):raise ValueError('Checkpoint action/observation interface mismatch')
            self.run_config['interface_migration']=dict(reason='audited target-bearing constructor extension; observation equations and actions unchanged' if bearing_update else 'bounded inventory observation refresh only; action IDs/order/timing and observation schema unchanged',
                previous_catalog_sha256=self.resume['interface']['action_catalog']['sha256'],current_catalog_sha256=env.interface['action_catalog']['sha256'])
        return self.envs

    def restore(self,agent,optimizer):
        if self.resume:
            _,name,commit=source(self.continuous)
            if (self.resume['upstream_script'],self.resume['upstream_commit'])!=(name,commit):raise ValueError('Checkpoint CleanRL revision mismatch')
            for key in ('gamma','gae_lambda','clip_coef','learning_rate','num_steps','num_minibatches','update_epochs','ent_coef','anneal_lr','target_kl','clip_vloss','norm_adv','vf_coef','max_grad_norm'):
                if self.resume['arguments'][key]!=getattr(self.args,key):
                    from tools.training_resources import valid_collection_migration
                    if key=='num_steps' and valid_collection_migration(self.run_config.get('rollout_layout_migration'),self.resume['arguments'],vars(self.args)):continue
                    raise ValueError('Resume setting mismatch: '+key)
            agent.load_state_dict(self.resume['agent']);optimizer.load_state_dict(self.resume['optimizer'])
            torch.set_rng_state(self.resume['torch_rng'])
            if self.cuda and self.resume['cuda_rng']:torch.cuda.set_rng_state_all(self.resume['cuda_rng'])
            random.setstate(self.resume['python_rng'])
            n=self.resume['numpy_rng'];np.random.set_state((n[0],np.asarray(n[1],np.uint32),n[2],n[3],n[4]))

    def agent(self,cls,envs):
        from tools.cleanrl_models import make_agent
        agent=make_agent(cls,envs)
        if self.run_config.get('actor_warm_start',{}).get('dynamic_input_ablation')=='position, heading and their validity only':
            from tools.cleanrl_input_masks import restrict_to_pose
            restrict_to_pose(agent.actor[0],envs.env.interface)
            self.run_config['input_ablation_gradient_mask']=True
        self.run_config['torch_execution']=dict(threads=torch.get_num_threads(),cudnn_enabled=torch.backends.cudnn.enabled)
        return agent

    def advantages(self,rewards,values,dones,next_value,next_done):
        if len(self.transition_discounts)!=len(rewards) or len(self.transition_lambda_powers)!=len(rewards):raise RuntimeError('Rollout duration alignment mismatch')
        discounts=np.asarray(self.transition_discounts,dtype=float);powers=np.asarray(self.transition_lambda_powers,dtype=float)
        if not np.isfinite(discounts).all() or not np.isfinite(powers).all() or np.any((discounts<0)|(discounts>1)) or np.any(powers<0):
            raise RuntimeError('Invalid rollout discount or elapsed time')
        if rewards.shape!=values.shape or rewards.shape!=dones.shape or not all(torch.isfinite(x).all() for x in (rewards,values,dones,next_value,next_done)):
            raise RuntimeError('Invalid rollout values or shape')
        if discounts.shape!=powers.shape or discounts.shape not in (tuple(rewards.shape),(len(rewards),)) or rewards.shape[1]>1 and discounts.ndim!=2:
            raise RuntimeError('Rollout discount worker alignment mismatch')
        advantages=torch.zeros_like(rewards);last=torch.zeros_like(next_value).flatten()
        deltas=[]
        for t in reversed(range(len(rewards))):
            alive=1-next_done if t==len(rewards)-1 else 1-dones[t+1]
            value=next_value.flatten() if t==len(rewards)-1 else values[t+1]
            discount=torch.as_tensor(discounts[t],dtype=values.dtype,device=values.device)
            trace=torch.as_tensor(self.args.gae_lambda**powers[t],dtype=values.dtype,device=values.device)
            delta=rewards[t]+discount*value*alive-values[t]
            deltas.append(delta)
            last=delta+discount*trace*alive*last;advantages[t]=last
        returns=advantages+values
        self.credit_diagnostics=dict(advantage_mean=float(advantages.mean()),advantage_std=float(advantages.std(unbiased=False)),
            td_error_abs_mean=float(torch.stack(deltas).abs().mean()),bootstrap_adjusted_reward_mean=float(rewards.mean()),
            rollout_value_mean=float(values.mean()),rollout_return_mean=float(returns.mean()))
        self.credit_diagnostics.update(rollout_elapsed_reference_units=float(powers.sum()),
            rollout_bootstrap_discount=float(np.prod(discounts,axis=0).mean()),
            rollout_trace_weight=float((np.prod(discounts,axis=0)*self.args.gae_lambda**np.sum(powers,axis=0)).mean()))
        return advantages,returns

    def event(self,row):
        row=diagnostic_event(row,self.full_step_logging)
        text=json.dumps(row,default=json_default,allow_nan=False,separators=(',',':'))+'\n'
        self.log.write(text);self.log.flush()
        if self.storage_guard:self.storage_guard.account_log(text,self.log.retained_bytes+self.metrics.retained_bytes+self.episode_log_bytes)

    def episode(self,info,origin,worker=None,end_step=None):
        self.episodes.append(dict(source=origin,return_=float(info['episode']['r']),steps=int(info['episode']['l']),
            end_step=self.interactions if end_step is None else end_step,
            game_counter=info.get('game_counter'),episode_start_counter=info.get('episode_start_counter'),
            player_health=info.get('diagnostics',{}).get('player_health'),
            player_virus_raw=info.get('diagnostics',{}).get('player_virus_raw'),
            player_virus_percent=info.get('diagnostics',{}).get('player_virus_percent'),
            terminal_health_trace=info.get('terminal_health_trace'),
            task_success=bool(info.get('task_success')),
            task_milestones=info.get('notebook_task',{}).get('milestones',[]),
            frozen_prefix=info.get('frozen_prefix'),learning_scope=info.get('learning_scope'),
            task_best_distance=info.get('task_best_distance'),
            success=bool(info.get('success')),failure=bool(info.get('failure')),
            truncated=bool(info.get('truncation_reason')),truncation_reason=info.get('truncation_reason'),
            terminal_signals_verified=bool(info.get('diagnostics',{}).get('terminal_signals_verified'))))
        if worker is not None:self.episodes[-1]['worker']=worker
        text=json.dumps(self.episodes[-1],allow_nan=False)+'\n'
        with (self.output/'episodes.jsonl').open('a',encoding='utf-8') as log:log.write(text)
        self.episode_log_bytes+=len(text.encode('utf-8'))

    def bootstrap_truncations(self,agent,device,reward,terminations,truncations,infos):
        reward=reward.copy()
        for index,(term,trunc) in enumerate(zip(terminations,truncations)):
            if not trunc or term:continue
            final=infos['final_observation']
            if self.env_factories or len(terminations)>1:final=final[index]
            with torch.no_grad():bootstrap=float(agent.get_value(torch.as_tensor(final[None],dtype=torch.float32,device=device)).item())
            discount=self.transition_discounts[-1] if self.transition_discounts else self.args.gamma
            if np.ndim(discount):discount=discount[index]
            reward[index]+=discount*bootstrap
        return reward

    def before_rollout(self,agent,obs,done,iteration,device):
        self.check_stop()
        self.optimization_totals={};self.optimization_batches=0
        self.transition_discounts.clear();self.transition_lambda_powers.clear()
        if self.initial_updates and self.args.anneal_lr:
            learning_rate=self.args.learning_rate*(1-self.updates/(self.initial_updates+self.args.num_iterations))
            for group in self.namespace['optimizer'].param_groups:group['lr']=learning_rate
        if iteration==1 or self.env_factories or self.envs.env.interface.get('interaction_clock') in ('private_process_boundary_v1','native_poll_gate_v1'):return obs,done
        env=self.envs.env
        fresh,reward,term,trunc,info=env.synchronize();self.gaps+=1
        self.envs.episode_return+=reward
        self.event(dict(kind='neutral_optimizer_gap',step=self.interactions,reward=reward,terminated=term,truncated=trunc,info=info))
        if term or trunc:
            self.episode(dict(info,episode=dict(r=self.envs.episode_return,l=self.envs.episode_steps)),'neutral_optimizer_gap')
            fresh,_=self.envs.reset();fresh=fresh[0]
        if env.interface.get('pose_only'):self.envs.current_navigation_pose=navigation_pose(fresh,env.interface)
        return torch.as_tensor(fresh[None],dtype=torch.float32,device=device),torch.tensor([float(term or trunc)],device=device)

    def optimization_diagnostics(self,scope):
        if not self.run_config.get('optimization_diagnostics') or self.continuous:return
        def norm(parameters):
            return math.sqrt(sum(float(p.grad.detach().square().sum()) for p in parameters if p.grad is not None))
        agent=scope['agent']
        total=norm(agent.parameters())
        selected=0.
        if self.args.clip_vloss:
            selected=float((scope['v_loss_clipped'].detach()>scope['v_loss_unclipped'].detach()).float().mean())
        values=dict(actor_gradient_norm=norm(agent.actor.parameters()),critic_gradient_norm=norm(agent.critic.parameters()),
            joint_grad_clip_scale=min(1.,self.args.max_grad_norm/(total+1e-6)),value_clip_selected_fraction=selected)
        self.optimization_batches+=1
        for key,value in values.items():self.optimization_totals[key]=self.optimization_totals.get(key,0.)+value

    def after_update(self,scope):
        self.updates+=1
        def scalar(name):return float(scope[name].detach().cpu())
        metrics=dict(update=self.updates,step=self.interactions,policy_loss=scalar('pg_loss'),value_loss=scalar('v_loss'),
                     entropy=scalar('entropy_loss'),approx_kl=scalar('approx_kl'))
        metrics.update(getattr(self,'credit_diagnostics',{}))
        if hasattr(self.envs,'step_seconds'):
            metrics['collection_seconds']=self.envs.step_seconds
            metrics['collection_decisions_per_second']=(self.interactions-self.initial_step)/max(self.envs.step_seconds,1e-9)
        if getattr(self,'optimization_batches',0):
            metrics.update({'optimization_'+key+'_mean':value/self.optimization_batches
                            for key,value in self.optimization_totals.items()})
        if not self.continuous and 'b_actions' in scope and 'b_advantages' in scope:
            actions=scope['b_actions'].flatten()
            for action in torch.unique(actions):
                selected=actions==action
                label='action_'+str(int(action))
                metrics[label+'_count']=int(selected.sum())
                metrics[label+'_raw_advantage_mean']=float(scope['b_advantages'].flatten()[selected].mean())
        metrics['explained_variance']=float(scope['explained_var']) if np.isfinite(scope.get('explained_var',np.nan)) else None
        metrics.update(cuda_allocated_bytes=torch.cuda.memory_allocated() if self.cuda else 0,
            cuda_reserved_bytes=torch.cuda.memory_reserved() if self.cuda else 0,
            cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated() if self.cuda else 0)
        if self.envs.env.interface.get('encoder')=='map_state_v1':
            for name in ('actor' if hasattr(scope['agent'],'actor') else 'actor_mean','critic'):
                network=getattr(scope['agent'],name,None)
                if network is not None:
                    with torch.no_grad():
                        encoded=network[0](scope['b_obs'][:32]);hidden=network[1][1](network[1][0](encoded))
                        label='actor' if name=='actor_mean' else name
                        metrics[label+'_saturation']=float((hidden.abs()>.99).float().mean())
        if not all(np.isfinite(v) for k,v in metrics.items() if k!='explained_variance'):raise RuntimeError('Nonfinite CleanRL update')
        text=json.dumps(metrics)+'\n'
        self.metrics.write(text);self.metrics.flush()
        if self.storage_guard:self.storage_guard.account_log(text,self.log.retained_bytes+self.metrics.retained_bytes+self.episode_log_bytes)
        if self.run_config.get('optimization_diagnostics') and not self.continuous:
            count=len(scope['b_values'])
            for i in range(count):
                row=dict(kind='credit_assignment',step=self.interactions-count+i+1,update=self.updates,worker=i%self.args.num_envs,
                    action=int(scope['b_actions'][i]),old_value=float(scope['b_values'][i]),
                    raw_advantage=float(scope['b_advantages'][i]),target_return=float(scope['b_returns'][i]))
                if self.envs.env.interface.get('pose_only'):
                    row['navigation_pose']=navigation_pose(scope['b_obs'][i].detach().cpu(),self.envs.env.interface)
                if self.envs.env.interface.get('navigation_feedback_slice'):
                    start,end=self.envs.env.interface['navigation_feedback_slice']
                    row['navigation_feedback']=scope['b_obs'][i,start:end].detach().cpu().tolist()
                self.event(row)
        if self.storage_guard:self.storage_guard.check(force=True)
        if self.last_checkpoint_time is None or time.monotonic()-self.last_checkpoint_time>=self.checkpoint_seconds:self.save(scope)
        if self.checkpoint_updates and self.updates%self.checkpoint_updates==0:
            self.save(scope)
            destination=self.output/f'candidate_{self.updates:08d}.pt'
            temporary=destination.with_suffix('.pt.tmp')
            estimate=(self.output/'last.pt').stat().st_size
            if self.storage_guard:self.storage_guard.check(force=True)
            if shutil.disk_usage(self.output.resolve()).free<estimate+4*1024*1024:
                raise OSError('Insufficient disk space for retained checkpoint')
            try:
                shutil.copyfile(self.output/'last.pt',temporary);temporary.replace(destination)
            finally:temporary.unlink(missing_ok=True)
            self.candidates.append(destination)
            while len(self.candidates)>self.checkpoint_keep:self.candidates.pop(0).unlink()

    def save(self,scope):
        if 'agent' not in scope or 'optimizer' not in scope or self.envs is None:return
        state=(self.interactions,self.updates)
        if self.checkpoint_error is not None or self.last_saved_state==state:return
        _,name,commit=source(self.continuous)
        n=np.random.get_state()
        checkpoint=dict(format='outbreak.cleanrl.v1',agent=scope['agent'].state_dict(),optimizer=scope['optimizer'].state_dict(),
            upstream_script=name,upstream_commit=commit,interface=self.envs.env.interface,arguments=vars(self.args),
            global_step=self.interactions,updates=self.updates,torch_rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state_all() if self.cuda else [],python_rng=random.getstate(),
            numpy_rng=(n[0],n[1].tolist(),n[2],n[3],n[4]),resume_restores_game=False,configuration=self.run_config)
        temporary=self.output/'last.pt.tmp';destination=self.output/'last.pt'
        estimate=(destination.stat().st_size if destination.exists() else
                  sum(v.numel()*v.element_size() for v in checkpoint['agent'].values())*4)
        required=estimate+4*1024*1024
        try:
            free=shutil.disk_usage(self.output.resolve()).free
            if free<required:raise OSError(f'Insufficient free disk space: need {required} bytes, have {free}')
            torch.save(checkpoint,temporary);temporary.replace(destination)
            self.last_saved_state=state
            self.last_checkpoint_time=time.monotonic()
        except (OSError,RuntimeError) as exc:
            self.checkpoint_error=f'Checkpoint write failed; last good checkpoint preserved at {destination}: {exc}'
            temporary.unlink(missing_ok=True)
            raise RuntimeError(self.checkpoint_error) from exc

    def run(self):
        _,name,commit=source(self.continuous)
        module=SimpleNamespace(__name__='__main__',__file__=str(UPSTREAM/name),_bridge=self)
        self.namespace=vars(module)
        status='complete';error=None
        try:
            exec(executable(self.continuous),self.namespace)
        except ResourceLimitError as exc:
            self.stopped=True;self.resource_stop_reason=str(exc);status='stopped'
        except KeyboardInterrupt:status='stopped' if self.stopped else 'interrupted'
        except BaseException as exc:
            status='failed';error=f'{type(exc).__name__}: {exc}';raise
        finally:
            try:
                if self.envs:self.envs.close()
            finally:
                try:self.save(self.namespace)
                finally:
                    if self.summary_writer:self.summary_writer.close()
                    self.log.close();self.metrics.close()
                    verified=[e for e in self.episodes if e['terminal_signals_verified'] and (e['success']!=e['failure'])]
                    wall_seconds=time.monotonic()-self.started
                    result=dict(status=status,error=error,algorithm='CleanRL PPO',upstream_script=name,upstream_commit=commit,
                        collection_seconds=getattr(self.envs,'step_seconds',None),synthetic=self.synthetic,num_envs=self.args.num_envs if hasattr(self,'args') else 0,steps_this_run=self.interactions-self.initial_step,
                        wall_seconds=wall_seconds,policy_decisions_per_second=(self.interactions-self.initial_step)/max(wall_seconds,1e-9),
                        updates_this_run=self.updates-self.initial_updates,episodes=self.episodes,neutral_gaps=self.gaps,
                        device='cuda' if self.cuda else 'cpu',gameplay_verified=False,
                        checkpoint_saved_step=self.last_saved_state[0] if self.last_saved_state else None,
                        checkpoint_saved_updates=self.last_saved_state[1] if self.last_saved_state else None,
                        checkpoint_error=self.checkpoint_error,
                        resource_stop_reason=self.resource_stop_reason,
                        storage_guard=self.storage_guard.report() if self.storage_guard else None,
                        logging=dict(full_step_logging=self.full_step_logging,jsonl_retained_bytes=self.log.retained_bytes+self.metrics.retained_bytes,jsonl_max_bytes=23*1024**2,checkpoint_seconds=self.checkpoint_seconds,
                            checkpoint_updates=self.checkpoint_updates,checkpoint_keep=self.checkpoint_keep,
                            retained_candidates=[str(path) for path in self.candidates]),
                        success_rate=None if self.synthetic or not verified else sum(e['success'] for e in verified)/len(verified))
                    (self.output/'summary.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
                    (self.output/'run_config.json').write_text(json.dumps(dict(self.run_config,upstream_commit=commit,
                        arguments=vars(self.args) if hasattr(self,'args') else self.overrides),indent=2)+'\n',encoding='utf-8')
        return result
