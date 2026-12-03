"""Training-only teacher collection and single-actor frozen evaluation."""
import json
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
import numpy as np
import torch
from gymnasium import spaces
from tools.cleanrl_models import make_agent
from tools.cleanrl_runtime import upstream_module
from tools.frozen_pickup_prefix import policy_digest


PHASES={'pickup':0,'ui':1,'exit':2}


def load_route_policy(path):
    saved=torch.load(path,map_location='cpu',weights_only=True)
    if saved.get('format')!='outbreak.cleanrl.v1' or saved['interface']['action_count']!=7 or saved['agent']['actor.0.weight'].shape[1]!=90:
        raise ValueError('Route policy requires ninety inputs and seven actions')
    boundary=SimpleNamespace(single_observation_space=spaces.Box(-np.inf,np.inf,(90,),np.float32),single_action_space=spaces.Discrete(7))
    agent=make_agent(upstream_module().Agent,boundary,saved['interface']);agent.load_state_dict(saved['agent']);agent.eval();agent.requires_grad_(False)
    return agent,saved


def probabilities(policy,obs):
    with torch.inference_mode():return torch.softmax(policy.actor(torch.as_tensor(np.asarray(obs)[None],dtype=torch.float32)),dim=-1)[0]


def collect(envs,policy,teacher_interface,trials,output,check):
    for env in envs:
        if not hasattr(env,'observer'):raise ValueError('Teacher collection requires the explicit pickup teacher prefix')
        if teacher_interface['action_catalog']['actions']!=env.interface['action_catalog']['actions']:raise ValueError('Teacher action recipes differ')
    initial=policy_digest(policy);began=time.monotonic();records=[[] for _ in envs];routes=[]
    generators=[torch.Generator().manual_seed(200000+i) for i in range(len(envs))]
    def append(index,group,obs,target,phase):
        if sum(len(r) for r in records)>=100000:raise RuntimeError('Teacher dataset row bound reached')
        records[index].append((np.asarray(obs,np.float32).copy(),np.asarray(target,np.float32).copy(),PHASES[phase],group))
    with ThreadPoolExecutor(max_workers=len(envs)) as pool:
        for trial in range(trials):
            check()
            for index,env in enumerate(envs):
                env.observer=lambda obs,target,phase,index=index:append(index,trial*len(envs)+index,obs,target,phase)
            states=list(pool.map(lambda e:e.reset(),envs));active=set(range(len(envs)));lengths=[0]*len(envs)
            for _ in range(1536):
                check();indices=sorted(active);jobs=[]
                for index in indices:
                    obs,info=states[index];target=probabilities(policy,obs)
                    action=int(torch.multinomial(target,1,generator=generators[index]).item())
                    jobs.append((index,action,obs.copy(),target.numpy().copy()))
                results=list(pool.map(lambda j:envs[j[0]].step(np.int64(j[1])),jobs))
                for job,result in zip(jobs,results):
                    index,action,before,target=job;obs,reward,term,trunc,info=result
                    append(index,trial*len(envs)+index,before,target,'exit');states[index]=(obs,info);lengths[index]+=1
                    if info['diagnostics'].get('player_health')!=2000:raise RuntimeError('Teacher route took damage')
                    if term or trunc:
                        active.remove(index);routes.append(dict(trial=trial,worker=index,exit_steps=lengths[index],success=bool(info.get('task_success')),
                            milestones=info.get('notebook_task',{}).get('milestones'),prefix=info.get('frozen_prefix')))
                if not active:break
            if active:raise RuntimeError('Teacher route failed to terminate at its validated horizon')
            for env in envs:env.frozen()
            progress=dict(trials_complete=trial+1,routes=len(routes),exits=sum(r['success'] for r in routes),rows=sum(map(len,records)),wall_seconds=time.monotonic()-began)
            (output/'collection_progress.json').write_text(json.dumps(progress,indent=2)+'\n')
    if policy_digest(policy)!=initial:raise RuntimeError('Exit teacher changed')
    flat=[row for worker in records for row in worker]
    np.savez_compressed(output/'teacher_dataset.npz',observations=np.stack([r[0] for r in flat]),targets=np.stack([r[1] for r in flat]),
        phases=np.asarray([r[2] for r in flat],np.uint8),route_ids=np.asarray([r[3] for r in flat],np.int32))
    return dict(training=False,supervision='Explicit learned pickup/exit teachers plus bounded procedural UI labels',
        routes=routes,rows=len(flat),phases={name:sum(r[2]==value for r in flat) for name,value in PHASES.items()},
        exit_teacher_unchanged=True,prefix_data_included=True,dataset=str(output/'teacher_dataset.npz'),wall_seconds=time.monotonic()-began)


def evaluate(envs,policy,episodes,output,check,seed=300000,horizon=3072):
    if not isinstance(horizon,int) or not 1<=horizon<=10000:raise ValueError('Invalid unified evaluation horizon')
    initial=policy_digest(policy);rows=[];generator=torch.Generator().manual_seed(seed)
    if any(env.interface.get('frozen_pickup_prefix') for env in envs):raise ValueError('Single-policy evaluation cannot use a teacher prefix')
    with ThreadPoolExecutor(max_workers=len(envs)) as pool:
        while len(rows)<episodes:
            lanes=min(len(envs),episodes-len(rows));states=list(pool.map(lambda e:e.reset(),envs[:lanes]));active=set(range(lanes));lengths=[0]*lanes;returns=[0.]*lanes
            for _ in range(horizon):
                check();jobs=[]
                for index in sorted(active):
                    action=int(torch.multinomial(probabilities(policy,states[index][0]),1,generator=generator).item());jobs.append((index,action))
                results=list(pool.map(lambda j:envs[j[0]].step(np.int64(j[1])),jobs))
                for (index,action),result in zip(jobs,results):
                    obs,reward,term,trunc,info=result;states[index]=(obs,info);lengths[index]+=1;returns[index]+=float(reward)
                    if info.get('frozen_prefix'):raise RuntimeError('Unexpected teacher during unified evaluation')
                    if term or trunc:
                        active.remove(index);rows.append(dict(episode=len(rows)+1,worker=index,steps=lengths[index],return_=returns[index],
                            task_success=bool(info.get('task_success')),task_milestones=info.get('notebook_task',{}).get('milestones',[]),
                            player_health=info['diagnostics'].get('player_health'),learning_scope=info.get('learning_scope')))
                        (output/'evaluation_progress.json').write_text(json.dumps(dict(episodes=rows,successes=sum(r['task_success'] for r in rows)),indent=2)+'\n')
                if not active:break
            if active:raise RuntimeError('Unified evaluation exceeded its episode horizon')
    if policy_digest(policy)!=initial:raise RuntimeError('Evaluated policy changed')
    return dict(training=False,one_actor=True,policy_switching=False,unchanged=True,sampling='sampled',seed=seed,episodes=rows,successes=sum(r['task_success'] for r in rows))
