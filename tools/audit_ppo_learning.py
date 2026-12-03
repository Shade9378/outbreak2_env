"""Audit a completed PPO resume chain without starting an emulator."""
import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import statistics


def chain(checkpoint):
    result=[]; seen=set(); cursor=Path(checkpoint).parent
    while cursor.resolve() not in seen:
        seen.add(cursor.resolve()); result.append(cursor)
        previous=json.loads((cursor/'run_config.json').read_text()).get('resume_checkpoint')
        if not previous:break
        cursor=Path(previous).parent
    return list(reversed(result))


def summary(values):
    values=sorted(float(x) for x in values if x is not None and math.isfinite(x))
    if not values:return None
    return dict(n=len(values),min=values[0],median=statistics.median(values),mean=statistics.mean(values),max=values[-1])


def stream_files(folder,stem):
    paths=list(folder.glob(stem+'.*'))
    paths=[p for p in paths if p.suffix[1:].isdigit()]
    paths.sort(key=lambda p:int(p.suffix[1:]),reverse=True)
    current=folder/stem
    if current.exists():paths.append(current)
    for path in paths:
        with path.open(encoding='utf-8') as source:
            for line in source:
                if line.strip():yield json.loads(line)


def trace_stats(rows):
    groups=defaultdict(lambda:dict(actions=Counter(),names=Counter(),rooms=Counter(),durations=[],rewards=Counter(),health_zero=0,n=0))
    gaps=[]
    for row in rows:
        if row.get('kind')=='neutral_optimizer_gap':gaps.append(row);continue
        if row.get('kind')!='policy_step':continue
        group=groups[row.get('method','training')]; info=row.get('info') or {}; d=info.get('diagnostics') or {}
        group['n']+=1;group['actions'][row['action']]+=1;group['names'][info.get('semantic_name','unknown')]+=1
        room=info.get('room',d.get('room'));group['rooms'][str(room)]+=1
        group['rewards'][str(row['reward'])]+=1
        duration=info.get('total_elapsed_updates')
        if duration is not None:group['durations'].append(duration)
        if info.get('player_health',d.get('player_health'))==0:group['health_zero']+=1
    result={}
    for name,g in groups.items():
        result[name]=dict(retained_decisions=g['n'],actions=dict(g['actions'].most_common()),names=dict(g['names'].most_common()),
            rooms=dict(g['rooms']),rewards=dict(g['rewards']),duration_counter_units=summary(g['durations']),
            health_zero_decisions=g['health_zero'])
    gap_result=dict(retained_count=len(gaps),elapsed_counter_units=summary([(g.get('info') or {}).get('total_elapsed_updates') for g in gaps]),
        nonzero_reward_count=sum(g.get('reward',0)!=0 for g in gaps),terminal_count=sum(g.get('terminated',False) for g in gaps))
    return dict(groups=result,optimizer_gaps=gap_result)


def checkpoint_audit(checkpoint,folders,observations=None):
    import numpy as np
    import torch
    from types import SimpleNamespace
    from tools.cleanrl_runtime import upstream_module
    from tools.storage_guard import StorageGuard
    torch.set_num_threads(1)
    guard=StorageGuard(checkpoint.parent);guard.check(force=True)
    final=torch.load(checkpoint,map_location='cpu',weights_only=True)
    dims=final['interface']['features']*final['interface']['history'];count=final['interface']['action_count']
    torch.manual_seed(final['arguments']['seed'])
    agent=upstream_module(False).Agent(SimpleNamespace(single_observation_space=SimpleNamespace(shape=(dims,)),single_action_space=SimpleNamespace(n=count)))
    initial=agent.state_dict()
    differences={}
    for family in ('actor','critic'):
        keys=[k for k in initial if k.startswith(family+'.')]
        norm=sum(float(initial[k].double().square().sum()) for k in keys)**.5
        delta=sum(float((final['agent'][k]-initial[k]).double().square().sum()) for k in keys)**.5
        differences[family]=dict(initial_l2=norm,delta_l2=delta,relative_delta_l2=delta/norm,
            changed_elements=sum(int(torch.count_nonzero(final['agent'][k]!=initial[k])) for k in keys),
            total_elements=sum(initial[k].numel() for k in keys))
    state=final['optimizer']['state']
    optimizer=dict(step_counts=sorted({int(v['step']) for v in state.values()}),
        moment_l2=sum(float(v['exp_avg'].double().square().sum()) for v in state.values())**.5,
        second_moment_sum=sum(float(v['exp_avg_sq'].double().sum()) for v in state.values()),
        final_learning_rate=final['optimizer']['param_groups'][0]['lr'])
    behavior=None
    if observations:
        x=torch.as_tensor(np.load(observations)['observations'],dtype=torch.float32)
        with torch.inference_mode():
            before=agent.actor(x).softmax(-1)
            agent.load_state_dict(final['agent'])
            after=agent.actor(x).softmax(-1);values=agent.get_value(x).flatten()
        behavior=dict(observations=len(x),initial_entropy=summary([float(v) for v in -(before*before.log()).sum(-1)]),
            final_entropy=summary([float(v) for v in -(after*after.log()).sum(-1)]),
            final_argmax_counts=dict(Counter(str(int(v)) for v in after.argmax(-1))),
            final_mean_probabilities=after.mean(0).tolist(),final_probability_std_across_states=after.std(0).tolist(),
            kl_final_initial=summary([float(v) for v in (after*(after.log()-before.log())).sum(-1)]),
            critic_values=summary(values.tolist()),
            varying_input_features=int(((x.max(0).values-x.min(0).values)>1e-7).sum()),
            limitation='Captured states from this probe only; does not establish behavior on unseen rooms')
    tensorboard={}
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    scalars=defaultdict(list)
    for folder in folders:
        events=EventAccumulator(str(folder/'tensorboard'),size_guidance={'scalars':0});events.Reload()
        for key in ('losses/explained_variance','losses/clipfrac','charts/learning_rate'):
            if key in events.Tags().get('scalars',[]):scalars[key].extend(v.value for v in events.Scalars(key))
    for key,values in scalars.items():tensorboard[key]=dict(first_50=summary(values[:50]),last_50=summary(values[-50:]))
    guard.check(force=True)
    return dict(checkpoint_step=final['global_step'],checkpoint_updates=final['updates'],
        input_dimensions=dims,action_count=count,finite=all(bool(torch.isfinite(v).all()) for v in final['agent'].values()),
        seeded_initial_comparison=differences,optimizer=optimizer,arguments=final['arguments'],
        observed_state_behavior=behavior,tensorboard=tensorboard,
        caveat='Weight/moment changes prove optimization, not improved gameplay; initial actor recreated using saved seed and pinned CPU initialization')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--evaluation',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--weights',action='store_true')
    p.add_argument('--observations',type=Path)
    a=p.parse_args();folders=chain(a.checkpoint);updates=[];episodes=[]
    for folder in folders:
        updates.extend(stream_files(folder,'updates.jsonl'))
        path=folder/'episodes.jsonl'
        if path.exists():episodes.extend(json.loads(x) for x in path.read_text().splitlines() if x.strip())
    traces=trace_stats(row for folder in folders for row in stream_files(folder,'steps.jsonl'))
    evaluation=json.loads((a.evaluation/'evaluation.json').read_text())
    evaluation_trace=trace_stats(stream_files(a.evaluation,'steps.jsonl'))
    windows={}
    for label,rows in [('first_50',updates[:50]),('last_50',updates[-50:])]:
        windows[label]={key:summary([r.get(key) for r in rows]) for key in ('entropy','policy_loss','value_loss','approx_kl')}
    gap_episodes=[e for e in episodes if e['source']=='neutral_optimizer_gap']
    successes=sum(bool(e.get('success')) for e in episodes)
    result=dict(resume_chain=[str(f) for f in folders],update_count=len(updates),update_windows=windows,
        max_policy_entropy=math.log(25),episodes=dict(count=len(episodes),successes=successes,
            failures=sum(bool(e.get('failure')) for e in episodes),returns=summary([e['return_'] for e in episodes]),
            optimizer_gap_terminals=len(gap_episodes),policy_step_terminals=len(episodes)-len(gap_episodes),
            first_50_game_seconds=summary([(e['game_counter']-e['episode_start_counter'])/30 for e in episodes[:50] if e.get('episode_start_counter') is not None]),
            last_50_game_seconds=summary([(e['game_counter']-e['episode_start_counter'])/30 for e in episodes[-50:] if e.get('episode_start_counter') is not None])),
        training_retained_trace=traces,evaluation=evaluation,evaluation_retained_trace=evaluation_trace,
        log_scope='Rotating step logs contain retained samples only; episodes and updates are complete for the recorded resume chain')
    if a.weights:result['weights']=checkpoint_audit(a.checkpoint,folders,a.observations)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:result[k] for k in ('update_count','update_windows','episodes')}))
    if a.weights:print(json.dumps(result['weights']))
    print(json.dumps(dict(evaluation_trace=evaluation_trace,training_trace=traces)))


if __name__=='__main__':main()
