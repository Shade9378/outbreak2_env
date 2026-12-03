"""Summarize matched frozen-policy trials without treating divergence as causation."""
import argparse
import json
import math
from pathlib import Path


def exact_paired_p(slow_only,fast_only):
    n=slow_only+fast_only
    return min(1.,2*sum(math.comb(n,k) for k in range(min(slow_only,fast_only)+1))/2**n) if n else 1.


def pose_error(a,b):
    distance=math.dist(a[:3],b[:3])*1000
    delta=(math.atan2(a[3],a[4])-math.atan2(b[3],b[4])+math.pi)%(2*math.pi)-math.pi
    return dict(world_units=distance,heading_degrees=abs(delta)*180/math.pi)


def compare_traces(slow,fast):
    prefix=0;first_observation=first_action=first_pose=None
    elapsed_differences=0;slow_updates=fast_updates=0;maximum_distance=maximum_heading=maximum_observation=maximum_reward=0.
    for a,b in zip(slow,fast):
        if a['step']!=b['step'] or len(a['observation'])!=len(b['observation']):raise ValueError('Trace steps or observation widths do not match')
        difference=max(abs(x-y) for x,y in zip(a['observation'],b['observation']))
        maximum_observation=max(maximum_observation,difference)
        if first_observation is None and difference>1e-6:
            index=max(range(len(a['observation'])),key=lambda i:abs(a['observation'][i]-b['observation'][i]))
            first_observation=dict(step=a['step'],maximum_absolute_difference=difference,feature_index=index)
        if a['action']!=b['action']:
            first_action=a['step'];break
        prefix+=1
        maximum_reward=max(maximum_reward,abs(a.get('reward',0.)-b.get('reward',0.)))
        elapsed_differences+=int(a['elapsed_updates']!=b['elapsed_updates'])
        slow_updates+=a['elapsed_updates'];fast_updates+=b['elapsed_updates']
        error=pose_error(a['next_pose'],b['next_pose'])
        maximum_distance=max(maximum_distance,error['world_units']);maximum_heading=max(maximum_heading,error['heading_degrees'])
        if first_pose is None and (error['world_units']>.5 or error['heading_degrees']>.1):
            first_pose=dict(step=a['step'],action=a['action'],**error,
                slow_elapsed_updates=a['elapsed_updates'],fast_elapsed_updates=b['elapsed_updates'],
                slow_phases=a['phases'],fast_phases=b['phases'])
    return dict(common_action_prefix=prefix,first_different_action=first_action,
        first_different_observation=first_observation,first_common_prefix_pose_drift=first_pose,
        common_prefix_elapsed_differences=elapsed_differences,
        common_prefix_game_updates=dict(slow=slow_updates,fast=fast_updates),
        common_prefix_maximum_pose_error=dict(world_units=maximum_distance,heading_degrees=maximum_heading),
        maximum_observation_difference=maximum_observation,common_prefix_maximum_reward_difference=maximum_reward)


def summarize(directory):
    cases={1:{},10:{}};traces={1:{},10:{}};sources=set();blocks=[]
    for label in ('a_1x','a_10x','b_10x','b_1x'):
        report=json.loads((directory/label/'evaluation.json').read_text())
        if report['status']!='complete' or report['training'] is not False:raise ValueError('Completed frozen blocks required')
        if not report.get('private_process_stopped') or not all(report['source_unchanged'].values()):raise ValueError('Source or cleanup check failed')
        case=report['cases'][0];speed=report['requested_speed'];sources.add(case['sha256'])
        if not case['checkpoint_unchanged']:raise ValueError('Source checkpoint changed')
        blocks.append(dict(label=label,speed=speed,successes=case['successes'],episodes=len(case['episodes']),wall_seconds=report['wall_seconds'],
            commit_limit_growth_bytes=report['resources']['commit_limit_growth_bytes']))
        for row in case['episodes']:
            if row['minimum_health']!=2000 or row['seed'] in cases[speed]:raise ValueError('Damage or duplicate seed')
            cases[speed][row['seed']]=row;traces[speed][row['seed']]=[]
        retries=0
        for line in (directory/label/'trace_00.jsonl').read_text().splitlines():
            event=json.loads(line)
            if event['kind']=='step':
                traces[speed][event['seed']].append(event)
                retries=max(retries,max((p.get('input_publication_misses') or 0 for p in event.get('phases',[])),default=0))
        blocks[-1]['publication_retry_batches']=retries
    if len(sources)!=1 or set(cases[1])!=set(cases[10]) or set(cases[1])!=set(range(20271201,20271207)):
        raise ValueError('Different checkpoints or unmatched predeclared seeds')
    pairs=[]
    for seed in sorted(cases[1]):
        a=cases[1][seed];b=cases[10][seed]
        pairs.append(dict(seed=seed,slow=a,fast=b,reset_pose_error=pose_error(a['initial_pose'],b['initial_pose']),
            trace_comparison=compare_traces(traces[1][seed],traces[10][seed])))
    slow_only=sum(p['slow']['success'] and not p['fast']['success'] for p in pairs)
    fast_only=sum(p['fast']['success'] and not p['slow']['success'] for p in pairs)
    aggregate={}
    for speed in (1,10):
        rows=list(cases[speed].values())
        deviations=[]
        for events in traces[speed].values():
            for event in events:
                for phase in event['phases']:
                    if phase.get('input_applied') and phase.get('native_input_timer') and not phase.get('input_interrupted') and phase.get('input_hold_ui_ticks')!=2*phase['updates']:
                        deviations.append(dict(seed=event['seed'],step=event['step'],action=event['action'],
                            successful_entry=bool(event['success']),requested_ui_ticks=2*phase['updates'],observed_ui_ticks=phase.get('input_hold_ui_ticks')))
        aggregate[str(speed)]=dict(episodes=len(rows),successes=sum(r['success'] for r in rows),decisions=sum(r['decisions'] for r in rows),
            raw_native_duration_deviations=sum(r.get('raw_native_duration_deviations',r.get('native_duration_errors',0)) for r in rows),native_phases=sum(r['native_phases'] for r in rows),
            native_duration_deviations=deviations,nonterminal_native_duration_deviations=sum(not d['successful_entry'] for d in deviations),
            interrupted_actions=sum(r['interrupted_actions'] for r in rows),stalled_forward_actions=sum(r['stalled_forward_actions'] for r in rows),
            mean_best_distance=sum(r['best_distance'] for r in rows)/len(rows),
            decision_loop_wall_seconds=sum(r['wall_seconds'] for r in rows),
            observed_game_seconds=sum(r['elapsed_updates'] for r in rows)/30)
    return dict(training=False,checkpoint_sha256=next(iter(sources)),blocks=blocks,aggregate=aggregate,pairs=pairs,
        paired_outcomes=dict(slow_only=slow_only,fast_only=fast_only,both_success=sum(p['slow']['success'] and p['fast']['success'] for p in pairs),
            both_fail=sum(not p['slow']['success'] and not p['fast']['success'] for p in pairs),exact_two_sided_p=exact_paired_p(slow_only,fast_only)),
        limitation='Small matched-seed diagnostic; equal outcomes do not establish equivalence, and closed-loop drift alone does not identify a timing fault')


def main():
    parser=argparse.ArgumentParser();parser.add_argument('directory',type=Path);args=parser.parse_args()
    result=summarize(args.directory);(args.directory/'comparison.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(aggregate=result['aggregate'],paired_outcomes=result['paired_outcomes']),indent=2))


if __name__=='__main__':main()
