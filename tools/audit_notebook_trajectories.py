"""Audit retained pre/post poses without replaying or changing the emulator."""
import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path
import struct


def f32(value):return struct.unpack('<f',struct.pack('<f',value))[0]


def main():
    p=argparse.ArgumentParser();p.add_argument('directory',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False);report=json.loads((a.directory/'continuation.json').read_text())
    episodes=[];rows=[];kinds=Counter();errors=[];blocks=[];credits={};target=(14430.,14470.)
    for chunk in report['chunks']:
        directory=Path(chunk['directory']);config=json.loads((directory/'training/run_config.json').read_text())['environment']
        expected=config['reset']['expected'];origin=[f32(expected[k]['value']/10000)*10000 for k in ('position_a','position_b')]
        paths=[directory/'training'/('steps.jsonl'+(f'.{i}' if i else '')) for i in (4,3,2,1,0)]
        ep=None;previous=None;room=3;seen_steps=set();chunk_steps=0
        def point(pose):return [origin[0]+pose[0]*1000,origin[1]+pose[2]*1000]
        for path in paths:
            if not path.exists():continue
            with path.open() as stream:
                for line in stream:
                    r=json.loads(line);kind=r['kind'];kinds[kind]+=1
                    if kind=='credit_assignment':
                        credits[r['step']]={k:r[k] for k in ('raw_advantage','target_return','old_value')};continue
                    if kind=='episode_reset':
                        if ep and ep['steps']:episodes.append(ep)
                        ep=dict(chunk=directory.name,episode=len(episodes)+1,reset_step=r['step'],steps=0,restaurant_steps=0,
                            minimum_distance=None,closest=None,actions=Counter(),near_interacts=[],terminal=False)
                        previous=point(r['navigation_pose']);previous_heading=math.atan2(r['navigation_pose'][3],r['navigation_pose'][4]);room=3;continue
                    if kind!='policy_step':continue
                    if r['step'] in seen_steps:raise ValueError('Duplicate policy record')
                    seen_steps.add(r['step']);chunk_steps+=1
                    if ep is None:raise ValueError('Retained trace starts mid-episode')
                    info=r['info'];next_room=info.get('room',info.get('diagnostics',{}).get('room'))
                    pose=r['navigation_pose'];current=point(pose);action=int(r['action']);ep['steps']+=1
                    pre=math.dist(previous,target) if room==1 else None;post=math.dist(current,target) if next_room==1 else None
                    if next_room==1:
                        ep['restaurant_steps']+=1
                        if ep['minimum_distance'] is None or post<ep['minimum_distance']:
                            ep['minimum_distance']=post;ep['closest']=dict(step=r['step'],position=current,action=action)
                        errors.append(abs(info['task_distance']-post))
                    if room==1:ep['actions'][action]+=1
                    if room==1 or next_room==1:
                        heading=math.atan2(pose[3],pose[4]);desired=math.atan2(target[0]-current[0],target[1]-current[1])
                        angle=(desired-heading+math.pi)%(2*math.pi)-math.pi
                        row=dict(episode=ep['episode'],chunk=directory.name,step=r['step'],action=action,pre_room=room,room=next_room,
                            pre_a=previous[0],pre_b=previous[1],a=current[0],b=current[1],pre_distance=pre,distance=post,
                            heading_error_deg=angle*180/math.pi,reward=r['reward'],task_distance=info['task_distance'],
                            forward_no_motion=info.get('navigation_feedback',[0]*11)[8],
                            applied=any(x.get('input_applied') for x in info.get('execution_phases',info.get('semantic_phases',[]))))
                        pre_angle=math.atan2(target[0]-previous[0],target[1]-previous[1])-previous_heading
                        row['pre_heading_error_deg']=((pre_angle+math.pi)%(2*math.pi)-math.pi)*180/math.pi
                        rows.append(row)
                        if room==1 and action==4 and pre<=800:ep['near_interacts'].append(row)
                    previous=current;previous_heading=math.atan2(pose[3],pose[4]);room=next_room
                    ep['terminal']=bool(r.get('terminated') or r.get('truncated'))
        if ep and ep['steps']:episodes.append(ep)
        blocks.append(dict(chunk=directory.name,retained_policy_steps=chunk_steps,expected_policy_steps=chunk['training']['steps_this_run']))
    for ep in episodes:ep['actions']=dict(ep['actions'])
    for row in rows:row.update(credits.get(row['step'],{}))
    thresholds={}
    for distance in (55,100,200,400,800,1600):
        thresholds[str(distance)]=dict(episodes=sum(e['minimum_distance'] is not None and e['minimum_distance']<=distance for e in episodes),
            policy_states=sum(r['distance'] is not None and r['distance']<=distance for r in rows),
            interact_attempts=sum(r['pre_room']==1 and r['action']==4 and r['pre_distance']<=distance for r in rows))
    actions=Counter()
    for ep in episodes:actions.update(ep['actions'])
    result=dict(training=False,blocks=blocks,episodes=episodes,restaurant_action_counts=dict(actions),thresholds=thresholds,
        retained_kinds=dict(kinds),maximum_coordinate_distance_disagreement=max(errors,default=None),
        restaurant_steps=sum(e['restaurant_steps'] for e in episodes),
        limitation='Pre-pose inferred from previous policy/reset record under native frozen boundaries; proximity bins are not inferred interaction hitboxes')
    nearby=[r for r in rows if r['pre_room']==1 and r['action']==4 and r['pre_distance']<=200]
    result['nearby_interaction_credit']=dict(attempts=len(nearby),
        heading_within_60_deg=sum(abs(r['pre_heading_error_deg'])<=60 for r in nearby),
        negative_advantages=sum(r.get('raw_advantage',0)<0 for r in nearby),
        positive_advantages=sum(r.get('raw_advantage',0)>0 for r in nearby),
        mean_reward=sum(r['reward'] for r in nearby)/len(nearby) if nearby else None)
    result['stationary_forward_steps']=sum(r['pre_room']==1 and r['action']==1 and r['forward_no_motion'] for r in rows)
    (a.output/'audit.json').write_text(json.dumps(result,indent=2)+'\n')
    with (a.output/'restaurant_steps.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    print(json.dumps({k:result[k] for k in ('blocks','restaurant_action_counts','thresholds','maximum_coordinate_distance_disagreement','restaurant_steps')},indent=2))


if __name__=='__main__':main()
