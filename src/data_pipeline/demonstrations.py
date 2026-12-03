"""Causal host-clock alignment, quality reporting and transition export.

Video stays external. Repeated/occluded frames cannot be visual targets.
Raw action changes remain in segments.jsonl; mixed intervals are not RL steps.
"""
import hashlib
import json
from pathlib import Path
import numpy as np
from src.environment.actions import from_input
from src.environment.observations import ObservationEncoder,flatten,SCHEMA
from tools.player_door_transition import door_transition


def rows(path,time_key):
    previous=-1
    with Path(path).open(encoding='utf-8') as stream:
        for number,line in enumerate(stream,1):
            row=json.loads(line)
            t=row.get(time_key)
            if not isinstance(t,int) or t<previous:raise ValueError(f'{path}:{number}: invalid/nonmonotonic {time_key}')
            previous=t;yield row


class Cursor:
    def __init__(self,iterator,key):self.iterator=iter(iterator);self.key=key;self.current=None;self.next=next(self.iterator,None)
    def through(self,t):
        consumed=[]
        while self.next is not None and self.next[self.key]<=t:
            self.current=self.next;consumed.append(self.current);self.next=next(self.iterator,None)
        return consumed


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def export_session(folder,output,binding,scenario,annotations=None,*,allow_incomplete=False,max_gap_s=.5,max_input_age_s=.1,
                   reward_mode='outcome',score_scale=.001):
    folder,output=Path(folder),Path(output)
    metadata=json.loads((folder/'session.json').read_text(encoding='utf-8'))
    if metadata.get('status')!='complete' and not allow_incomplete:raise ValueError('Incomplete/failed session; inspect before allowing export')
    if binding.get('verified') is not True:raise ValueError('Unverified controller bindings')
    if metadata.get('settings',{}).get('action_mode',binding['mode'])!=binding['mode']:raise ValueError('Recorded action mode differs; automatic control conversion is not supported')
    if binding.get('device_guid') and binding['device_guid']!=metadata.get('controller',{}).get('guid'):raise ValueError('Controller device GUID mismatch')
    if metadata.get('settings',{}).get('player',1)!=1:player=metadata['settings']['player']
    else:player=1
    ann=annotations or {};outcome=ann.get('outcome','unknown')
    if outcome not in ('success','failure','interrupted','unknown'):raise ValueError('Invalid outcome')
    verified=ann.get('verified') is True and outcome in ('success','failure')
    if verified and not isinstance(ann.get('end_ns'),int):raise ValueError('Verified outcome requires end_ns')
    if reward_mode not in ('outcome','game_score'):raise ValueError('Invalid export reward mode')
    if type(score_scale) not in (int,float) or not np.isfinite(score_scale) or score_scale<=0:
        raise ValueError('Export score scale must be finite and positive')
    if reward_mode=='game_score':
        score=ann.get('result_score');recorded=ann.get('score_recorded_ns')
        if (not verified or ann.get('score_verified') is not True or type(score) is not int or
                not 0<=score<=0xFFFFFFFF or type(recorded) is not int or recorded<ann['end_ns']):
            raise ValueError('Game-score export requires a verified outcome and post-outcome verified result score')
    encoder=ObservationEncoder(scenario)
    map_hash=metadata.get('settings',{}).get('scenario_hash')
    if map_hash and map_hash!=encoder.map_hash:raise ValueError('Recording and export maps differ; use the original recorded map version')
    states=iter(rows(folder/'states.jsonl','read_end_ns'))
    inputs=Cursor(rows(folder/'inputs.jsonl','poll_end_ns'),'poll_end_ns')
    frames=Cursor(rows(folder/'frames.jsonl','capture_end_ns'),'capture_end_ns')
    output.mkdir(parents=True,exist_ok=False)
    report=dict(intervals=0,exported=0,bc_eligible=0,rl_eligible=0,rejected={},outcome=outcome,outcome_verified=verified,
                reward_mode=reward_mode)
    def reject(reason):report['rejected'][reason]=report['rejected'].get(reason,0)+1
    arrays={k:[] for k in ('obs','next_obs','actions','rewards','terminated','truncated','duration_s','start_ns','end_ns','bc_mask','rl_mask','sequence_start','video_frame','visual_mask','next_video_frame','next_visual_mask','state_age_s')}
    previous=next(states,None);last_exported_end=None
    with (output/'segments.jsonl').open('w',encoding='utf-8') as segments:
        for following in states:
            a,b=previous,following;previous=following
            t0,t1=a['read_end_ns'],b['read_end_ns'];report['intervals']+=1
            if t1<=t0:reject('duplicate_time');continue
            inputs.through(t0);initial=inputs.current
            changes=inputs.through(t1)
            frames.through(t0);frame=frames.current
            frames.through(t1);next_frame=frames.current
            sample,next_sample=a['decoded']['sample'],b['decoded']['sample']
            sample=dict(sample,_player_pointer=0x4C5E10+(player-1)*0x1100)
            next_sample=dict(next_sample,_player_pointer=0x4C5E10+(player-1)*0x1100)
            if verified and t0>=ann['end_ns']:break
            terminal=bool(verified and t0<ann['end_ns']<=t1)
            if t1-t0>max_gap_s*1e9:reject('state_gap');continue
            if a.get('read_start_ns',t0)>t0 or b.get('read_start_ns',t1)>t1:raise ValueError('Reversed read interval')
            if initial is None or t0-initial['poll_end_ns']>max_input_age_s*1e9:reject('stale_input');continue
            if not all(isinstance(s.get('tick'),(int,float)) and np.isfinite(s['tick']) for s in (sample,next_sample)):
                reject('counter_missing');continue
            if next_sample['tick']<sample['tick'] or next_sample['tick']==sample['tick'] and not terminal:reject('pause_or_counter_reset');continue
            if any(t0<end and t1>start for start,end in ann.get('invalid_intervals',[])):reject('annotated_invalid');continue
            if door_transition(sample)['active'] is not False or not terminal and door_transition(next_sample)['active'] is not False:reject('door_control_unknown_or_blocked');continue
            if sample.get('emulator_status_raw',0)!=0 or next_sample.get('emulator_status_raw',0)!=0:reject('emulator_not_running');continue
            action_rows=[(t0,initial)]+[(r['poll_end_ns'],r) for r in changes if r['poll_end_ns']<t1]
            try:converted=[(t,from_input(r,binding)) for t,r in action_rows]
            except (ValueError,KeyError,IndexError,TypeError) as exc:reject('unsupported_input');continue
            action=converted[0][1]
            transient_events=[e for _,r in action_rows for e in r.get('events',[])
                              if 'button' in e.get('type','').lower() or 'hat' in e.get('type','').lower()]
            mixed=bool(transient_events) or any(not np.allclose(action,v,atol=.02,rtol=0) for _,v in converted[1:])
            max_input_gap=max(np.diff([initial['poll_end_ns']]+[r['poll_end_ns'] for r in changes]+[t1]))
            if max_input_gap>max_input_age_s*1e9:reject('input_gap');continue
            obs,next_obs=encoder.encode(sample),encoder.encode(next_sample)
            if not obs['player_valid'].all() or not terminal and not next_obs['player_valid'].all():reject('player_fields_missing_or_changing');continue
            if not obs['room_valid'][0] or not terminal and not next_obs['room_valid'][0]:reject('room_changing');continue
            if terminal and not next_obs['player_valid'].all():next_obs={k:np.zeros_like(v) for k,v in next_obs.items()}
            reward=(ann['result_score']*score_scale if reward_mode=='game_score' else
                    1 if outcome=='success' else -1) if terminal else 0
            bc=not mixed;rl=bc and verified
            frame_index=frame.get('frame',-1) if frame else -1
            visual=bool(frame and not frame.get('repeated',True) and frame.get('pcsx2_foreground') and t0-frame['capture_end_ns']<=max_gap_s*1e9)
            next_visual=bool(next_frame and not next_frame.get('repeated',True) and next_frame.get('pcsx2_foreground') and t1-next_frame['capture_end_ns']<=max_gap_s*1e9)
            payload=dict(obs=flatten(obs),next_obs=flatten(next_obs),actions=action,rewards=reward,
                         terminated=terminal,truncated=False,duration_s=(t1-t0)/1e9,start_ns=t0,end_ns=t1,
                         bc_mask=bc,rl_mask=rl,sequence_start=last_exported_end!=t0,
                         video_frame=frame_index,visual_mask=visual,next_video_frame=next_frame.get('frame',-1) if next_frame else -1,
                         next_visual_mask=next_visual,state_age_s=(t0-a.get('read_start_ns',t0))/1e9)
            for k,v in payload.items():arrays[k].append(v)
            segments.write(json.dumps(dict(transition=len(arrays['obs'])-1,start_ns=t0,end_ns=t1,
                events=[dict(poll_end_ns=r['poll_end_ns'],events=r.get('events',[])) for _,r in action_rows if r.get('events')],
                segments=[dict(start_ns=t,end_ns=converted[j+1][0] if j+1<len(converted) else t1,action=v.tolist()) for j,(t,v) in enumerate(converted)]))+'\n')
            report['exported']+=1;report['bc_eligible']+=int(bc);report['rl_eligible']+=int(rl)
            last_exported_end=t1
            if terminal:break
    if not arrays['obs']:
        (output/'quality_report.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
        raise ValueError('No valid transitions; quality report: '+json.dumps(report))
    if verified and not any(t and m for t,m in zip(arrays['terminated'],arrays['rl_mask'])):
        arrays['rl_mask']=[False]*len(arrays['obs']);report['rl_eligible']=0
        report['outcome_verified']=False;report['warning']='Outcome was not covered by an eligible single-action transition; RL disabled'
    arrays['truncated'][-1]=not arrays['terminated'][-1]
    for i in range(len(arrays['obs'])-1):
        if arrays['end_ns'][i]!=arrays['start_ns'][i+1]:arrays['truncated'][i]=True
    np.savez_compressed(output/'transitions.npz',**{k:np.asarray(v) for k,v in arrays.items()})
    manifest=dict(dataset_schema='outbreak.demonstrations.v2' if reward_mode=='game_score' else 'outbreak.demonstrations.v1',
        reward=dict(mode=reward_mode,score_scale=score_scale if reward_mode=='game_score' else None),
        observation=encoder.description(),
        action_mode=binding['mode'],binding=binding,annotations=ann,session=metadata,
        source_hashes={name:digest(folder/name) for name in ('session.json','inputs.jsonl','states.jsonl','frames.jsonl')},
        source_session=str(folder.resolve()),
        transitions_sha256=digest(output/'transitions.npz'),
        report=report,limitations=['Host-time alignment, not emulated frame consumption','No automatic modern-to-tank conversion',
            'Reward mode is explicit; positive game score does not imply a successful clear','Mixed-action intervals excluded from BC and RL masks',
            'Map projection and raw fields retain reverse-engineering uncertainty'])
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    return manifest


def split_sessions(datasets,seed=0,validation_fraction=.2):
    groups={}
    for folder in map(Path,datasets):
        meta=json.loads((folder/'manifest.json').read_text(encoding='utf-8'))
        group=meta['source_hashes']['inputs.jsonl']+meta['source_hashes']['states.jsonl']
        groups.setdefault(group,[]).append(str(folder.resolve()))
    if len(groups)<2:raise ValueError('At least two independent sessions needed for held-out validation')
    if not 0<validation_fraction<1:raise ValueError('Invalid split fraction')
    keys=sorted(groups);np.random.default_rng(seed).shuffle(keys)
    n=min(len(keys)-1,max(1,round(len(keys)*validation_fraction)))
    return dict(seed=seed,train=[p for k in keys[n:] for p in groups[k]],validation=[p for k in keys[:n] for p in groups[k]])
