"""Small rotating JSONL streams for online training diagnostics."""
from pathlib import Path


def navigation_pose(observation,interface):
    start,end=interface.get('navigation_pose_slice',(len(observation)-7,len(observation)))
    return observation[start:end].tolist()


def diagnostic_event(row,full=False):
    if full or row.get('kind') not in ('policy_step','neutral_optimizer_gap') or row.get('terminated') or row.get('truncated'):return row
    info=row.get('info') or {};diagnostics=info.get('diagnostics') or {}
    row=dict(row,info={k:info[k] for k in ('game_counter','result_score','semantic_name','total_elapsed_updates','ready_attempt_result','inventory_toggle_result','transition_discount','elapsed_reference_units','reward_terms','task_success','task_distance','task_best_distance','navigation_feedback') if k in info})
    row['info']['room']=diagnostics.get('room')
    if 'notebook_task' in info:
        row['info']['notebook_task']={k:info['notebook_task'][k] for k in ('target','target_room','milestones','new_milestones') if k in info['notebook_task']}
        state=diagnostics.get('notebook_gate',{})
        row['info']['notebook_state']={k:state.get(k) for k in ('valid','notebook_owned','joseph_event','document_visible','document_id')}
    if 'notebook_alignment' in info:row['info']['notebook_alignment']=info['notebook_alignment']
    if 'semantic_phases' in info:
        row['info']['execution_phases']=[{key:phase.get(key) for key in
            ('updates','elapsed_updates','input_applied','input_hold_updates','pre_input_elapsed_updates','input_clock','action','extra','reason')}
            for phase in info['semantic_phases']]
    elif 'requested_updates' in info:
        for key in ('requested_updates','input_hold_updates','pre_input_elapsed_updates','post_input_elapsed_updates','input_clock'):
            row['info'][key]=info.get(key)
    for key in ('player_health','player_virus_raw','player_virus_percent'):
        row['info'][key]=diagnostics.get(key)
    for key in ('player_action','player_action_valid','control_blocked'):
        if key in diagnostics:row['info'][key]=diagnostics[key]
    if 'inventory_toggle_result' in row['info']:row['info']['inventory_ui_context']=diagnostics.get('ui')
    return row


class BoundedLog:
    def __init__(self,path,max_bytes,backups):
        if max_bytes<1 or backups<1:raise ValueError('Positive log size and backups required')
        self.path=Path(path);self.max_bytes=max_bytes;self.backups=backups
        self.sizes=[0]*(backups+1);self.stream=self.path.open('x',encoding='utf-8',newline='\n')

    @property
    def retained_bytes(self):return sum(self.sizes)

    def write(self,text):
        size=len(text.encode('utf-8'))
        if size>self.max_bytes:raise ValueError('Single diagnostic record exceeds log segment budget')
        if self.sizes[0]+size>self.max_bytes:
            self.stream.close()
            for index in range(self.backups,0,-1):
                source=self.path if index==1 else Path(str(self.path)+f'.{index-1}')
                if source.exists():source.replace(Path(str(self.path)+f'.{index}'))
            self.sizes=[0]+self.sizes[:-1]
            self.stream=self.path.open('x',encoding='utf-8',newline='\n')
        self.stream.write(text);self.sizes[0]+=size

    def flush(self):self.stream.flush()
    def close(self):self.stream.close()
