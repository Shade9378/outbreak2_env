import argparse
from datetime import datetime,timezone
import json
import math
from pathlib import Path
import time

from src.environment.episode_signals import fields,result_pointer,interpret
from src.environment.pcsx2_backend import Field,PineClient


class OutcomeTracker:
    def __init__(self):self.armed=False;self.previous_tick=None;self.outcome=None

    def update(self,values):
        tick=values.get('tick')
        if not isinstance(tick,(int,float)) or not math.isfinite(tick):
            self.armed=False;self.previous_tick=None;self.outcome=None;return None
        if self.previous_tick is not None and tick is not None and tick<self.previous_tick:
            self.armed=False;self.outcome=None
        self.previous_tick=tick
        coherent=all(values.get('episode_'+key)==values.get('episode_'+key+'_start') and
            values.get('episode_'+key) in (0,1) for key in ('failure','clear_flag'))
        if not coherent:return None
        if (values.get('episode_stage')==2 and values.get('allocated')==values.get('allocated_guard')==1 and
                values.get('episode_failure')==values.get('episode_clear_flag')==0):self.armed=True
        state=interpret(values)
        if not self.armed or state['success']==state['failure']:return None
        self.outcome='success' if state['success'] else 'failure'
        if not state['results_ready']:return None
        return dict(outcome=self.outcome,score=values['episode_result_score'],
                    evidence='fresh observed outcome transition and guarded results; observer sent no inputs')


def read_sample(client):
    layout=fields(Field)+[Field('tick',0x830D08,'f32'),Field('allocated',0x4C5E10,'u8'),
        Field('target_start',0x4C5E34,'u32'),Field('input_held',0x4C6D98,'u32'),
        Field('input_edge',0x4C6DA0,'u32'),Field('player_health',0x4C6350,'u16'),
        Field('player_category',0x4C5E18,'u8'),Field('player_action',0x4C5E19,'u8'),
        Field('player_phase',0x4C5E1A,'u8'),Field('target',0x4C5E34,'u32'),
        Field('allocated_guard',0x4C5E10,'u8')]
    values=client.read(layout);pointer=result_pointer(values)
    if pointer is not None:
        values.update(client.read([Field('episode_result_state',pointer,'u8'),
            Field('episode_result_score',0x3D4EB4,'u32'),Field('episode_failure_guard',0x4DB437,'u8'),
            Field('episode_clear_flag_guard',0x3D4EF6,'u8'),Field('episode_result_state_guard',pointer,'u8'),
            Field('episode_results_pointer_guard',0x898B80,'u32'),Field('episode_program_pointer_guard',0x3009B4,'u32'),
            Field('episode_result_mode_guard',0x4DB3B9,'u8'),Field('episode_stage_guard',0x30097B,'u8')]))
    target=values['target']
    if target==values['target_start'] and 0<=target-0x44DE90<50*0xDB0 and (target-0x44DE90)%0xDB0==0:
        values['target_actor']=client.read([Field('allocated',target,'u8'),Field('type',target+3,'u8'),
            Field('health',target+0x540,'i16'),Field('category',target+8,'u8'),
            Field('action',target+9,'u8'),Field('allocated_guard',target,'u8')])
    return values


def main():
    p=argparse.ArgumentParser(description='Read-only outcome/target evidence observer; no controller, input, memory writes or save loading')
    p.add_argument('--port',type=int,default=28011);p.add_argument('--seconds',type=float,default=7200)
    p.add_argument('--hz',type=float,default=60);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if not 0<a.seconds<=43200 or not 1<=a.hz<=120:p.error('Duration0..43200s and rate1..120Hz required')
    if a.output.exists():p.error('Output already exists')
    a.output.mkdir(parents=True);client=None;tracker=OutcomeTracker();started=time.monotonic()
    status='time_limit';ending=None;previous=None;last_write=0.;switches=[];last_target=0;error=None
    try:
        client=PineClient(a.port)
        if client.game_id()!='SLUS-20984':raise RuntimeError('Observer supports the tested US game only')
        with (a.output/'events.jsonl').open('x',encoding='utf-8') as stream:
            while time.monotonic()-started<a.seconds:
                try:values=read_sample(client)
                except RuntimeError as exc:
                    if 'must be running' not in str(exc):raise
                    time.sleep(.1);continue
                ending=tracker.update(values)
                target=values['target'] if values['target']==values['target_start'] else None
                actor=values.get('target_actor',{})
                valid=actor.get('allocated')==actor.get('allocated_guard')==1 and actor.get('health',0)>0
                if target and valid and last_target and target!=last_target:
                    switches.append(dict(previous=last_target,current=target,held=values['input_held'],
                        edge=values['input_edge'],note='candidate change; inspect button/eligibility context before confirming'))
                if target and valid:last_target=target
                signature=tuple(values.get(k) for k in ('episode_failure','episode_clear_flag','episode_stage',
                    'episode_result_mode','episode_results_pointer','episode_result_state','target','input_held','input_edge'))
                now=time.monotonic()
                if signature!=previous or now-last_write>=10 or ending:
                    stream.write(json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(),elapsed=now-started,
                        armed=tracker.armed,values=values,ending=ending))+'\n');stream.flush()
                    previous=signature;last_write=now
                if ending:status='outcome_observed';break
                time.sleep(1/a.hz)
    except KeyboardInterrupt:status='interrupted'
    except BaseException as exc:status='failed';error=f'{type(exc).__name__}: {exc}';raise
    finally:
        if client:client.close()
        report=dict(status=status,error=error,ending=ending,target_switch_candidates=switches,
            game_inputs_sent=False,save_loads=0,memory_writes=0,
            limitations=['Observed metadata is evidence, not universal gameplay certification',
                'Target changes need eligibility/button context; candidates are not automatically verified switches',
                'Observer score is not a live environment reward-delivery test'])
        (a.output/'summary.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
        print(json.dumps(dict(status=status,ending=ending,target_candidates=len(switches),error=error)))


if __name__=='__main__':main()
