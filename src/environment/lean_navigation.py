"""Minimal raw observations for the existing pose-only navigation contract."""
import numpy as np
from src.environment.navigation_setup import NavigationSetupBackend
from src.environment.observations import PLAYER_FIELDS,coherent,finite,room_id
from src.environment.pcsx2_backend import Field


class PoseEncoder:
    def __init__(self,original,doors=False):
        self.original=original
        self.shapes={k:original.shapes[k] for k in ('player','player_valid','room','room_valid')}
        if doors:self.shapes.update({k:original.shapes[k] for k in ('doors','door_valid')})

    def __getattr__(self,name):return getattr(self.original,name)

    def description(self):
        return dict(self.original.description(),shapes={k:list(v) for k,v in self.shapes.items()})

    def encode(self,sample):
        out={k:np.zeros(shape,np.float32) for k,shape in self.shapes.items()}
        valid=coherent(sample,'',('player_allocated','action_category','action_id','action_phase')) and bool(sample.get('player_allocated'))
        for i,key in enumerate(PLAYER_FIELDS):
            value=sample.get(key)
            if not valid or not finite(value):continue
            divisor=10000 if key.startswith('position') else 4000 if key=='health' else 1e6 if key=='virus' else 32768 if key in ('heading','aim_angle') else 65536
            out['player'][i]=np.clip(value/divisor,-100,100);out['player_valid'][i]=1
        rid=room_id(sample)
        if rid:
            out['room'][:]=[sample[k]/1000 for k in ('resource_scenario','resource_room','resource_variant')]
            out['room_valid'][0]=1
        if rid and 'doors' in out:
            for door in self.scenario.get('rooms',{}).get(rid,{}).get('doors',[]):
                index=door.get('field_0x30_raw');poly=door.get('polygon_xz',[])
                if not isinstance(index,int) or not 0<=index<16 or len(poly)<3:continue
                room_number=int(rid[3:5]);height=door.get('vertical_interval',[None,None])
                phase=sample.get(f'door_phase_{index}');activity=sample.get(f'door_activity_{index}');locks=sample.get(f'door_locks_{room_number}')
                values=[sum(p[0] for p in poly)/len(poly),sum(p[1] for p in poly)/len(poly),*height,
                    sample.get(f'door_hp_{room_number}_{index}'),phase if phase in (0,1,2) and activity in (0,1,2) else None,
                    int(bool(locks&(1<<index))) if isinstance(locks,int) else None]
                for j,(value,scale) in enumerate(zip(values,[10000,10000,10000,10000,1500,2,1])):
                    if finite(value):out['doors'][index,j]=value/scale;out['door_valid'][index,j]=1
        return out


class LeanNavigationBackend(NavigationSetupBackend):
    def __init__(self,config,**kwargs):
        super().__init__(config,**kwargs)
        required=set(config['reset']['expected'])
        self.fields=[f for f in self.fields if f.name in required or not f.name.startswith(('enemy_','item_','inventory_','status_'))]
        self.encoder=PoseEncoder(self.encoder,doors=bool(config.get('notebook_gate')));self.observation_shapes=self.encoder.shapes
        self.observation_schema=self.encoder.description();self.cached_values=None;self.native_sentinel_clear=False
        self.sentinels=[Field('room_start',0x30095C,'u16')]
        self.sentinels.extend(Field(f'e{i}',0x44DE90+i*0xDB0,'u8') for i in range(50))
        for i in range(1,256):
            base=0x3E1C60+(i-1)*0x3C
            self.sentinels.extend((Field(f'i{i}',base-4,'u8'),Field(f'c{i}',base+0x24,'u8'),Field(f'n{i}',base,'u8')))
        self.sentinels.append(Field('room_end',0x30095C,'u16'))
        self.prepared=[];self.batch_attempts=0;self.batch_phases=0;self.batch_handoffs=0

    def reset(self):
        self.prepared=[];self.cached_values=None;self.native_sentinel_clear=False
        return super().reset()

    def snapshot_values(self):
        if self.cached_values is not None:
            values=self.cached_values;self.cached_values=None;return values
        return super().snapshot_values()

    def suppress(self):
        if not getattr(self,'setup_enabled',False):return super().suppress()
        if getattr(self,'native_sentinel_clear',False):
            self.native_sentinel_clear=False;return
        values=self.client.read(self.sentinels)
        if values['room_start']==values['room_end'] and not any(values[f'e{i}'] for i in range(50)) and not any(values[f'i{i}'] and values[f'n{i}']==i and values[f'c{i}']==0 for i in range(1,256)):return
        self.cached_values=None
        return super().suppress()

    def prepared_snapshot(self,values,guard,final):
        if not final:return self._snapshot(values)
        self.cached_values=values;self.native_sentinel_clear=guard==0
        return self.read()

    def take_prepared(self,action,updates):
        if not self.prepared:return None
        item=self.prepared.pop(0)
        if item['updates']!=updates or not np.array_equal(item['action'],action):raise RuntimeError('Native batch phase does not match semantic recipe')
        return item

    def prepare_batch(self,phases,timeout):
        if not self.config.get('native_batch') or not self.setup_enabled or self.prepared:return False
        self.batch_attempts+=1
        results=self.controller.execute_batch(phases,self.fields,timeout=timeout)
        self.batch_phases+=len(results);self.batch_handoffs+=int(self.controller.last_batch_reason!=0)
        self.release()
        self.prepared=[dict(action=phase['action'],updates=phase['updates'],values=result['values'],timing=result['timing'],guard=result['guard'],final=i==len(results)-1)
            for i,(phase,result) in enumerate(zip(phases,results))]
        return bool(self.prepared)
