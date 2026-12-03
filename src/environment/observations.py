"""Versioned, finite policy observations shared by recordings and live telemetry."""
import hashlib
import json
import math
from pathlib import Path
import numpy as np
from tools.enemy_lifecycle import body_removal_state
from tools.player_door_transition import door_transition
from tools.ui_context import ui_context
from tools.item_labels import world_item_visible

ROOT=Path(__file__).resolve().parents[2]
SCHEMA='outbreak.telemetry.v3'
PLAYER_FIELDS=('position_a','position_height','position_b','health','virus','heading',
               'character','equipped','action_category','action_id','action_phase',
               'animation_selector','animation_clip','aim_angle','aim_band',
               'door_interaction_variant','door_traversal_mode','paired_mode')
ENEMY_FIELDS=('a','height','b','health','type','variant','heading','action_category',
              'action_id','action_phase','animation_selector','animation_clip','flags','target_pointer')
ITEM_FIELDS=('a','b','appearance','uses','collected','behavior')


def finite(value):
    return isinstance(value,(int,float)) and math.isfinite(value)


def room_id(sample):
    keys=('resource_scenario','resource_room','resource_variant')
    if any(not isinstance(sample.get(k),int) or sample[k]!=sample.get(k+'_start') for k in keys):return None
    return '%03d%02d%02d'%tuple(sample[k] for k in keys)


def coherent(sample,prefix,names):
    return all(sample.get(prefix+n) is not None and sample.get(prefix+n)==sample.get(prefix+n+'_start') for n in names)


class ObservationEncoder:
    def __init__(self,scenario=None,resolution=32,item_count=255):
        if not 8<=resolution<=128 or not 0<=item_count<=255:raise ValueError('Invalid observation bounds')
        self.scenario=scenario or {'rooms':{}}
        self.resolution,self.item_count=resolution,item_count
        self.cache={}
        self.denominators={d['id']:d['denominator'] for d in json.loads((ROOT/'derived/player_virus_denominators.json').read_text(encoding='utf-8'))['characters']}
        self.map_hash=hashlib.sha256(json.dumps(self.scenario,sort_keys=True).encode()).hexdigest()
        self.shapes={'player':(len(PLAYER_FIELDS),),'player_valid':(len(PLAYER_FIELDS),),
                     'status_bits':(32,),'room':(3,),'room_valid':(1,),
                     'enemies':(50,len(ENEMY_FIELDS)),'enemy_mask':(50,),
                     'items':(item_count,len(ITEM_FIELDS)),'item_mask':(item_count,),
                     'inventory':(9,5),'inventory_mask':(9,),
                     'map':(3,resolution,resolution),'map_bounds':(4,),'map_valid':(1,),
                     'door_control':(2,), 'ui_context':(6,), 'ui_submenu':(2,)}
        self.shapes.update(doors=(16,7),door_valid=(16,7),virus_percentage=(2,),heading_sincos=(2,),status_valid=(32,))

    def description(self):
        return dict(version=SCHEMA,shapes={k:list(v) for k,v in self.shapes.items()},
                    player_fields=list(PLAYER_FIELDS),enemy_fields=list(ENEMY_FIELDS),item_fields=list(ITEM_FIELDS),
                    ui_context_fields=['gameplay','inventory','map','pause','other_ui','valid'],
                    ui_submenu_fields=['inventory_item_menu','valid'],
                    pause_input_clock=dict(address='0x00300974',type='u32',ticks_per_action_unit=2),
                    map_hash=self.map_hash,scaling='positions/10000, health/4000, virus/1e6, yaw/32768, other values/65536',
                    virus_denominator_hash=hashlib.sha256(json.dumps(self.denominators,sort_keys=True).encode()).hexdigest(),
                    excluded=['completion ratio','score','other-room maps','adjacency','destination room IDs'])

    @staticmethod
    def polygon_mask(poly,x,z):
        mask=np.zeros(x.shape,dtype=bool)
        for i,(ax,az) in enumerate(poly):
            bx,bz=poly[(i+1)%len(poly)]
            if bz!=az:mask^=((az>z)!=(bz>z)) & (x<(bx-ax)*(z-az)/(bz-az)+ax)
        return mask

    def room_map(self,rid):
        if rid in self.cache:return self.cache[rid]
        room=self.scenario.get('rooms',{}).get(rid)
        empty=(np.zeros(self.shapes['map'],np.float32),np.zeros(4,np.float32),None)
        if not room:return empty
        geometry=room.get('geometry',{})
        tris=[t['vertices'] for m in geometry.values() for t in m.get('triangles',[])]
        if not tris:return empty
        p=np.asarray(tris).reshape(-1,3);bounds=np.array([p[:,0].min(),p[:,0].max(),p[:,2].min(),p[:,2].max()])
        if bounds[1]<=bounds[0] or bounds[3]<=bounds[2]:return empty
        n=self.resolution
        xx,zz=np.meshgrid(bounds[0]+(np.arange(n)+.5)*(bounds[1]-bounds[0])/n,
                          bounds[2]+(np.arange(n)+.5)*(bounds[3]-bounds[2])/n)
        image=np.zeros(self.shapes['map'],np.float32)
        for tri in geometry.get('ground_candidate',{}).get('triangles',[]):
            image[0][self.polygon_mask([(v[0],v[2]) for v in tri['vertices']],xx,zz)]=1
        width=max(bounds[1]-bounds[0],bounds[3]-bounds[2])/n*.65
        for tri in geometry.get('wall_candidate',{}).get('triangles',[]):
            v=tri['vertices']
            for a,b in zip(v,v[1:]+v[:1]):
                dx,dz=b[0]-a[0],b[2]-a[2];den=dx*dx+dz*dz
                if not den:continue
                t=np.clip(((xx-a[0])*dx+(zz-a[2])*dz)/den,0,1)
                image[1][(xx-a[0]-t*dx)**2+(zz-a[2]-t*dz)**2<=width*width]=1
        for door in room.get('doors',[]):
            poly=door.get('polygon_xz',[])
            if len(poly)>=3:image[2][self.polygon_mask(poly,xx,zz)]=1
        self.cache[rid]=(image,bounds.astype(np.float32),room)
        return self.cache[rid]

    def inside(self,room,a,b):
        if room is None or not finite(a) or not finite(b):return False
        for t in room.get('geometry',{}).get('ground_candidate',{}).get('triangles',[]):
            v=t['vertices'];x,z=float(a),float(b)
            ax,az=v[0][0],v[0][2];bx,bz=v[1][0],v[1][2];cx,cz=v[2][0],v[2][2]
            den=(bz-cz)*(ax-cx)+(cx-bx)*(az-cz)
            if abs(den)<1e-8:continue
            u=((bz-cz)*(x-cx)+(cx-bx)*(z-cz))/den
            w=((cz-az)*(x-cx)+(ax-cx)*(z-cz))/den
            if min(u,w,1-u-w)>=-1e-4:return True
        return False

    def encode(self,sample):
        out={k:np.zeros(shape,np.float32) for k,shape in self.shapes.items()}
        player_ok=coherent(sample,'',('player_allocated','action_category','action_id','action_phase')) and bool(sample.get('player_allocated'))
        for i,k in enumerate(PLAYER_FIELDS):
            value=sample.get(k)
            if not player_ok or not finite(value):continue
            divisor=10000 if k.startswith('position') else 4000 if k=='health' else 1e6 if k=='virus' else 32768 if k in ('heading','aim_angle') else 65536
            out['player'][i]=np.clip(value/divisor,-100,100);out['player_valid'][i]=1
        for j in range(4):
            raw=sample.get(f'status_{j}')
            if player_ok and isinstance(raw,int):
                out['status_bits'][j*8:(j+1)*8]=[(raw>>b)&1 for b in range(8)]
                out['status_valid'][j*8:(j+1)*8]=1
        rid=room_id(sample)
        image,bounds,room=self.room_map(rid)
        if rid:
            out['room'][:]=[sample[k]/1000 for k in ('resource_scenario','resource_room','resource_variant')]
            out['room_valid'][0]=1
        if room:
            out['map'][:]=image;out['map_bounds'][:]=bounds/10000;out['map_valid'][0]=1
            for door in room.get('doors',[]):
                index=door.get('field_0x30_raw');poly=door.get('polygon_xz',[])
                if not isinstance(index,int) or not 0<=index<16 or len(poly)<3:continue
                height=door.get('vertical_interval',[None,None]);room_number=int(rid[3:5])
                hp=sample.get(f'door_hp_{room_number}_{index}');phase=sample.get(f'door_phase_{index}')
                activity=sample.get(f'door_activity_{index}');locks=sample.get(f'door_locks_{room_number}')
                values=[sum(p[0] for p in poly)/len(poly),sum(p[1] for p in poly)/len(poly),*height,hp,
                        phase if phase in (0,1,2) and activity in (0,1,2) else None,
                        int(bool(locks&(1<<index))) if isinstance(locks,int) else None]
                for j,(value,scale) in enumerate(zip(values,[10000,10000,10000,10000,1500,2,1])):
                    if finite(value):out['doors'][index,j]=value/scale;out['door_valid'][index,j]=1
        char=sample.get('character');virus=sample.get('virus');heading=sample.get('heading')
        if player_ok and finite(virus) and char in self.denominators:
            out['virus_percentage'][:]=[virus/self.denominators[char],1]
        if player_ok and finite(heading):out['heading_sincos'][:]=[math.sin(heading*2*math.pi/65536),math.cos(heading*2*math.pi/65536)]
        player_pointer=sample.get('_player_pointer',0x4C5E10)
        for i in range(50):
            prefix=f'enemy_{i}_'
            if not coherent(sample,prefix,('allocated','type','action_category','action_id','action_phase')) or not sample.get(prefix+'allocated'):continue
            kind,cat,act=(sample.get(prefix+k) for k in ('type','action_category','action_id'))
            if sample.get(prefix+'behavior_handler')!=sample.get(prefix+'behavior_handler_start'):continue
            callback=sample.get(prefix+'behavior_handler')
            if not isinstance(callback,int) or not 0x100000<=callback<0x2000000 or callback%4:continue
            if callback==0x6C69D0 and body_removal_state(kind,cat,act):continue
            a,b=sample.get(prefix+'a'),sample.get(prefix+'b')
            if not self.inside(room,a,b) and sample.get(prefix+'target_pointer')!=player_pointer:continue
            values=[sample.get(prefix+k) for k in ENEMY_FIELDS]
            if not all(finite(v) for v in values):continue
            values[-1]=int(values[-1]==player_pointer)
            scales=[10000,10000,10000,4000,255,65535,32768,255,255,255,65535,65535,65535,1]
            out['enemies'][i]=np.clip(np.array(values)/scales,-100,100);out['enemy_mask'][i]=1
        for i in range(1,self.item_count+1):
            prefix=f'item_{i}_'
            if not coherent(sample,prefix,('allocated','entry','appearance','behavior')) or not sample.get(prefix+'allocated'):continue
            values=[sample.get(prefix+k) for k in ITEM_FIELDS]
            if not all(finite(v) for v in values):continue
            if sample.get(prefix+'entry')!=i or values[4]!=0 or not world_item_visible(
                    rid,self.scenario.get('rooms',{}),values[2],values[0],values[1],self.inside):continue
            out['items'][i-1]=np.clip(np.array(values)/[10000,10000,65535,65535,255,255],-100,100);out['item_mask'][i-1]=1
        for i in range(9):
            entry=sample.get(f'inventory_{i}')
            if not player_ok or not isinstance(entry,int) or not 1<=entry<=255:continue
            if entry!=sample.get(f'inventory_{i}_end'):continue
            prefix=f'item_{entry}_'
            if not coherent(sample,prefix,('allocated','entry','appearance','behavior')) or not sample.get(prefix+'allocated'):continue
            if sample.get(prefix+'entry') not in (0,entry):continue
            vals=[entry,sample.get(prefix+'appearance'),sample.get(prefix+'uses'),sample.get(prefix+'behavior'),int(sample.get('equipped')==entry)]
            if all(finite(v) for v in vals):out['inventory'][i]=np.array(vals)/[255,65535,65535,255,1];out['inventory_mask'][i]=1
        traversal=door_transition(sample)['active']
        if traversal is not None:out['door_control'][:]=[float(traversal),1]
        ui=ui_context(sample)
        if ui['valid']:
            out['ui_context'][ui['kind'] if ui['kind'] in (0,1,2) else 3 if ui['kind']==4 else 4]=1
            out['ui_context'][5]=1
            if ui['submenu'] is not None:out['ui_submenu'][:]=[float(ui['submenu']),1]
        return out


def flatten(observation):
    if not observation:return np.empty(0,np.float32)
    return np.concatenate([np.asarray(observation[k],np.float32).ravel() for k in sorted(observation)])
