"""Read-only r020 geometry viewer. Offline by default; connect explicitly to PINE.

Python standard library + Tk (no third-party packages). No game controls/writes.
"""
import argparse
from collections import deque
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import queue
import struct
import threading
import time
import tkinter as tk
from tkinter import ttk

from log_r020_transition import ROOT, FIELDS, ReadOnlyPine
from r020_map_connections import ROOM_COLORS, candidate_connections, height_range
from door_map_status import COLORS as DOOR_COLORS,door_key,door_status

AXES = ('A → component 0, B → component 2', 'B → component 0, A → component 2')
RUNTIME_FIELDS = FIELDS + [(f'door{i+1}_health_raw', 1, 0x004C1800+2*i, 'H') for i in range(4)]

def mapped_position(sample, swapped=False):
    a,b=sample.get('position_a'),sample.get('position_b')
    if not all(isinstance(v,(int,float)) and math.isfinite(v) for v in (a,b)):
        return None
    return (b,a) if swapped else (a,b)

def floor_height(vertices, x, z):
    a,b,c=vertices
    den=(b[2]-c[2])*(a[0]-c[0])+(c[0]-b[0])*(a[2]-c[2])
    if abs(den)<1e-8:return None
    u=((b[2]-c[2])*(x-c[0])+(c[0]-b[0])*(z-c[2]))/den
    v=((c[2]-a[2])*(x-c[0])+(a[0]-c[0])*(z-c[2]))/den
    w=1-u-v
    if min(u,v,w)<-1e-4:return None
    return u*a[1]+v*b[1]+w*c[1]

def inside_polygon(poly,x,z):
    inside=False
    for i,(ax,az) in enumerate(poly):
        bx,bz=poly[(i+1)%len(poly)]
        cross=(x-ax)*(bz-az)-(z-az)*(bx-ax)
        if abs(cross)<1e-6 and min(ax,bx)<=x<=max(ax,bx) and min(az,bz)<=z<=max(az,bz):return True
        if (az>z)!=(bz>z) and x<(bx-ax)*(z-az)/(bz-az)+ax:inside=not inside
    return inside

def room_bounds(room):
    points=[p for mesh in room['geometry'].values() for tri in mesh['triangles'] for p in tri['vertices']]
    return min(p[0] for p in points),max(p[0] for p in points),min(p[2] for p in points),max(p[2] for p in points)

class Session:
    def __init__(self, folder, metadata):
        folder.mkdir(parents=True,exist_ok=True)
        stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
        self.path=folder/f'r020_viewer_{stamp}.jsonl'
        self.file=self.path.open('x',encoding='utf-8')
        self.start=time.monotonic();self.count=0
        self.write('metadata',metadata)
    def write(self,kind,data):
        row=dict(kind=kind,utc=datetime.now(timezone.utc).isoformat(),elapsed_seconds=round(time.monotonic()-self.start,6),**data)
        self.file.write(json.dumps(row,allow_nan=False)+'\n');self.file.flush();self.count+=1
    def close(self):
        self.write('recording_stopped',{});self.file.close()

def pine_worker(port,hz,stop,messages):
    pine=None
    def post(kind,data):
        try:messages.put_nowait((kind,data))
        except queue.Full:
            try:messages.get_nowait()
            except queue.Empty:pass
            messages.put_nowait((kind,data))
    try:
        pine=ReadOnlyPine(port);pine.sock.settimeout(1)
        version=pine.string(8);status=pine.status()
        if status not in (0,1):raise RuntimeError('Load a game/save first')
        serial=pine.string(12)
        if serial.replace('_','-').replace('.','')!='SLUS-20984':raise RuntimeError(f'Wrong game: {serial}')
        post('connected',dict(version=version,serial=serial))
        while not stop.is_set():
            sample=pine.snapshot(RUNTIME_FIELDS)
            sample['sample_utc']=datetime.now(timezone.utc).isoformat()
            post('sample',sample)
            if stop.wait(1/hz):break
    except (OSError,ValueError,RuntimeError,struct.error) as exc:post('error',str(exc))
    finally:
        if pine:pine.sock.close()
        post('ended',None)

class Viewer:
    def __init__(self,root,scenario,path,port=28011,hz=5):
        self.root=root;self.scenario=scenario;self.path=path;self.port=port;self.hz=hz
        self.sample=None;self.trail=deque(maxlen=2000);self.session=None
        self.messages=queue.Queue(maxsize=30);self.worker=None;self.stop=threading.Event()
        self.center=[0.,0.];self.scale=1.;self.drag=None
        self.room=tk.StringVar(value=next(iter(scenario['rooms'])))
        self.overview=tk.BooleanVar(value=False)
        self.player_visibility=tk.StringVar(value='Player: no live sample — connect to PCSX2')
        self.connections=candidate_connections(scenario)
        self.door_keys=sorted({door_key(rid,r['index'],self.connections) for rid,room in scenario['rooms'].items() for r in room['transitions'] if r['kind_raw']==0})
        self.bindings={};self.binding_path=ROOT/'derived/runtime'/f'{path.stem}_door_bindings.json'
        self.binding_notice=tk.StringVar(value='Unbound doors have unknown state; bindings are manual hypotheses')
        if self.binding_path.exists():
            try:
                saved=json.loads(self.binding_path.read_text(encoding='utf-8'))
                for key,slot in saved['bindings'].items():
                    if key in self.door_keys and type(slot) is int and slot in (1,2,3) and slot not in self.bindings.values():self.bindings[key]=slot
            except (OSError,ValueError,KeyError,TypeError,AttributeError):self.binding_notice.set('Could not load door bindings; all door states unknown')
        self.selected_door=tk.StringVar(value=self.door_keys[0] if self.door_keys else '')
        self.selected_slot=tk.StringVar(value='Unbound')
        self.axes=tk.StringVar(value=AXES[0]);self.label=tk.StringVar();self.note=tk.StringVar()
        self.show={name:tk.BooleanVar(value=name!='Unknown volumes') for name in ('Ground','Walls','Transitions','Static items','Unknown volumes')}
        self.connection=tk.StringVar(value='OFFLINE — click Connect after loading the game')
        self.position=tk.StringVar(value='No runtime sample');self.match=tk.StringVar(value='Room selection is manual; runtime room ID UNKNOWN')
        self.group=scenario.get('scenario_group','unknown')
        root.title(f'Resource group {self.group} — read-only reconstruction validation');root.geometry('1250x850')
        root.protocol('WM_DELETE_WINDOW',self.close)
        bar=ttk.Frame(root,padding=8);bar.pack(fill='x')
        ttk.Label(bar,text='Manual room ID:').pack(side='left')
        combo=ttk.Combobox(bar,textvariable=self.room,values=list(scenario['rooms']),state='readonly',width=12);combo.pack(side='left',padx=6)
        combo.bind('<<ComboboxSelected>>',lambda e:self.context_changed(room_changed=True))
        ttk.Label(bar,text='In-game room name:').pack(side='left')
        entry=ttk.Entry(bar,textvariable=self.label,width=23);entry.pack(side='left',padx=6)
        entry.bind('<Return>',lambda e:self.mark('room_label'))
        ttk.Button(bar,text='Connect (read only)',command=self.connect).pack(side='left',padx=4)
        ttk.Button(bar,text='Disconnect',command=self.disconnect).pack(side='left')
        options=ttk.Frame(root,padding=(8,0));options.pack(fill='x')
        axis=ttk.Combobox(options,textvariable=self.axes,values=AXES,state='readonly',width=37);axis.pack(side='left')
        axis.bind('<<ComboboxSelected>>',lambda e:self.context_changed())
        for name,var in self.show.items():ttk.Checkbutton(options,text=name,variable=var,command=self.draw).pack(side='left',padx=4)
        ttk.Button(options,text='Fit room',command=self.fit).pack(side='left',padx=4)
        ttk.Button(options,text='Clear trail',command=self.clear_trail).pack(side='left')
        overview_bar=ttk.Frame(root,padding=(8,4));overview_bar.pack(fill='x')
        ttk.Checkbutton(overview_bar,text='Combined map (all rooms)',variable=self.overview,command=self.view_changed).pack(side='left')
        ttk.Button(overview_bar,text='Fit map + player',command=lambda:self.fit(include_player=True)).pack(side='left',padx=6)
        ttk.Button(overview_bar,text='Center on player',command=self.center_player).pack(side='left')
        ttk.Label(overview_bar,text='Room colors identify resource IDs. Dashed connectors are candidate adjacency, not paths; heights may overlap.').pack(side='left',padx=12)
        ttk.Label(root,text=f'Loaded group {self.group}: {path.name}. Empty item/transition overlays may mean undecoded data.',padding=(8,0)).pack(fill='x')
        ttk.Label(root,text='Door colors: red locked · green unlocked · blue open · yellow changing · gray unknown. Orange = other transition. Live colors require a manual binding; fields remain candidate interpretations.',wraplength=1200,padding=8).pack(fill='x')
        doors=ttk.Frame(root,padding=(8,0));doors.pack(fill='x')
        ttk.Label(doors,text='Map door:').pack(side='left')
        selector=ttk.Combobox(doors,textvariable=self.selected_door,values=self.door_keys,state='readonly',width=37);selector.pack(side='left',padx=6)
        selector.bind('<<ComboboxSelected>>',lambda e:self.sync_binding_selection())
        slot_selector=ttk.Combobox(doors,textvariable=self.selected_slot,values=('Unbound','Runtime door 1','Runtime door 2','Runtime door 3 (unverified)'),state='readonly',width=27);slot_selector.pack(side='left')
        ttk.Button(doors,text='Apply binding',command=self.bind_door).pack(side='left',padx=6)
        ttk.Label(doors,textvariable=self.binding_notice,wraplength=400).pack(side='left')
        self.sync_binding_selection()
        self.canvas=tk.Canvas(root,bg='#f5f8fc',highlightthickness=0);self.canvas.pack(fill='both',expand=True,padx=8)
        self.canvas.bind('<Configure>',lambda e:self.draw())
        self.canvas.bind('<MouseWheel>',self.zoom);self.canvas.bind('<ButtonPress-1>',self.pan_start);self.canvas.bind('<B1-Motion>',self.pan)
        info=ttk.Frame(root,padding=8);info.pack(fill='x')
        ttk.Label(info,textvariable=self.player_visibility,wraplength=1200,foreground='#8d2bb3').pack(anchor='w')
        for var in (self.connection,self.position,self.match):ttk.Label(info,textvariable=var,wraplength=1200).pack(anchor='w')
        self.record_label=tk.StringVar(value='Not recording')
        marks=ttk.Frame(root,padding=(8,0));marks.pack(fill='x')
        self.record_button=ttk.Button(marks,text='Start recording',command=self.toggle_recording);self.record_button.pack(side='left')
        for name in ('Opened door','Crossed','Picked up item','Boundary match','Boundary mismatch'):
            ttk.Button(marks,text=name,command=lambda n=name:self.mark(n)).pack(side='left',padx=3)
        ttk.Label(marks,textvariable=self.record_label).pack(side='left',padx=8)
        notes=ttk.Frame(root,padding=8);notes.pack(fill='x')
        ttk.Label(notes,text='Observation note:').pack(side='left')
        ttk.Entry(notes,textvariable=self.note).pack(side='left',fill='x',expand=True,padx=8)
        ttk.Button(notes,text='Save note',command=lambda:self.mark('note')).pack(side='left')
        ttk.Label(root,text='Player addresses 0x004C5E48/0x004C5E50. Door bindings are user-assigned and unverified. Only runtime door 1 has a documented open-state field; doors 2/3 show lock state only. No live room-ID detection.',wraplength=1200,padding=8).pack(fill='x')
        root.update_idletasks();self.fit();root.after(100,self.poll)

    def current_room(self):return self.scenario['rooms'][self.room.get()]
    def context(self):return dict(manual_room_id=self.room.get(),manual_room_name=self.label.get(),axis_mapping_hypothesis=self.axes.get(),room_id_status='manual_unverified',map_view='combined' if self.overview.get() else 'single_room',door_bindings=dict(self.bindings),door_binding_status='manual_unverified')
    def sync_binding_selection(self):
        slot=self.bindings.get(self.selected_door.get())
        self.selected_slot.set({1:'Runtime door 1',2:'Runtime door 2',3:'Runtime door 3 (unverified)'}.get(slot,'Unbound'))
    def select_map_door(self,key):
        self.selected_door.set(key);self.sync_binding_selection()
        self.binding_notice.set('Selected map door; choose its runtime slot and Apply binding')
    def bind_door(self):
        key=self.selected_door.get()
        if key not in self.door_keys:return
        slot={'Runtime door 1':1,'Runtime door 2':2,'Runtime door 3 (unverified)':3}.get(self.selected_slot.get())
        if slot is not None:

            self.bindings={k:v for k,v in self.bindings.items() if v!=slot}
            self.bindings[key]=slot
        else:self.bindings.pop(key,None)
        try:
            self.binding_path.parent.mkdir(parents=True,exist_ok=True)
            payload=dict(source_scenario=str(self.path),bindings=self.bindings,status='manual_unverified',runtime_verified=False)
            temp=self.binding_path.with_suffix('.tmp');temp.write_text(json.dumps(payload,indent=2),encoding='utf-8');temp.replace(self.binding_path)
            self.binding_notice.set('Binding saved; verify this door changes with the chosen runtime slot')
        except OSError as exc:self.binding_notice.set('Binding active but save failed: '+str(exc))
        self.mark('door_binding_changed',dict(map_door=key,runtime_door_slot=slot));self.draw()
    def view_changed(self):
        self.mark('map_view_changed');self.fit();self.update_match()
    def context_changed(self,room_changed=False):
        self.trail.clear()
        if room_changed:self.label.set('')
        self.mark('context_changed');self.fit();self.update_match()
    def fit(self,include_player=False):
        bounds=[room_bounds(r) for r in self.scenario['rooms'].values()] if self.overview.get() else [room_bounds(self.current_room())]
        xmin=min(b[0] for b in bounds);xmax=max(b[1] for b in bounds)
        zmin=min(b[2] for b in bounds);zmax=max(b[3] for b in bounds)
        if include_player:
            p=mapped_position(self.sample or {},self.axes.get()==AXES[1])
            if p:
                xmin=min(xmin,p[0]);xmax=max(xmax,p[0]);zmin=min(zmin,p[1]);zmax=max(zmax,p[1])
        self.center=[(xmin+xmax)/2,(zmin+zmax)/2]
        self.scale=min(max(1,self.canvas.winfo_width()-90)/max(1,xmax-xmin),max(1,self.canvas.winfo_height()-90)/max(1,zmax-zmin));self.draw()
    def center_player(self):
        p=mapped_position(self.sample or {},self.axes.get()==AXES[1])
        if p:self.center=list(p);self.draw()
        else:
            detail=self.connection.get()
            if self.sample is not None:
                detail=f'Invalid coordinate values: A={self.sample.get("position_a")!r}, B={self.sample.get("position_b")!r}'
            self.player_visibility.set('Player unavailable — '+detail)
    def screen(self,x,z):return self.canvas.winfo_width()/2+(x-self.center[0])*self.scale,self.canvas.winfo_height()/2-(z-self.center[1])*self.scale
    def world(self,x,y):return self.center[0]+(x-self.canvas.winfo_width()/2)/self.scale,self.center[1]-(y-self.canvas.winfo_height()/2)/self.scale
    def pan_start(self,e):self.drag=(e.x,e.y,*self.center)
    def pan(self,e):
        if self.drag:self.center=[self.drag[2]-(e.x-self.drag[0])/self.scale,self.drag[3]+(e.y-self.drag[1])/self.scale];self.draw()
    def zoom(self,e):
        before=self.world(e.x,e.y);self.scale=max(.005,min(20,self.scale*(1.2 if e.delta>0 else 1/1.2)))
        after=self.world(e.x,e.y);self.center[0]+=before[0]-after[0];self.center[1]+=before[1]-after[1];self.draw()
    def clear_trail(self):self.trail.clear();self.draw_live()
    def polygon(self,vertices,**style):
        points=[n for p in vertices for n in self.screen(p[0],p[2])]
        return self.canvas.create_polygon(*points,**style)
    def draw(self):
        c=self.canvas;c.delete('all')
        if self.overview.get():
            rooms=list(self.scenario['rooms'])

            rooms.remove(self.room.get());rooms.append(self.room.get())
            for rid in rooms:self.draw_room(rid,combined=True)
            if self.show['Transitions'].get():self.draw_connections()
            self.draw_graph()
        else:self.draw_room(self.room.get())
        c.create_text(12,12,text=f'{"Combined map · " if self.overview.get() else ""}{self.room.get()} — manually selected; game room unknown',anchor='nw',fill='#203347')
        length=100;px,py=20,c.winfo_height()-25;c.create_line(px,py,px+length*self.scale,py,width=2)
        c.create_text(px,py-8,text='100 world units (units unverified)',anchor='sw')
        self.draw_live()
    def draw_room(self,rid,combined=False):
        c=self.canvas;room=self.scenario['rooms'][rid]
        color=ROOM_COLORS[list(self.scenario['rooms']).index(rid)%len(ROOM_COLORS)]
        prefix=f'{rid}: ' if combined else ''
        if self.show['Ground'].get():
            for tri in room['geometry']['ground_candidate']['triangles']:
                self.polygon(tri['vertices'],fill=color if combined else '#c6def0',outline=color if combined else '#8aaac4',width=.5,stipple='gray25' if combined else '')
        if self.show['Walls'].get():
            for tri in room['geometry']['wall_candidate']['triangles']:self.polygon(tri['vertices'],fill='',outline='#69747f',width=1)
        if self.show['Unknown volumes'].get():
            for v in room['volumes']:self.polygon(v['corners'][:4],fill='',outline='#ba83bb',dash=(3,4))
        if self.show['Transitions'].get():
            for region in room['transitions']:
                state='';tag=f'transition_{rid}_{region["index"]}'
                if region['kind_raw']==0:
                    key=door_key(rid,region['index'],self.connections)
                    state=door_status(self.sample,self.bindings.get(key));color=DOOR_COLORS[state]
                else:color='#d57b13'
                vertices=[[x,0,z] for x,z in region['polygon_xz']];self.polygon(vertices,fill='',outline=color,width=3,tags=(tag,'door_overlay'))
                x=sum(p[0] for p in vertices)/4;z=sum(p[2] for p in vertices)/4;px,py=self.screen(x,z)
                target=region['candidate_target_room']
                unloaded=' [not loaded]' if target not in self.scenario['rooms'] else ''
                caption=f'{prefix}T{region["index"]} → {target}{unloaded}'+(f' [{state}]' if state else '')
                c.create_text(px+5,py-10,text=caption,anchor='sw',fill=color,tags=(tag,'door_overlay'))
                if region['kind_raw']==0:
                    c.tag_bind(tag,'<Button-3>',lambda event,k=key:self.select_map_door(k))
        if self.show['Static items'].get():
            for item in room['items']:
                x,z=item['position'][0::2];px,py=self.screen(x,z)
                c.create_oval(px-5,py-5,px+5,py+5,outline='#007f79',width=2)
                c.create_text(px+8,py-7,text=f'{prefix}I{item["placement_id"]} y={item["position"][1]:g}',anchor='sw',fill='#00645f')
    def draw_connections(self):
        for link in self.connections:
            if link['target_center_xz'] is None:continue
            a=self.screen(*link['source_center_xz']);b=self.screen(*link['target_center_xz'])
            self.canvas.create_line(*a,*b,fill='#151c28',width=3,dash=(5,4),arrow='both',tags='connection')
    def draw_graph(self):
        c=self.canvas;ids=list(self.scenario['rooms'])
        ids+=sorted({link['target_room'] for link in self.connections if link['target_room'] not in self.scenario['rooms']})
        x=max(12,c.winfo_width()-310);y=45
        c.create_rectangle(x,y,x+296,y+max(110,74+len(ids)*39),fill='#ffffff',outline='#b5c0cf',tags='graph')
        c.create_text(x+10,y+12,text='Candidate room graph — unverified',anchor='nw',tags='graph')
        nodes={rid:(x+24,y+52+i*39) for i,rid in enumerate(ids)}
        for link in self.connections:
            if link['target_room'] in nodes:
                c.create_line(*nodes[link['source_room']],*nodes[link['target_room']],dash=(4,3),fill='#525b65',arrow='both' if link['reciprocal_candidate'] else 'last',tags='graph')
        for i,rid in enumerate(ids):
            px,py=nodes[rid]
            loaded=rid in self.scenario['rooms']
            color=ROOM_COLORS[i%len(ROOM_COLORS)] if loaded else '#727b86'
            if loaded:
                lo,hi=height_range(self.scenario['rooms'][rid]);label=f'{rid}  ground y={lo:.1f}…{hi:.1f}'
            else:label=f'{rid}  [geometry not loaded]'
            c.create_oval(px-6,py-6,px+6,py+6,fill=color,outline='#111111' if rid==self.room.get() else color,width=2,tags='graph')
            c.create_text(px+16,py,text=label,anchor='w',fill=color,tags='graph')
    def draw_live(self):
        c=self.canvas;c.delete('live')
        pts=[n for p in self.trail for n in self.screen(*p)]
        if len(pts)>=4:c.create_line(*pts,fill='#923bb3',width=2,tags='live')
        p=mapped_position(self.sample or {},self.axes.get()==AXES[1])
        if p:
            x,y=self.screen(*p);width=c.winfo_width();height=c.winfo_height()
            if 12<=x<=width-12 and 12<=y<=height-12:
                c.create_oval(x-8,y-8,x+8,y+8,fill='#8d2bb3',outline='white',width=3,tags='live')
                c.create_text(x+13,y-13,text='PLAYER',fill='#70238f',anchor='sw',tags='live')
                self.player_visibility.set(f'Player visible at component 0={p[0]:.1f}, component 2={p[1]:.1f}')
            else:


                cx,cy=width/2,height/2;dx,dy=x-cx,y-cy
                factor=min((max(1,width/2-28)/abs(dx) if dx else float('inf')),
                           (max(1,height/2-28)/abs(dy) if dy else float('inf')))
                ex,ey=cx+dx*factor,cy+dy*factor;length=math.hypot(dx,dy)
                ux,uy=dx/length,dy/length
                c.create_line(ex-25*ux,ey-25*uy,ex,ey,fill='#8d2bb3',width=4,arrow='last',tags='live')
                c.create_text(max(80,min(width-80,ex)),max(18,min(height-18,ey-22)),text='PLAYER off screen',fill='#70238f',tags='live')
                self.player_visibility.set(f'Player OFF SCREEN at component 0={p[0]:.1f}, component 2={p[1]:.1f} — click Fit map + player')
        else:self.player_visibility.set('Player: no valid live sample — click Connect and check the connection status')
    def update_match(self):
        s=self.sample or {};p=mapped_position(s,self.axes.get()==AXES[1])
        if not p:
            self.position.set('No position sample — '+self.connection.get())
            self.match.set('Room selection manual; runtime room ID UNKNOWN');return
        status={0:'running',1:'paused',2:'shutdown'}.get(s.get('emulator_status_raw'),'unknown')
        self.position.set(f'Status={status} | A={s["position_a"]:.2f}  B={s["position_b"]:.2f} | Door1 state raw={s.get("door1_state_raw")} | Locks raw={s.get("door1_lock_raw")}/{s.get("door2_lock_raw")}/{s.get("door3_lock_raw_unverified")} (third unverified) | Door health raw={[s.get(f"door{i}_health_raw") for i in range(1,5)]}')
        room=self.current_room();heights=[y for t in room['geometry']['ground_candidate']['triangles'] if (y:=floor_height(t['vertices'],*p)) is not None]
        regions=[r['index'] for r in room['transitions'] if inside_polygon(r['polygon_xz'],*p)]
        floor='Outside selected ground projection' if not heights else 'Ground heights under point: '+', '.join(f'{y:.1f}' for y in sorted(set(round(h,1) for h in heights)))
        overlaps=[]
        if self.overview.get():
            overlaps=[rid for rid,r in self.scenario['rooms'].items() if any(floor_height(t['vertices'],*p) is not None for t in r['geometry']['ground_candidate']['triangles'])]
        bounds=[room_bounds(r) for r in self.scenario['rooms'].values()]
        within=any(b[0]<=p[0]<=b[1] and b[2]<=p[1]<=b[3] for b in bounds)
        suffix=f' | Ground projections at point: {", ".join(overlaps) or "none"} (not room detection)' if self.overview.get() else ''
        if not within:suffix+=f' | Outside ALL r{self.group} room bounds: check current area/scenario and A/B mapping; addresses may need validation'
        self.match.set(f'{floor} | Candidate transition footprints: {regions or "none"}; vertical overlap UNKNOWN. Room/axes remain manual hypotheses.{suffix}')
    def connect(self):
        if self.worker and self.worker.is_alive():return
        while not self.messages.empty():
            try:self.messages.get_nowait()
            except queue.Empty:break
        self.trail.clear()
        self.stop=threading.Event();self.connection.set('Connecting…');self.sample=None
        self.update_match();self.draw()
        self.worker=threading.Thread(target=pine_worker,args=(self.port,self.hz,self.stop,self.messages),daemon=True);self.worker.start()
    def disconnect(self):
        self.stop.set();self.sample=None;self.connection.set('Disconnected — no fresh player sample');self.update_match();self.draw()
    def poll(self):
        try:
            while True:
                kind,data=self.messages.get_nowait()
                if kind=='connected' and not self.stop.is_set():self.connection.set(f'Connected read-only: {data["version"]} / {data["serial"]}');self.mark('connected',data)
                elif kind=='sample' and not self.stop.is_set():
                    self.sample=data;pos=mapped_position(data,self.axes.get()==AXES[1])
                    if pos:self.trail.append(pos)
                    self.update_match();self.draw()
                    if self.session:self.session.write('sample',dict(**self.context(),runtime=data))
                elif kind=='error' and not self.stop.is_set():self.stop.set();self.sample=None;self.connection.set('Connection error: '+data);self.mark('connection_error',{'error':data});self.update_match();self.draw()
                elif kind=='ended' and not self.stop.is_set():self.sample=None;self.connection.set('Connection ended');self.update_match();self.draw()
        except queue.Empty:pass
        except OSError as exc:self.record_label.set('Recording error: '+str(exc));self.stop_recording()
        self.root.after(100,self.poll)
    def toggle_recording(self):
        if self.session:self.stop_recording();return
        try:
            self.session=Session(ROOT/'derived/runtime',dict(source_scenario=str(self.path),**self.context(),fields=[dict(name=n,address=hex(a),encoding=f) for n,_,a,f in RUNTIME_FIELDS],runtime_room_id='UNKNOWN',sampling_hz=self.hz,semantics='manual observations; no automatic validation',address_notes='documentation/notes/Resident evil Outbreak file 2 address.txt'))
            self.record_button.config(text='Stop recording');self.record_label.set(self.session.path.name)
        except OSError as exc:self.record_label.set('Cannot record: '+str(exc))
    def stop_recording(self):
        if not self.session:return
        s=self.session;self.session=None
        try:s.close();self.record_label.set('Saved: '+str(s.path))
        except OSError as exc:self.record_label.set('Save error: '+str(exc))
        self.record_button.config(text='Start recording')
    def mark(self,event,extra=None):
        if not self.session:
            self.record_label.set('Start recording to save observations');return
        data=dict(**self.context(),event=event,note=self.note.get(),runtime=self.sample,**(extra or {}))
        try:self.session.write('observation',data);self.record_label.set(f'Saved marker: {event}');self.note.set('')
        except OSError as exc:self.record_label.set('Save error: '+str(exc));self.stop_recording()
    def close(self):self.stop.set();self.stop_recording();self.root.destroy()

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--scenario',type=Path,default=ROOT/'derived/r020_scenario.json')
    ap.add_argument('--port',type=int,default=28011);ap.add_argument('--hz',type=float,default=5)
    args=ap.parse_args()
    if not 1<=args.hz<=10:ap.error('Use 1–10 Hz')
    scenario=json.loads(args.scenario.read_text(encoding='utf-8'))
    root=tk.Tk();Viewer(root,scenario,args.scenario,args.port,args.hz);root.mainloop()

if __name__=='__main__':main()
