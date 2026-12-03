"""DualSense + dashboard telemetry + PCSX2 video debug recorder; no game control."""
import argparse
import hashlib
from datetime import datetime,timezone
import json
from pathlib import Path
import sys
import time
import tkinter as tk
from tkinter import ttk

ROOT=Path(__file__).resolve().parents[1]
if (ROOT/'.recorder_deps').exists():sys.path.insert(0,str(ROOT/'.recorder_deps'))
import training_dashboard as dashboard
from debug_recording import DualSense,WindowsCapture,Recording,save_map,clean


class RecorderDashboard(dashboard.Dashboard):
    def __init__(self,root,scenario,catalog,args):
        self.recording=None;self.visit=0;self.recorded_room=None;self.last_input=None
        self.controller=DualSense();self.capture=WindowsCapture()
        super().__init__(root,scenario,catalog,args)
        controls=ttk.LabelFrame(root,text='Demonstration recorder · passive DualSense input / PCSX2 visible window',padding=5)
        controls.pack(side='bottom',fill='x')
        self.window_choice=ttk.Combobox(controls,state='readonly',width=45)
        self.window_choice.pack(side='left',padx=3)
        self.pad_choice=ttk.Combobox(controls,state='readonly',width=28)
        self.pad_choice.pack(side='left',padx=3)
        ttk.Button(controls,text='Refresh devices',command=self.refresh_devices).pack(side='left')
        self.start_button=ttk.Button(controls,text='Start recording',command=self.start_recording)
        self.start_button.pack(side='left',padx=5)
        self.stop_button=ttk.Button(controls,text='Stop recording',command=self.stop_recording,state='disabled')
        self.stop_button.pack(side='left')
        self.record_status=tk.StringVar(value='Not recording · Keep PCSX2 visible and unobscured. Video has no audio.')
        ttk.Label(root,textvariable=self.record_status,wraplength=1300,padding=5).pack(side='bottom',fill='x')
        self.refresh_devices();root.after(1,self.input_tick)
    def refresh_devices(self):
        if self.recording:return
        self.windows=self.capture.windows();self.pads=self.controller.devices()
        self.window_choice['values']=[f'{w["title"]} · {w["region"]["width"]}×{w["region"]["height"]} · {w["hwnd"]}' for w in self.windows]
        self.pad_choice['values']=[f'{p["index"]}: {p["name"]}' for p in self.pads]
        if self.windows:self.window_choice.current(max(range(len(self.windows)),key=lambda i:self.windows[i]['region']['width']*self.windows[i]['region']['height']))
        if self.pads:
            preferred=next((i for i,p in enumerate(self.pads) if 'dualsense' in p['name'].lower() or 'ps5' in p['name'].lower()),0)
            self.pad_choice.current(preferred)
    def start_recording(self):
        if self.recording:return
        if not self.thread or not self.thread.is_alive() or not self.sample:
            self.record_status.set('Connect the live dashboard first; recording requires fresh telemetry.');return
        if self.window_choice.current()<0 or self.pad_choice.current()<0:
            self.record_status.set('Select PCSX2 game window and controller; connect DualSense then Refresh devices.');return
        recording=None
        try:
            controller=self.controller.select(self.pads[self.pad_choice.current()]['index'])
            window=self.windows[self.window_choice.current()]
            self.capture.region(window['hwnd'])
            folder=self.args.output/datetime.now(timezone.utc).strftime('session_%Y%m%dT%H%M%S_%fZ')
            recording=Recording(folder,self.args.fps,window,controller,
                dict(state_hz=self.args.hz,input_hz=self.args.input_hz,player=self.args.player,
                     action_mode=getattr(self.args,'action_mode','modern'),
                     scenario_hash=hashlib.sha256(json.dumps(self.scenario,sort_keys=True).encode()).hexdigest(),
                     scenario_path=str(self.args.scenario),port=self.args.port))
            self.recording=recording;self.visit=0;self.recorded_room=None
            self.controller.poll()
            recording.start_video(self.capture)
            self.start_button.configure(state='disabled');self.stop_button.configure(state='normal')
            self.window_choice.configure(state='disabled');self.pad_choice.configure(state='disabled')
            self.record_status.set(f'RECORDING → {folder} · {self.args.fps} fps · DualSense input · state {self.args.hz:g} Hz')
        except Exception as exc:
            if recording:recording.error=str(exc);recording.close()
            self.recording=None;self.record_status.set(f'Cannot start: {exc}')
    def stop_recording(self):
        recording=self.recording
        if not recording:return
        self.recording=None
        self.record_status.set('Finalizing video…');self.root.update_idletasks()
        try:
            recording.close()
            self.record_status.set(f'{"FAILED" if recording.error else "SAVED"} → {recording.folder}'+
                                   (f' · {recording.error}' if recording.error else ''))
        except Exception as exc:self.record_status.set(f'Finalization error: {exc}')
        self.start_button.configure(state='normal');self.stop_button.configure(state='disabled')
        self.window_choice.configure(state='readonly');self.pad_choice.configure(state='readonly')
    def input_tick(self):
        if self.recording:
            try:
                if self.recording.error:raise RuntimeError(self.recording.error)
                if not self.thread or not self.thread.is_alive():raise RuntimeError('Telemetry connection ended')
                start=time.perf_counter_ns();values=self.controller.poll();end=time.perf_counter_ns()
                self.recording.input(values,start,end)
            except Exception as exc:
                self.recording.error=str(exc);self.stop_recording()
        else:
            self.controller.pg.event.pump()
        self.root.after(max(1,round(1000/self.args.input_hz)),self.input_tick)
    def refresh(self):
        if self.recording:self.root.update_idletasks()
        super().refresh()
        recording=self.recording
        if not recording:return
        start=self.sample.get('_read_started_ns');end=self.sample.get('_read_finished_ns')

        if start is None or end is None or start<recording.clock.origin_ns:return
        try:
            tables={name:dict(columns=list(tree['columns']),rows=list(self.row_details[name].values()))
                    for name,tree in self.tables.items()}
            recording.state(self.view,tables,start,end)
            if self.view['room'] and self.view['room']!=self.recorded_room:
                self.recorded_room=self.view['room'];self.visit+=1
                folder=recording.folder/'maps';folder.mkdir(exist_ok=True)
                basename=f'{self.visit:04d}_{self.recorded_room}'
                save_map(self.canvas,folder/(basename+'.png'))
                metadata=dict(room=self.recorded_room,state_sequence=recording.state_count,
                    **recording.clock.stamp(end),image=basename+'.png',
                    initial_tables=tables,source='Rasterized dashboard canvas with current markers',
                    static_candidates_visible=self.show_static_items.get(),
                    zoom=self.scale,center=self.center,uncertainty=self.view['room_status'])
                (folder/(basename+'.json')).write_text(json.dumps(clean(metadata),indent=2)+'\n',encoding='utf-8')
            elif not self.view['room']:self.recorded_room=None
        except Exception as exc:
            recording.error=f'State/map recording failed: {exc}';self.stop_recording()
    def close(self):
        self.stop_recording();self.controller.close();super().close()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port',type=int,default=28011)
    parser.add_argument('--hz',type=float,default=5)
    parser.add_argument('--fps',type=int,default=30)
    parser.add_argument('--input-hz',type=int,default=120)
    parser.add_argument('--action-mode',choices=['tank','modern'],default='modern')
    parser.add_argument('--player',type=int,choices=range(1,5),default=1)
    parser.add_argument('--difficulty',choices=['AUTO',*dashboard.DIFFICULTIES],default='AUTO')
    parser.add_argument('--scenario',type=Path,default=dashboard.MAP)
    parser.add_argument('--output',type=Path,default=ROOT/'derived/demonstrations')
    args=parser.parse_args()
    if not 1<=args.hz<=10 or not 1<=args.fps<=60 or not 20<=args.input_hz<=240:
        parser.error('Use state1..10Hz, video1..60fps, input20..240Hz')
    args.item_count=255;args.enemy_bases=list(dashboard.ENEMY_BASES);args.virus_max=None

    import ctypes
    try:ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
    except (AttributeError,OSError):pass
    root=tk.Tk();root.title('Outbreak demonstration recorder · DualSense / telemetry / video')
    try:
        RecorderDashboard(root,json.loads(args.scenario.read_text(encoding='utf-8')),dashboard.load_catalog(),args)
        root.mainloop()
    except ImportError as exc:
        root.destroy();parser.exit(1,f'Missing recorder dependency: {exc}\nInstall requirements-recorder.txt or use tools/run_debug_recorder.ps1 -InstallDependencies\n')


if __name__=='__main__':main()
