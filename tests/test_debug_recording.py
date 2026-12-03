"""Recorder timing, video, map and stream tests; no live capture or controller inputs."""
import io
import json
import re
import subprocess
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
if (ROOT/'.recorder_deps').exists():sys.path.insert(0,str(ROOT/'.recorder_deps'))
from debug_recording import Timeline,Recording,save_map


class RecorderTests(unittest.TestCase):
    def test_capture_never_grabs_unfocused_window_or_saves_focus_race(self):
        import mss
        for focus_race in (False,True):
            calls=[]
            class Screen:
                def __enter__(self):return self
                def __exit__(self,*args):pass
                def grab(self,region):
                    calls.append('grab')
                    return type('Shot',(),{'size':(32,24),'rgb':bytes([255])*32*24*3})()
            class Capture:
                def region(self,hwnd):return dict(left=0,top=0,width=32,height=24)
                def foreground(self):return 7 if focus_race and not calls else 8
            with tempfile.TemporaryDirectory(dir=ROOT/'derived') as folder:
                rec=Recording(Path(folder)/'session',30,{'hwnd':7},{'name':'fake'},{})
                with patch.object(mss,'mss',Screen):
                    rec.start_video(Capture())
                    deadline=time.monotonic()+10
                    while rec.frame_count<3 and rec.error is None and time.monotonic()<deadline:time.sleep(.02)
                    rec.close()
                self.assertIsNone(rec.error)
                self.assertEqual(len(calls),int(focus_race))
                frames=[json.loads(line) for line in (rec.folder/'frames.jsonl').read_text().splitlines()]
                self.assertTrue(frames)
                self.assertTrue(all(f['repeated'] and not f['pcsx2_foreground'] for f in frames))
                import imageio_ffmpeg
                reader=imageio_ffmpeg.read_frames(str(rec.folder/'pcsx2.mp4'));next(reader)
                self.assertTrue(all(not any(frame) for frame in reader))

    def test_recorder_exports_full_dashboard_and_initial_map_visit(self):
        import argparse,tkinter as tk
        import record_demonstration as ui
        class Controller:
            pg=type('Events',(),{'event':type('Pump',(),{'pump':staticmethod(lambda:None)})()})()
            def devices(self):return []
        class Capture:
            def windows(self):return []
        root=tk.Tk();root.withdraw()
        try:
            with tempfile.TemporaryDirectory(dir=ROOT/'derived') as folder,patch.object(ui,'DualSense',Controller),patch.object(ui,'WindowsCapture',Capture):
                args=argparse.Namespace(port=28011,hz=5,player=1,difficulty='EASY',item_count=1,
                    enemy_bases=[],virus_max=None,input_hz=120,fps=30,scenario=ui.dashboard.MAP,output=Path(folder))
                room={'geometry':{'ground_candidate':{'triangles':[{'vertices':[[0,0,0],[100,0,0],[0,0,100]]}]},
                                  'wall_candidate':{'triangles':[]}},'doors':[]}
                app=ui.RecorderDashboard(root,{'rooms':{'0400100':room}},ui.dashboard.load_catalog(),args)
                root.geometry('1400x900+10000+10000');root.deiconify();root.update()
                rec=Recording(Path(folder)/'session',30,{'hwnd':7},{'name':'fake'},{})
                app.recording=rec
                origin=rec.clock.origin_ns
                app.sample=dict(position_a=10.,position_b=10.,character=5,health=100,virus=1,
                    resource_scenario=40,resource_scenario_start=40,resource_room=1,resource_room_start=1,
                    resource_variant=0,resource_variant_start=0,difficulty_raw=0,difficulty_start=0,
                    action_category=2,action_category_start=2,action_id=1,action_id_start=1,
                    action_phase=1,action_phase_start=1,player_allocated=1,player_allocated_start=1,
                    _read_started_ns=origin+1,_read_finished_ns=origin+10)
                app.refresh()
                app.sample['_read_finished_ns']=origin+20;app.refresh()
                app.recording=None;rec.close()
                states=[json.loads(line) for line in (rec.folder/'states.jsonl').read_text().splitlines()]
                self.assertEqual(len(states),2)
                self.assertEqual(set(states[0]['tables']),set(app.tables))
                self.assertIn('USER-OBSERVED',next(r[1] for r in states[0]['tables']['Player']['rows'] if r[0]=='Current action'))
                self.assertEqual(states[0]['decoded']['sample']['health'],100)
                self.assertEqual(len(list((rec.folder/'maps').glob('*.png'))),1)
                map_info=json.loads(next((rec.folder/'maps').glob('*.json')).read_text())
                self.assertEqual(map_info['state_sequence'],1)
                self.assertEqual(map_info['room'],'0400100')
        finally:root.destroy()

    def test_shared_clock_exact_cfr_intervals(self):
        timeline=Timeline(30,origin_ns=10_000)
        self.assertEqual(timeline.stamp(10_000)['t_ns'],0)
        self.assertEqual(timeline.stamp(1_000_010_000)['video_frame_interval'],30)
        self.assertEqual(timeline.pts_ns(30),1_000_000_000)
        self.assertEqual(timeline.pts_ns(1),33_333_333)

    def test_separate_streams_preserve_intervals_and_repeated_frames(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'derived') as folder:
            rec=Recording(Path(folder)/'session',30,{'hwnd':7},{'name':'fake'},{})
            origin=rec.clock.origin_ns
            rec.input(dict(buttons=[1,0],axes=[.5]),origin+10,origin+30)
            rec.state({'sample':{'health':100,'bad':float('nan')}},{'Player':{'rows':[['Health','100']]}},origin+40,origin+80)
            fake=type('Encoder',(),{'stdin':io.BytesIO()})()
            rec.write_frame(fake,0,b'abc',(origin,origin+100),False,7)
            rec.write_frame(fake,1,b'abc',(origin,origin+100),True,8)
            rec.close()
            inputs=json.loads((rec.folder/'inputs.jsonl').read_text())
            states=json.loads((rec.folder/'states.jsonl').read_text())
            frames=[json.loads(line) for line in (rec.folder/'frames.jsonl').read_text().splitlines()]
            self.assertEqual(inputs['t_ns'],20)
            self.assertEqual(states['t_ns'],60)
            self.assertEqual(states['decoded']['sample']['bad'],None)
            self.assertTrue(frames[1]['repeated'])
            self.assertEqual(frames[1]['pts_ns'],33_333_333)
            self.assertFalse(frames[1]['pcsx2_foreground'])
            self.assertEqual(json.loads((rec.folder/'session.json').read_text())['frames'],2)

    def test_synthetic_video_has_same_frame_count_as_timestamp_index(self):
        import imageio_ffmpeg,mss
        from PIL import Image
        class Screen:
            def __enter__(self):return self
            def __exit__(self,*args):pass
            def grab(self,region):
                return type('Shot',(),{'size':(32,24),'rgb':bytes([20,100,200])*32*24})()
        class Capture:
            def region(self,hwnd):return dict(left=0,top=0,width=32,height=24)
            def foreground(self):return 7
        with tempfile.TemporaryDirectory(dir=ROOT/'derived') as folder:
            rec=Recording(Path(folder)/'session',30,{'hwnd':7},{'name':'fake'},{})
            with patch.object(mss,'mss',Screen):
                rec.start_video(Capture())
                deadline=time.monotonic()+10
                while rec.frame_count<4 and rec.error is None and time.monotonic()<deadline:time.sleep(.02)
                rec.close()
            self.assertIsNone(rec.error)
            self.assertGreaterEqual(rec.frame_count,4)
            reader=imageio_ffmpeg.read_frames(str(rec.folder/'pcsx2.mp4'))
            metadata=next(reader);count=sum(1 for _ in reader)
            self.assertEqual(count,rec.frame_count)
            self.assertEqual(metadata['size'],(32,24))
            frames=[json.loads(line) for line in (rec.folder/'frames.jsonl').read_text().splitlines()]
            self.assertEqual([f['frame'] for f in frames],list(range(count)))
            self.assertEqual([f['pts_ns'] for f in frames],[rec.clock.pts_ns(i) for i in range(count)])
            result=subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),'-hide_banner','-i',str(rec.folder/'pcsx2.mp4'),
                '-vf','showinfo','-an','-f','null','-'],capture_output=True,text=True,check=True,
                creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            actual_pts=[float(value) for value in re.findall(r'pts_time:([0-9.]+)',result.stderr)]
            self.assertEqual(len(actual_pts),count)
            for i,pts in enumerate(actual_pts):self.assertAlmostEqual(pts,i/30,places=5)

    def test_map_export_renders_marker_without_desktop_screenshot(self):
        import tkinter as tk
        from PIL import Image
        root=tk.Tk();root.withdraw()
        try:
            canvas=tk.Canvas(root,width=100,height=100,background='#000000');canvas.pack()
            root.geometry('120x120+10000+10000');root.deiconify();root.update()
            canvas.create_polygon(10,10,40,10,40,40,fill='#22d3ee')
            canvas.create_text(50,50,text='Room0400100',fill='#ffffff',anchor='nw')
            with tempfile.TemporaryDirectory(dir=ROOT/'derived') as folder:
                path=Path(folder)/'map.png';save_map(canvas,path)
                with Image.open(path) as image:self.assertEqual(image.getpixel((35,20)),(34,211,238))
        finally:root.destroy()


if __name__=='__main__':unittest.main()
