"""Passive recording primitives: one host clock, separate streams, explicit video PTS."""
import ctypes
from ctypes import wintypes
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import subprocess
import threading
import time


def clean(value):
    if isinstance(value, float) and not math.isfinite(value):return None
    if isinstance(value, dict):return {str(k):clean(v) for k,v in value.items()}
    if isinstance(value, (tuple,list)):return [clean(v) for v in value]
    return value


class JsonLines:
    def __init__(self,path):self.file=Path(path).open('w',encoding='utf-8');self.lock=threading.Lock()
    def write(self,row):
        with self.lock:
            self.file.write(json.dumps(clean(row),ensure_ascii=False,allow_nan=False)+'\n');self.file.flush()
    def close(self):self.file.close()


class Timeline:
    def __init__(self,fps,origin_ns=None):
        self.fps=fps;self.origin_ns=time.perf_counter_ns() if origin_ns is None else origin_ns
    def stamp(self,now_ns=None):
        now=time.perf_counter_ns() if now_ns is None else now_ns
        elapsed=now-self.origin_ns
        return dict(t_ns=elapsed,video_time_s=elapsed/1e9,video_frame_interval=elapsed*self.fps//1_000_000_000)
    def pts_ns(self,index):return index*1_000_000_000//self.fps


class WindowsCapture:
    def __init__(self):
        if os.name!='nt':raise RuntimeError('Windows recorder only')
        self.user=ctypes.WinDLL('user32',use_last_error=True)
        self.kernel=ctypes.WinDLL('kernel32',use_last_error=True)
        self.user.GetForegroundWindow.restype=wintypes.HWND
        for name,args,result in [
            ('IsWindow',[wintypes.HWND],wintypes.BOOL),('IsWindowVisible',[wintypes.HWND],wintypes.BOOL),
            ('IsIconic',[wintypes.HWND],wintypes.BOOL),('GetWindowTextLengthW',[wintypes.HWND],ctypes.c_int),
            ('GetWindowTextW',[wintypes.HWND,wintypes.LPWSTR,ctypes.c_int],ctypes.c_int),
            ('GetWindowThreadProcessId',[wintypes.HWND,ctypes.POINTER(wintypes.DWORD)],wintypes.DWORD),
            ('GetClientRect',[wintypes.HWND,ctypes.POINTER(wintypes.RECT)],wintypes.BOOL),
            ('ClientToScreen',[wintypes.HWND,ctypes.POINTER(wintypes.POINT)],wintypes.BOOL)]:
            fn=getattr(self.user,name);fn.argtypes=args;fn.restype=result
        self.kernel.OpenProcess.argtypes=[wintypes.DWORD,wintypes.BOOL,wintypes.DWORD]
        self.kernel.OpenProcess.restype=wintypes.HANDLE
        self.kernel.QueryFullProcessImageNameW.argtypes=[wintypes.HANDLE,wintypes.DWORD,wintypes.LPWSTR,ctypes.POINTER(wintypes.DWORD)]
        self.kernel.CloseHandle.argtypes=[wintypes.HANDLE]
    def windows(self):
        result=[]
        callback_type=ctypes.WINFUNCTYPE(wintypes.BOOL,wintypes.HWND,wintypes.LPARAM)
        @callback_type
        def visit(hwnd,param):
            if not self.user.IsWindowVisible(hwnd):return True
            pid=wintypes.DWORD();self.user.GetWindowThreadProcessId(hwnd,ctypes.byref(pid))
            process=self.kernel.OpenProcess(0x1000,False,pid.value)
            if not process:return True
            try:
                path=ctypes.create_unicode_buffer(32768);length=wintypes.DWORD(len(path))
                if not self.kernel.QueryFullProcessImageNameW(process,0,path,ctypes.byref(length)):return True
                if not Path(path.value).name.lower().startswith('pcsx2'):return True
                title=ctypes.create_unicode_buffer(self.user.GetWindowTextLengthW(hwnd)+1)
                self.user.GetWindowTextW(hwnd,title,len(title))
                region=self.region(hwnd)
                if region['width']>32 and region['height']>32:
                    result.append(dict(hwnd=int(hwnd),title=title.value,pid=pid.value,executable=path.value,region=region))
            except OSError:pass
            finally:self.kernel.CloseHandle(process)
            return True
        self.user.EnumWindows.argtypes=[callback_type,wintypes.LPARAM]
        self.user.EnumWindows(visit,0)
        return result
    def region(self,hwnd):
        if not self.user.IsWindow(hwnd):raise OSError('Selected PCSX2 window closed')
        if self.user.IsIconic(hwnd):raise OSError('PCSX2 minimized; keep the game window visible')
        rect=wintypes.RECT();point=wintypes.POINT()
        if not self.user.GetClientRect(hwnd,ctypes.byref(rect)) or not self.user.ClientToScreen(hwnd,ctypes.byref(point)):
            raise OSError('Cannot locate PCSX2 client area')
        return dict(left=point.x,top=point.y,width=rect.right,height=rect.bottom)
    def foreground(self):return int(self.user.GetForegroundWindow() or 0)


class DualSense:
    """SDL joystick channels and event queue; no synthetic inputs or effects."""
    def __init__(self):
        os.environ['SDL_JOYSTICK_ALLOW_BACKGROUND_EVENTS']='1'
        os.environ['PYGAME_HIDE_SUPPORT_PROMPT']='1'
        import pygame
        from pygame._sdl2 import controller
        self.pg=pygame;pygame.display.init();pygame.joystick.init()
        self.controller_api=controller;controller.init()
        self.device=None;self.standard=None
    def devices(self):
        self.pg.event.pump()
        return [dict(index=i,name=self.pg.joystick.Joystick(i).get_name()) for i in range(self.pg.joystick.get_count())]
    def select(self,index):
        self.device=self.pg.joystick.Joystick(index);self.device.init()
        if self.standard:self.standard.quit()
        self.standard=(self.controller_api.Controller.from_joystick(self.device)
                       if self.controller_api.is_controller(index) else None)
        return dict(index=index,name=self.device.get_name(),guid=self.device.get_guid(),
                    instance_id=self.device.get_instance_id(),axes=self.device.get_numaxes(),
                    buttons=self.device.get_numbuttons(),hats=self.device.get_numhats(),
                    sdl_mapping=self.standard.get_mapping() if self.standard else None,
                    sdl_version=self.pg.get_sdl_version(),
                    mapping='Raw SDL indices plus SDL standardized channels where supported; PCSX2 bindings not assumed')
    def poll(self):
        events=self.pg.event.get()
        if self.device is None:raise RuntimeError('Select controller first')
        ident=self.device.get_instance_id()
        relevant=[]
        for event in events:
            event_id=event.dict.get('instance_id',event.dict.get('which'))
            if event.type in (self.pg.JOYDEVICEREMOVED,self.pg.CONTROLLERDEVICEREMOVED) and event_id==ident:
                raise RuntimeError('Controller disconnected; recording stopped')
            if event_id==ident:
                relevant.append(dict(type=self.pg.event.event_name(event.type),data=event.dict))
        standard=None
        if self.standard:
            standard=dict(axes={name:self.standard.get_axis(getattr(self.pg,name))
                for name in dir(self.pg) if name.startswith('CONTROLLER_AXIS_') and name not in ('CONTROLLER_AXIS_MAX','CONTROLLER_AXIS_INVALID')},
                buttons={name:bool(self.standard.get_button(getattr(self.pg,name)))
                for name in dir(self.pg) if name.startswith('CONTROLLER_BUTTON_') and name not in ('CONTROLLER_BUTTON_MAX','CONTROLLER_BUTTON_INVALID')})
        return dict(axes=[self.device.get_axis(i) for i in range(self.device.get_numaxes())],
                    buttons=[self.device.get_button(i) for i in range(self.device.get_numbuttons())],
                    hats=[self.device.get_hat(i) for i in range(self.device.get_numhats())],events=relevant,standard=standard)
    def close(self):self.controller_api.quit();self.pg.joystick.quit();self.pg.display.quit()


class Recording:
    def __init__(self,folder,fps,window,controller,settings):
        self.folder=Path(folder);self.folder.mkdir(parents=True,exist_ok=False)
        self.clock=Timeline(fps);self.fps=fps;self.window=window
        self.inputs=JsonLines(self.folder/'inputs.jsonl');self.states=JsonLines(self.folder/'states.jsonl')
        self.frames=JsonLines(self.folder/'frames.jsonl')
        self.stop_event=threading.Event();self.error=None;self.frame_count=0;self.state_count=0
        self.metadata=dict(schema_version=1,started_utc=datetime.now(timezone.utc).isoformat(),
            clock='time.perf_counter_ns',origin_ns=self.clock.origin_ns,fps=fps,
            video='pcsx2.mp4',inputs='inputs.jsonl',states='states.jsonl',frame_index='frames.jsonl',
            window=window,controller=controller,settings=settings,status='recording',
            limitations=['Host timestamps, not emulated frame/input-consumption timestamps.',
                'Video PTS=index/fps. Each frame records its actual host capture interval separately.',
                'Memory is sequentially sampled; read intervals are retained, not atomic.',
                'Controller events are timestamped on receipt; raw channels need binding calibration.',
                'Desktop client-area capture: keep PCSX2 visible and unobscured. No audio.',
                'SDL-exposed buttons/sticks/triggers/dpad and touch events are retained; gyro and keyboard are not recorded.',
                'Physical SDL input is not proof of PCSX2 consuming that input; save your emulator bindings separately.'])
        self.save_metadata()
    def save_metadata(self):
        (self.folder/'session.json').write_text(json.dumps(clean(self.metadata),indent=2)+'\n',encoding='utf-8')
    def start_video(self,capture):
        self.thread=threading.Thread(target=self.video,args=(capture,),daemon=True);self.thread.start()
    def video(self,capture):
        process=None;log=None
        try:
            import mss
            import imageio_ffmpeg
            from PIL import Image
            region=capture.region(self.window['hwnd'])
            width=region['width']-region['width']%2;height=region['height']-region['height']%2
            if width<2 or height<2:raise RuntimeError('Invalid capture size')
            self.metadata['video_size']=[width,height]
            log=(self.folder/'encoder.log').open('wb')
            command=[imageio_ffmpeg.get_ffmpeg_exe(),'-hide_banner','-loglevel','warning','-y',
                '-f','rawvideo','-pixel_format','rgb24','-video_size',f'{width}x{height}',
                '-framerate',str(self.fps),'-i','pipe:0','-an','-c:v','libx264',
                '-preset','ultrafast','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(self.folder/'pcsx2.mp4')]
            process=subprocess.Popen(command,stdin=subprocess.PIPE,stdout=subprocess.DEVNULL,stderr=log,
                creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            index=0;previous=None;previous_interval=None
            with mss.mss() as screen:
                while not self.stop_event.is_set():
                    due=self.clock.origin_ns+self.clock.pts_ns(index)
                    if self.stop_event.wait(max(0,(due-time.perf_counter_ns())/1e9)):break
                    region=capture.region(self.window['hwnd'])
                    start=time.perf_counter_ns();foreground=capture.foreground()
                    duplicate=foreground!=self.window['hwnd']
                    if not duplicate:
                        shot=screen.grab(region)
                        foreground=capture.foreground()
                        duplicate=foreground!=self.window['hwnd']
                    end=time.perf_counter_ns()
                    if duplicate:
                        data=previous if previous is not None else bytes(width*height*3)
                        interval=previous_interval or (start,end)
                    else:
                        data=Image.frombytes('RGB',shot.size,shot.rgb)
                        if data.size!=(width,height):data=data.resize((width,height))
                        data=data.tobytes();interval=(start,end)
                    target=max(index,(start-self.clock.origin_ns)*self.fps//1_000_000_000)
                    while index<target:
                        self.write_frame(process,index,previous or data,previous_interval or (start,end),True,capture.foreground())
                        index+=1
                    self.write_frame(process,index,data,interval,duplicate,foreground)
                    previous=data;previous_interval=interval;index+=1

                target=self.clock.stamp()['video_frame_interval']
                while previous is not None and index<=target:
                    self.write_frame(process,index,previous,previous_interval,True,capture.foreground());index+=1
        except Exception as exc:
            self.error=f'{type(exc).__name__}: {exc}';self.stop_event.set()
        finally:
            if process:
                try:
                    if process.stdin:process.stdin.close()
                    process.wait(timeout=30)
                    if process.returncode and not self.error:self.error=f'Video encoder failed ({process.returncode}); see encoder.log'
                except (OSError,subprocess.TimeoutExpired) as exc:
                    process.kill();process.wait();self.error=f'Encoder finalization failed: {exc}'
            if log:log.close()
    def write_frame(self,process,index,data,interval,duplicate,foreground):
        process.stdin.write(data)
        self.frames.write(dict(frame=index,pts_ns=self.clock.pts_ns(index),pts_s=index/self.fps,
            capture_start_ns=interval[0]-self.clock.origin_ns,capture_end_ns=interval[1]-self.clock.origin_ns,
            repeated=duplicate,foreground_hwnd=foreground,pcsx2_foreground=foreground==self.window['hwnd']))
        self.frame_count=index+1
    def input(self,values,start_ns,end_ns):
        self.inputs.write(dict(kind='controller_sample',**self.clock.stamp((start_ns+end_ns)//2),
            poll_start_ns=start_ns-self.clock.origin_ns,poll_end_ns=end_ns-self.clock.origin_ns,**values))
    def state(self,view,tables,read_start_ns,read_end_ns):
        self.state_count+=1
        self.states.write(dict(kind='dashboard_state',sequence=self.state_count,
            **self.clock.stamp((read_start_ns+read_end_ns)//2),
            read_start_ns=read_start_ns-self.clock.origin_ns,read_end_ns=read_end_ns-self.clock.origin_ns,
            displayed_at_ns=time.perf_counter_ns()-self.clock.origin_ns,tables=tables,decoded=view))
    def close(self):
        self.stop_event.set()
        if hasattr(self,'thread'):self.thread.join(timeout=35)
        if hasattr(self,'thread') and self.thread.is_alive():
            raise RuntimeError('Video thread still finalizing; do not close its output streams')
        self.inputs.close();self.states.close();self.frames.close()
        self.metadata.update(status='failed' if self.error else 'complete',error=self.error,
            ended_utc=datetime.now(timezone.utc).isoformat(),frames=self.frame_count,states=self.state_count,
            video_duration_s=self.frame_count/self.fps)
        self.save_metadata()


def save_map(canvas,path):
    """Rasterize already-drawn Tk map objects; does not screenshot other windows."""
    from PIL import Image,ImageDraw,ImageFont
    image=Image.new('RGB',(max(1,canvas.winfo_width()),max(1,canvas.winfo_height())),canvas.cget('background'))
    draw=ImageDraw.Draw(image)
    font_path=Path(os.environ.get('WINDIR','C:/Windows'))/'Fonts/segoeui.ttf'
    font=ImageFont.truetype(str(font_path),12) if font_path.exists() else ImageFont.load_default()
    for item in canvas.find_all():
        kind=canvas.type(item);xy=canvas.coords(item)
        fill=canvas.itemcget(item,'fill') or None
        if kind in ('polygon','oval','rectangle'):
            outline=canvas.itemcget(item,'outline') or None;width=max(1,round(float(canvas.itemcget(item,'width'))))
            if kind=='polygon':
                pts=list(zip(xy[::2],xy[1::2]));draw.polygon(pts,fill=fill)
                if outline:draw.line(pts+[pts[0]],fill=outline,width=width)
            elif kind=='oval':draw.ellipse(xy,fill=fill,outline=outline,width=width)
            else:draw.rectangle(xy,fill=fill,outline=outline,width=width)
        elif kind=='line':draw.line(list(zip(xy[::2],xy[1::2])),fill=fill,width=max(1,round(float(canvas.itemcget(item,'width')))))
        elif kind=='text':
            anchor=canvas.itemcget(item,'anchor');mapping={'nw':'lt','n':'mt','ne':'rt','w':'lm','center':'mm','e':'rm','sw':'lb','s':'mb','se':'rb'}
            draw.text(xy,text=canvas.itemcget(item,'text'),fill=fill,font=font,anchor=mapping.get(anchor,'lt'))
    image.save(path)
