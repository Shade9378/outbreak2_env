"""Process-local pad transport; no system device or desktop input is created."""
import ctypes
from enum import IntEnum
import mmap
import re
import struct
import threading
import time
from types import SimpleNamespace
from src.environment.pcsx2_backend import XboxController


class Buttons(IntEnum):
    XUSB_GAMEPAD_DPAD_UP=1
    XUSB_GAMEPAD_DPAD_DOWN=2
    XUSB_GAMEPAD_DPAD_LEFT=4
    XUSB_GAMEPAD_DPAD_RIGHT=8
    XUSB_GAMEPAD_START=16
    XUSB_GAMEPAD_BACK=32
    XUSB_GAMEPAD_LEFT_SHOULDER=256
    XUSB_GAMEPAD_RIGHT_SHOULDER=512
    XUSB_GAMEPAD_A=4096
    XUSB_GAMEPAD_B=8192
    XUSB_GAMEPAD_X=16384
    XUSB_GAMEPAD_Y=32768


class LocalController(XboxController):
    def __init__(self,config):
        name=config['name'];self.consumer_pid=int(config['consumer_pid'])
        if not re.fullmatch(r'Local\\PCSX_RL_[0-9a-f]{32}',name) or self.consumer_pid<=0:
            raise ValueError('Invalid private input channel')
        self.vg=SimpleNamespace(XUSB_BUTTON=Buttons);self.user_index=0;self.pad=self
        self.lock=threading.RLock();self.stopped=threading.Event()
        self.tick=ctypes.windll.kernel32.GetTickCount64;self.tick.restype=ctypes.c_ulonglong
        self.memory=mmap.mmap(-1,96,tagname=name)
        self.batch_memory=mmap.mmap(-1,4096,tagname=name+'_Batch')
        self.duration=0;self.duration_flags=0;self.boundary=False
        self.sequence=0;self.packet=0;self.reset();self.update()
        self.thread=threading.Thread(target=self._heartbeat,daemon=True);self.thread.start()
        try:
            deadline=time.monotonic()+10
            while time.monotonic()<deadline:
                if struct.unpack_from('<I',self.memory,36)[0]==self.consumer_pid:return
                time.sleep(.01)
            raise RuntimeError('Private PCSX2 input adapter did not acknowledge its channel')
        except BaseException:self.close();raise

    def reset(self):self.buttons=0;self.lt=0;self.rt=0;self.lx=0;self.ly=0
    def press_button(self,button):self.buttons|=int(button)
    def left_trigger(self,value):self.lt=value
    def right_trigger(self,value):self.rt=value
    def left_joystick_float(self,x_value_float,y_value_float):
        self.lx=round(max(-1,min(1,x_value_float))*32767)
        self.ly=round(max(-1,min(1,y_value_float))*32767)
    def update(self):
        with self.lock:
            self.packet=(self.packet+1)&0xffffffff
            self.report=(self.buttons|getattr(self,'pending_buttons',0),self.lt,self.rt,self.lx,self.ly,0,0)
            self.timed_report=(3 if self.boundary else 2,self.duration,self.duration_flags|(4 if self.boundary else 0))
            self._publish()
    def _publish(self):
        self.sequence=(self.sequence+2)&0xfffffffe
        struct.pack_into('<I',self.memory,0,self.sequence|1)
        struct.pack_into('<IQIHBBhhhh',self.memory,4,0xC0DEC0DE,self.tick(),self.packet,*self.report)
        struct.pack_into('<III',self.memory,40,*self.timed_report)
        struct.pack_into('<I',self.memory,0,self.sequence)
    def arm_duration(self,updates,ui_clock=False):
        if not isinstance(updates,int) or not 1<=updates<=120:raise ValueError('Native hold must be 1..120 units')
        if self.boundary:self.boundary_wait()
        if struct.unpack_from('<I',self.memory,88)[0] not in (0x54494D32,0x54494D33):
            raise RuntimeError('Private adapter cannot read the native game clock')
        self.duration=updates;self.duration_flags=1|(2 if ui_clock else 0)
    def boundary_wait(self,timeout=3):
        deadline=time.monotonic()+timeout
        while time.monotonic()<deadline:
            timing=self.timing(self.packet)
            if timing and timing['status']&4:raise RuntimeError('Native boundary watchdog/clock failed')
            if timing and timing['status']&16:return timing
            time.sleep(.001)
        raise TimeoutError(f'Native input-poll boundary did not stop: {self.timing(self.packet)}')
    def set_boundary(self,enabled):
        if enabled and struct.unpack_from('<I',self.memory,88)[0]!=0x54494D33:
            raise RuntimeError('Native input-poll boundary adapter required')
        self.boundary=enabled;self.cancel_duration();self.reset();self.update()
        if enabled:return self.boundary_wait()
    def yield_boundary(self):
        if not self.boundary:raise RuntimeError('Load-state yield requires an armed boundary')
        self.duration=0;self.duration_flags=8;self.reset();self.update()
        return self.boundary_wait()
    def cancel_duration(self):self.duration=0;self.duration_flags=0
    def execute_batch(self,phases,fields,timeout=5):
        from src.environment.actions import apply
        from src.environment.pcsx2_backend import FORMATS
        if not self.boundary or not 1<=len(phases)<=4 or not 1<=len(fields)<=128:raise ValueError('Invalid native batch bounds')
        self.boundary_wait();reports=[]
        cache=getattr(self,'_batch_reports',{});self._batch_reports=cache
        for phase in phases:
            if phase.get('extra') or not 1<=phase['updates']<=120:raise ValueError('Native movement batches require bounded plain phases')
            key=tuple(phase['action']);report=cache.get(key)
            if report is None:
                builder=LocalController.__new__(LocalController);builder.vg=self.vg;builder.pad=builder;builder.update=lambda:None;builder.reset()
                apply(builder,phase['action'],'tank')
                report=(builder.buttons,builder.lt,builder.rt,builder.lx,builder.ly,0,0);cache[key]=report
            reports.append(report)
        field_key=tuple((f.name,f.address,f.kind) for f in fields)
        if getattr(self,'_batch_field_key',None)!=field_key:
            self._batch_field_key=field_key
            self._batch_field_bytes=b''.join(struct.pack('<II',f.address,struct.calcsize(FORMATS[f.kind][1])) for f in fields)
            self._batch_names=[f.name for f in fields]
            self._batch_decoder=struct.Struct('<'+''.join(FORMATS[f.kind][1]+('x'*(4-struct.calcsize(FORMATS[f.kind][1]))) for f in fields))
        packet=(self.packet+1)&0xffffffff
        with self.lock:
            struct.pack_into('<I',self.batch_memory,0,1)
            struct.pack_into('<IIII',self.batch_memory,4,0x42544348,packet,len(phases),len(fields))
            for i,(phase,report) in enumerate(zip(phases,reports)):
                struct.pack_into('<IHBBhhhhI',self.batch_memory,32+20*i,packet,*report,phase['updates'])
            self.batch_memory[112:112+len(self._batch_field_bytes)]=self._batch_field_bytes
            struct.pack_into('<I',self.batch_memory,0,2)
            self.report=reports[0];self.duration=phases[0]['updates'];self.duration_flags=1|16
            self.packet=packet;self.timed_report=(3,self.duration,1|4|16);self._publish()
        deadline=time.monotonic()+timeout
        while time.monotonic()<deadline:
            timing=self.timing(packet)
            if timing and timing['status']&4:raise RuntimeError('Native batch clock/publication fault')
            if timing and timing['status']&16:
                sequence=struct.unpack_from('<I',self.batch_memory,20)[0]
                if sequence&1:continue
                completed,reason=struct.unpack_from('<II',self.batch_memory,24)
                if completed>len(phases) or reason not in (0,1):raise RuntimeError('Invalid native batch acknowledgement')
                results=[]
                for i in range(completed):
                    offset=1136+536*i;start,end,start_ui,end_ui,status,guard=struct.unpack_from('<ffIIII',self.batch_memory,offset)
                    values=dict(zip(self._batch_names,self._batch_decoder.unpack_from(self.batch_memory,offset+24)))
                    results.append(dict(values=values,guard=guard,timing=dict(start_game=start,end_game=end,start_ui=start_ui,end_ui=end_ui,status=status&255,publication_misses=status>>8)))
                if sequence==struct.unpack_from('<I',self.batch_memory,20)[0]:
                    self.last_batch_reason=reason;return results
            time.sleep(.001)
        raise TimeoutError(f'Native batched action exceeded its wall budget: packet={packet}, timing={self.timing(packet)}, receipt={struct.unpack_from("<III",self.batch_memory,20)}')
    def timing(self,packet):
        for _ in range(5):
            before=struct.unpack_from('<I',self.memory,52)[0]
            if before&1:continue
            values=struct.unpack_from('<IIffIIfI',self.memory,56)
            misses=struct.unpack_from('<I',self.memory,92)[0]>>8
            after=struct.unpack_from('<I',self.memory,52)[0]
            if before!=after or values[0]!=packet:continue
            return dict(packet=values[0],status=values[1],start_game=values[2],end_game=values[3],
                start_ui=values[4],end_ui=values[5],now_game=values[6],now_ui=values[7],publication_misses=misses)
        return None
    def _heartbeat(self):
        while not self.stopped.wait(.05):
            with self.lock:self._publish()
    def close(self):
        if getattr(self,'memory',None) is None:return
        self.stopped.set()
        if getattr(self,'thread',None):self.thread.join(timeout=1)
        self.boundary=False;self.cancel_duration();self.reset();self.update()
        with self.lock:struct.pack_into('<Q',self.memory,8,0)
        self.memory.close();self.memory=None;self.pad=None
        if getattr(self,'batch_memory',None) is not None:self.batch_memory.close();self.batch_memory=None
