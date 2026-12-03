"""Freeze only the private emulator between policy interactions."""
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
import gymnasium as gym
import psutil


class ProcessClock:
    def __init__(self,config):
        self.closed=False;self.paused=False;self.lock=threading.Lock();self.replies=queue.Queue();self.stop=threading.Event()
        parent=psutil.Process();root=Path(__file__).resolve().parents[2]
        command=[sys.executable,str(root/'tools/project.py'),'tools.process_clock_worker',json.dumps(config),str(os.getpid()),str(parent.create_time())]
        self.worker=subprocess.Popen(command,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,text=True,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
        def read():
            for line in self.worker.stdout:self.replies.put(json.loads(line))
        threading.Thread(target=read,daemon=True).start()
        try:
            if not self.replies.get(timeout=10).get('ready'):raise RuntimeError('Clock watchdog rejected target')
        except BaseException:self.close();raise
        def heartbeat():
            while not self.stop.wait(.25):
                try:self.send('ping',reply=False)
                except (OSError,RuntimeError):return
        self.thread=threading.Thread(target=heartbeat,daemon=True);self.thread.start()

    def send(self,command,reply=True):
        with self.lock:
            if self.worker.poll() is not None:raise RuntimeError('Private emulator clock watchdog exited')
            self.worker.stdin.write(json.dumps({'command':command})+'\n');self.worker.stdin.flush()
            if reply:
                try:result=self.replies.get(timeout=5)
                except queue.Empty:raise RuntimeError('Private emulator clock acknowledgement timed out')
                if not result.get('ok'):raise RuntimeError('Private emulator clock failed')
                self.paused=result['paused']

    def freeze(self):self.send('freeze')
    def resume(self):self.send('resume')
    def close(self):
        if self.closed:return
        self.closed=True;self.stop.set()
        if self.worker.poll() is None:
            try:self.send('close',reply=False)
            except OSError:pass
            try:self.worker.wait(timeout=12)
            except subprocess.TimeoutExpired:raise RuntimeError('Clock watchdog did not release its emulator')
        self.worker.stdin.close();self.worker.stdout.close()


class FrozenBoundaryEnv(gym.Wrapper):
    def __init__(self,env,clock):
        super().__init__(env);self.clock=clock;self.interface=dict(env.interface,interaction_clock='private_process_boundary_v1')

    def reset(self,**kwargs):
        self.clock.resume()
        try:return self.env.reset(**kwargs)
        finally:self.clock.freeze()

    def step(self,action):
        self.clock.resume()
        try:return self.env.step(action)
        finally:self.clock.freeze()

    def synchronize(self):raise RuntimeError('Frozen boundaries must not synchronize through an optimizer gap')

    def close(self):
        try:self.clock.close()
        finally:self.env.close()
