"""Watchdog that resumes an owned emulator if its trainer disappears."""
import json
from pathlib import Path
import queue
import sys
import threading
import time
import psutil


def run(config,parent_pid,parent_created):
    target=psutil.Process(config['pid']);parent=psutil.Process(parent_pid)
    if target.create_time()!=config['created'] or parent.create_time()!=parent_created:raise RuntimeError('Process identity changed')
    root=(Path(__file__).resolve().parents[1]/'derived/pcsx2_input_isolated').resolve()
    if Path(target.exe()).resolve()!=Path(config['executable']).resolve() or not Path(target.exe()).resolve().is_relative_to(root):
        raise RuntimeError('Clock may control only the private emulator copy')
    commands=queue.Queue();paused=False;last=time.monotonic()
    def read():
        for line in sys.stdin:commands.put(json.loads(line))
        commands.put({'command':'close'})
    threading.Thread(target=read,daemon=True).start()
    print(json.dumps({'ready':True}),flush=True)
    try:
        while True:
            if not parent.is_running() or not target.is_running():break
            if time.monotonic()-last>10:break
            try:message=commands.get(timeout=.1)
            except queue.Empty:continue
            command=message['command'];last=time.monotonic()
            if command=='ping':continue
            if command=='close':break
            if command=='freeze' and not paused:target.suspend();paused=True
            elif command=='resume' and paused:target.resume();paused=False
            elif command not in ('freeze','resume'):raise ValueError('Unknown clock command')
            print(json.dumps({'ok':True,'paused':paused}),flush=True)
    finally:
        if paused and target.is_running():target.resume()


if __name__=='__main__':run(json.loads(sys.argv[1]),int(sys.argv[2]),float(sys.argv[3]))
