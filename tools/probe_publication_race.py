"""Exercise a torn private-input publication without creating a system controller."""
import argparse
import ctypes
import hashlib
import json
import mmap
import os
from pathlib import Path
import struct
import threading
import time
import uuid


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    name='Local\\PCSX_RL_'+uuid.uuid4().hex;os.environ['PCSX_RL_LOCAL_PAD']=name
    memory=mmap.mmap(-1,96,tagname=name)
    tick=ctypes.windll.kernel32.GetTickCount64;tick.restype=ctypes.c_ulonglong
    path=Path('derived/pcsx2_input_isolated/xinput1_3.dll').resolve();dll=ctypes.WinDLL(str(path))
    class State(ctypes.Structure):_fields_=[('packet',ctypes.c_uint32),('buttons',ctypes.c_uint16),('rest',ctypes.c_ubyte*10)]
    struct.pack_into('<IIQIHH',memory,0,2,0xC0DEC0DE,tick(),1,4096,0)
    state=State();dll.XInputGetState(0,ctypes.byref(state));first=state.buttons
    struct.pack_into('<I',memory,0,3)
    def complete():
        time.sleep(.01);struct.pack_into('<I',memory,0,4)
    writer=threading.Thread(target=complete);writer.start();started=time.monotonic()
    dll.XInputGetState(0,ctypes.byref(state));unstable=state.buttons;wait=time.monotonic()-started;writer.join()
    struct.pack_into('<I',memory,0,5)
    started=time.monotonic();dll.XInputGetState(0,ctypes.byref(state));stalled=state.buttons;stall_wait=time.monotonic()-started
    stall_fault=bool(struct.unpack_from('<I',memory,60)[0]&4)
    struct.pack_into('<I',memory,16,2);struct.pack_into('<H',memory,20,0);struct.pack_into('<I',memory,0,4)
    dll.XInputGetState(0,ctypes.byref(state));released=state.buttons
    result=dict(game_running=False,system_controller_created=False,adapter_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        initial_buttons=first,during_unstable_publication=unstable,after_explicit_release=released,
        publication_wait_seconds=wait,stalled_writer_returns_neutral=stalled==0,
        stalled_writer_reports_fault=stall_fault,stall_wait_seconds=stall_wait,
        neutral_glitch=first==4096 and unstable==0,held_state_preserved=first==unstable==4096,explicit_release_works=released==0)
    (args.output/'result.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))


if __name__=='__main__':main()
