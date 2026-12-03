"""Read-only PINE logger for one manual Outbreak File #2 door experiment.

No game inputs, memory writes, save/load-state operations or memory scans.
Wire protocol source: https://github.com/PCSX2/pcsx2/blob/master/pcsx2/PINE.cpp
Requires only Python 3's standard library. Windows PINE default slot: 28011.
"""
import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import socket
import struct
import time

ROOT = Path(__file__).resolve().parents[1]

FIELDS = [
    ('position_a', 2, 0x004C5E48, 'f'),
    ('position_b', 2, 0x004C5E50, 'f'),
    ('health_raw', 1, 0x004C6350, 'H'),
    ('door1_state_raw', 0, 0x004C38C4, 'B'),
    ('door1_lock_raw', 0, 0x004DA318, 'B'),
    ('door2_lock_raw', 0, 0x004DA30C, 'B'),
    ('door3_lock_raw_unverified', 0, 0x004DA324, 'B'),
]

class ReadOnlyPine:
    def __init__(self, port):
        self.sock = socket.create_connection(('127.0.0.1', port), timeout=3)
        self.sock.settimeout(3)

    def receive(self, count):
        chunks = []
        while count:
            b = self.sock.recv(count)
            if not b: raise ConnectionError('PCSX2 closed the connection')
            chunks.append(b)
            count -= len(b)
        return b''.join(chunks)

    def request(self, commands):

        body = bytearray()
        for op, address in commands:
            if op not in (0, 1, 2, 8, 11, 12, 15):
                raise ValueError('Non-read-only PINE command refused')
            body.append(op)
            if op in (0, 1, 2):
                if address is None or not 0 <= address < 0x02000000:
                    raise ValueError('Address outside bounded EE RAM')
                body.extend(struct.pack('<I', address))
        self.sock.sendall(struct.pack('<I', len(body)+4)+body)
        length = struct.unpack('<I', self.receive(4))[0]
        if not 5 <= length <= 65536: raise ValueError('Invalid PINE response size')
        response = self.receive(length-4)
        if response[0] != 0:
            raise RuntimeError('PINE rejected the request; ensure a game is loaded')
        return response[1:]

    def string(self, opcode):
        b = self.request([(opcode, None)])
        n = struct.unpack_from('<I', b)[0]
        if n+4 != len(b): raise ValueError('Malformed PINE string response')
        return b[4:].rstrip(b'\0').decode('utf-8', errors='replace')

    def status(self):
        return struct.unpack('<I', self.request([(15, None)]))[0]

    def snapshot(self, fields):
        b = self.request([(15, None)] + [(op, addr) for _,op,addr,_ in fields])
        row = {'emulator_status_raw': struct.unpack_from('<I', b)[0]}
        pos = 4
        for name, _, _, fmt in fields:
            v = struct.unpack_from('<'+fmt, b, pos)[0]
            pos += struct.calcsize('<'+fmt)
            row[name] = v if not isinstance(v, float) or math.isfinite(v) else None
        if pos != len(b): raise ValueError('Unexpected snapshot payload length')
        return row

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--port', type=int, default=28011)
    ap.add_argument('--seconds', type=float, default=120)
    ap.add_argument('--hz', type=float, default=10)
    ap.add_argument('--probe', action='store_true', help='Read version, status and game ID only; save nothing')
    ap.add_argument('--room-address', type=lambda s:int(s,0), help='Optional independently known EE room-ID address; no searching')
    ap.add_argument('--room-width', type=int, choices=(1,2,4), default=2)
    args = ap.parse_args()
    if not 1 <= args.seconds <= 300 or not 1 <= args.hz <= 20:
        ap.error('Bounded capture requires 1–300 seconds and 1–20 Hz')
    fields = list(FIELDS)
    if args.room_address is not None:
        op,fmt = {1:(0,'B'),2:(1,'H'),4:(2,'I')}[args.room_width]
        fields.append(('room_id_raw_user_supplied',op,args.room_address,fmt))
    pine = None
    try:
        pine = ReadOnlyPine(args.port)
        version = pine.string(8)
        status = pine.status()
        print('Connected:',version,'status:',{0:'running',1:'paused',2:'shutdown'}.get(status,status), flush=True)
        if status not in (0,1): raise RuntimeError('Load the game/save before recording')
        game_id = pine.string(12)
        if game_id.replace('_','-').replace('.','') not in ('SLUS-20984',):
            raise RuntimeError(f'Unexpected game ID {game_id!r}; expected SLUS-20984')
        print('Game:',game_id,'— READ ONLY',flush=True)
        if args.probe:return
        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
        folder = ROOT/'derived/runtime';folder.mkdir(parents=True,exist_ok=True)
        output = folder/f'r020_transition_{stamp}.jsonl'
        meta = dict(kind='metadata',started_utc=datetime.now(timezone.utc).isoformat(),game_id=game_id,version=version,hz=args.hz,seconds_limit=args.seconds,fields=[dict(name=n,address=hex(a),format=f) for n,_,a,f in fields],room_id_status='user_supplied_unverified' if args.room_address is not None else 'UNKNOWN',door_state_mapping='repository_candidate_not_yet_correlated_to_static_door',coordinate_mapping='A/B axis correspondence to static mesh UNKNOWN',capture_atomicity='batched sequential reads; game may advance within a sample',note='Manual action only; no game input or mutation commands')
        count=0;states=[];ranges={n:[None,None] for n in ('position_a','position_b')}
        error=None;start=time.monotonic();deadline=start
        print(f'RECORDING for up to {args.seconds:g}s. Wait ~5s, cross the door, wait ~5s, then return.',flush=True)
        print('Output:',output,flush=True)
        with output.open('x',encoding='utf-8') as f:
            f.write(json.dumps(meta)+'\n');f.flush()
            try:
                while time.monotonic()-start < args.seconds:
                    row=pine.snapshot(fields)
                    row.update(kind='sample',elapsed_seconds=round(time.monotonic()-start,6),utc=datetime.now(timezone.utc).isoformat())
                    f.write(json.dumps(row,allow_nan=False)+'\n');f.flush();count+=1
                    state=row['door1_state_raw']
                    if not states or states[-1]['value']!=state:
                        states.append(dict(elapsed_seconds=row['elapsed_seconds'],value=state))
                        print(f'{row["elapsed_seconds"]:7.2f}s door1={state} A={row["position_a"]} B={row["position_b"]}',flush=True)
                    for name in ranges:
                        v=row[name]
                        if v is not None:
                            lo,hi=ranges[name];ranges[name]=[v if lo is None else min(lo,v),v if hi is None else max(hi,v)]
                    deadline+=1/args.hz
                    time.sleep(max(0,deadline-time.monotonic()))
            except KeyboardInterrupt: print('Capture stopped by Ctrl+C',flush=True)
            except (OSError,ValueError,RuntimeError) as exc:
                error=str(exc);print('Capture stopped:',error,flush=True)
        summary=dict(samples=count,elapsed_seconds=time.monotonic()-start,position_ranges=ranges,door1_state_changes=states,error=error,transition_verified=False,room_id_status=meta['room_id_status'])
        summary_path=output.with_suffix('.summary.json')
        summary_path.write_text(json.dumps(summary,indent=2),encoding='utf-8')
        print('Saved:',output,summary_path,flush=True)
    except (OSError,ValueError,RuntimeError) as exc:
        raise SystemExit(f'Cannot record: {exc}. Check PINE enable/port and loaded game.')
    finally:
        if pine is not None:pine.sock.close()

if __name__=='__main__':main()
