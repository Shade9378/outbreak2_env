"""Bounded read-only capture of the four newly documented player-status bytes.

Bit names are candidate meanings from user notes, never validated automatically.
No writes/freezes/inputs, scans or game-file access. Standard library only.
"""
import argparse
from datetime import datetime,timezone
import json
import time
from log_r020_transition import ROOT,ReadOnlyPine

STATUS_BASE=0x004C69C8
FIELDS=[('status_word_raw',2,STATUS_BASE,'I')]+[(f'byte_{i}_raw',0,STATUS_BASE+i,'B') for i in range(4)]+[
    ('health_raw',1,0x004C6350,'H'),('position_a',2,0x004C5E48,'f'),('position_b',2,0x004C5E50,'f')]
CANDIDATES=(
    (0,0x02,'bleeding_candidate'),(0,0x08,'downed_candidate'),
    (1,0x04,'contact_candidate'),(1,0x10,'contact_immunity_candidate'),(1,0x80,'grab_contact_candidate'),
    (2,0x02,'control_base_candidate'),(2,0x80,'motion_active_candidate'),
    (3,0x04,'grab_forced_action_candidate'))


def decode(word):
    if not 0<=word<=0xffffffff:raise ValueError('Expected unsigned 32-bit word')
    values=[(word>>(8*i))&255 for i in range(4)]
    return dict(bytes_from_word=values,candidate_bits={name:bool(values[i]&mask) for i,mask,name in CANDIDATES})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seconds',type=float,default=5)
    parser.add_argument('--hz',type=float,default=10)
    parser.add_argument('--port',type=int,default=28011)
    parser.add_argument('--label',default='unlabeled; no observed action supplied')
    args=parser.parse_args()
    if not 1<=args.seconds<=60 or not 1<=args.hz<=20:parser.error('Use 1–60 seconds, 1–20 Hz')
    pine=None
    try:
        pine=ReadOnlyPine(args.port)
        serial=pine.string(12)
        if serial.replace('_','-').replace('.','')!='SLUS-20984':raise RuntimeError(f'Unexpected game: {serial}')
        if pine.status() not in (0,1):raise RuntimeError('Load game first')
        folder=ROOT/'derived/runtime';folder.mkdir(parents=True,exist_ok=True)
        output=folder/f'player_status_{datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")}.jsonl'
        count=changes=mismatches=0;seen=[set() for _ in range(4)];previous=None
        started=time.monotonic();error=None
        with output.open('x',encoding='utf-8') as stream:
            stream.write(json.dumps(dict(kind='metadata',game_serial=serial,action_label=args.label,
                base_address=hex(STATUS_BASE),seconds_limit=args.seconds,hz=args.hz,
                candidate_meanings_status='USER_REPORTED_UNVERIFIED',
                capture_atomicity='sequential reads; bytes may change between word and byte requests',
                original_game_files_modified=False))+'\n');stream.flush()
            print('Read-only capture:',output,flush=True)
            try:
                while time.monotonic()-started<args.seconds:
                    sample=pine.snapshot(FIELDS);decoded=decode(sample['status_word_raw'])
                    sample.update(decoded,kind='sample',elapsed_seconds=round(time.monotonic()-started,6),utc=datetime.now(timezone.utc).isoformat())
                    sample['sequential_byte_reads_match_word']=decoded['bytes_from_word']==[sample[f'byte_{i}_raw'] for i in range(4)]
                    mismatches+=not sample['sequential_byte_reads_match_word']
                    for i,v in enumerate(decoded['bytes_from_word']):seen[i].add(v)
                    if sample['status_word_raw']!=previous:
                        if previous is not None:changes+=1
                        print(f'{sample["elapsed_seconds"]:.3f}s word=0x{sample["status_word_raw"]:08X} bytes='+','.join(f'{v:02X}' for v in decoded['bytes_from_word']),flush=True)
                    previous=sample['status_word_raw'];count+=1
                    stream.write(json.dumps(sample,allow_nan=False)+'\n');stream.flush()
                    time.sleep(max(0,started+count/args.hz-time.monotonic()))
            except (OSError,ValueError,RuntimeError,KeyboardInterrupt) as exc:error=type(exc).__name__+': '+str(exc)
        summary=dict(samples=count,status_word_changes=changes,byte_values_hex=[[f'0x{v:02X}' for v in sorted(s)] for s in seen],
            sequential_read_mismatches=mismatches,action_label=args.label,error=error,
            semantics_verified=False,note='Stable/changing bits alone do not establish grabbed, bleeding or control semantics.')
        output.with_suffix('.summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
        print(json.dumps(summary,indent=2),flush=True)
    finally:
        if pine:pine.sock.close()


if __name__=='__main__':main()
