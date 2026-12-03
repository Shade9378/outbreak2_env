"""Read the private transport counters without publishing controller input."""
import json
import mmap
from pathlib import Path
import struct


def main():
    config=json.loads(Path('derived/training/emulator/environment.local.json').read_text())
    with mmap.mmap(-1,40,tagname=config['local_pad']['name']) as memory:
        row=struct.unpack('<IIQI HBBhhhh II',memory[:40])
        print(json.dumps(dict(sequence=row[0],magic=hex(row[1]),heartbeat=row[2],published_packet=row[3],
            buttons=row[4],consumed_packet=row[-2],consumer_pid=row[-1],expected_pid=config['local_pad']['consumer_pid'])))


if __name__=='__main__':main()
