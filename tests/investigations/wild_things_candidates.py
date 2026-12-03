"""Targeted ground-mesh test of the strongest metadata candidates (<64 KiB)."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'tools'))

import hashlib
import json
from inspect_r020 import ROOT, SOURCE, Reader
from build_r020_scenario import hits
from r020_validation_viewer import floor_height

TARGETS={'r006.afs':['g0065200.bin'], 'r030.afs':['g0300100.bin'],
         'r040.afs':['g0400100.bin','g0400101.bin','g0400200.bin','g0400300.bin','g0400301.bin','g0400302.bin']}


def main():
    metadata=json.loads((ROOT/'derived/wild_things_identification.json').read_text())
    points=metadata['calibration_points']
    reader=Reader(SOURCE)
    rows=[]
    try:
        for group in metadata['groups']:
            archive=group['archive']['name']
            for entry in group['members']:
                if entry['name'] not in TARGETS.get(archive,[]):continue
                if entry['size']>20000 or reader.bytes_read+entry['size']>65536:raise RuntimeError('Geometry read budget exceeded')
                raw=reader.read(entry['base'],entry['size'],0,entry['size'])
                mesh=hits(raw.hex())
                vertices=[p for t in mesh['triangles'] for p in t['vertices']]
                scores={}
                for label,samples in [('direct',points),('swapped',[(b,a) for a,b in points])]:
                    scores[label]=[i+1 for i,(a,b) in enumerate(samples) if any(floor_height(t['vertices'],a,b) is not None for t in mesh['triangles'])]
                row=dict(archive=archive,member=entry,sha256=hashlib.sha256(raw).hexdigest(),mesh=mesh,
                         calibration_point_triangle_matches=scores,
                         bounds_xyz=[[min(p[i] for p in vertices),max(p[i] for p in vertices)] for i in range(3)])
                rows.append(row)
                print(archive,entry['name'],'triangles',len(mesh['triangles']),'matches',scores,'bounds',row['bounds_xyz'])
        result=dict(game_bytes_read=reader.bytes_read,candidates=rows,status='Structural and static-coordinate comparison; no runtime identity proof')
        (ROOT/'derived/wild_things_candidate_tests.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
        print('Bytes read:',reader.bytes_read)
    finally:reader.f.close()


if __name__=='__main__':main()
