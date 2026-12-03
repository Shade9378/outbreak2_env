"""Bounded resource identification: AFS metadata + 40-byte HITS headers only."""
import json
import re
import struct
from inspect_r020 import ROOT, SOURCE, Reader


def main():
    calibration=json.loads((ROOT/'data/calibrations/1_wild_things/near_zoo_calibration.json').read_text())
    points=[(p['pos_a'],p['pos_b']) for p in calibration['points_used']]
    reader=Reader(SOURCE)
    try:
        outer=reader.afs(0,SOURCE.stat().st_size)
        result=dict(method='AFS metadata and 40-byte g*.bin HITS headers; bounds are spatial-grid candidates',groups=[],calibration_points=points)
        for archive in outer:
            if not re.fullmatch(r'r\d{3}\.afs',archive['name']):continue
            if reader.bytes_read>2_000_000:raise RuntimeError('Metadata budget reached')
            entries=reader.afs(archive['base'],archive['size'])
            rows=[]
            for entry in entries:
                if not re.fullmatch(r'g\d{7}\.bin',entry['name']) or entry['size']<40:continue
                raw=reader.read(entry['base'],entry['size'],0,40)
                if raw[:4]!=b'HITS':continue
                words=struct.unpack('<10I',raw)
                dx,dz,nx,nz,x,z=words[2:8]
                bounds=[x,x+dx*nx,z,z+dz*nz]
                if not (0<dx<100000 and 0<dz<100000 and 0<nx<10000 and 0<nz<10000):continue
                counts={}
                for label,samples in [('direct',points),('swapped',[(b,a) for a,b in points])]:
                    counts[label]=sum(bounds[0]<=a<=bounds[1] and bounds[2]<=b<=bounds[3] for a,b in samples)
                rows.append(dict(member=entry,header_hex=raw.hex(),grid_bounds_candidate=bounds,calibration_bounds_hits=counts))
            group=dict(archive=archive,members=entries,ground_headers=rows)
            result['groups'].append(group)
            ranked=sorted(rows,key=lambda r:max(r['calibration_bounds_hits'].values()),reverse=True)
            print(archive['name'],'rooms',sum(e['name'].endswith('.rdt') for e in entries),'best',[(r['member']['name'],r['calibration_bounds_hits'],r['grid_bounds_candidate']) for r in ranked[:3]])
        result['game_bytes_read']=reader.bytes_read
        (ROOT/'derived/wild_things_identification.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
        print('Bytes read:',reader.bytes_read)
    finally:reader.f.close()


if __name__=='__main__':main()
