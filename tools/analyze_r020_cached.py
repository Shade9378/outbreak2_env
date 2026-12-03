"""Offline hypothesis tests over already-read bytes; no game access."""
import json,struct
from inspect_r020 import ROOT

def main():
    p=json.loads((ROOT/'derived/r020_probes.json').read_text())
    q=json.loads((ROOT/'derived/r020_structure_probes.json').read_text())
    for name,hx in q['hits'].items():
        b=bytes.fromhex(hx); w=struct.unpack_from('<10I',b)
        nx,nz=w[4:6]; table=8+w[8]; geom=8+w[9]
        offsets=struct.unpack_from('<'+'I'*(nx*nz),b,table)
        cells=[]
        for off in offsets:
            pos=8+off; refs=[]
            while pos<geom:
                v=struct.unpack_from('<I',b,pos)[0]; pos+=4
                if v==0xffffffff: break
                refs.append(v)
            else: raise ValueError('Missing cell terminator')
            assert all(v%56==0 and geom+v+56<=len(b) for v in refs)
            cells.append(refs)
        assert (len(b)-geom)%56==0
        n=(len(b)-geom)//56
        print(name,'grid',nx,nz,'geom_base',geom,'records',n,'empty',sum(not c for c in cells),'refs',sum(map(len,cells)))
        for i in range(min(2,n)):
            raw=b[geom+i*56:geom+(i+1)*56]
            print(' geometry',i,'i32',struct.unpack('<14i',raw),'f32',struct.unpack('<14f',raw))
    for name,d in p['rooms'].items():
        good=0; ydiff=[]
        for rec in d['records']:
            b=bytes.fromhex(rec['hex']); xyz=[struct.unpack_from('<3i',b,0x24+i*12) for i in range(8)]
            if all(xyz[i][0::2]==xyz[i+4][0::2] for i in range(4)): good+=1
            ydiff.extend(xyz[i+4][1]-xyz[i][1] for i in range(4))
        print('VOLUME',name,'matching extrusion',good,'/',len(d['records']),'height range',min(ydiff),max(ydiff))
    b=bytes.fromhex(q['item']['item020.dat']); sb=24
    print('ITEM section header',struct.unpack_from('<8I',b,sb))
    for i in range(5):
        pos=sb+32+i*24
        print('ITEM rec',i,'u16',struct.unpack_from('<12H',b,pos),'i32',struct.unpack_from('<6i',b,pos))
    for off in (1304,1516,1532):
        print('ITEM subtable',off, b[sb+off:sb+off+64].hex(' '))
    for off,n in ((2128,332),(2460,436)):
        print('ITEM section',off,n,b[off:off+96].hex(' '))

if __name__=='__main__': main()
