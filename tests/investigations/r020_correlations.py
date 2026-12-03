"""Offline, falsifiable floor/item and bounded script-structure tests."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'tools'))

import json,struct,math
from inspect_r020 import ROOT

def height_at(v,x,z):
    a,b,c=v; den=(b[2]-c[2])*(a[0]-c[0])+(c[0]-b[0])*(a[2]-c[2])
    if abs(den)<1e-8:return None
    u=((b[2]-c[2])*(x-c[0])+(c[0]-b[0])*(z-c[2]))/den
    w=((c[2]-a[2])*(x-c[0])+(a[0]-c[0])*(z-c[2]))/den
    t=1-u-w
    if min(u,w,t)<-1e-4:return None
    return u*a[1]+w*b[1]+t*c[1]

def main():
    q=json.loads((ROOT/'derived/r020_structure_probes.json').read_text());result={'items':[],'script_tests':{}}
    b=bytes.fromhex(q['item']['item020.dat'])
    for i in range(9):
        pos=2136+i*36;room,item=struct.unpack_from('<HH',b,pos);xyz=struct.unpack_from('<3f',b,pos+4)
        hx=q['hits'][f'g020{room:02d}00.bin'];g=bytes.fromhex(hx);base=8+struct.unpack_from('<I',g,36)[0]
        candidates=[]
        for k,off in enumerate(range(base,len(g),56)):
            f=struct.unpack_from('<9f',g,off+4);v=[f[j:j+3] for j in (0,3,6)]
            y=height_at(v,xyz[0],xyz[2])
            if y is not None:candidates.append({'triangle':k,'floor_y':y,'item_minus_floor_y':xyz[1]-y})
        row={'index':i,'room_field':room,'placement_id':item,'xyz':xyz,'floor_matches':candidates}
        result['items'].append(row);print('ITEM',row)
    for name,s in q['second_sections'].items():
        b=bytes.fromhex(s['hex']);starts=struct.unpack_from('<8I',b,32);rows=[]
        for start in starts:
            if not start:continue
            count=struct.unpack_from('<I',b,start)[0];pos=start+4;decoded=[];ok=True
            if count>256:ok=False
            else:
                for i in range(count):
                    if pos+4>len(b):ok=False;break
                    word=struct.unpack_from('<I',b,pos)[0];argc=word>>24;pos+=4
                    if argc>16 or pos+argc*4>len(b):ok=False;break
                    args=struct.unpack_from('<'+'I'*argc,b,pos);pos+=argc*4
                    decoded.append({'opcode':hex(word&0xffffff),'argc':argc,'args':args})
            rows.append({'start':start,'count':count,'end':pos,'ok':ok,'decoded':decoded})
            print('SCRIPT',name,'start',start,'count',count,'end',pos,'ok',ok,'first',decoded[:5],'last',decoded[-3:])
        result['script_tests'][name]=rows
    (ROOT/'derived/r020_correlations.json').write_text(json.dumps(result,indent=2))

if __name__=='__main__':main()
