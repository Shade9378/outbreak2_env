"""Targeted follow-up using cached metadata. No rendering payload reads."""
import json, struct
from inspect_r020 import ROOT, SOURCE, Reader

def main():
    p=json.loads((ROOT/'derived/r020_probes.json').read_text())
    r=Reader(SOURCE)
    byname={e['name']:e for e in p['members']}
    out={'second_sections':{},'hits':{},'item':{}}
    for name,room in p['rooms'].items():
        e=room['member']; h=room['header_words']; off,n=h[2:4]
        b=r.read(e['base'],e['size'],off,n)
        out['second_sections'][name]={'offset':off,'hex':b.hex()}
        print('RDT second',name,n,'first words',struct.unpack('<'+'I'*min(24,n//4),b[:min(24,n//4)*4]))
    for name,e in byname.items():
        if name.startswith(('g020','w020')) and name.endswith('.bin'):
            b=r.read(e['base'],e['size'],0,e['size'])
            out['hits'][name]=b.hex()
            w=struct.unpack('<'+'I'*(len(b)//4),b[:len(b)//4*4])
            print('HITS',name,'first64words',w[:64])
        elif name=='item020.dat':
            b=r.read(e['base'],e['size'],0,e['size'])
            out['item'][name]=b.hex()
            print('ITEM first64words',struct.unpack('<64I',b[:256]))
    out['bytes_read']=r.bytes_read
    (ROOT/'derived/r020_structure_probes.json').write_text(json.dumps(out,indent=2))
    print('New bytes read',r.bytes_read)
    r.f.close()

if __name__=='__main__': main()
