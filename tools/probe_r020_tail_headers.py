"""Read only 32-byte headers of populated small RDT tail sections."""
import json,struct
from inspect_r020 import ROOT,SOURCE,Reader

def main():
    p=json.loads((ROOT/'derived/r020_probes.json').read_text());r=Reader(SOURCE);out={}
    for name,d in p['rooms'].items():
        e=d['member'];h=d['header_words'];rows=[]
        assert all(h[i*2]+h[i*2+1]==h[(i+1)*2] for i in range(31))
        assert h[-2]+h[-1]==e['size']
        for i in (7,10,11,13,15,16):
            off,n=h[i*2:i*2+2]
            if not n:continue
            raw=r.read(e['base'],e['size'],off,min(n,32))
            rows.append(dict(section_index=i,offset=off,size=n,prefix_hex=raw.hex()))
            print(name,'section',i,'offset',hex(off),'size',n,'header',struct.unpack('<'+'I'*(len(raw)//4),raw))
        out[name]=rows
    out['bytes_read']=r.bytes_read
    (ROOT/'derived/r020_tail_headers.json').write_text(json.dumps(out,indent=2))
    print('New bytes read',r.bytes_read)
    r.f.close()

if __name__=='__main__':main()
