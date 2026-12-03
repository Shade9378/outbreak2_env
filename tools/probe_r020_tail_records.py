"""Read only three small, header-identified RDT tables (no large sections)."""
import json,struct
from inspect_r020 import ROOT,SOURCE,Reader

def main():
    p=json.loads((ROOT/'derived/r020_probes.json').read_text());r=Reader(SOURCE);out={}
    for name,d in p['rooms'].items():
        e=d['member'];h=d['header_words'];out[name]={}
        for i in (10,13,16):
            off,n=h[i*2:i*2+2];assert n<=4096
            b=r.read(e['base'],e['size'],off,n);out[name][str(i)]=dict(offset=off,size=n,hex=b.hex())
            a,c=struct.unpack_from('<2I',b)
            count=c if i in (10,13) else a+c
            offsets=struct.unpack_from('<'+'I'*count,b,8)
            print(name,'section',i,'header',a,c,'offsets',offsets)
            for k in range(min(2,count)):
                start=offsets[k];end=offsets[k+1] if k+1<count else n;raw=b[start:end]
                print(' record',k,'span',len(raw),'i32',struct.unpack('<'+'i'*(len(raw)//4),raw[:len(raw)//4*4]))
    out['bytes_read']=r.bytes_read
    (ROOT/'derived/r020_tail_records.json').write_text(json.dumps(out,indent=2));print('New bytes read',r.bytes_read);r.f.close()

if __name__=='__main__':main()
