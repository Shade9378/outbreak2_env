"""Bounded read-only human-zombie dispatch audit; requires existing Capstone.

Only explicit tables/handler spans are read. No emulator access, broad xrefs,
decompression, game-file writes or executable execution.
"""
import argparse
import json
from pathlib import Path
import struct
import sys
from zombie_action_labels import ACTION_LABELS, structural_label

ROOT = Path(__file__).resolve().parents[1]
TABLES = {1:(0x774B80,40),2:(0x774C20,16),3:(0x774C60,12),
          4:(0x774C90,16),5:(0x774CD0,52),7:(0x774DA0,8),10:(0x774DC0,6)}
WRAPPERS = (0x6C6D40,0x6C7410,0x6CB180,0x6CE1C0,0x6CEDD0,0x6D0320,0x5C8CC0,0x6D4970,0x6D6400)


class Module:
    def __init__(self,path):
        self.stream=Path(path).open('rb'); self.bytes_read=0
        header=self.read_offset(0,64)
        if header[:4]!=b'MWo3': raise ValueError('Expected MWo3 module')
        _,_,self.base,self.code_size,self.data_size,_,_,_=struct.unpack('<8I',header[:32])
    def read_offset(self,offset,size):
        self.stream.seek(offset);data=self.stream.read(size);self.bytes_read+=len(data)
        if len(data)!=size:raise ValueError('Short module read')
        return data
    def read(self,pc,size):
        offset=pc-self.base
        if not 0<=offset or offset+size>self.code_size+self.data_size+64:
            raise ValueError('Address outside module')
        return self.read_offset(offset,size)


def audit(path,dependency_path=None):
    if dependency_path:sys.path.insert(0,str(dependency_path))
    from capstone import Cs,CS_ARCH_MIPS,CS_MODE_MIPS64,CS_MODE_LITTLE_ENDIAN
    decoder=Cs(CS_ARCH_MIPS,CS_MODE_MIPS64|CS_MODE_LITTLE_ENDIAN)
    module=Module(path)
    try:
        main=list(struct.unpack('<12I',module.read(0x774B50,48)))
        entries=[]
        for category,(table,count) in TABLES.items():
            for action,handler in enumerate(struct.unpack('<'+str(count)+'I',module.read(table,count*4))):
                if handler and not module.base<=handler<module.base+module.code_size:
                    raise ValueError('Non-code pointer in bounded dispatch table')
                entries.append(dict(category=category,action=action,table_address=hex(table+action*4),
                                    handler=hex(handler) if handler else None))
        addresses=sorted(set([int(e['handler'],16) for e in entries if e['handler']]+list(WRAPPERS)))
        handlers={};assembly=[]
        for index,pc in enumerate(addresses):
            bound=addresses[index+1] if index+1<len(addresses) else pc+256
            size=min(bound-pc,4096)
            raw=module.read(pc,size);lines=[];calls=[];phase_checks=[]
            for offset in range(0,len(raw)-3,4):
                word=int.from_bytes(raw[offset:offset+4],'little')
                ins=None if word>>26 in (0x12,0x1C,0x1E,0x1F) else next(decoder.disasm(raw[offset:offset+4],pc+offset),None)
                text=f'{ins.mnemonic} {ins.op_str}' if ins else '.word (EE-specific/undecoded)'
                lines.append(f'{pc+offset:08X}: {word:08X}  {text}')
                if ins and ins.mnemonic in ('jal','j'):
                    calls.append(dict(pc=hex(ins.address),instruction=text,
                        context=lines[max(0,len(lines)-7):]+[]))
                if ins and ins.mnemonic=='lbu' and '0xa(' in ins.op_str:phase_checks.append(hex(ins.address))
            aliases=[f"{e['category']}/{e['action']}" for e in entries if e['handler']==hex(pc)]
            noop=raw[:4]==bytes.fromhex('0800e003') and raw[4:8]==b'\0'*4
            handlers[hex(pc)]=dict(address=hex(pc),aliases=aliases,span_bytes=size,
                span_truncated=bound-pc>4096,no_op=noop,phase_reads=phase_checks,calls=calls)
            assembly.append('\n'.join([f'\nHANDLER {hex(pc)} aliases {", ".join(aliases)} span {size}']+lines))
        for e in entries:
            e['status']='NULL' if not e['handler'] else 'NO_OP' if handlers[e['handler']]['no_op'] else 'CODE'
            e['aliases']=handlers[e['handler']]['aliases'] if e['handler'] else []
            e['label']=ACTION_LABELS.get((e['category'],e['action'])) or structural_label(e['category'],e['action'])
            e['structure_confidence']='CONFIRMED'
            e['pose_confidence']='UNKNOWN' if not e['label'] or any(s in e['label'] for s in ('unresolved','unverified','dispatch entry')) else 'PROBABLE'
            e['phase_coverage']='Incomplete; consult documented phase-specific observations'
        result=dict(module=str(Path(path).relative_to(ROOT)),load_base=hex(module.base),
            main_table=hex(0x774B50),categories=[dict(category=i,handler=hex(pc),
                subaction_table=hex(TABLES[i][0]) if i in TABLES else None,
                subaction_ignored=i not in TABLES) for i,pc in enumerate(main)],
            entries=entries,handlers=handlers,bytes_read=module.bytes_read,
            limits='Table storage bounds are explicit; non-null does not establish runtime reachability. '
                   'Calls/contexts are syntactic evidence, not semantic proof. Phase jump tables not yet expanded.')
        return result,'\n'.join(assembly)
    finally:module.stream.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--module',type=Path,default=ROOT/'game_iso/Resident Evil - Outbreak - File 2 (USA)/BIN/2.dat')
    parser.add_argument('--dependency-path',type=Path)
    parser.add_argument('--output',type=Path,default=ROOT/'derived/zombie_dispatch_audit.json')
    args=parser.parse_args();result,assembly=audit(args.module,args.dependency_path)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    args.output.with_suffix('.asm.txt').write_text(assembly,encoding='utf-8')
    print(json.dumps(dict(categories=len(result['categories']),entries=len(result['entries']),
        code=sum(e['status']=='CODE' for e in result['entries']),
        no_op=sum(e['status']=='NO_OP' for e in result['entries']),
        null=sum(e['status']=='NULL' for e in result['entries']),
        distinct_handlers=len(result['handlers']),bytes_read=result['bytes_read'])))


if __name__=='__main__':main()
