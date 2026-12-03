"""Bounded EE instruction inspection with a seek reader; no whole-file loads."""
import argparse
import json
from pathlib import Path
import sys
from audit_zombie_actions import Module, ROOT


def decode(raw,pc,decoder):
    lines=[]
    for offset in range(0,len(raw)-3,4):
        word=int.from_bytes(raw[offset:offset+4],'little')
        ins=None if word>>26 in (0x12,0x1C,0x1E,0x1F) else next(decoder.disasm(raw[offset:offset+4],pc+offset),None)
        text=f'{ins.mnemonic} {ins.op_str}' if ins else '.word (EE-specific/undecoded)'
        lines.append(f'{pc+offset:08X}: {word:08X}  {text}')
    return lines


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--module',default='2.dat')
    parser.add_argument('--span',action='append',required=True,help='Address:size, hex accepted')
    parser.add_argument('--dependency-path',default='C:/Users/irona/AppData/Local/Temp/pcsx_rl_disasm_deps')
    parser.add_argument('--output',type=Path)
    args=parser.parse_args();sys.path.insert(0,args.dependency_path)
    from capstone import Cs,CS_ARCH_MIPS,CS_MODE_MIPS64,CS_MODE_LITTLE_ENDIAN
    d=Cs(CS_ARCH_MIPS,CS_MODE_MIPS64|CS_MODE_LITTLE_ENDIAN)
    m=Module(ROOT/'game_iso/Resident Evil - Outbreak - File 2 (USA)/BIN'/args.module)
    result=[]
    try:
        for span in args.span:
            address,size=(int(x,0) for x in span.split(':'))
            if not 0<size<=4096 or size%4: raise ValueError('Span must be aligned and <=4096 bytes')
            lines=decode(m.read(address,size),address,d)
            result.append(dict(module=args.module,address=hex(address),size=size,lines=lines))
        if args.output:
            args.output.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
        else:
            for r in result:
                print('SPAN',r['module'],r['address'],r['size']);print('\n'.join(r['lines']))
    finally:m.stream.close()


if __name__=='__main__':main()
