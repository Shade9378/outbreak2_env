"""Optional bounded follow-up for checked tables; never executes the game."""
import argparse
import json
import sys
from audit_zombie_actions import Module, ROOT
from inspect_enemy_span import decode


def probe(dependency_path):
    sys.path.insert(0,dependency_path)
    from capstone import Cs,CS_ARCH_MIPS,CS_MODE_MIPS64,CS_MODE_LITTLE_ENDIAN
    decoder=Cs(CS_ARCH_MIPS,CS_MODE_MIPS64|CS_MODE_LITTLE_ENDIAN)
    catalog=json.loads((ROOT/'derived/enemy_actions.json').read_text())
    families=catalog['checked_families']
    starts=sorted({int(p,16) for f in families for p in f['category_handlers']} |
                  {int(r['handler'],16) for f in families for r in f['entries']})
    module=Module(ROOT/'game_iso/Resident Evil - Outbreak - File 2 (USA)/BIN/2.dat')
    cache={};entries=[]
    try:
        for family in families:
            for entry in family['entries']:
                pc=int(entry['handler'],16)
                if pc not in cache:
                    end=next((p for p in starts if p>pc),pc+512)
                    size=min(end-pc,4096)
                    cache[pc]=dict(size=size,truncated=end-pc>4096,
                        boundary_is_candidate=True,lines=decode(module.read(pc,size),pc,decoder))
                entries.append(dict(entry,family_handler=family['handler'],**cache[pc]))
        return dict(bytes_read=module.bytes_read,unique_handler_count=len(cache),entries=entries,
            warning='Next known function start is an upper bound, not a proven function end. '
                    'Contains undecoded EE instructions. No pose semantics automatically inferred.')
    finally:module.stream.close()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dependency-path',default='C:/Users/irona/AppData/Local/Temp/pcsx_rl_disasm_deps')
    args=parser.parse_args()
    result=probe(args.dependency_path)
    (ROOT/'derived/enemy_checked_action_probe.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(result['bytes_read'],'bytes;',result['unique_handler_count'],'unique handlers')
