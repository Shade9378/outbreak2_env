"""Read only the command dispatch pointers relevant to the cached gate script."""
from pathlib import Path
import struct
from tools.inspect_enemy_span import Module,ROOT


def main():
    module=Module(ROOT/'game_iso/Resident Evil - Outbreak - File 2 (USA)/BIN/2.dat')
    try:
        for index in (0x132,0xD0,0x73,0xED,0xE3,0x58):
            print(hex(index),hex(struct.unpack('<I',module.read(0x773B60+4*index,4))[0]))
    finally:module.stream.close()


if __name__=='__main__':main()
