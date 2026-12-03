"""Read-only ELF/MIPS inspection. Xrefs are candidates, not semantic proof.

Capstone is optional for --disassemble; use --dependency-path for a temp install.
No emulator connection or game-file modifications.
"""
import argparse
import re
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / 'game_iso/Resident Evil - Outbreak - File 2 (USA)/SLUS_209.84'


def number(value):
    return int(value, 0)


class Elf:
    def __init__(self, path):
        self.data = Path(path).read_bytes()
        if self.data[:4] == b'MWo3':
            _, _, va, code_size, data_size, bss_size, _, _ = struct.unpack_from('<8I', self.data)
            if code_size + data_size + 64 != len(self.data):
                raise ValueError('Unexpected MWo3 payload length')


            self.segments = [(0, va, code_size, 5),
                             (code_size, va + code_size, data_size, 6)]
            return
        h = struct.unpack_from('<16sHHIIIIIHHHHHH', self.data)
        if h[0][:6] != b'\x7fELF\x01\x01' or h[2] != 8:
            raise ValueError('Expected little-endian ELF32 MIPS')
        self.segments = []
        for i in range(h[10]):
            typ, off, va, _, size, _, flags, _ = struct.unpack_from(
                '<8I', self.data, h[5] + i * h[9])
            if typ == 1 and size:
                if off + size > len(self.data):
                    raise ValueError('Segment outside file')
                self.segments.append((off, va, size, flags))

    def virtual(self, offset):
        for off, va, size, _ in self.segments:
            if off <= offset < off + size:
                return va + offset - off
        return None

    def read(self, address, size):
        for off, va, length, _ in self.segments:
            if va <= address and address + size <= va + length:
                return self.data[off + address - va:off + address - va + size]
        raise ValueError('Requested bytes are not file-backed')

    def words(self):
        for off, va, size, flags in self.segments:
            if flags & 1:
                for i in range(0, size - 3, 4):
                    yield va + i, struct.unpack_from('<I', self.data, off + i)[0]

    def references(self, target):
        for off, va, size, _ in self.segments:
            for i in range(0, size - 3, 4):
                if struct.unpack_from('<I', self.data, off + i)[0] == target:
                    yield va + i, 'raw pointer'
        words = list(self.words())
        for i, (pc, word) in enumerate(words):
            if word >> 26 != 15:
                continue
            reg = (word >> 16) & 31
            upper = (word & 65535) << 16

            for next_pc, next_word in words[i + 1:i + 17]:
                if next_pc - pc > 64:
                    break
                op, rs = next_word >> 26, (next_word >> 21) & 31
                imm = next_word & 65535
                signed = imm if imm < 32768 else imm - 65536
                if rs == reg and op in (9, 13, 24, 32, 33, 35, 36, 37, 40, 41, 43, 49, 57):
                    value = upper | imm if op == 13 else (upper + signed) & 0xffffffff
                    if value == target:
                        yield next_pc, f'lui pair at {pc:#010x} (syntactic candidate)'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--elf', type=Path, default=DEFAULT)
    parser.add_argument('--strings', help='ASCII string regex')
    parser.add_argument('--refs', type=number)
    parser.add_argument('--calls', type=number, help='Direct j/jal target')
    parser.add_argument('--disassemble', type=number, help='Virtual start address')
    parser.add_argument('--size', type=number, default=256)
    parser.add_argument('--dependency-path', type=Path)
    args = parser.parse_args()
    elf = Elf(args.elf)
    if args.strings:
        pattern = re.compile(args.strings, re.I)
        for match in re.finditer(rb'[ -~]{4,}', elf.data):
            value = match.group().decode('ascii')
            if pattern.search(value):
                address = elf.virtual(match.start())
                print(f'{address:#010x}' if address is not None else 'unmapped', value)
    if args.refs is not None:
        for pc, kind in elf.references(args.refs):
            print(f'{pc:#010x}', kind)
    if args.calls is not None:
        for pc, word in elf.words():
            if word >> 26 in (2, 3):
                target = ((pc + 4) & 0xf0000000) | ((word & 0x3ffffff) << 2)
                if target == args.calls:
                    print(f'{pc:#010x}', 'jal' if word >> 26 == 3 else 'j')
    if args.disassemble is not None:
        if not 4 <= args.size <= 65536 or args.size % 4 or args.disassemble % 4:
            parser.error('Aligned disassembly size must be 4..65536')
        if args.dependency_path:
            sys.path.insert(0, str(args.dependency_path))
        from capstone import Cs, CS_ARCH_MIPS, CS_MODE_MIPS64, CS_MODE_LITTLE_ENDIAN
        decoder = Cs(CS_ARCH_MIPS, CS_MODE_MIPS64 | CS_MODE_LITTLE_ENDIAN)
        raw = elf.read(args.disassemble, args.size)
        for offset in range(0, len(raw), 4):
            pc = args.disassemble + offset
            word = struct.unpack_from('<I', raw, offset)[0]


            instruction = (None if word >> 26 in (0x12, 0x1c, 0x1e, 0x1f)
                           else next(decoder.disasm(raw[offset:offset + 4], pc), None))
            text = f'{instruction.mnemonic} {instruction.op_str}' if instruction else '.word (EE-specific or undecoded)'
            print(f'{pc:08x}: {word:08x}  {text}')


if __name__ == '__main__':
    main()
