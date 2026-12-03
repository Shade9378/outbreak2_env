"""Offline tests for the reusable PCSX2 memory utilities."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from memory_watch import parse_watch_spec
from memory_write import masked_value, parse_write_spec, validate_targets
from pcsx2_memory import (
    decode_value,
    encode_value,
    read_bytes,
    read_typed,
    write_bytes,
)


class FakeInterface:
    def __init__(self, data: bytes):
        self.memory = bytearray(data)

    def read_int32(self, address: int) -> int:
        raw = int.from_bytes(self.memory[address : address + 4], "little")
        return raw - 0x100000000 if raw >= 0x80000000 else raw

    def write_int32(self, address: int, value: int) -> None:
        self.memory[address : address + 4] = (value & 0xFFFFFFFF).to_bytes(4, "little")


class MemoryAccessTests(unittest.TestCase):
    def test_unaligned_read_crosses_word_boundary(self):
        interface = FakeInterface(bytes(range(16)))
        self.assertEqual(read_bytes(interface, 3, 6), bytes([3, 4, 5, 6, 7, 8]))

    def test_unaligned_write_preserves_neighbors(self):
        interface = FakeInterface(bytes(range(16)))
        write_bytes(interface, 3, bytes([0xAA, 0xBB, 0xCC, 0xDD, 0xEE]))
        self.assertEqual(
            interface.memory,
            bytearray([0, 1, 2, 0xAA, 0xBB, 0xCC, 0xDD, 0xEE, 8, 9, 10, 11, 12, 13, 14, 15]),
        )

    def test_signed_and_float_round_trip(self):
        for data_type, value in (("i16", -1234), ("u32", 0xF1234567), ("f32", 12.5)):
            raw = encode_value(value, data_type)
            self.assertEqual(decode_value(raw, data_type), value)

    def test_typed_read_returns_one_consistent_snapshot(self):
        interface = FakeInterface(b"\x00\x34\x12\x00\x00\x00\x00\x00")
        value, raw = read_typed(interface, 1, "u16")
        self.assertEqual((value, raw), (0x1234, b"\x34\x12"))


class CommandParsingTests(unittest.TestCase):
    def test_watch_spec(self):
        spec = parse_watch_spec("health=0x004C6350:i32:max=2000:scale=0.5")
        self.assertEqual(spec.label, "health")
        self.assertEqual(spec.address, 0x004C6350)
        self.assertEqual(spec.data_type, "i32")
        self.assertEqual(spec.maximum, 2000)
        self.assertEqual(spec.scale, 0.5)

    def test_write_spec_and_overlap_validation(self):
        first = parse_write_spec("slot=0x1001:u8:0")
        second = parse_write_spec("0x1002:u16:4")
        validate_targets([first, second], "write")
        with self.assertRaises(ValueError):
            validate_targets([first, parse_write_spec("0x1001:u16:4")], "write")
        with self.assertRaises(ValueError):
            validate_targets([parse_write_spec("0x1004:i32:1")], "set-mask")

    def test_masks(self):
        self.assertEqual(masked_value(0b0011, 0b1100, "set-mask"), 0b1111)
        self.assertEqual(masked_value(0b1111, 0b0101, "clear-mask"), 0b1010)


if __name__ == "__main__":
    unittest.main()
