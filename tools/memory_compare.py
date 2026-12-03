"""Compare arbitrary PCSX2 memory blocks or capture before/after changes."""

from __future__ import annotations

import argparse
from dataclasses import dataclass

from pcsx2_memory import (
    DEFAULT_DLL_DIR,
    TYPE_FORMATS,
    connect_pcsx2,
    decode_value,
    parse_int,
    read_bytes,
    type_size,
)


@dataclass(frozen=True)
class BlockSpec:
    label: str
    address: int


def parse_block_spec(text: str) -> BlockSpec:
    if "=" in text:
        label, address_text = text.split("=", 1)
        if not label:
            raise ValueError("Block label cannot be empty")
    else:
        label, address_text = text, text
    return BlockSpec(label, parse_int(address_text))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compare two or more memory blocks, or diff a block before and after an action.",
        epilog="Block format: [LABEL=]ADDRESS",
    )
    parser.add_argument("blocks", nargs="+", type=parse_block_spec)
    parser.add_argument("--size", type=parse_int, default=4, help="Bytes per block. Default: 4.")
    snapshots = parser.add_mutually_exclusive_group()
    snapshots.add_argument("--before-after", action="store_true", help="Capture the same blocks twice and diff them.")
    snapshots.add_argument("--snapshots", type=int, default=1, help="Number of interactive snapshots. Default: 1.")
    parser.add_argument("--decode", action="append", choices=tuple(TYPE_FORMATS), default=[], help="Decode values at each natural-width offset.")
    parser.add_argument("--dll-dir", default=DEFAULT_DLL_DIR)
    return parser


def hexdump(spec: BlockSpec, data: bytes) -> None:
    print(f"\n{spec.label} @ 0x{spec.address:08X} ({len(data)} bytes)")
    for offset in range(0, len(data), 16):
        chunk = data[offset : offset + 16]
        print(f"+0x{offset:04X}  " + " ".join(f"{value:02X}" for value in chunk))


def print_differences(labels: list[str], snapshots: list[bytes]) -> None:
    print("\nChanged/different bytes")
    print("offset     " + "  ".join(f"{label:>12}" for label in labels))
    changes = 0
    for offset, values in enumerate(zip(*snapshots)):
        if len(set(values)) == 1:
            continue
        changes += 1
        print(f"+0x{offset:04X}  " + "  ".join(f"0x{value:02X} ({value:3d})" for value in values))
    if changes == 0:
        print("No byte differences detected.")
    else:
        print(f"Total differing offsets: {changes}")


def print_decoded(spec: BlockSpec, data: bytes, data_types: list[str]) -> None:
    for data_type in data_types:
        width = type_size(data_type)
        print(f"\n{spec.label}: {data_type} values")
        for offset in range(0, len(data) - width + 1, width):
            value = decode_value(data[offset : offset + width], data_type)
            print(f"  +0x{offset:04X}  0x{spec.address + offset:08X}  {value}")


def main() -> int:
    args = build_parser().parse_args()
    if args.size <= 0:
        raise SystemExit("--size must be greater than zero")
    snapshot_count = 2 if args.before_after else args.snapshots
    if snapshot_count <= 0:
        raise SystemExit("--snapshots must be greater than zero")
    if snapshot_count == 1 and len(args.blocks) < 2:
        raise SystemExit("Provide at least two blocks, or request multiple snapshots")

    interface = connect_pcsx2(args.dll_dir)
    captures: list[list[bytes]] = []
    for capture_index in range(snapshot_count):
        if capture_index:
            input(
                f"\nPerform the next in-game action, then press Enter to capture "
                f"snapshot {capture_index + 1}/{snapshot_count}..."
            )
        capture = [read_bytes(interface, block.address, args.size) for block in args.blocks]
        captures.append(capture)
        for block, data in zip(args.blocks, capture):
            suffix = "" if snapshot_count == 1 else f" snapshot {capture_index + 1}"
            hexdump(BlockSpec(block.label + suffix, block.address), data)
            print_decoded(block, data, args.decode)

    if snapshot_count > 1:
        labels = [f"snapshot {index + 1}" for index in range(snapshot_count)]
        for block_index, block in enumerate(args.blocks):
            print(f"\n{block.label}: snapshot comparison")
            print_differences(labels, [capture[block_index] for capture in captures])
    else:
        print_differences([block.label for block in args.blocks], captures[0])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
