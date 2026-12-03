"""Preview, write, or freeze typed values at one or more PCSX2 addresses."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import time
from typing import Any

from pcsx2_memory import (
    DEFAULT_DLL_DIR,
    TYPE_FORMATS,
    connect_pcsx2,
    decode_value,
    encode_value,
    parse_int,
    parse_scalar,
    read_bytes,
    type_size,
    write_bytes,
)


UNSIGNED_INTEGER_TYPES = {"u8", "u16", "u32", "u64"}


@dataclass(frozen=True)
class WriteSpec:
    label: str
    address: int
    data_type: str
    value_text: str


def parse_write_spec(text: str) -> WriteSpec:
    """Parse ``[LABEL=]ADDRESS:TYPE:VALUE``; VALUE may be ``current``."""
    parts = text.split(":", 2)
    if len(parts) != 3:
        raise ValueError("Expected [LABEL=]ADDRESS:TYPE:VALUE")
    head, data_type, value_text = parts
    if "=" in head:
        label, address_text = head.split("=", 1)
        if not label:
            raise ValueError("Write label cannot be empty")
    else:
        address_text = head
        label = address_text
    if data_type not in TYPE_FORMATS:
        raise ValueError(f"Unsupported type {data_type!r}")
    if not value_text:
        raise ValueError("Write value cannot be empty")
    return WriteSpec(label, parse_int(address_text), data_type, value_text)


def masked_value(current: int, mask: int, operation: str) -> int:
    if operation == "set-mask":
        return current | mask
    if operation == "clear-mask":
        return current & ~mask
    raise ValueError(f"Not a mask operation: {operation}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Safely write or freeze typed PCSX2 memory values.",
        epilog=(
            "Target format: [LABEL=]ADDRESS:TYPE:VALUE. VALUE may be 'current'. "
            "Nothing is written unless --apply is supplied."
        ),
    )
    parser.add_argument("targets", nargs="+", type=parse_write_spec)
    parser.add_argument("--operation", choices=("write", "set-mask", "clear-mask"), default="write")
    parser.add_argument("--apply", action="store_true", help="Perform writes; otherwise preview only.")
    parser.add_argument("--freeze", action="store_true", help="Continuously enforce targets.")
    parser.add_argument("--hz", type=float, default=30.0, help="Freeze writes per second.")
    restore = parser.add_mutually_exclusive_group()
    restore.add_argument("--restore-on-exit", dest="restore", action="store_true")
    restore.add_argument("--no-restore-on-exit", dest="restore", action="store_false")
    parser.set_defaults(restore=None)
    parser.add_argument("--dll-dir", default=DEFAULT_DLL_DIR)
    return parser


def validate_targets(targets: list[WriteSpec], operation: str) -> None:
    ranges = []
    for spec in targets:
        size = type_size(spec.data_type)
        ranges.append((spec.address, spec.address + size, spec.label))
        if operation != "write":
            if spec.data_type not in UNSIGNED_INTEGER_TYPES:
                raise ValueError("Mask operations require an unsigned integer type")
            if spec.value_text.lower() == "current":
                raise ValueError("Mask operations require an explicit mask")
    ranges.sort()
    for previous, current in zip(ranges, ranges[1:]):
        if current[0] < previous[1]:
            raise ValueError(f"Overlapping targets: {previous[2]!r} and {current[2]!r}")


def describe(spec: WriteSpec, raw: bytes, value: Any) -> str:
    hexadecimal = int.from_bytes(raw, "little", signed=False)
    return (
        f"{spec.label:<20} | 0x{spec.address:08X} | {spec.data_type:<5} | "
        f"0x{hexadecimal:0{len(raw) * 2}X} | {value}"
    )


def main() -> int:
    args = build_parser().parse_args()
    if args.hz <= 0:
        raise SystemExit("--hz must be greater than zero")
    try:
        validate_targets(args.targets, args.operation)
    except ValueError as error:
        raise SystemExit(str(error)) from error

    interface = connect_pcsx2(args.dll_dir)
    originals: dict[WriteSpec, bytes] = {}
    target_values: dict[WriteSpec, Any] = {}

    print("Connected. Current and requested values:")
    for spec in args.targets:
        raw = read_bytes(interface, spec.address, type_size(spec.data_type))
        current = decode_value(raw, spec.data_type)
        originals[spec] = raw
        if spec.value_text.lower() == "current":
            target = current
        else:
            target = parse_scalar(spec.value_text, spec.data_type)
            encode_value(target, spec.data_type)
        target_values[spec] = target
        print("  current: " + describe(spec, raw, current))
        operation_label = "target" if args.operation == "write" else args.operation
        print(f"  {operation_label:<7}: {target}")

    if not args.apply:
        print("Preview only: no memory was changed. Add --apply to perform the operation.")
        return 0

    restore = args.restore if args.restore is not None else args.freeze

    def apply_targets() -> int:
        corrections = 0
        for spec in args.targets:
            size = type_size(spec.data_type)
            current_raw = read_bytes(interface, spec.address, size)
            current = decode_value(current_raw, spec.data_type)
            target = target_values[spec]
            desired = target if args.operation == "write" else masked_value(current, target, args.operation)
            desired_raw = encode_value(desired, spec.data_type)
            if current_raw != desired_raw:
                write_bytes(interface, spec.address, desired_raw)
                corrections += 1
        return corrections

    try:
        corrections = apply_targets()
        if not args.freeze:
            print(f"Applied operation to {len(args.targets)} target(s); writes={corrections}.")
            return 0

        print("Freeze active. Press Ctrl+C to stop.")
        total = corrections
        last_report = time.monotonic()
        while True:
            total += apply_targets()
            now = time.monotonic()
            if now - last_report >= 1.0:
                print(f"Corrections so far: {total}")
                last_report = now
            time.sleep(1.0 / args.hz)
    except KeyboardInterrupt:
        print("\nStopping.")
    finally:
        if restore:
            print("Restoring original state...")
            for spec in args.targets:
                original_raw = originals[spec]
                if args.operation == "write":
                    restored_raw = original_raw
                else:
                    current_raw = read_bytes(interface, spec.address, len(original_raw))
                    current = decode_value(current_raw, spec.data_type)
                    original = decode_value(original_raw, spec.data_type)
                    mask = target_values[spec]
                    restored = (current & ~mask) | (original & mask)
                    restored_raw = encode_value(restored, spec.data_type)
                write_bytes(interface, spec.address, restored_raw)
            print("Original state restored.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
