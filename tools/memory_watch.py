"""Watch one or more typed PCSX2 addresses and report value changes."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import math
import time
from typing import Any

from pcsx2_memory import (
    DEFAULT_DLL_DIR,
    FLOAT_TYPES,
    TYPE_FORMATS,
    connect_pcsx2,
    parse_int,
    read_typed,
)


@dataclass(frozen=True)
class WatchSpec:
    label: str
    address: int
    data_type: str
    maximum: float | None = None
    scale: float | None = None


def parse_watch_spec(text: str) -> WatchSpec:
    """Parse ``[LABEL=]ADDRESS[:TYPE[:max=N][:scale=N]]``."""
    parts = text.split(":")
    head = parts.pop(0)
    if "=" in head:
        label, address_text = head.split("=", 1)
        if not label:
            raise ValueError("Watch label cannot be empty")
    else:
        address_text = head
        label = address_text

    address = parse_int(address_text)
    data_type = parts.pop(0) if parts and "=" not in parts[0] else "u32"
    if data_type not in TYPE_FORMATS:
        raise ValueError(f"Unsupported type {data_type!r}")

    options: dict[str, float] = {}
    for option in parts:
        if "=" not in option:
            raise ValueError(f"Invalid watch option {option!r}")
        key, value = option.split("=", 1)
        if key not in {"max", "scale"}:
            raise ValueError(f"Unknown watch option {key!r}")
        if key in options:
            raise ValueError(f"Duplicate watch option {key!r}")
        options[key] = float(value)

    maximum = options.get("max")
    if maximum == 0:
        raise ValueError("max cannot be zero")
    return WatchSpec(label, address, data_type, maximum, options.get("scale"))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Watch typed values at one or more PCSX2 memory addresses.",
        epilog=(
            "Spec format: [LABEL=]ADDRESS[:TYPE[:max=N][:scale=N]]. "
            "Example: health=0x004C6350:i32:max=2000"
        ),
    )
    parser.add_argument("addresses", nargs="+", type=parse_watch_spec)
    parser.add_argument("--interval", type=float, default=0.05, help="Poll interval in seconds.")
    parser.add_argument("--print-all", action="store_true", help="Print every sample, not only changes.")
    parser.add_argument("--epsilon", type=float, default=0.0001, help="Float change threshold.")
    parser.add_argument("--dll-dir", default=DEFAULT_DLL_DIR)
    return parser


def changed(old: Any, new: Any, data_type: str, epsilon: float) -> bool:
    if old is None:
        return True
    if data_type in FLOAT_TYPES:
        if math.isnan(old) and math.isnan(new):
            return False
        if math.isnan(old) or math.isnan(new):
            return True
        return abs(new - old) > epsilon
    return old != new


def format_sample(spec: WatchSpec, value: Any, raw: bytes) -> str:
    raw_number = int.from_bytes(raw, "little", signed=False)
    fields = [
        f"{spec.label:<20}",
        f"0x{spec.address:08X}",
        spec.data_type,
        f"raw=0x{raw_number:0{len(raw) * 2}X}",
        f"value={value}",
    ]
    if spec.scale is not None:
        fields.append(f"scaled={value * spec.scale:.8g}")
    if spec.maximum is not None:
        normalized = max(0.0, min(1.0, float(value) / spec.maximum))
        fields.extend((f"normalized={normalized:.6f}", f"percent={normalized * 100:.2f}%"))
    fields.append("bytes=" + " ".join(f"{byte:02X}" for byte in raw))
    return " | ".join(fields)


def main() -> int:
    args = build_parser().parse_args()
    if args.interval <= 0:
        raise SystemExit("--interval must be greater than zero")
    if args.epsilon < 0:
        raise SystemExit("--epsilon cannot be negative")

    interface = connect_pcsx2(args.dll_dir)
    previous = {index: None for index in range(len(args.addresses))}
    started = time.monotonic()
    print("Connected. Press Ctrl+C to stop.")

    try:
        while True:
            for index, spec in enumerate(args.addresses):
                value, raw = read_typed(interface, spec.address, spec.data_type)
                if args.print_all or changed(previous[index], value, spec.data_type, args.epsilon):
                    elapsed = time.monotonic() - started
                    print(f"[{elapsed:9.4f}s] {format_sample(spec, value, raw)}")
                previous[index] = value
            time.sleep(args.interval)
    except KeyboardInterrupt:
        print("\nStopped.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
