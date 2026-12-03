"""Shared, alignment-safe PCSX2 memory access helpers."""

from __future__ import annotations

import os
import struct
from typing import Any


DEFAULT_DLL_DIR = r"C:\msys64\ucrt64\bin"

TYPE_FORMATS = {
    "u8": "<B",
    "i8": "<b",
    "u16": "<H",
    "i16": "<h",
    "u32": "<I",
    "i32": "<i",
    "u64": "<Q",
    "i64": "<q",
    "f32": "<f",
    "f64": "<d",
    "bool8": "<?",
}

INTEGER_TYPES = {"u8", "i8", "u16", "i16", "u32", "i32", "u64", "i64"}
FLOAT_TYPES = {"f32", "f64"}


def parse_int(text: str) -> int:
    """Parse decimal, hexadecimal, octal, or binary integer text."""
    try:
        value = int(text, 0)
    except ValueError as error:
        raise ValueError(f"Invalid integer {text!r}") from error
    return value


def validate_address(address: int) -> None:
    if not 0 <= address <= 0xFFFFFFFF:
        raise ValueError(f"Address is outside the 32-bit range: {address!r}")


def type_size(data_type: str) -> int:
    try:
        return struct.calcsize(TYPE_FORMATS[data_type])
    except KeyError as error:
        supported = ", ".join(TYPE_FORMATS)
        raise ValueError(
            f"Unsupported type {data_type!r}. Supported types: {supported}"
        ) from error


def decode_value(data: bytes, data_type: str) -> Any:
    expected = type_size(data_type)
    if len(data) != expected:
        raise ValueError(
            f"{data_type} requires {expected} bytes, received {len(data)}"
        )
    return struct.unpack(TYPE_FORMATS[data_type], data)[0]


def parse_scalar(text: str, data_type: str) -> Any:
    type_size(data_type)
    if data_type == "bool8":
        normalized = text.strip().lower()
        if normalized in {"1", "true", "yes", "on"}:
            return True
        if normalized in {"0", "false", "no", "off"}:
            return False
        raise ValueError(f"Invalid bool8 value {text!r}")
    if data_type in FLOAT_TYPES:
        try:
            return float(text)
        except ValueError as error:
            raise ValueError(f"Invalid {data_type} value {text!r}") from error
    return parse_int(text)


def encode_value(value: Any, data_type: str) -> bytes:
    try:
        return struct.pack(TYPE_FORMATS[data_type], value)
    except KeyError:
        type_size(data_type)
        raise AssertionError("unreachable")
    except (struct.error, OverflowError) as error:
        raise ValueError(f"Value {value!r} does not fit {data_type}") from error


def u32_to_i32(value: int) -> int:
    value &= 0xFFFFFFFF
    return value - 0x100000000 if value >= 0x80000000 else value


def read_u32(interface: Any, address: int) -> int:
    validate_address(address)
    return interface.read_int32(address) & 0xFFFFFFFF


def write_u32(interface: Any, address: int, value: int) -> None:
    validate_address(address)
    interface.write_int32(address, u32_to_i32(value))


def read_bytes(interface: Any, address: int, count: int) -> bytes:
    """Read an arbitrary byte range using aligned 32-bit reads."""
    validate_address(address)
    if count < 0:
        raise ValueError("Byte count cannot be negative")
    if count == 0:
        return b""
    validate_address(address + count - 1)

    aligned_start = address & ~0x3
    aligned_end = (address + count + 3) & ~0x3
    buffer = bytearray()
    for word_address in range(aligned_start, aligned_end, 4):
        buffer.extend(read_u32(interface, word_address).to_bytes(4, "little"))
    offset = address - aligned_start
    return bytes(buffer[offset : offset + count])


def write_bytes(interface: Any, address: int, data: bytes) -> None:
    """Write an arbitrary byte range while preserving neighboring bytes."""
    validate_address(address)
    if not data:
        return
    validate_address(address + len(data) - 1)

    first_word = address & ~0x3
    last_word = (address + len(data) - 1) & ~0x3
    for word_address in range(first_word, last_word + 1, 4):
        original = bytearray(read_u32(interface, word_address).to_bytes(4, "little"))
        changed = False
        for byte_offset in range(4):
            absolute = word_address + byte_offset
            source_offset = absolute - address
            if 0 <= source_offset < len(data):
                original[byte_offset] = data[source_offset]
                changed = True
        if changed:
            write_u32(interface, word_address, int.from_bytes(original, "little"))


def read_typed(interface: Any, address: int, data_type: str) -> tuple[Any, bytes]:
    raw = read_bytes(interface, address, type_size(data_type))
    return decode_value(raw, data_type), raw


def write_typed(interface: Any, address: int, value: Any, data_type: str) -> None:
    write_bytes(interface, address, encode_value(value, data_type))


def connect_pcsx2(dll_dir: str | None = DEFAULT_DLL_DIR) -> Any:
    if os.name == "nt" and dll_dir:
        if not os.path.isdir(dll_dir):
            raise FileNotFoundError(f"DLL directory does not exist: {dll_dir}")
        os.add_dll_directory(dll_dir)

    import pcsx2_interface

    pcsx2_interface.connect()
    if not pcsx2_interface.is_connected():
        raise RuntimeError("Failed to connect to PCSX2. Make sure PINE is enabled.")
    return pcsx2_interface
