import argparse
import json
import os
import struct
import time
from pathlib import Path

import msvcrt


# Confirmed authoritative Alyssa movement-position addresses
PLAYER_POS_A_ADDR = 0x004C5E48
PLAYER_POS_B_ADDR = 0x004C5E50

# Required for pcsx2_interface on this Windows/MSYS2 setup
DEFAULT_DLL_DIR = r"C:\msys64\ucrt64\bin"

POLL_INTERVAL = 0.1


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Log calibration points by matching live PCSX2 memory coordinates "
            "to semantic grid row/col."
        )
    )

    parser.add_argument(
        "output_file",
        help="Output calibration points JSON file.",
    )

    parser.add_argument(
        "--grid-width",
        type=int,
        default=64,
        help="Semantic grid width. Default: 64.",
    )

    parser.add_argument(
        "--grid-height",
        type=int,
        default=64,
        help="Semantic grid height. Default: 64.",
    )

    parser.add_argument(
        "--dll-dir",
        default=DEFAULT_DLL_DIR,
        help=f"Directory containing required MSYS2 DLLs. Default: {DEFAULT_DLL_DIR}",
    )

    parser.add_argument(
        "--append",
        action="store_true",
        help="Append to an existing calibration points file instead of overwriting.",
    )

    return parser.parse_args()


def setup_pcsx2_interface(dll_dir):
    """
    Import pcsx2_interface after adding the DLL directory.

    This is needed on this Windows setup because pcsx2_interface depends on
    MSYS2/MinGW runtime DLLs.
    """
    if dll_dir:
        os.add_dll_directory(dll_dir)

    import pcsx2_interface

    return pcsx2_interface


def read_u32(pcsx2_interface, address: int) -> int:
    """
    pcsx2_interface does not have read_uint32,
    so read signed int32 and reinterpret it as unsigned.
    """
    return pcsx2_interface.read_int32(address) & 0xFFFFFFFF


def read_float32(pcsx2_interface, address: int) -> float:
    raw = read_u32(pcsx2_interface, address)
    return struct.unpack("<f", struct.pack("<I", raw))[0]


def load_existing_points(output_file):
    path = Path(output_file)

    if not path.exists():
        return []

    with open(path, "r", encoding="utf-8") as f:
        points = json.load(f)

    if not isinstance(points, list):
        raise ValueError("Existing calibration file must contain a JSON list.")

    return points


def save_points(points, output_file):
    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(points, f, indent=4)


def ask_for_grid_position(grid_width, grid_height):
    label = input("Label: ").strip()

    row = int(input("Grid row: ").strip())
    col = int(input("Grid col: ").strip())

    if not (0 <= row < grid_height):
        raise ValueError(f"Grid row must be between 0 and {grid_height - 1}.")

    if not (0 <= col < grid_width):
        raise ValueError(f"Grid col must be between 0 and {grid_width - 1}.")

    return label, row, col


def connect_to_pcsx2(pcsx2_interface):
    print("Connecting to PCSX2...")
    pcsx2_interface.connect()

    if not pcsx2_interface.is_connected():
        raise RuntimeError("Failed to connect to PCSX2 IPC.")

    print("Connected.")


def read_current_position(pcsx2_interface):
    pos_a = read_float32(pcsx2_interface, PLAYER_POS_A_ADDR)
    pos_b = read_float32(pcsx2_interface, PLAYER_POS_B_ADDR)

    return pos_a, pos_b


def print_settings(args):
    print()
    print("Calibration logging settings:")
    print(f"  output_file = {args.output_file}")
    print(f"  pos_a_addr  = 0x{PLAYER_POS_A_ADDR:08X}")
    print(f"  pos_b_addr  = 0x{PLAYER_POS_B_ADDR:08X}")
    print(f"  grid_size   = {args.grid_width}x{args.grid_height}")
    print(f"  append      = {args.append}")
    print()
    print("Controls:")
    print("  s = save current position as calibration point")
    print("  q = quit and save")
    print()
    print("When saving, enter the corresponding grid row/col from your semantic map.")
    print("Example: spawn, 42, 18")
    print()


def main():
    args = parse_args()

    pcsx2_interface = setup_pcsx2_interface(args.dll_dir)

    if args.append:
        points = load_existing_points(args.output_file)
    else:
        points = []

    try:
        connect_to_pcsx2(pcsx2_interface)
    except RuntimeError as e:
        print(f"Fatal Error: {e}")
        return

    print_settings(args)

    while True:
        pos_a, pos_b = read_current_position(pcsx2_interface)

        print(
            f"\rpos_a={pos_a:12.4f} | pos_b={pos_b:12.4f} | saved={len(points)}",
            end="",
            flush=True,
        )

        if msvcrt.kbhit():
            key = msvcrt.getwch().lower()

            if key == "s":
                print()

                try:
                    label, row, col = ask_for_grid_position(
                        grid_width=args.grid_width,
                        grid_height=args.grid_height,
                    )
                except ValueError as e:
                    print(f"Invalid point: {e}")
                    print()
                    continue

                point = {
                    "label": label,
                    "pos_a": pos_a,
                    "pos_b": pos_b,
                    "grid_row": row,
                    "grid_col": col,
                }

                points.append(point)
                save_points(points, args.output_file)

                print(f"Saved: {point}")
                print()

            elif key == "q":
                print()
                save_points(points, args.output_file)
                print(f"Saved {len(points)} points to {args.output_file}")
                break

        time.sleep(POLL_INTERVAL)


if __name__ == "__main__":
    main()