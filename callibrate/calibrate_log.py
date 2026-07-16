import os
os.add_dll_directory(r"C:\msys64\ucrt64\bin")

import json
import struct
import time
import msvcrt

import pcsx2_interface


PLAYER_POS_A_ADDR = 0x004C5E48
PLAYER_POS_B_ADDR = 0x004C5E50

OUTPUT_FILE = "near_zoo_calibration_points.json"


def read_u32(address: int) -> int:
    return pcsx2_interface.read_int32(address) & 0xFFFFFFFF


def read_float32(address: int) -> float:
    raw = read_u32(address)
    return struct.unpack("<f", struct.pack("<I", raw))[0]


def save_points(points):
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(points, f, indent=4)


def main():
    print("Connecting to PCSX2...")
    pcsx2_interface.connect()

    if not pcsx2_interface.is_connected():
        print("Failed to connect to PCSX2 IPC.")
        return

    print("Connected.")
    print()
    print("Controls:")
    print("  s = save current position as calibration point")
    print("  q = quit and save")
    print()
    print("When saving, enter the corresponding grid row/col from your 64x64 map.")
    print("Example: spawn, 42, 18")
    print()

    points = []

    while True:
        pos_a = read_float32(PLAYER_POS_A_ADDR)
        pos_b = read_float32(PLAYER_POS_B_ADDR)

        print(
            f"\rpos_a={pos_a:12.4f} | pos_b={pos_b:12.4f} | saved={len(points)}",
            end="",
            flush=True,
        )

        if msvcrt.kbhit():
            key = msvcrt.getwch().lower()

            if key == "s":
                print()
                label = input("Label: ").strip()
                row = int(input("Grid row: ").strip())
                col = int(input("Grid col: ").strip())

                point = {
                    "label": label,
                    "pos_a": pos_a,
                    "pos_b": pos_b,
                    "grid_row": row,
                    "grid_col": col,
                }

                points.append(point)
                save_points(points)

                print(f"Saved: {point}")
                print()

            elif key == "q":
                print()
                save_points(points)
                print(f"Saved {len(points)} points to {OUTPUT_FILE}")
                break

        time.sleep(0.1)


if __name__ == "__main__":
    main()