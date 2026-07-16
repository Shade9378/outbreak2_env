import os
os.add_dll_directory(r"C:\msys64\ucrt64\bin")

import time
import struct
import math
import pcsx2_interface

# Put candidate movement/position addresses here.
# If you only have one address, put one.
# If you suspect X/Y/Z are nearby, put all 2-3 candidates.
CANDIDATE_ADDRESSES = [
     0x004C5E48,
     0x004C5E50,
]
WRITE_HZ = 60
RESTORE_ON_EXIT = True


def read_u32(address: int) -> int:
    raw_i32 = pcsx2_interface.read_int32(address)
    return raw_i32 & 0xFFFFFFFF


def write_u32(address: int, value: int):
    value = value & 0xFFFFFFFF
    pcsx2_interface.write_int32(address, value)


def u32_to_float(value: int) -> float:
    return struct.unpack("<f", struct.pack("<I", value & 0xFFFFFFFF))[0]


def sane_float(value: float) -> str:
    if math.isfinite(value) and -1_000_000.0 < value < 1_000_000.0:
        return f"{value:.6f}"
    return "not sane"


def main():
    addresses = [addr for addr in CANDIDATE_ADDRESSES if addr != 0]

    if not addresses:
        print("Put at least one candidate address in CANDIDATE_ADDRESSES.")
        return

    print("Connecting to PCSX2...")
    pcsx2_interface.connect()

    if not pcsx2_interface.is_connected():
        print("Failed to connect to PCSX2. Make sure PINE is enabled.")
        return

    print("Connected.")
    print()

    # Capture original values.
    frozen_values = {}

    for addr in addresses:
        raw = read_u32(addr)
        frozen_values[addr] = raw

        print(
            f"Address 0x{addr:08X} | "
            f"raw=0x{raw:08X} / {raw} | "
            f"float={sane_float(u32_to_float(raw))}"
        )

    print()
    print("[MOVEMENT FREEZE ACTIVE]")
    print("Go back to the game and try to move.")
    print("If these are real position/movement addresses, the character should get stuck, rubber-band, or become unable to move.")
    print("Press Ctrl+C to stop.")
    print()

    last_print = time.time()

    try:
        while True:
            # Read before writing so we can see whether the game tried to change it.
            changes = []

            for addr, frozen_raw in frozen_values.items():
                current_raw = read_u32(addr)

                if current_raw != frozen_raw:
                    changes.append((addr, current_raw, frozen_raw))

                write_u32(addr, frozen_raw)

            now = time.time()
            if now - last_print >= 1.0:
                if changes:
                    print("Game tried to change these values; freezing them back:")
                    for addr, current_raw, frozen_raw in changes[:10]:
                        print(
                            f"  0x{addr:08X}: "
                            f"current=0x{current_raw:08X} / {current_raw} "
                            f"-> frozen=0x{frozen_raw:08X} / {frozen_raw}"
                        )
                else:
                    print("No changes detected in frozen addresses.")

                last_print = now

            time.sleep(1.0 / WRITE_HZ)

    except KeyboardInterrupt:
        print("\nStopping movement freeze...")

    except Exception as e:
        print(f"\nError occurred: {e}")

    finally:
        if RESTORE_ON_EXIT:
            print("Restoring original values...")
            for addr, raw in frozen_values.items():
                try:
                    write_u32(addr, raw)
                    print(f"  Restored 0x{addr:08X} to 0x{raw:08X}")
                except Exception as e:
                    print(f"  Failed to restore 0x{addr:08X}: {e}")
            print("Done.")


if __name__ == "__main__":
    main()