import os
os.add_dll_directory(r"C:\msys64\ucrt64\bin")

import time
import pcsx2_interface

VIRUS_ADDRESS = 0x004C69D4

VIRUS_MAX_RAW = 201600

VIRUS_START_RAW = 0


def clamp(value, low=0.0, high=1.0):
    return max(low, min(high, value))


def read_u32(address: int) -> int:
    """
    pcsx2_interface does not have read_uint32,
    so read signed int32 and reinterpret it as unsigned.
    """
    raw_i32 = pcsx2_interface.read_int32(address)
    return raw_i32 & 0xFFFFFFFF


def virus_percentage(raw_value: int) -> float:
    """
    Convert raw infection counter into percentage.

    If VIRUS_START_RAW = 0:
        percent = raw / max * 100

    If VIRUS_START_RAW is nonzero:
        percent = (raw - start) / (max - start) * 100
    """
    denominator = VIRUS_MAX_RAW - VIRUS_START_RAW

    if denominator <= 0:
        return 0.0

    normalized = (raw_value - VIRUS_START_RAW) / denominator
    normalized = clamp(normalized)

    return normalized * 100.0


def main():
    print("Connecting to PCSX2 IPC Server...")
    pcsx2_interface.connect()

    if not pcsx2_interface.is_connected():
        print("Fatal Error: Failed to connect to PCSX2 IPC.")
        return

    print("Connection established. Reading virus gauge candidate...")
    print(f"Address: 0x{VIRUS_ADDRESS:08X}")
    print(f"Max raw threshold: {VIRUS_MAX_RAW}")
    print(f"Start raw baseline: {VIRUS_START_RAW}")
    print()

    last_raw = None

    while True:
        try:
            raw = read_u32(VIRUS_ADDRESS)
            percent = virus_percentage(raw)

            delta = None if last_raw is None else raw - last_raw
            last_raw = raw

            print(
                f"raw={raw:6d} | "
                f"hex=0x{raw:08X} | "
                f"virus={percent:6.2f}% | "
                f"normalized={percent / 100.0:.4f} | "
                f"delta={delta}"
            )

            time.sleep(0.5)

        except KeyboardInterrupt:
            print("\nStopped.")
            break

        except Exception as e:
            print(f"Memory read error: {e}")
            break


if __name__ == "__main__":
    main()