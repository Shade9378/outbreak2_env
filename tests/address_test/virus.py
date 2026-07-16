import os
os.add_dll_directory(r"C:\msys64\ucrt64\bin")

import time
import pcsx2_interface


HEALTH_ADDRESS = 0x004C6350
MAX_HEALTH = 2000
POLL_INTERVAL = 0.5


def clamp(value, low=0.0, high=1.0):
    return max(low, min(high, value))


def connect_to_pcsx2():
    print("Connecting to PCSX2 IPC Server...")
    pcsx2_interface.connect()

    if not pcsx2_interface.is_connected():
        raise RuntimeError("Failed to connect to PCSX2 IPC.")

    print("Connection established.")


def read_i32(address: int) -> int:
    return pcsx2_interface.read_int32(address)


def health_normalized(raw_health: int) -> float:
    return clamp(raw_health / MAX_HEALTH)


def main():
    try:
        connect_to_pcsx2()
    except RuntimeError as e:
        print(f"Fatal Error: {e}")
        return

    print("Reading health...")
    print(f"Address: 0x{HEALTH_ADDRESS:08X}")
    print(f"Max health: {MAX_HEALTH}")
    print()

    last_raw = None

    while True:
        try:
            raw = read_i32(HEALTH_ADDRESS)
            normalized = health_normalized(raw)
            percent = normalized * 100.0

            delta = None if last_raw is None else raw - last_raw
            last_raw = raw

            print(
                f"raw={raw:6d} | "
                f"health={percent:6.2f}% | "
                f"normalized={normalized:.4f} | "
                f"delta={delta}"
            )

            time.sleep(POLL_INTERVAL)

        except KeyboardInterrupt:
            print("\nStopped.")
            break

        except Exception as e:
            print(f"Memory read error: {e}")
            break


if __name__ == "__main__":
    main()