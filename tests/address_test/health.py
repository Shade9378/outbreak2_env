import os
os.add_dll_directory(r"C:\msys64\ucrt64\bin")

import time
import pcsx2_interface


HEALTH_ADDRESS = 0x004C6350
MAX_HEALTH = 2000


def clamp(value, low=0.0, high=1.0):
    return max(low, min(high, value))


def read_health_raw() -> int:
    return pcsx2_interface.read_int32(HEALTH_ADDRESS)


def health_normalized(raw_health: int) -> float:
    return clamp(raw_health / MAX_HEALTH)


def main():
    print("Connecting to PCSX2 IPC Server...")
    pcsx2_interface.connect()

    if not pcsx2_interface.is_connected():
        print("Fatal Error: Failed to connect to PCSX2 IPC.")
        return

    print("Connection established. Reading health...")
    print(f"Address: 0x{HEALTH_ADDRESS:08X}")
    print(f"Max health: {MAX_HEALTH}")
    print()

    last_health = None

    while True:
        try:
            raw_health = read_health_raw()
            health_norm = health_normalized(raw_health)

            delta = None if last_health is None else raw_health - last_health
            last_health = raw_health

            print(
                f"raw={raw_health:6d} | "
                f"health={health_norm * 100:6.2f}% | "
                f"normalized={health_norm:.4f} | "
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