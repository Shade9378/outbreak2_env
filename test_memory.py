import os

os.add_dll_directory(r"C:\msys64\ucrt64\bin")

import time
import pcsx2_interface

HEALTH_ADDRESS = 0x004C69D4

def main():
    print("Connecting to PCSX2...")
    pcsx2_interface.connect()
    
    if not pcsx2_interface.is_connected():
        print("Failed to connect to PCSX2. Make sure the emulator is running and PINE is enabled.")
        return

    print("Connected. Reading health...")
    
    while True:
        try:
            raw_memory = pcsx2_interface.read_int32(HEALTH_ADDRESS)
            
            current_health = raw_memory & 0xFFFF
            
            max_health = (raw_memory >> 16) & 0xFFFF
            
            if max_health > 0:
                health_percentage = current_health / max_health
            else:
                health_percentage = 0.0
            
            print(f"HP: {current_health} / {max_health} | RL Normalized: {round(health_percentage, 3)}")
            
            time.sleep(0.5)
            
        except Exception as e:
            print(f"Error occurred: {e}")
            break

if __name__ == "__main__":
    main()