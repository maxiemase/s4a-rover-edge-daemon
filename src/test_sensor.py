import serial
import argparse
import time

def main():
    parser = argparse.ArgumentParser(description="Test WitMotion WTGAHRS3-485 Sensor")
    parser.add_argument("--port", type=str, default="/dev/ttyUSB0", help="Serial port (e.g. /dev/ttyUSB0 or COM3)")
    parser.add_argument("--baud", type=int, default=9600, help="Baudrate (try 9600 or 115200)")
    args = parser.parse_args()

    print(f"Attempting to connect to {args.port} at {args.baud} baud...")
    
    try:
        ser = serial.Serial(args.port, args.baud, timeout=1)
        print("Successfully opened port!")
    except Exception as e:
        print(f"ERROR opening port: {e}")
        print("Did you run 'sudo chmod 666 /dev/ttyUSB0' ?")
        return

    print("Waiting for data... (Press Ctrl+C to stop)")
    
    try:
        while True:
            # Read whatever is in the buffer
            if ser.in_waiting > 0:
                data = ser.read(ser.in_waiting)
                
                # Print raw hex to see exactly what the sensor is sending
                hex_data = " ".join([f"{b:02X}" for b in data])
                print(f"Raw received: {hex_data}")
                
                # Check for WitMotion header (0x55)
                if 0x55 in data:
                    print("--> Found WitMotion Header (0x55)! Active Output is working.")
                
            time.sleep(0.1)
    except KeyboardInterrupt:
        print("\nExiting.")
    finally:
        ser.close()

if __name__ == "__main__":
    main()
