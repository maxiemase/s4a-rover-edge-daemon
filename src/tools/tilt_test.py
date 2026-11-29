"""Step 2 desk tilt test: reads the real WitMotion sensor and prints AngleX / AngleY live, so you can
tilt it left/right and forward/back and check that small tilts show up as small positive AND negative
angles (for example +1.5 and -1.5 degrees, never +358.5).

It uses the same Modbus read and to_int16() conversion as live_detection_and_sensor.py, and prints the
raw 16-bit word next to the converted value, so the output itself shows the signed conversion working.
Values are NOT smoothed or tared here, so they are the sensor's own readings.

Usage (on the Jetson, from the jetson_transfer folder):
    python3 tools/tilt_test.py --port /dev/ttyUSB0 --baud 9600 --seconds 40
    python3 tools/tilt_test.py --self-test        # conversion examples only, no sensor needed
"""
import argparse
import csv
import os
import sys
import time
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from live_detection_and_sensor import (BLOCK_COUNT, BLOCK_START, SENSOR_ADDRESS, SPLIT_BLOCKS,  # noqa: E402
                                       poll_sensor, serial_timeout, to_int16)


def degrees(raw):
    return to_int16(raw) / 32768.0 * 180.0


def self_test():
    print("to_int16() conversion examples (raw Modbus word -> signed value -> AngleX degrees):")
    for raw in (0, 91, 273, 32767, 32768, 65263, 65445, 65535):
        print(f"  raw {raw:5d} (0x{raw:04X}) -> {to_int16(raw):+6d} -> {degrees(raw):+8.3f} deg")
    print("Without the conversion, raw 65263 would read as", f"{65263 / 32768.0 * 180.0:.1f} deg instead of -1.5 deg.")


def main():
    parser = argparse.ArgumentParser(description="Desk tilt test for the WitMotion sensor (Step 2)")
    parser.add_argument("--port", default="/dev/ttyUSB0")
    parser.add_argument("--baud", type=int, default=9600)
    parser.add_argument("--seconds", type=float, default=40.0, help="How long to run")
    parser.add_argument("--interval", type=float, default=0.5, help="Seconds between printed readings")
    parser.add_argument("--output-dir", default="logs", help="Where the CSV copy of the readings is saved")
    parser.add_argument("--self-test", action="store_true", help="Only print conversion examples")
    args = parser.parse_args()

    self_test()
    if args.self_test:
        return

    import serial
    ser = serial.Serial(args.port, args.baud, timeout=serial_timeout(args.baud))
    print(f"\nConnected to {args.port} @ {args.baud} baud (Modbus address 0x{SENSOR_ADDRESS:02X})")

    # Same read as the main script: one 25-register read, or the 2-block fallback if the sensor refuses it
    split = False
    if poll_sensor(ser, False) is None and poll_sensor(ser, False) is None:
        split = True
    print(f"Read mode: {'split (2 reads: ' + str(SPLIT_BLOCKS) + ')' if split else f'single {BLOCK_COUNT}-register read from 0x{BLOCK_START:02X}'}")
    print("Tilt the sensor slowly LEFT and RIGHT, then FORWARD and BACK. Note which angle changes for each.\n")

    os.makedirs(args.output_dir, exist_ok=True)
    path = os.path.join(args.output_dir, f"step2_tilt_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv")
    header = ["Time", "Raw0x3D", "Int16_0x3D", "AngleX_deg", "Raw0x3E", "Int16_0x3E", "AngleY_deg", "AngleZ_deg"]
    print(f"{'time':>8}  {'raw 0x3D':>8} {'int16':>7} {'AngleX':>8}   {'raw 0x3E':>8} {'int16':>7} {'AngleY':>8}   {'AngleZ':>8}")
    seen = {"x+": False, "x-": False, "y+": False, "y-": False}
    start = time.monotonic()
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        while time.monotonic() - start < args.seconds:
            regs = poll_sensor(ser, split)
            t = time.monotonic() - start
            if regs is None:
                print(f"{t:8.1f}  (no reply)")
            else:
                rx, ry, rz = regs[0x3D], regs[0x3E], regs[0x3F]
                ax, ay, az = degrees(rx), degrees(ry), degrees(rz)
                seen["x+"] |= ax >= 0.5
                seen["x-"] |= ax <= -0.5
                seen["y+"] |= ay >= 0.5
                seen["y-"] |= ay <= -0.5
                print(f"{t:8.1f}  {rx:8d} {to_int16(rx):+7d} {ax:+8.2f}   {ry:8d} {to_int16(ry):+7d} {ay:+8.2f}   {az:+8.2f}")
                writer.writerow([f"{t:.2f}", rx, to_int16(rx), f"{ax:.3f}", ry, to_int16(ry), f"{ay:.3f}", f"{az:.3f}"])
                f.flush()
            time.sleep(args.interval)
    ser.close()

    print("\nResult:")
    print(f"  AngleX went positive (>= +0.5 deg): {'yes' if seen['x+'] else 'NO'},  negative (<= -0.5 deg): {'yes' if seen['x-'] else 'NO'}")
    print(f"  AngleY went positive (>= +0.5 deg): {'yes' if seen['y+'] else 'NO'},  negative (<= -0.5 deg): {'yes' if seen['y-'] else 'NO'}")
    print(f"  Readings saved to {path}")


if __name__ == "__main__":
    main()
