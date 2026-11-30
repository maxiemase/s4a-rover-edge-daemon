"""Runs the sensor process from live_detection_and_sensor.py against a simulated WitMotion
Modbus sensor, so the 250 ms schedule, drop counting, GPS filter, and reconnect logic can be
tested without hardware.

The simulated sensor:
- has no GPS fix for 1 s, then sends a false fix (14.43, -33.40) for 1.2 s, then a real one
- drops one reply in every 40 requests
- "disconnects the cable" between 5.0 s and 5.3 s

Usage (from the project folder):
    python tests/test_sensor.py
    python tests/test_sensor.py --split-only   # sensor refuses the 25-register read
"""
import csv
import multiprocessing as mp
import os
import struct
import sys
import tempfile
import threading
import time

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_DIR)
import live_detection_and_sensor as L  # noqa: E402

SPLIT_ONLY = "--split-only" in sys.argv
RUN_SECONDS = 12.0
T0 = time.monotonic()


def gps_words(nmea):
    v = int(round(nmea * 100000)) & 0xFFFFFFFF
    return v & 0xFFFF, v >> 16


class FakeSensor:
    opened = 0

    def __init__(self, port, baud, timeout):
        FakeSensor.opened += 1
        self.baud, self.resp, self.n = baud, b"", 0

    def reset_input_buffer(self):
        self.resp = b""

    def close(self):
        pass

    def write(self, req):
        addr, func, start, count = struct.unpack(">BBHH", req[:6])
        assert req[6:] == L.calculate_crc(req[:6]), "bad CRC in request"
        self.n += 1
        t = time.monotonic() - T0
        if 5.0 <= t < 5.3:
            raise L.serial.SerialException("device disconnected")
        if self.n % 40 == 0 or (SPLIT_ONLY and count > 12):  # lost reply
            self.resp = b""
            return
        regs = {r: 0 for r in range(0x34, 0x4D)}
        regs[0x36] = int(1.0 / 16 * 32768)   # accel z = 1 g
        regs[0x3D] = int(1.0 / 180 * 32768)  # 1 deg running slope
        regs[0x3E] = int(0.5 / 180 * 32768)  # 0.5 deg cross slope
        if t < 1.0:
            lat = lon = 0.0                       # no fix yet
        elif t < 2.2:
            lat, lon = 1425.7433, -3324.3069      # false fix (14.43, -33.40)
        else:
            lat, lon = 3758.2720 + (t - 2.2) * 0.00001, -8708.1476  # walking slowly
        regs[0x4B], regs[0x4C] = gps_words(lat)
        regs[0x49], regs[0x4A] = gps_words(lon)
        body = struct.pack(f">{count}H", *[regs[start + i] & 0xFFFF for i in range(count)])
        frame = struct.pack(">BBB", addr, 3, count * 2) + body
        self.resp = frame + L.calculate_crc(frame)
        time.sleep((len(req) + len(self.resp)) * 11 / self.baud + 0.01)  # wire time + latency

    def read(self, n):
        r, self.resp = self.resp[:n], b""
        return r


def main():
    L.serial.Serial = FakeSensor
    out = tempfile.mkdtemp(prefix="s4a_sensor_test_")
    csv_path, summary_path = os.path.join(out, "sensor.csv"), os.path.join(out, "summary.txt")
    shared = mp.Array("d", len(L.FIELDS))
    stop = threading.Event()
    threading.Timer(RUN_SECONDS, stop.set).start()
    L.sensor_process("FAKE", 9600, csv_path, summary_path, shared, stop)

    rows = list(csv.DictReader(open(csv_path)))
    mono = [float(r["Monotonic"]) for r in rows]
    gaps = [b - a for a, b in zip(mono, mono[1:])]
    avg_gap = sum(gaps) / len(gaps)
    lats = [float(r["Lat"]) for r in rows]
    fixes = [r for r in rows if float(r["Lat"]) != 0]

    checks = [
        ("one row per 250 ms slot (average gap 0.24-0.26 s)", 0.24 <= avg_gap <= 0.26, f"{avg_gap:.3f} s"),
        ("sequence numbers have no gaps", [int(r["Seq"]) for r in rows] == list(range(1, len(rows) + 1)), f"{len(rows)} rows"),
        ("false GPS fix never logged", not any(10 < x < 20 for x in lats), ""),
        ("real GPS fix accepted", bool(fixes), f"first at {fixes[0]['Lat']}, {fixes[0]['Lon']}" if fixes else "none"),
        ("disconnect detected and counted", any(r["Status"] != "OK" for r in rows), ""),
        ("reconnected after disconnect", FakeSensor.opened >= 2, f"{FakeSensor.opened} connections"),
        ("summary file written", os.path.exists(summary_path), summary_path),
    ]
    # Dr. O's review: percent-grade limits, compound flags, vibration RMS, GPS in meters
    checks += [
        ("ADA limits are atan(2%) / atan(5%) + 0.30 deg", abs(L.ADA_CROSS_DEG - 1.446) < 0.001
         and abs(L.ADA_RUN_DEG - 3.162) < 0.001, f"{L.ADA_CROSS_DEG:.3f} / {L.ADA_RUN_DEG:.3f} deg"),
        ("2.5% cross slope (1.43 deg) not flagged, 2.6% (1.49 deg) flagged",
         L.get_ada_flag(1.0, 0.0, 1.43) == "OK" and L.get_ada_flag(1.0, 0.0, 1.49) == "High Cross Slope", ""),
        ("compound violations all kept", L.get_ada_flag(1.5, 3.5, -2.0)
         == "High Cross Slope|High Running Slope|Vertical Shock", L.get_ada_flag(1.5, 3.5, -2.0)),
        ("percent grade: 2.862 deg = 5.00%", abs(L.deg_to_grade_pct(2.862) - 5.0) < 0.01,
         f"{L.deg_to_grade_pct(2.862):.3f}%"),
        ("GPS distance: 0.001 deg of latitude = 111.2 m", abs(L.gps_distance_m(37.96, -87.17, 37.961, -87.17)
                                                            - 111.19) < 0.1, ""),
        ("GPS distance: 0.001 deg of longitude at 37.96 N = 87.7 m",
         abs(L.gps_distance_m(37.96, -87.17, 37.96, -87.169) - 87.69) < 0.1, ""),
        ("new columns logged (grades, AccelZ RMS ~0 at rest, GPS error)",
         all(k in rows[0] for k in ("RunningGrade(%)", "CrossGrade(%)", "AccelZ_RMS(g)", "GpsErr(m)"))
         and all(float(r["AccelZ_RMS(g)"]) < 0.01 for r in rows if r["Status"] == "OK"),
         f"cross grade {fixes[-1]['CrossGrade(%)'] if fixes else '?'}%, GPS error {fixes[-1]['GpsErr(m)'] if fixes else '?'} m"),
    ]
    if SPLIT_ONLY:
        checks.append(("fell back to two smaller reads", "split" in open(summary_path).read(), ""))

    print("\nResults:")
    for name, ok, detail in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f" ({detail})" if detail else ""))
    failed = sum(not ok for _, ok, _ in checks)
    print(f"\n{len(checks) - failed} passed, {failed} failed. Output in {out}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
