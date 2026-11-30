'''
Sidewalks4All live detection + WitMotion WTGAHRS3-485 sensor logger.

Run on the Jetson (the model can be best.pt or an exported TensorRT best.engine):
bash
python3 live_detection_and_sensor.py --model models/best.pt --port /dev/ttyUSB0 --baud 9600 --source 0 --tare --tegrastats

How it works:
- The sensor runs in its own process on a fixed 250 ms schedule, so slow inference can never delay it.
- Every 250 ms slot writes exactly one sensor row with a sequence number and a status
  (OK / STALE / NO_SENSOR), and skipped slots are counted, so the dropped-record rate is measured.
- FPS and inference time are written to perf_*.csv every 5 s (baseline for the problem statement).
- Logs are flushed every row and fsync'd once per second, video is written in short segments,
  and Ctrl+C / SIGTERM shut down cleanly, so a crash or power cut loses at most ~1 s of logs.
- Privacy: people are found with a standard COCO-trained YOLO model (models/yolov8n.pt) and pixelated
  before anything is drawn, shown, or saved. The sidewalk model still sees the original frame. The time
  this takes is written to perf_*.csv. Vehicles (and so license plates) are blurred only if added
  with --blur-classes.
'''

import argparse
import csv
import math
import multiprocessing as mp
import os
import shutil
import signal
import struct
import subprocess
import time
from datetime import datetime

import cv2
import numpy as np
import serial

# --- WitMotion sensor (Modbus RTU over RS485) ---
SENSOR_ADDRESS = 0x50  # Default device address for this RS485 sensor
POLL_PERIOD_S = 0.25   # One sensor record every 250 ms

# One read covers 0x34..0x4C: accel (0x34), angular velocity (0x37), magnetometer (0x3A), angles (0x3D),
# temperature/status/pressure/height (0x40-0x48), lon (0x49-0x4A), lat (0x4B-0x4C).
# 25 registers is far below the Modbus limit of 125, and replaces the old 4 polls + 4 sleeps (~385 ms).
BLOCK_START = 0x34
BLOCK_COUNT = 25
# Fallback if the sensor refuses the 25-register read: motion block + GPS block
SPLIT_BLOCKS = ((0x34, 12), (0x49, 4))
BLOCK_FAILS_BEFORE_SPLIT = 8

SMOOTH_LEN = 4  # Moving average over 4 x 250 ms = 1 s (angles, vertical vibration RMS, GPS position)

# ADA / PROWAG limits are percent grades (G = tan(angle) x 100), not degrees:
#   cross slope 2% -> atan(0.02) = 1.146 deg, running slope 5% -> atan(0.05) = 2.862 deg.
# Plus 0.30 deg for the tolerance of the digital level used to check the sensor (desk tilt test):
ADA_LEVEL_TOL_DEG = 0.30
ADA_CROSS_DEG = math.degrees(math.atan(0.02)) + ADA_LEVEL_TOL_DEG  # 1.45 deg
ADA_RUN_DEG = math.degrees(math.atan(0.05)) + ADA_LEVEL_TOL_DEG    # 3.16 deg
SHOCK_HIGH_G, SHOCK_LOW_G = 1.35, 0.65  # Instantaneous vertical acceleration outside this band = shock

# GPS filter, in meters so it behaves the same at any latitude (1 deg of longitude is 111 km at the
# equator but about 88 km in Evansville). A first fix, or a jump > GPS_MAX_JUMP_M, is only accepted once
# the new position has stayed within GPS_CONSISTENT_M from tick to tick for GPS_CONFIRM_S.
EARTH_RADIUS_M = 6371000.0
GPS_MAX_JUMP_M = 5000.0
GPS_CONSISTENT_M = 8.0
GPS_CONFIRM_S = 2.0

FSYNC_INTERVAL_S = 1.0  # Worst-case log loss on a power cut
PERF_INTERVAL_S = 5.0   # How often FPS / inference time are written to the perf log

# Latest sensor state, shared between the sensor process and the detection process
FIELDS = ['lat', 'lon', 'angle_x', 'angle_y', 'angle_z',
          'accel_x', 'accel_y', 'accel_z', 'angvel_x', 'angvel_y', 'angvel_z',
          'raw_x', 'raw_y', 'tare_x', 'tare_y', 'last_ok_mono', 'accel_z_rms', 'gps_err_m']
IDX = {name: i for i, name in enumerate(FIELDS)}

SENSOR_HEADER = ["Seq", "Timestamp", "Monotonic", "Status", "Lat", "Lon", "VerticalAccelZ(g)", "AngVelZ(deg/s)",
                 "AngleX(RunningSlope)", "AngleY(CrossSlope)", "AngleZ(Heading)", "ADA_Flags",
                 "RunningGrade(%)", "CrossGrade(%)", "AccelZ_RMS(g)", "GpsErr(m)"]
DETECTION_HEADER = ["Timestamp", "Monotonic", "Frame", "Class", "Conf", "Lat", "Lon", "AngleX(RunningSlope)",
                    "AngleY(CrossSlope)", "VerticalAccelZ(g)", "ADA_Flags", "SensorAge(ms)", "BBox(x1,y1,x2,y2)"]
PERF_HEADER = ["Timestamp", "Monotonic", "Frames", "FPS", "AvgInferenceMs", "AvgBlurMs", "AvgLoopMs", "TotalFrames"]

# --- Privacy blurring ---
# OpenCV's face detectors were tried first, but on our Evansville photos every "face" they found was
# sidewalk texture, grass, or a shadow, so they would have pixelated the defects themselves.
_HERE = os.path.dirname(os.path.abspath(__file__))
# models/ next to this script (Jetson kit), or one folder up (GitHub repo layout: src/ and models/)
DEFAULT_BLUR_MODEL = next((p for p in (os.path.join(_HERE, "models", "yolov8n.pt"),
                                       os.path.join(_HERE, "..", "models", "yolov8n.pt")) if os.path.exists(p)),
                          os.path.join(_HERE, "models", "yolov8n.pt"))
BLUR_PAD = 0.10        # Grow each box by 10% on every side
BLUR_BLOCKS = 24       # The longer side of a blurred box is shown as about 24 blocks (a face becomes 2-4 blocks)

stop_requested = False


def request_stop(signum, frame):
    global stop_requested
    stop_requested = True


def now_str():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]


def snapshot(shared):
    with shared.get_lock():
        return {name: shared[i] for name, i in IDX.items()}


class DurableCsv:
    """CSV kept open for the whole run. Rows are flushed on every commit() (survives a crash of
    this process) and fsync'd at most once per second (survives a power cut, losing <= ~1 s)."""

    def __init__(self, path, header):
        self.f = open(path, mode='w', newline='')
        self.writer = csv.writer(self.f)
        self.last_sync = 0.0
        self.writer.writerow(header)
        self.commit()

    def writerow(self, row):
        self.writer.writerow(row)

    def commit(self):
        self.f.flush()
        now = time.monotonic()
        if now - self.last_sync >= FSYNC_INTERVAL_S:
            os.fsync(self.f.fileno())
            self.last_sync = now

    def close(self):
        self.f.flush()
        os.fsync(self.f.fileno())
        self.f.close()


def calculate_crc(data):
    crc = 0xFFFF
    for pos in data:
        crc ^= pos
        for _ in range(8):
            if (crc & 1) != 0:
                crc >>= 1
                crc ^= 0xA001
            else:
                crc >>= 1
    return struct.pack('<H', crc)


def read_registers(ser, address, start_reg, count):
    req = struct.pack('>BBHH', address, 0x03, start_reg, count)
    req += calculate_crc(req)

    # Clear input buffer before sending poll to avoid reading stale data
    ser.reset_input_buffer()
    ser.write(req)

    expected_len = 5 + (count * 2)
    resp = ser.read(expected_len)

    if len(resp) == expected_len and calculate_crc(resp[:-2]) == resp[-2:]:
        return resp[3:-2]
    return None


def serial_timeout(baudrate):
    # Time to receive the longest reply (11 bits per byte, with margin) plus 80 ms for sensor + USB latency.
    # The old fixed 0.5 s meant one missed reply stalled the loop for two whole 250 ms slots.
    reply_bytes = 5 + BLOCK_COUNT * 2
    return reply_bytes * 11 / baudrate + 0.08


def poll_sensor(ser, split):
    """Returns {register address: raw 16-bit word, 0 to 65535}, or None if any read failed.
    Modbus only sends raw words; the sensor's angle, acceleration, and angular velocity registers hold
    signed values (-32768 to +32767), so each is converted with to_int16() before scaling. The
    raw words are kept unsigned here because GPS uses two words per value, and its low word is unsigned."""
    blocks = SPLIT_BLOCKS if split else ((BLOCK_START, BLOCK_COUNT),)
    regs = {}
    for start, count in blocks:
        data = read_registers(ser, SENSOR_ADDRESS, start, count)
        if data is None:
            return None
        regs.update(zip(range(start, start + count), struct.unpack(f'>{count}H', data)))
    return regs


def to_int16(val):
    """Two's complement: a raw word of 0 to 65535 becomes -32768 to +32767 (e.g. 65535 -> -1, 32768 -> -32768).
    Used for AngleX/Y/Z (0x3D-0x3F), acceleration (0x34-0x36), and angular velocity (0x37-0x39)."""
    return val - 65536 if val >= 32768 else val


def nmea_to_decimal(low, high):
    # Combine high and low words, treat as signed 32-bit (negative longitudes like USA)
    value = (high << 16) | low
    if value > 0x7FFFFFFF:
        value -= 0x100000000
    # Sensor reports NMEA ddmm.mmmmm x 100000
    nmea = value / 100000.0
    degrees = math.trunc(nmea / 100)
    return degrees + (nmea - degrees * 100) / 60.0


def gps_distance_m(lat1, lon1, lat2, lon2):
    """Distance in meters (equirectangular approximation on a spherical Earth; within 0.1% of the
    great-circle distance for the short hops between 250 ms fixes, at any latitude)."""
    phi = math.radians((lat1 + lat2) * 0.5)
    dx = math.radians(lon2 - lon1) * EARTH_RADIUS_M * math.cos(phi)
    dy = math.radians(lat2 - lat1) * EARTH_RADIUS_M
    return math.hypot(dx, dy)


class GpsFilter:
    """Blocks bad first fixes and impossible jumps. Unlike the old filter (which needed 3 *identical*
    readings, so a moving rover could get stuck on an old position forever), a candidate position is
    followed as it moves and accepted once it has stayed self-consistent for GPS_CONFIRM_S.
    The logged position is the mean of the last SMOOTH_LEN confirmed fixes (1 s), which smooths GNSS
    jitter; the error estimate is the RMS distance of those fixes from their mean, in meters."""

    def __init__(self):
        self.lat = None
        self.lon = None
        self.candidate = None
        self.candidate_since = 0.0
        self.recent = []

    def _accept(self, lat, lon):
        self.lat, self.lon = lat, lon
        self.candidate = None
        self.recent.append((lat, lon))
        if len(self.recent) > SMOOTH_LEN:
            self.recent.pop(0)

    def update(self, lat, lon, now):
        """Returns (lat, lon, error_m); (0, 0, 0) until the first fix is confirmed."""
        valid = not (lat == 0.0 and lon == 0.0) and abs(lat) <= 90.0 and abs(lon) <= 180.0
        if valid:
            if self.lat is not None and gps_distance_m(self.lat, self.lon, lat, lon) <= GPS_MAX_JUMP_M:
                self._accept(lat, lon)
            elif (self.candidate is not None
                  and gps_distance_m(self.candidate[0], self.candidate[1], lat, lon) <= GPS_CONSISTENT_M):
                self.candidate = (lat, lon)
                if now - self.candidate_since >= GPS_CONFIRM_S:
                    self.recent = []  # A confirmed jump starts a new averaging window
                    self._accept(lat, lon)
            else:
                self.candidate = (lat, lon)
                self.candidate_since = now
        if self.lat is None:
            return 0.0, 0.0, 0.0  # No confirmed fix yet
        mean_lat = sum(p[0] for p in self.recent) / len(self.recent)
        mean_lon = sum(p[1] for p in self.recent) / len(self.recent)
        err_m = math.sqrt(sum(gps_distance_m(mean_lat, mean_lon, p[0], p[1]) ** 2 for p in self.recent)
                          / len(self.recent))
        return mean_lat, mean_lon, err_m


def deg_to_grade_pct(deg):
    """Slope angle in degrees -> percent grade (rise / run x 100), the unit ADA / PROWAG limits use."""
    return math.tan(math.radians(deg)) * 100.0


def get_ada_flag(accel_z, ang_x, ang_y):
    """Every active flag joined with '|' (e.g. 'High Cross Slope|Vertical Shock'), or 'OK'.
    X = running slope, Y = cross slope (degrees, already smoothed over 1 s and tared)."""
    flags = []
    if abs(ang_y) > ADA_CROSS_DEG:
        flags.append("High Cross Slope")
    if abs(ang_x) > ADA_RUN_DEG:
        flags.append("High Running Slope")
    if accel_z > SHOCK_HIGH_G or accel_z < SHOCK_LOW_G:
        flags.append("Vertical Shock")
    return "|".join(flags) if flags else "OK"


class QueueSink:
    """Stands in for DurableCsv when a separate storage process writes the records (s4a_daemon.py)."""

    def __init__(self, q, kind):
        self.q, self.kind = q, kind

    def writerow(self, row):
        self.q.put((self.kind, row))

    def commit(self):
        pass

    def close(self):
        pass


def sensor_process(port, baudrate, csv_path, summary_path, shared, stop_event, record_queue=None):
    # Ctrl+C reaches every process in the group; the main process coordinates shutdown via stop_event
    signal.signal(signal.SIGINT, signal.SIG_IGN)

    # v2 writes its own CSV; the v3 daemon passes a queue so the storage process writes every record
    log = QueueSink(record_queue, 'sensor') if record_queue is not None else DurableCsv(csv_path, SENSOR_HEADER)
    gps = GpsFilter()
    hist_x, hist_y, hist_az = [], [], []
    ser = None
    reported_offline = False
    split = False
    block_ok_seen = False
    block_fails = 0
    seq = 0
    counts = {'OK': 0, 'STALE': 0, 'NO_SENSOR': 0}
    missed_slots = 0
    last_ok_mono = None   # For the average and longest gap between successful reads
    ok_gap_total = 0.0
    ok_gap_count = 0
    ok_gap_max = 0.0
    start_mono = time.monotonic()
    next_t = start_mono

    try:
        while not stop_event.is_set():
            # Fixed 250 ms schedule: sleep until the next slot; if we overran, count the skipped slots
            now = time.monotonic()
            if now < next_t:
                time.sleep(next_t - now)
            elif now - next_t >= POLL_PERIOD_S:
                skipped = int((now - next_t) / POLL_PERIOD_S)
                missed_slots += skipped
                next_t += skipped * POLL_PERIOD_S
            next_t += POLL_PERIOD_S

            # (Re)connect, so a loose USB cable no longer kills the sensor for the rest of the run
            if ser is None:
                try:
                    ser = serial.Serial(port, baudrate, timeout=serial_timeout(baudrate))
                    print(f"Connected to sensor on {port} @ {baudrate} baud")
                    reported_offline = False
                except (serial.SerialException, OSError) as e:
                    if not reported_offline:
                        print(f"Sensor not available on {port}: {e} (retrying)")
                        reported_offline = True

            regs = None
            if ser is not None:
                try:
                    regs = poll_sensor(ser, split)
                except (serial.SerialException, OSError) as e:
                    print(f"Sensor disconnected: {e} (retrying)")
                    try:
                        ser.close()
                    except Exception:
                        pass
                    ser = None
            poll_mono = time.monotonic()

            if ser is not None and not split and not block_ok_seen:
                if regs is None:
                    block_fails += 1
                    if block_fails >= BLOCK_FAILS_BEFORE_SPLIT:
                        split = True
                        print("Sensor did not answer the 25-register read; switching to two smaller reads")
                else:
                    block_ok_seen = True

            if regs is not None:
                s16 = lambda addr: to_int16(regs[addr])

                # Apply moving average filter (length 4 = 1 second)
                hist_x.append(s16(0x3D) / 32768.0 * 180.0)
                hist_y.append(s16(0x3E) / 32768.0 * 180.0)
                if len(hist_x) > SMOOTH_LEN:
                    hist_x.pop(0)
                    hist_y.pop(0)
                smooth_x = sum(hist_x) / len(hist_x)
                smooth_y = sum(hist_y) / len(hist_y)

                # 1 s RMS of vertical acceleration around 1 g. At 4 Hz a single sample can miss a 20 ms wheel
                # impact on a 1/4-inch lip, so this measures overall surface roughness, not individual lips.
                hist_az.append(s16(0x36) / 32768.0 * 16.0)
                if len(hist_az) > SMOOTH_LEN:
                    hist_az.pop(0)
                accel_z_rms = math.sqrt(sum((az - 1.0) ** 2 for az in hist_az) / len(hist_az))

                lat, lon, gps_err_m = gps.update(nmea_to_decimal(regs[0x4B], regs[0x4C]),
                                                 nmea_to_decimal(regs[0x49], regs[0x4A]), poll_mono)

                with shared.get_lock():
                    shared[IDX['raw_x']] = smooth_x
                    shared[IDX['raw_y']] = smooth_y
                    shared[IDX['angle_x']] = smooth_x - shared[IDX['tare_x']]
                    shared[IDX['angle_y']] = smooth_y - shared[IDX['tare_y']]
                    shared[IDX['angle_z']] = s16(0x3F) / 32768.0 * 180.0
                    for i, axis in enumerate('xyz'):
                        shared[IDX['accel_' + axis]] = s16(0x34 + i) / 32768.0 * 16.0
                        shared[IDX['angvel_' + axis]] = s16(0x37 + i) / 32768.0 * 2000.0
                    shared[IDX['lat']] = lat
                    shared[IDX['lon']] = lon
                    shared[IDX['accel_z_rms']] = accel_z_rms
                    shared[IDX['gps_err_m']] = gps_err_m
                    shared[IDX['last_ok_mono']] = poll_mono
                if last_ok_mono is not None:
                    gap = poll_mono - last_ok_mono
                    ok_gap_total += gap
                    ok_gap_count += 1
                    ok_gap_max = max(ok_gap_max, gap)
                last_ok_mono = poll_mono
                status = 'OK'
            else:
                status = 'STALE' if ser is not None else 'NO_SENSOR'

            # One row per slot; STALE / NO_SENSOR rows repeat the last good values and count as dropped
            d = snapshot(shared)
            seq += 1
            counts[status] += 1
            ada_flag = get_ada_flag(d['accel_z'], d['angle_x'], d['angle_y']) if status == 'OK' else ""
            log.writerow([seq, now_str(), f"{poll_mono:.3f}", status, f"{d['lat']:.7f}", f"{d['lon']:.7f}",
                          f"{d['accel_z']:.3f}", f"{d['angvel_z']:.3f}", f"{d['angle_x']:.2f}",
                          f"{d['angle_y']:.2f}", f"{d['angle_z']:.2f}", ada_flag,
                          f"{deg_to_grade_pct(d['angle_x']):.2f}", f"{deg_to_grade_pct(d['angle_y']):.2f}",
                          f"{d['accel_z_rms']:.3f}", f"{d['gps_err_m']:.1f}"])
            log.commit()
    finally:
        log.close()
        if ser is not None:
            ser.close()

        elapsed = time.monotonic() - start_mono
        expected = seq + missed_slots
        dropped = expected - counts['OK']
        drop_pct = 100.0 * dropped / expected if expected else 0.0
        lines = [
            f"Sensor run: {elapsed:.1f} s, {expected} expected 250 ms records",
            f"  OK:               {counts['OK']}",
            f"  STALE (no reply): {counts['STALE']}",
            f"  NO_SENSOR:        {counts['NO_SENSOR']}",
            f"  Missed slots:     {missed_slots}",
            f"  Dropped:          {dropped} ({drop_pct:.2f}%)",
            f"  Read mode:        {'split (2 reads)' if split else 'single 25-register read'}",
            (f"  Poll gap (OK):    average {ok_gap_total / ok_gap_count * 1000:.1f} ms, "
             f"longest {ok_gap_max * 1000:.0f} ms" if ok_gap_count else "  Poll gap (OK):    no successful reads"),
        ]
        with open(summary_path, 'w') as f:
            f.write("\n".join(lines) + "\n")
        print("\n".join(lines))


class SegmentedVideoWriter:
    """Writes the annotated video as a series of short MP4 segments. An MP4 is unreadable until it is
    closed, so on a crash or power cut only the current segment is lost. Each new segment uses the frame
    rate actually measured on the previous one, so playback speed matches real time."""

    def __init__(self, path_prefix, segment_s, initial_fps):
        self.path_prefix = path_prefix
        self.segment_s = segment_s
        self.fps = initial_fps
        self.writer = None
        self.part = 0
        self.segment_start = 0.0
        self.segment_frames = 0

    def write(self, frame, now):
        if self.writer is not None and self.segment_s > 0 and now - self.segment_start >= self.segment_s:
            self.fps = max(1.0, self.segment_frames / (now - self.segment_start))
            self.close()
        if self.writer is None:
            self.part += 1
            height, width = frame.shape[:2]
            path = f"{self.path_prefix}_part{self.part:03d}.mp4"
            self.writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*'mp4v'), self.fps, (width, height))
            if not self.writer.isOpened():
                print(f"WARNING: could not open video writer for {path}")
            self.segment_start = now
            self.segment_frames = 0
        self.writer.write(frame)
        self.segment_frames += 1

    def close(self):
        if self.writer is not None:
            self.writer.release()
            self.writer = None


class PrivacyBlurrer:
    """Finds people (and any other COCO classes asked for, such as cars) with a standard COCO-trained YOLO
    model and pixelates them. A person detector works from any angle, including people facing away or in
    wheelchairs, and does not fire on sidewalk texture. The boxes from the last two searches are both
    blurred, so a person the detector misses for a single frame stays covered."""

    def __init__(self, model_path, class_names, conf=0.25, imgsz=640, every=1):
        if not os.path.isfile(model_path):
            raise RuntimeError(f"blur model not found: {model_path} (copy yolov8n.pt into models/)")
        from ultralytics import YOLO
        self.model = YOLO(model_path)
        lookup = {name: idx for idx, name in self.model.names.items()}
        missing = [c for c in class_names if c not in lookup]
        if missing:
            raise RuntimeError(f"{model_path} has no class {missing}; use a COCO model such as yolov8n.pt")
        self.classes = [lookup[c] for c in class_names]
        self.conf, self.imgsz, self.every = conf, imgsz, max(1, every)
        self.calls = 0
        self.current, self.previous = [], []
        self.found = 0  # Boxes found over the run (the same person counts once per search)

    def find(self, frame):
        """Searches every `every` frames (in between, the last boxes are reused)."""
        if self.calls % self.every == 0:
            r = self.model.predict(frame, imgsz=self.imgsz, conf=self.conf, classes=self.classes, verbose=False)[0]
            self.previous, self.current = self.current, [tuple(b) for b in r.boxes.xyxy.tolist()]
            self.found += len(self.current)
        self.calls += 1
        return self.current + self.previous

    def boxes_in(self, frame):
        """Boxes found in this frame only, with no reuse from earlier frames (for saved images, which are
        seconds apart, in the v3 storage worker)."""
        r = self.model.predict(frame, imgsz=self.imgsz, conf=self.conf, classes=self.classes, verbose=False)[0]
        boxes = [tuple(b) for b in r.boxes.xyxy.tolist()]
        self.found += len(boxes)
        return boxes

    @staticmethod
    def blur(frame, boxes):
        """Pixelates each box (grown by BLUR_PAD) in place."""
        h, w = frame.shape[:2]
        for x1, y1, x2, y2 in boxes:
            px, py = (x2 - x1) * BLUR_PAD, (y2 - y1) * BLUR_PAD
            x1, y1 = max(0, int(x1 - px)), max(0, int(y1 - py))
            x2, y2 = min(w, int(x2 + px)), min(h, int(y2 + py))
            if x2 - x1 < 2 or y2 - y1 < 2:
                continue
            block = max(4, max(x2 - x1, y2 - y1) / BLUR_BLOCKS)
            small = cv2.resize(frame[y1:y2, x1:x2], (max(1, round((x2 - x1) / block)), max(1, round((y2 - y1) / block))),
                               interpolation=cv2.INTER_AREA)
            frame[y1:y2, x1:x2] = cv2.resize(small, (x2 - x1, y2 - y1), interpolation=cv2.INTER_NEAREST)


def start_tegrastats(path):
    exe = shutil.which('tegrastats')
    if exe is None:
        print("tegrastats not found (not running on a Jetson?) - power logging skipped")
        return None
    print(f"Logging power/thermals to {path}")
    return subprocess.Popen([exe, '--interval', '1000', '--logfile', path],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def tare_sensor(shared, wait_s=5.0):
    deadline = time.monotonic() + wait_s
    while snapshot(shared)['last_ok_mono'] == 0.0:
        if time.monotonic() > deadline or stop_requested:
            print("No sensor data yet - skipping calibration")
            return
        time.sleep(0.1)

    print("Calibrating sensor... Please keep the robot completely still on a flat surface for 3 seconds!")
    time.sleep(3)
    with shared.get_lock():
        shared[IDX['tare_x']] = shared[IDX['raw_x']]
        shared[IDX['tare_y']] = shared[IDX['raw_y']]
        tare_x, tare_y = shared[IDX['tare_x']], shared[IDX['tare_y']]
    print(f"Calibration Complete! Tare Offsets -> X: {tare_x:.2f}, Y: {tare_y:.2f}")


DEFAULT_CAM_MODE = "640x480@30:MJPG"


def parse_cam_mode(text):
    """'640x480@30:MJPG' -> (640, 480, 30, 'MJPG'); 'default' -> None (keep the driver's own mode)."""
    if not text or text.lower() in ("default", "none", "off"):
        return None
    size, _, rest = text.partition("@")
    fps, _, fourcc = rest.partition(":")
    w, _, h = size.lower().partition("x")
    return int(w), int(h), int(fps or 30), (fourcc or "MJPG").upper()


def open_camera(source, cam_mode=DEFAULT_CAM_MODE):
    if source.isdigit():
        source = int(source)
        # On Jetson, OpenCV defaults to GStreamer which can crash USB webcams
        # Forcing V4L2 backend bypasses the 'inappropriate ioctl for device' error
        if os.name == 'posix':
            cap = cv2.VideoCapture(source, cv2.CAP_V4L2)
        else:
            cap = cv2.VideoCapture(source)
        mode = parse_cam_mode(cam_mode)
        if mode is not None and cap.isOpened():
            # Uncompressed YUYV at a high resolution can lock a USB 2.0 camera at 5 FPS (200 ms).
            # MJPG at 640x480 lets it run at 30 FPS (advisor's rerun guide, Note 1).
            w, h, fps, fourcc = mode
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
            cap.set(cv2.CAP_PROP_FPS, fps)
        # Keep only the newest frame, so a slow loop processes what the camera sees now, not a backlog
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if cap.isOpened():
            got = int(cap.get(cv2.CAP_PROP_FOURCC))
            got_fourcc = "".join(chr((got >> (8 * i)) & 0xFF) for i in range(4)).strip() or "?"
            print(f"Camera mode: {int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))} "
                  f"{got_fourcc} @ {cap.get(cv2.CAP_PROP_FPS):.0f} FPS (requested {cam_mode})")
    else:
        cap = cv2.VideoCapture(source)

    if not cap.isOpened():
        print(f"Failed to open video source {source}")
        if isinstance(source, int):
            print("  The camera may be busy. Run:  fuser -k /dev/video0  (then wait 3 s and try again)")
        return None
    return cap


def main(args):
    # Setup directories
    os.makedirs(args.output_dir, exist_ok=True)
    images_dir = os.path.join(args.output_dir, "detections")
    os.makedirs(images_dir, exist_ok=True)

    timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = lambda name: os.path.join(args.output_dir, f"{name}_{timestamp_str}")

    # Ctrl+C / SIGTERM (e.g. systemd stop) end the loop so every file is closed properly
    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)

    ctx = mp.get_context('spawn')
    shared = ctx.Array('d', len(FIELDS))
    stop_event = ctx.Event()
    sensor_proc = None
    tegra_proc = None
    cap = video = det_log = perf_log = None
    blurrer = None
    frame_count = 0
    infer_total = 0.0
    blur_total = 0.0
    loop_start = None

    try:
        if args.tegrastats:
            tegra_proc = start_tegrastats(out_path("tegrastats") + ".txt")

        # Start the sensor process before loading the model, so it never shares a process with CUDA
        if args.port:
            sensor_proc = ctx.Process(target=sensor_process, daemon=True, args=(
                args.port, args.baud, out_path("sensor_continuous") + ".csv",
                out_path("sensor_summary") + ".txt", shared, stop_event))
            sensor_proc.start()
            if args.tare:
                tare_sensor(shared)

        # Load YOLO Model (imported here so the sensor process doesn't load torch)
        from ultralytics import YOLO
        print(f"Loading model: {args.model}")
        model = YOLO(args.model)

        # Blurring is on unless turned off; if it cannot start, the run stops, so people are never saved by accident
        if not args.no_blur:
            classes = [c.strip() for c in args.blur_classes.split(",") if c.strip()]
            try:
                blurrer = PrivacyBlurrer(args.blur_model, classes, args.blur_conf, args.blur_imgsz, args.blur_every)
            except RuntimeError as e:
                print(f"ERROR: privacy blurring could not start: {e}\n"
                      "Fix this, or pass --no-blur for a private test run (people will then be saved).")
                return
            print(f"Privacy blurring on: {', '.join(classes)} (model {args.blur_model})")
        else:
            print("WARNING: privacy blurring is OFF - saved video and images will show people")

        cap = open_camera(args.source, args.cam_mode)
        if cap is None:
            return
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
        cam_fps = cap.get(cv2.CAP_PROP_FPS)
        if not cam_fps or cam_fps != cam_fps:  # Handle NaN or 0
            cam_fps = 30.0

        # Warm up (the first CUDA/TensorRT inference is slow) and estimate FPS for the first video segment
        dummy = np.zeros((height, width, 3), dtype=np.uint8)
        model.predict(dummy, conf=args.conf, verbose=False)
        if blurrer is not None:
            blurrer.model.predict(dummy, imgsz=blurrer.imgsz, verbose=False)
        t0 = time.monotonic()
        for _ in range(5):
            model.predict(dummy, conf=args.conf, verbose=False)
        est_fps = min(cam_fps, 5 / max(time.monotonic() - t0, 1e-6))

        video = SegmentedVideoWriter(out_path("recording"), args.segment_sec, est_fps)
        det_log = DurableCsv(out_path("log") + ".csv", DETECTION_HEADER)
        perf_log = DurableCsv(out_path("perf") + ".csv", PERF_HEADER)

        print("Starting detection. Press 'q' (window) or Ctrl+C to quit.")
        loop_start = window_start = time.monotonic()
        window_frames = 0
        window_infer = 0.0
        window_blur = 0.0
        current_fps = 0.0
        last_image_saved = -math.inf

        while not stop_requested:
            ret, frame = cap.read()
            if not ret:
                print("Failed to grab frame or end of video.")
                break

            # Timestamp and sensor state at capture time, not after inference
            frame_mono = time.monotonic()
            frame_time = now_str()
            d = snapshot(shared)
            frame_count += 1

            # Inference
            t_infer = time.monotonic()
            results = model.predict(frame, conf=args.conf, verbose=False)
            infer_s = time.monotonic() - t_infer
            infer_total += infer_s
            window_infer += infer_s
            window_frames += 1

            # Privacy: pixelate people before anything is drawn, shown, or saved
            if blurrer is not None:
                t_blur = time.monotonic()
                PrivacyBlurrer.blur(frame, blurrer.find(frame))
                blur_s = time.monotonic() - t_blur
                blur_total += blur_s
                window_blur += blur_s
            annotated_frame = results[0].plot(img=frame)

            has_sensor = d['last_ok_mono'] > 0.0
            sensor_age_ms = f"{(frame_mono - d['last_ok_mono']) * 1000:.0f}" if has_sensor else ""
            # Without sensor data every value is 0, which used to flag every detection as "Vertical Shock"
            ada_flag_text = get_ada_flag(d['accel_z'], d['angle_x'], d['angle_y']) if has_sensor else ""

            # Log detections
            boxes = results[0].boxes
            if len(boxes) > 0:
                for box in boxes:
                    cls = int(box.cls[0])
                    conf = float(box.conf[0])
                    class_name = model.names[cls]
                    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                    det_log.writerow([
                        frame_time, f"{frame_mono:.3f}", frame_count, class_name, f"{conf:.2f}",
                        f"{d['lat']:.7f}", f"{d['lon']:.7f}", f"{d['angle_x']:.2f}", f"{d['angle_y']:.2f}",
                        f"{d['accel_z']:.3f}", ada_flag_text, sensor_age_ms, f"{x1},{y1},{x2},{y2}"
                    ])
                det_log.commit()

                # Save at most one image per --save-interval, instead of every detection frame
                if args.save_interval <= 0 or frame_mono - last_image_saved >= args.save_interval:
                    last_image_saved = frame_mono
                    img_name = f"det_{timestamp_str}_f{frame_count}.jpg"
                    cv2.imwrite(os.path.join(images_dir, img_name), annotated_frame)

            # Display Sensor Data on Frame
            cv2.putText(annotated_frame, f"GPS: {d['lat']:.5f}, {d['lon']:.5f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(annotated_frame, f"Cross Slope: {d['angle_y']:.2f} deg", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(annotated_frame, f"FPS: {current_fps:.1f}", (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            if args.port and (not has_sensor or frame_mono - d['last_ok_mono'] > 1.0):
                cv2.putText(annotated_frame, "WARNING: no fresh sensor data", (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            elif ada_flag_text not in ("", "OK"):
                cv2.putText(annotated_frame, f"WARNING: {ada_flag_text}", (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

            # Write to video
            video.write(annotated_frame, frame_mono)

            # Performance log: real FPS and inference time on this device
            window_elapsed = time.monotonic() - window_start
            if window_elapsed >= PERF_INTERVAL_S:
                current_fps = window_frames / window_elapsed
                perf_log.writerow([now_str(), f"{time.monotonic():.3f}", window_frames, f"{current_fps:.2f}",
                                   f"{window_infer / window_frames * 1000:.1f}",
                                   f"{window_blur / window_frames * 1000:.1f}" if blurrer is not None else "",
                                   f"{window_elapsed / window_frames * 1000:.1f}", frame_count])
                perf_log.commit()
                window_start = time.monotonic()
                window_frames = 0
                window_infer = 0.0
                window_blur = 0.0

            # Display window
            if not args.no_display:
                cv2.imshow("Sidewalks4All Detection", annotated_frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
    finally:
        if cap is not None:
            cap.release()
        if video is not None:
            video.close()
        for log in (det_log, perf_log):
            if log is not None:
                log.close()
        if not args.no_display:
            try:
                cv2.destroyAllWindows()
            except cv2.error:
                pass

        if sensor_proc is not None:
            stop_event.set()
            sensor_proc.join(timeout=3)
            if sensor_proc.is_alive():
                sensor_proc.terminate()
        if tegra_proc is not None:
            tegra_proc.terminate()
            tegra_proc.wait(timeout=3)

        if loop_start is not None and frame_count > 0:
            elapsed = time.monotonic() - loop_start
            lines = [
                f"Detection run: {elapsed:.1f} s, {frame_count} frames",
                f"  Average FPS:            {frame_count / elapsed:.2f}",
                f"  Average inference time: {infer_total / frame_count * 1000:.1f} ms",
                f"  Model:                  {args.model}",
                (f"  Privacy blurring:       on, {blur_total / frame_count * 1000:.1f} ms per frame, "
                 f"{blurrer.found} boxes found ({args.blur_classes})"
                 if blurrer is not None else "  Privacy blurring:       OFF"),
            ]
            with open(out_path("run_summary") + ".txt", 'w') as f:
                f.write("\n".join(lines) + "\n")
            print("\n".join(lines))
    print("Finished.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run YOLO live detection with WTGAHRS3-485 Sensor")
    parser.add_argument("--model", type=str, default="models/best.pt", help="Path to YOLO model (.pt or .engine)")
    parser.add_argument("--port", type=str, default=None, help="Serial port for sensor (e.g. /dev/ttyUSB0 on Linux or COM3 on Windows)")
    parser.add_argument("--baud", type=int, default=9600, help="Baudrate for sensor (default 9600; 115200 recommended, set it on the sensor first)")
    parser.add_argument("--source", "--cam", type=str, default="0", help="Webcam device index or video file path (default '0')")
    parser.add_argument("--cam-mode", default=DEFAULT_CAM_MODE,
                        help="Webcam mode WIDTHxHEIGHT@FPS:FOURCC (default 640x480@30:MJPG), or 'default' for the driver's own mode")
    parser.add_argument("--conf", type=float, default=0.5, help="Confidence threshold")
    parser.add_argument("--output-dir", type=str, default="data_collection", help="Directory to save logs and images")
    parser.add_argument("--no-display", action="store_true", help="Do not show the video window (useful for headless servers)")
    parser.add_argument("--tare", action="store_true", help="Perform a 3-second zero-calibration on startup to remove mounting tilt")
    parser.add_argument("--save-interval", type=float, default=1.0, help="Minimum seconds between saved detection images (0 = every detection frame)")
    parser.add_argument("--segment-sec", type=float, default=60.0, help="Length of each video segment in seconds (0 = one file)")
    parser.add_argument("--tegrastats", action="store_true", help="Also log Jetson power/thermals with tegrastats")
    parser.add_argument("--no-blur", action="store_true", help="Turn privacy blurring off (private test runs only: people will be saved)")
    parser.add_argument("--blur-model", type=str, default=DEFAULT_BLUR_MODEL, help="COCO-trained YOLO model used to find people (.pt or .engine)")
    parser.add_argument("--blur-classes", type=str, default="person", help="COCO classes to blur, e.g. 'person,car,truck,bus,motorcycle' to also hide license plates")
    parser.add_argument("--blur-conf", type=float, default=0.25, help="Confidence for blurring (kept low: blurring too much is safer than missing someone)")
    parser.add_argument("--blur-imgsz", type=int, default=640, help="Image size for the blur model (320 is faster but found only half as many people in our photos)")
    parser.add_argument("--blur-every", type=int, default=1, help="Search every N frames, reusing the boxes in between (faster, but a moving person can slip out)")
    args = parser.parse_args()
    main(args)
