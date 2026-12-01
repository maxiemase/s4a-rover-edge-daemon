'''
Sidewalks4All v3 daemon: the full multi-process split (Final Sprint Guide, Step 5).

Four worker processes, so no stage can block another:

  1. Camera Capture   reads frames and puts each one in a bounded queue (maxsize=1). If inference is busy,
                      the old frame is replaced, so inference always gets the NEWEST frame, never a backlog.
                      It also reads the latest IMU/GPS snapshot from shared memory at the moment of capture.
  2. Sensor Poller    the v2 sensor process (fixed 250 ms schedule, to_int16 conversion, reconnects by itself).
                      It writes the latest reading into the lock-protected shared-memory block and sends every
                      250 ms record to the storage process.
  3. Inference        runs the TensorRT engine (or best.pt) on the newest frame and tags each detection with
                      the sensor snapshot taken at capture. It never writes to disk.
  4. Storage          the only process that writes to disk: SQLite (with a synced column for the offline sync
                      tool) plus CSV copies, committed at least every 0.5 s. It blurs people in saved defect
                      images (outside the live loop) and keeps the data folder private (chmod 700).

Usage (on the Jetson, from the jetson_transfer folder):
  python3 s4a_daemon.py --model models/best_int8.engine --port /dev/ttyUSB0 --baud 9600 --source 0 \\
      --no-display --tegrastats --duration 600 --output-dir runs/step5_int8

Output (in --output-dir): s4a.db (SQLite), sensor_continuous_*.csv, log_*.csv (detections), perf_*.csv,
sensor_summary_*.txt, run_summary_*.txt, tegrastats_*.txt, and detections/ (blurred defect images).
The same tools work on it as on v2: tools/summarize_run.py, and tools/sync_upload.py for the synced column.
'''

import argparse
import math
import multiprocessing as mp
import os
import queue
import signal
import sqlite3
import time
from datetime import datetime

import cv2
import numpy as np

import live_detection_and_sensor as v2

# Shared counters (one float array, written by the workers, read by the main process for the run summary)
CAM_FRAMES, CAM_REPLACED, INF_FRAMES, INF_SECONDS, IMAGES_SAVED, BLUR_SECONDS, DET_ROWS, SENSOR_ROWS = range(8)
PERF_HEADER = ["Timestamp", "Monotonic", "Frames", "FPS", "AvgInferenceMs", "AvgLoopMs", "TotalFrames",
               "CameraFrames", "FramesReplaced"]
DETECTION_HEADER = v2.DETECTION_HEADER + ["Image"]
COMMIT_INTERVAL_S = 0.5  # Storage commits SQLite and flushes the CSVs at least this often

stop_requested = False


def request_stop(signum, frame):
    global stop_requested
    stop_requested = True


def add(stats, index, value=1.0):
    with stats.get_lock():
        stats[index] += value


# ---------------------------------------------------------------- 1. camera capture

def camera_process(source, frame_q, shared, stats, stop_event, camera_done, cam_mode=v2.DEFAULT_CAM_MODE):
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    frame_q.cancel_join_thread()  # A frame still in the queue at shutdown must not keep this process alive
    cap = v2.open_camera(source, cam_mode)
    if cap is None:
        camera_done.set()
        return
    # A video file is read at its own frame rate, so a test file behaves like a live camera
    file_fps = cap.get(cv2.CAP_PROP_FPS) if not source.isdigit() else 0
    period = 1.0 / file_fps if file_fps and file_fps == file_fps and file_fps > 0 else 0.0
    next_t = time.monotonic()
    frame_id = 0
    try:
        while not stop_event.is_set():
            ok, frame = cap.read()
            if not ok:
                print("Camera: no more frames (end of video or camera lost)")
                break
            frame_id += 1
            item = (frame_id, time.monotonic(), v2.now_str(), v2.snapshot(shared), frame)
            add(stats, CAM_FRAMES)
            try:
                frame_q.put_nowait(item)
            except queue.Full:
                # Inference is still busy: replace the waiting frame with this newer one
                try:
                    frame_q.get_nowait()
                except queue.Empty:
                    pass
                add(stats, CAM_REPLACED)
                try:
                    frame_q.put_nowait(item)
                except queue.Full:
                    pass
            if period:
                next_t += period
                time.sleep(max(0.0, next_t - time.monotonic()))
    finally:
        cap.release()
        camera_done.set()


# ---------------------------------------------------------------- 3. inference

def inference_process(a, frame_q, store_q, stats, stop_event, ready_event, camera_done):
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    from ultralytics import YOLO
    print(f"Loading model: {a['model']}")
    model = YOLO(a['model'])
    dummy = np.zeros((480, 640, 3), dtype=np.uint8)
    for _ in range(6):  # The first CUDA / TensorRT runs are slow
        model.predict(dummy, conf=a['conf'], verbose=False)
    ready_event.set()

    window_start = time.monotonic()
    window_frames, window_infer, total_frames = 0, 0.0, 0
    last_image = -math.inf
    try:
        while not stop_event.is_set():
            try:
                frame_id, frame_mono, frame_time, d, frame = frame_q.get(timeout=0.5)
            except queue.Empty:
                if camera_done.is_set():
                    break
                continue

            t0 = time.monotonic()
            results = model.predict(frame, conf=a['conf'], verbose=False)
            infer_s = time.monotonic() - t0
            add(stats, INF_FRAMES)
            add(stats, INF_SECONDS, infer_s)
            window_frames += 1
            window_infer += infer_s
            total_frames += 1

            has_sensor = d['last_ok_mono'] > 0.0
            sensor_age_ms = f"{(frame_mono - d['last_ok_mono']) * 1000:.0f}" if has_sensor else ""
            ada_flag = v2.get_ada_flag(d['accel_z'], d['angle_x'], d['angle_y']) if has_sensor else ""
            boxes = results[0].boxes
            if len(boxes) > 0:
                rows, drawn = [], []
                for box in boxes:
                    name = model.names[int(box.cls[0])]
                    conf = float(box.conf[0])
                    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                    rows.append([frame_time, f"{frame_mono:.3f}", frame_id, name, f"{conf:.2f}",
                                 f"{d['lat']:.7f}", f"{d['lon']:.7f}", f"{d['angle_x']:.2f}", f"{d['angle_y']:.2f}",
                                 f"{d['accel_z']:.3f}", ada_flag, sensor_age_ms, f"{x1},{y1},{x2},{y2}"])
                    drawn.append((name, conf, x1, y1, x2, y2))
                # At most one image per --save-interval; storage blurs and saves it
                save = a['save_interval'] <= 0 or frame_mono - last_image >= a['save_interval']
                if save:
                    last_image = frame_mono
                store_q.put(('det', rows, frame if save else None, f"det_{a['ts']}_f{frame_id}.jpg", drawn))

            if not a['no_display']:
                # Live operator view only: it is never saved, so it is not blurred
                shown = results[0].plot()
                cv2.putText(shown, f"GPS: {d['lat']:.5f}, {d['lon']:.5f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                cv2.putText(shown, f"Cross Slope: {d['angle_y']:.2f} deg", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                if a['port'] and (not has_sensor or frame_mono - d['last_ok_mono'] > 1.0):
                    cv2.putText(shown, "WARNING: no fresh sensor data", (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                cv2.imshow("Sidewalks4All v3", shown)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    stop_event.set()

            elapsed = time.monotonic() - window_start
            if elapsed >= v2.PERF_INTERVAL_S:
                with stats.get_lock():
                    cam, replaced = int(stats[CAM_FRAMES]), int(stats[CAM_REPLACED])
                store_q.put(('perf', [v2.now_str(), f"{time.monotonic():.3f}", window_frames,
                                      f"{window_frames / elapsed:.2f}", f"{window_infer / window_frames * 1000:.1f}",
                                      f"{elapsed / window_frames * 1000:.1f}", total_frames, cam, replaced]))
                window_start, window_frames, window_infer = time.monotonic(), 0, 0.0
    finally:
        if not a['no_display']:
            try:
                cv2.destroyAllWindows()
            except cv2.error:
                pass


# ---------------------------------------------------------------- 4. storage

SCHEMA = """
CREATE TABLE IF NOT EXISTS sensor_records (
    run_id TEXT, seq INTEGER, timestamp TEXT, mono REAL, status TEXT, lat REAL, lon REAL, accel_z REAL,
    angvel_z REAL, angle_x REAL, angle_y REAL, angle_z REAL, ada_flag TEXT, synced INTEGER NOT NULL DEFAULT 0,
    running_grade_pct REAL, cross_grade_pct REAL, accel_z_rms REAL, gps_err_m REAL);
CREATE TABLE IF NOT EXISTS detections (
    run_id TEXT, timestamp TEXT, mono REAL, frame INTEGER, class TEXT, conf REAL, lat REAL, lon REAL,
    angle_x REAL, angle_y REAL, accel_z REAL, ada_flag TEXT, sensor_age_ms REAL, bbox TEXT, image TEXT,
    synced INTEGER NOT NULL DEFAULT 0);
CREATE INDEX IF NOT EXISTS sensor_unsynced ON sensor_records (synced);
CREATE INDEX IF NOT EXISTS detections_unsynced ON detections (synced);
"""
SENSOR_COLUMNS = ("run_id, seq, timestamp, mono, status, lat, lon, accel_z, angvel_z, angle_x, angle_y, angle_z, "
                  "ada_flag, running_grade_pct, cross_grade_pct, accel_z_rms, gps_err_m")
NEW_SENSOR_COLUMNS = ("running_grade_pct", "cross_grade_pct", "accel_z_rms", "gps_err_m")


def migrate(db):
    """Adds the columns introduced after Nov 27 to a database made by an older version (same folder reused)."""
    have = {row[1] for row in db.execute("PRAGMA table_info(sensor_records)")}
    for col in NEW_SENSOR_COLUMNS:
        if col not in have:
            db.execute(f"ALTER TABLE sensor_records ADD COLUMN {col} REAL")


def num(text):
    """CSV text -> number for SQLite (empty stays NULL)."""
    return float(text) if text not in ("", None) else None


def draw(image, drawn):
    for name, conf, x1, y1, x2, y2 in drawn:
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 255), 2)
        cv2.putText(image, f"{name} {conf:.2f}", (x1, max(15, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)


def storage_process(a, store_q, stats):
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    os.umask(0o077)  # Every file and folder created here is private to the project account
    out = a['output_dir']
    images_dir = os.path.join(out, "detections")
    os.makedirs(images_dir, exist_ok=True)
    out_path = lambda name: os.path.join(out, f"{name}_{a['ts']}.csv")

    db = sqlite3.connect(os.path.join(out, "s4a.db"))
    db.execute("PRAGMA journal_mode=WAL")    # Readers (the sync tool) never block the writer
    db.execute("PRAGMA synchronous=FULL")    # Each commit is on disk before the next one starts
    db.executescript(SCHEMA)
    migrate(db)
    sensor_csv = v2.DurableCsv(out_path("sensor_continuous"), v2.SENSOR_HEADER)
    det_csv = v2.DurableCsv(out_path("log"), DETECTION_HEADER)
    perf_csv = v2.DurableCsv(out_path("perf"), PERF_HEADER)

    blurrer, images_ok = None, True
    if a['no_blur']:
        print("WARNING: privacy blurring is OFF - saved images will show people")
    else:
        try:
            blurrer = v2.PrivacyBlurrer(a['blur_model'], a['blur_classes'], a['blur_conf'], a['blur_imgsz'])
            # Warm up now, so the first saved image does not wait seconds for CUDA start-up
            blurrer.model.predict(np.zeros((480, 640, 3), dtype=np.uint8), imgsz=blurrer.imgsz, verbose=False)
        except RuntimeError as e:
            images_ok = False
            print(f"ERROR: privacy blurring could not start ({e}); defect images will NOT be saved, records will")

    last_commit = time.monotonic()
    try:
        while True:
            try:
                msg = store_q.get(timeout=COMMIT_INTERVAL_S)
            except queue.Empty:
                msg = None
            if msg is not None:
                kind = msg[0]
                if kind == 'stop':
                    break
                if kind == 'sensor':
                    r = msg[1]
                    sensor_csv.writerow(r)
                    db.execute(f"INSERT INTO sensor_records ({SENSOR_COLUMNS}) "
                               f"VALUES ({','.join('?' * 17)})",
                               (a['ts'], r[0], r[1], num(r[2]), r[3], num(r[4]), num(r[5]), num(r[6]), num(r[7]),
                                num(r[8]), num(r[9]), num(r[10]), r[11], num(r[12]), num(r[13]), num(r[14]),
                                num(r[15])))
                    add(stats, SENSOR_ROWS)
                elif kind == 'det':
                    rows, frame, image_name, drawn = msg[1:]
                    image_rel = ""
                    if frame is not None and images_ok:
                        t0 = time.monotonic()
                        if blurrer is not None:
                            v2.PrivacyBlurrer.blur(frame, blurrer.boxes_in(frame))  # Blur first, then draw labels
                        add(stats, BLUR_SECONDS, time.monotonic() - t0)
                        draw(frame, drawn)
                        cv2.imwrite(os.path.join(images_dir, image_name), frame)
                        image_rel = os.path.join("detections", image_name)
                        add(stats, IMAGES_SAVED)
                    for r in rows:
                        det_csv.writerow(r + [image_rel])
                        db.execute("INSERT INTO detections VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,0)",
                                   (a['ts'], r[0], num(r[1]), r[2], r[3], num(r[4]), num(r[5]), num(r[6]), num(r[7]),
                                    num(r[8]), num(r[9]), r[10], num(r[11]), r[12], image_rel))
                    add(stats, DET_ROWS, len(rows))
                elif kind == 'perf':
                    perf_csv.writerow(msg[1])
            if time.monotonic() - last_commit >= COMMIT_INTERVAL_S:
                db.commit()
                for log in (sensor_csv, det_csv, perf_csv):
                    log.commit()
                last_commit = time.monotonic()
    finally:
        db.commit()
        db.close()
        for log in (sensor_csv, det_csv, perf_csv):
            log.close()


# ---------------------------------------------------------------- main process

def main(args):
    os.umask(0o077)
    os.makedirs(args.output_dir, exist_ok=True)
    os.chmod(args.output_dir, 0o700)  # Data folder readable only by the project account (no effect on Windows)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = lambda name, ext: os.path.join(args.output_dir, f"{name}_{ts}.{ext}")
    a = dict(vars(args), ts=ts, blur_classes=[c.strip() for c in args.blur_classes.split(",") if c.strip()])

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)

    ctx = mp.get_context('spawn')
    shared = ctx.Array('d', len(v2.FIELDS))
    stats = ctx.Array('d', 8)
    stop_event, camera_done, ready = ctx.Event(), ctx.Event(), ctx.Event()
    frame_q = ctx.Queue(maxsize=1)  # Newest frame only
    store_q = ctx.Queue()           # Records must never be dropped, so this one is not bounded

    tegra = v2.start_tegrastats(out_path("tegrastats", "txt")) if args.tegrastats else None
    storage = ctx.Process(target=storage_process, args=(a, store_q, stats), name="storage")
    storage.start()
    sensor = None
    if args.port:
        sensor = ctx.Process(target=v2.sensor_process, name="sensor", args=(
            args.port, args.baud, None, out_path("sensor_summary", "txt"), shared, stop_event, store_q))
        sensor.start()
        if args.tare:
            v2.tare_sensor(shared)
    inference = ctx.Process(target=inference_process, name="inference",
                            args=(a, frame_q, store_q, stats, stop_event, ready, camera_done))
    inference.start()
    while not ready.wait(0.5):
        if not inference.is_alive() or stop_requested:
            print("Inference worker did not start")
            break
    camera = ctx.Process(target=camera_process, name="camera",
                         args=(args.source, frame_q, shared, stats, stop_event, camera_done, args.cam_mode))
    start = time.monotonic()
    if ready.is_set() and not stop_requested:
        camera.start()
        workers = [p for p in (camera, sensor, inference, storage) if p is not None]
        print("Workers running: " + ", ".join(f"{p.name} (pid {p.pid})" for p in workers))
        print("Starting detection. Press Ctrl+C (or 'q' in the window) to stop.")
        while not stop_requested and not stop_event.is_set() and inference.is_alive():
            if args.duration and time.monotonic() - start >= args.duration:
                break
            time.sleep(0.2)
    elapsed = time.monotonic() - start

    # Stop the producers first, then let storage write everything they sent before it closes
    stop_event.set()
    for p, wait in ((camera, 5), (inference, 15), (sensor, 5)):
        if p is not None and p.pid is not None:
            p.join(wait)
            if p.is_alive():
                p.terminate()
    store_q.put(('stop',))
    storage.join(60)
    if storage.is_alive():
        storage.terminate()
    if tegra is not None:
        tegra.terminate()
        tegra.wait(timeout=3)

    s = list(stats)
    frames = int(s[INF_FRAMES])
    lines = [f"v3 daemon run: {elapsed:.1f} s, model {args.model}"]
    if frames:
        lines += [
            f"  Average FPS:            {frames / elapsed:.2f} ({frames} frames processed)",
            f"  Average inference time: {s[INF_SECONDS] / frames * 1000:.1f} ms",
            f"  Camera frames:          {int(s[CAM_FRAMES])} read, {int(s[CAM_REPLACED])} replaced by a newer frame",
        ]
    lines += [
        f"  Detections stored:      {int(s[DET_ROWS])} rows, {int(s[IMAGES_SAVED])} images"
        + (f" (blurring {s[BLUR_SECONDS] / s[IMAGES_SAVED] * 1000:.0f} ms per image, in the storage worker)"
           if s[IMAGES_SAVED] and not args.no_blur else (" (blurring OFF)" if args.no_blur else "")),
        f"  Sensor records stored:  {int(s[SENSOR_ROWS])}",
        f"  Database:               {os.path.join(args.output_dir, 's4a.db')}",
    ]
    with open(out_path("run_summary", "txt"), 'w') as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("Finished.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Sidewalks4All v3: four-process daemon")
    parser.add_argument("--model", default="models/best.pt", help="best.pt or a TensorRT .engine")
    parser.add_argument("--port", default=None, help="Sensor serial port, e.g. /dev/ttyUSB0")
    parser.add_argument("--baud", type=int, default=9600)
    parser.add_argument("--source", "--cam", default="0", help="Camera index or video file")
    parser.add_argument("--cam-mode", default=v2.DEFAULT_CAM_MODE,
                        help="Webcam mode WIDTHxHEIGHT@FPS:FOURCC (default 640x480@30:MJPG), or 'default'")
    parser.add_argument("--conf", type=float, default=0.5)
    parser.add_argument("--output-dir", default="data_collection")
    parser.add_argument("--duration", type=float, default=0, help="Stop after this many seconds (0 = until Ctrl+C)")
    parser.add_argument("--no-display", action="store_true")
    parser.add_argument("--tare", action="store_true")
    parser.add_argument("--save-interval", type=float, default=1.0, help="Minimum seconds between saved defect images")
    parser.add_argument("--tegrastats", action="store_true")
    parser.add_argument("--no-blur", action="store_true", help="Save images without blurring (private test runs only)")
    parser.add_argument("--blur-model", default=v2.DEFAULT_BLUR_MODEL)
    parser.add_argument("--blur-classes", default="person")
    parser.add_argument("--blur-conf", type=float, default=0.25)
    parser.add_argument("--blur-imgsz", type=int, default=640)
    main(parser.parse_args())
