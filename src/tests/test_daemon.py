"""Runs the v3 daemon (s4a_daemon.py) end to end for 8 seconds with the stand-in models in tests/stub and a
simulated level sensor in tests/stub_serial, then checks the four-process design and its outputs:
- all four workers start, and the run stops cleanly by itself (--duration)
- the frame queue keeps only the newest frame (the camera reads faster than the stand-in model)
- every 250 ms sensor record reaches the storage worker, with the -1.5 deg tilt kept negative
- SQLite holds the sensor records and detections, all with synced = 0
- saved images are pixelated where the stand-in blur model reports a person, and nowhere else
- tools/sync_upload.py exports the unsynced rows and marks them synced

Usage (from the project folder):
    python tests/test_daemon.py
"""
import csv
import glob
import os
import shutil
import sqlite3
import subprocess
import sys

import cv2
import numpy as np

TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(TESTS_DIR)
# yolov8n.pt next to the scripts, or in a models/ folder beside or above them (only its name matters to the stub)
BLUR_MODEL = next((p for p in (os.path.join(PROJECT_DIR, "yolov8n.pt"), os.path.join(PROJECT_DIR, "models", "yolov8n.pt"),
                               os.path.join(PROJECT_DIR, "..", "models", "yolov8n.pt")) if os.path.exists(p)),
                  os.path.join(PROJECT_DIR, "yolov8n.pt"))
sys.path.insert(0, TESTS_DIR)
from test_detection import CLEAR_BOX, PERSON_BOX, VIDEO, make_video  # noqa: E402

RUN_DIR = os.path.join(TESTS_DIR, "output", "daemon_run")
EXPORT_DIR = os.path.join(TESTS_DIR, "output", "daemon_export")
DURATION = 8


def detail(img, box):  # average difference between side-by-side pixels: high for stripes, ~0 when pixelated
    x1, y1, x2, y2 = box
    return float(np.abs(np.diff(img[y1:y2, x1:x2].astype(int), axis=1)).mean())


def main():
    os.makedirs(os.path.dirname(RUN_DIR), exist_ok=True)
    for d in (RUN_DIR, EXPORT_DIR):
        shutil.rmtree(d, ignore_errors=True)
    if not os.path.exists(VIDEO):
        make_video(VIDEO)

    env = dict(os.environ, PYTHONPATH=os.pathsep.join([os.path.join(TESTS_DIR, "stub"), os.path.join(TESTS_DIR, "stub_serial")]))
    cmd = [sys.executable, os.path.join(PROJECT_DIR, "s4a_daemon.py"), "--model", "stub.pt",
           "--blur-model", BLUR_MODEL, "--source", VIDEO, "--port", "FAKE",
           "--no-display", "--duration", str(DURATION), "--output-dir", RUN_DIR]
    result = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=180)
    out = result.stdout + result.stderr
    print(out)

    def one(pattern):
        found = glob.glob(os.path.join(RUN_DIR, pattern))
        return found[0] if found else None

    perf = list(csv.DictReader(open(one("perf_*.csv")))) if one("perf_*.csv") else []
    sensor = list(csv.DictReader(open(one("sensor_continuous_*.csv")))) if one("sensor_continuous_*.csv") else []
    db_path = os.path.join(RUN_DIR, "s4a.db")
    counts = {}
    if os.path.exists(db_path):
        db = sqlite3.connect(db_path)
        for t in ("sensor_records", "detections"):
            counts[t] = db.execute(f"SELECT COUNT(*), SUM(synced = 0) FROM {t}").fetchone()
        neg_angles = db.execute("SELECT COUNT(*) FROM sensor_records WHERE status = 'OK' AND angle_x < -1.4 AND angle_x > -1.6").fetchone()[0]
        db.close()
    images = sorted(glob.glob(os.path.join(RUN_DIR, "detections", "*.jpg")))
    pixelation = [(detail(im, PERSON_BOX), detail(im, CLEAR_BOX)) for im in map(cv2.imread, images)]
    replaced = int(perf[-1]["FramesReplaced"]) if perf else 0

    sync = subprocess.run([sys.executable, os.path.join(PROJECT_DIR, "tools", "sync_upload.py"), "--db", db_path,
                           "--export-dir", EXPORT_DIR], capture_output=True, text=True, timeout=60)
    print(sync.stdout + sync.stderr)
    after = {}
    if os.path.exists(db_path):
        db = sqlite3.connect(db_path)
        after = {t: db.execute(f"SELECT SUM(synced = 0) FROM {t}").fetchone()[0] for t in ("sensor_records", "detections")}
        db.close()
    exported = glob.glob(os.path.join(EXPORT_DIR, "*.json"))

    s_rows, s_unsynced = counts.get("sensor_records", (0, 0))
    d_rows, d_unsynced = counts.get("detections", (0, 0))
    checks = [
        ("daemon exited cleanly after --duration", result.returncode == 0, f"exit code {result.returncode}"),
        ("all four workers started", all(f"{n} (pid" in out for n in ("camera", "sensor", "inference", "storage")), ""),
        ("frame queue keeps only the newest frame", replaced > 0, f"{replaced} older frames replaced"),
        ("perf log written by storage", len(perf) >= 1, f"{len(perf)} rows"),
        ("sensor records stored every 250 ms", len(sensor) >= DURATION * 4 * 0.8 and all(r["Status"] == "OK" for r in sensor),
         f"{len(sensor)} rows for {DURATION} s"),
        ("negative tilt stays negative (-1.5 deg)", bool(sensor) and neg_angles == len(sensor), f"{neg_angles} of {len(sensor)}"),
        ("SQLite rows match the CSV, all synced = 0", s_rows == len(sensor) and s_unsynced == s_rows and d_rows > 0 and d_unsynced == d_rows,
         f"{s_rows} sensor, {d_rows} detection rows"),
        ("saved images blurred where a person is, rest untouched",
         bool(pixelation) and any(p < 15 for p, _ in pixelation) and all(c > 15 for _, c in pixelation),
         ", ".join(f"{p:.0f}/{c:.0f}" for p, c in pixelation[:4]) + " (person/clear area)"),
        ("sync tool exported and marked every row synced", sync.returncode == 0 and after == {"sensor_records": 0, "detections": 0} and exported,
         f"{len(exported)} files"),
    ]
    print("Results:")
    for name, ok, info in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f" ({info})" if info else ""))
    failed = sum(not ok for _, ok, _ in checks)
    print(f"\n{len(checks) - failed} passed, {failed} failed. Output in {RUN_DIR}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
