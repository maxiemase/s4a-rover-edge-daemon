"""Runs live_detection_and_sensor.py end to end on a generated test video, using the stand-in
model in tests/stub instead of YOLO, then checks that every output file was written and that
the video survives a simulated Ctrl+C. A stand-in blur model reports one "person" box, and the test
checks that this area is pixelated in the saved images.

No sensor is connected, so the sensor summary should report 100% dropped (NO_SENSOR).

Usage (from the project folder):
    python tests/test_detection.py
"""
import csv
import glob
import os
import shutil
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
OUT_DIR = os.path.join(TESTS_DIR, "output")
VIDEO = os.path.join(OUT_DIR, "test_video_striped.mp4")
RUN_DIR = os.path.join(OUT_DIR, "run")
STOP_AFTER = 150  # frames before the simulated Ctrl+C
MISSING_PORT = "COM99" if os.name == "nt" else "/dev/ttyNONEXISTENT"
PERSON_BOX = (400, 100, 520, 400)  # must match STUB_PERSON_BOX in tests/stub/ultralytics
CLEAR_BOX = (200, 100, 320, 400)   # same size, never blurred


def make_video(path, frames=400):
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 30, (640, 480))
    for i in range(frames):
        frame = np.full((480, 640, 3), i % 255, np.uint8)
        frame[:, ::4] = 255  # fine stripes, which pixelation removes
        frame[:, 1::4] = 0
        cv2.putText(frame, str(i), (50, 240), cv2.FONT_HERSHEY_SIMPLEX, 3, (255, 255, 255), 5)
        writer.write(frame)
    writer.release()


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    shutil.rmtree(RUN_DIR, ignore_errors=True)
    if not os.path.exists(VIDEO):
        make_video(VIDEO)

    env = dict(os.environ, PYTHONPATH=os.path.join(TESTS_DIR, "stub"), STUB_STOP_AFTER=str(STOP_AFTER))
    cmd = [sys.executable, os.path.join(PROJECT_DIR, "live_detection_and_sensor.py"),
           "--model", "stub.pt", "--blur-model", BLUR_MODEL, "--source", VIDEO, "--port", MISSING_PORT,
           "--no-display", "--segment-sec", "3", "--output-dir", RUN_DIR]
    result = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=120)
    print(result.stdout + result.stderr)

    def one(pattern):
        found = glob.glob(os.path.join(RUN_DIR, pattern))
        return found[0] if found else None

    segments = sorted(glob.glob(os.path.join(RUN_DIR, "recording_*_part*.mp4")))
    readable = []
    for seg in segments:
        cap = cv2.VideoCapture(seg)
        ok, _ = cap.read()
        readable.append(ok)
        cap.release()
    det_log, perf_log = one("log_*.csv"), one("perf_*.csv")
    det_rows = list(csv.DictReader(open(det_log))) if det_log else []
    images = glob.glob(os.path.join(RUN_DIR, "detections", "*.jpg"))
    sensor_summary = one("sensor_summary_*.txt")
    perf_rows = list(csv.DictReader(open(perf_log))) if perf_log else []

    def detail(img, box):  # average difference between side-by-side pixels: high for stripes, ~0 when pixelated
        x1, y1, x2, y2 = box
        region = img[y1:y2, x1:x2].astype(int)
        return float(np.abs(np.diff(region, axis=1)).mean())
    pixelated = [(detail(im, PERSON_BOX), detail(im, CLEAR_BOX)) for im in map(cv2.imread, images)]

    checks = [
        ("script exited cleanly after Ctrl+C", result.returncode == 0, f"exit code {result.returncode}"),
        (f"processed {STOP_AFTER} frames", f"{STOP_AFTER} frames" in result.stdout, ""),
        ("detection log has rows", len(det_rows) > 0, f"{len(det_rows)} rows"),
        ("perf log written", perf_log is not None, ""),
        ("run summary written", one("run_summary_*.txt") is not None, ""),
        ("video split into segments", len(segments) >= 2, f"{len(segments)} segments"),
        ("every video segment readable", bool(readable) and all(readable), ""),
        ("images limited to about one per second", 0 < len(images) < len(det_rows), f"{len(images)} images for {len(det_rows)} detections"),
        ("privacy blurring started", "Privacy blurring on" in result.stdout, ""),
        ("blur time in perf log", bool(perf_rows) and all(r.get("AvgBlurMs") for r in perf_rows), ""),
        ("person area pixelated in saved images, rest untouched",
         bool(pixelated) and all(p < 15 < c for p, c in pixelated),
         ", ".join(f"{p:.0f} vs {c:.0f}" for p, c in pixelated[:3]) + " (person vs clear area)"),
        ("missing sensor reported, not hidden", sensor_summary is not None and "NO_SENSOR" in open(sensor_summary).read(), ""),
    ]

    print("Results:")
    for name, ok, detail in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f" ({detail})" if detail else ""))
    failed = sum(not ok for _, ok, _ in checks)
    print(f"\n{len(checks) - failed} passed, {failed} failed. Output in {RUN_DIR}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
