# Sidewalks4All tests

These tests check `live_detection_and_sensor.py` without the Jetson, the WitMotion sensor, or the real YOLO model. They test the software's logic only. They say nothing about real FPS, power, or model accuracy, which need the Jetson.

## Setup (one time)

```bash
pip install opencv-python numpy pyserial
```

Neither test needs `ultralytics` or PyTorch.

## 1. Sensor test

```bash
python tests/test_sensor.py
```

This runs the sensor process for 12 seconds against a simulated sensor that sends a false GPS fix, drops one reply in 40, and disconnects briefly at 5 seconds. It checks that:

- one row is logged every 250 ms, with no gaps in the sequence numbers
- the false GPS fix is rejected and the real one is accepted
- the disconnect is detected, counted, and recovered from

To check the fallback for sensors that refuse the 25-register read, add `--split-only`:

```bash
python tests/test_sensor.py --split-only
```

## 2. Detection pipeline test

```bash
python tests/test_detection.py
```

This runs the full script on a generated 400-frame video, using the stand-in model in `tests/stub/` instead of YOLO, with no sensor connected, and sends Ctrl+C after 150 frames. It checks that:

- the script shuts down cleanly
- the detection log, perf log, and run summary are written
- the video is split into segments and every segment is still readable
- saved images are limited to about one per second
- privacy blurring starts, its time is written to the perf log, and the area where the stand-in blur model reports a person is pixelated in the saved images while the rest of the image is untouched
- the missing sensor is reported as `NO_SENSOR`, not hidden

The test needs `yolov8n.pt` in the project folder, because the script checks that the blur model file exists (the stand-in does not actually load it). The FPS it prints comes from the stand-in model, which sleeps about 40 ms per frame. It is not the real model's speed.

## 3. Four-process daemon test (v3, Step 5)

```bash
python tests/test_daemon.py
```

This runs `s4a_daemon.py` for 8 seconds with the stand-in models in `tests/stub/` and a simulated level sensor in `tests/stub_serial/` (tilted -1.5 degrees). It checks that all four workers start and the run stops by itself, the frame queue keeps only the newest frame, every 250 ms sensor record reaches SQLite and the CSV with the negative tilt kept negative, saved images are pixelated only where a person is reported, and `tools/sync_upload.py` exports the rows and marks them synced. It needs `yolov8n.pt` in the project folder, for the same reason as test 2.

## Reading the results

Each test prints a `[PASS]` or `[FAIL]` line for every check, then exits with code 0 if everything passed. Output files go to a temporary folder (sensor test) or to `tests/output/` (detection test), which is safe to delete.
