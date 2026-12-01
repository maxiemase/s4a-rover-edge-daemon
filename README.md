# s4a-rover-edge-daemon
### Sidewalks4All: Autonomous Onboard Rover Edge Telemetry & Vision Daemon
**University of Evansville — School of Engineering & Computer Science**  
**Senior Design Capstone (CS 495)**  
*Student Researcher: Rustambek Shodiyev | Faculty Advisor: Dr. Maxwell Omwenga*

---

## 1. Project Overview & Mission
The Sidewalks4All rover platform ("Gizmo") surveys urban pedestrian infrastructure to map Americans with Disabilities Act (ADA) compliance violations (e.g., cross slope $>2\%$, running slope $>5\%$, vertical trip hazards $>0.25''$). 

This repository contains the onboard edge computing software running on the rover's **NVIDIA Jetson Orin Nano** embedded computer.

### The Problem Statement (CS 495 Benchmark):
> *"Evansville's sidewalk repair crews and manual wheelchair users have no public, citywide record of which sidewalks and curb ramps violate ADA limits (5% running slope, 2% cross slope, ¼-inch vertical change, 60-inch passing space), and the Sidewalks4All rover built to collect that data cannot yet do so reliably. Its current script, `live_detection_and_sensor.py`, runs camera capture, FP32 YOLO inference, and disk logging in a single synchronous loop on a Jetson board drawing about 4.8 W. In an 8-minute test it logged only 1,291 of about 1,990 expected 250 ms IMU/GPS records, so about 35% were dropped. Can an asynchronous multi-process daemon running an INT8-quantized YOLO model sustain vision inference at ≥15–20 FPS while polling the IMU at 250 ms, with ≤1% dropped records and zero data loss over a 45-minute survey run, within the rover's 20 W total payload power budget?"*

---

## 2. Repository Structure
```text
s4a-rover-edge-daemon/
├── README.md                      # Project documentation & benchmark specs
├── .gitignore                     # Excludes heavy datasets, videos, and temp files
├── requirements.txt               # Python package dependencies
│
├── src/                           # Source code
│   ├── live_detection_and_sensor.py  # [TARGET] Synchronous baseline to refactor into async daemon
│   ├── test_modbus.py                # Standalone Modbus RTU reader for WitMotion IMU/GPS (addr 0x50)
│   ├── test_sensor.py                # Sensor interface verification
│   ├── export.py                     # TensorRT / ONNX engine export script
│   └── refine_gps.py                 # Time-synchronization and spatial interpolation reference
│
├── models/                        # Trained computer vision weights
│   ├── best.pt                       # Pre-trained YOLOv8 weights (curbramps, crosswalks, obstacles, surfaceproblem)
│   └── model_results.txt             # Model performance baseline and validation metrics
│
├── sample_data/                   # Offline sample CSV logs for parser testing
│   ├── sensor_continuous_sample.csv  # 250ms IMU stream (angles, accelerations, flags)
│   └── log_sample.csv                # Synchronous vision+sensor log
│
└── docs/                          # Hardware & architectural reference
    ├── Jetson_Setup_Guide.md         # JetPack configuration, drivers (ch341), and dialout setup
    ├── tegrastats.txt                # Empirical 4.8W power & GPU utilization baseline log
    ├── sensor_specs.txt              # Hardware register map & Modbus protocol specs
    ├── system_architecture.png       # End-to-end Sidewalks4All macro architecture diagram
    └── CS495_Proposal_Guide_RS.tex   # Senior capstone proposal blueprint
```

---

## 3. Getting Started on the Jetson Orin Nano

### Prerequisites
* NVIDIA Jetson Orin Nano / Nano running **JetPack 5.x or 6.x**
* Python 3.8+ with PyTorch for Jetson (built with CUDA support)
* WitMotion WTGAHRS3-485 GPS/IMU Sensor connected via USB-to-RS485 adapter (`/dev/ttyUSB0`)
* USB Webcam / CSI camera

### Setup Environment
```bash
# 1. Clone repository
git clone https://github.com/maxiemase/s4a-rover-edge-daemon.git
cd s4a-rover-edge-daemon

# 2. Install dependencies
pip3 install -r requirements.txt

# 3. Grant serial port permissions (logout and log back in after this)
sudo usermod -aG dialout $USER
```

### Running the Baseline Script
```bash
python3 src/live_detection_and_sensor.py \
    --model models/best.pt \
    --port /dev/ttyUSB0 \
    --source 0 \
    --tare
```

---

## 4. Engineering Milestones (CS 495 / CS 497)
1. **Multiprocessing Decoupling:** Separate Modbus polling (250 ms / 4 Hz) and video inference into independent non-blocking processes via `multiprocessing.Queue` or shared memory.
2. **Model Quantization:** Quantize `models/best.pt` to TensorRT INT8/FP16 using `model.export(format="engine", half=True)` to maximize frame rate under the embedded power envelope.
3. **Field Reliability:** Implement local SQLite caching to guarantee zero dropped sensor records during Wi-Fi disconnects, with auto-sync upon reconnection.

---

## 5. Final Rerun Results (Jetson Orin Nano, November 27, 2026)
All three milestones above are implemented and were measured on the rover's Jetson Orin Nano (JetPack 6.2, 25 W mode) after the advisor's "Hardware Log Audit & Final Rerun Guide" (USB camera set to MJPG 640x480 @ 30 FPS). The model is the frozen `models/best.pt` (imgsz 416) in every row.

### Golden Table
| Configuration | Vision FPS (live camera) | Inference | IMU records dropped | Poll gap | mAP50 (143 test images) | Power (VDD_IN) |
|---|---|---|---|---|---|---|
| 1. Original v1 (sync loop, PyTorch FP32) | 16.9 | 32.1 ms | 34.92% (768 of 1,180) | 384.4 ms | 0.659 | 4.80 W |
| 2. v2 (separate 250 ms sensor process, FP32) | 17.0 | 32.1 ms | 0.00% (0 of 2,398) | 250.0 ms | 0.659 | 4.84 W |
| 3. v3 daemon (4 processes) + TensorRT FP16 | 15.0 | 17.8 ms | 0.00% (0 of 2,423) | 250.0 ms | 0.652 | 4.21 W |
| 4. v3 daemon (4 processes) + TensorRT INT8 | 15.0 | 16.6 ms | 0.00% (0 of 2,423) | 250.0 ms | 0.651 | 4.14 W |

* **Live FPS is set by the camera, not the software.** No run ever replaced a waiting frame, so inference always waited for the camera, which delivers about 15-17 FPS indoors. Fed the 30 FPS sidewalk test video instead, the INT8 daemon ran at **29.3 FPS** with real sidewalk content (`evidence/2026-11-27/runs/step5_detect/`).
* **TensorRT halves inference time** (32.1 ms to 16.6 ms), cuts GPU load from 31% to 10% and saves about 0.7 W, for a 0.008 drop in mAP50.
* **The sensor fix holds.** v1 drops about 35% of the 250 ms records with a 384 ms gap (the same in July, November 22 and November 27); v2 and the daemon drop none in 10-minute runs.
* **Storage and privacy:** the detection run stored 2,636 detections (all four classes) and 67 images, with people blurred in the storage process (about 67 ms per image, off the live loop). The data folder is `drwx------`, and the sync tool exported every unsynced row and marked it `synced = 1`.
* GPS had a real fix in every run. Because the bench tests ran at a private location (not on a sidewalk), the published Lat/Lon are rounded to 2 decimals (about 1 km); every other value is as recorded. The Nov 27 `ADA_Flags` column was computed with the old 2.0/4.0 degree limits (the bench read OK under both).

### Code, physics and math review (November 30, 2026)
* **ADA limits in percent grade.** `get_ada_flag()` now uses atan(2%) = 1.146 deg (cross slope) and atan(5%) = 2.862 deg (running slope), plus the 0.30 deg digital-level tolerance (1.45 / 3.16 deg), instead of 2.0 / 4.0 deg, which only flagged slopes above 3.49% and 6.99%. Every active flag is kept (`High Cross Slope|Vertical Shock`), and the sensor log adds `RunningGrade(%)` and `CrossGrade(%)` (tan(angle) x 100).
* **Vertical vibration.** A 1 s RMS of vertical acceleration around 1 g (`AccelZ_RMS(g)`) is logged. At 4 Hz a single reading can miss the ~20 ms impact of a 1/4-inch lip (Nyquist), so 250 ms polling measures slope and overall roughness; detecting individual lips needs a 100 Hz+ IMU or depth sensing.
* **GPS in meters.** `GpsFilter` gates fixes by distance in meters (`gps_distance_m`, equirectangular on a 6,371 km sphere: 5 km jump limit, 8 m consistency), averages the last 4 fixes (1 s) and logs the spread as `GpsErr(m)`, so it behaves the same at any latitude.
* **Service and map export.** `docs/jetson/s4a-daemon.service` runs the daemon at boot and restarts it after a crash (NFR-6). `sync_upload.py --geojson defects.geojson` writes every located detection as a GeoJSON FeatureCollection, most severe first, for QGIS or the map dashboard (FR-6).
* Databases from older runs are upgraded in place with the new columns. Tests: `src/tests/test_sensor.py` (14 checks) and `test_daemon.py` (11 checks, including the GeoJSON export and the database upgrade).

### What was added
```text
src/
├── live_detection_and_sensor.py   # v2: separate 250 ms sensor process, signed int16 angles, reconnect, MJPG camera mode
├── s4a_daemon.py                  # v3: camera / sensor / inference / storage processes, SQLite with a synced column
├── baseline_v1/                   # the original July script + FPS/power logging only (lines marked [baseline instrumentation])
├── tools/                         # summarize_run.py (Golden Table row), sync_upload.py, tilt_test.py, make_test_video.py
└── tests/                         # runs v2 and the daemon without the Jetson (simulated sensor, stand-in model)
models/yolov8n.pt                  # COCO model used only to find and blur people
docs/jetson/                       # RERUN.txt (exact commands), RUN_SHEET.txt, PYTORCH_SETUP.txt (Jetson torch/TensorRT setup)
evidence/2026-11-27/               # terminal logs and per-run CSV/TXT files behind the Golden Table
```

### Running the daemon (from the repository root)
```bash
python3 src/s4a_daemon.py --model models/best.pt --port /dev/ttyUSB0 --baud 9600 --source 0 --no-display --duration 600 --output-dir runs/daemon
python3 src/tools/summarize_run.py runs/daemon --label "daemon run"
python3 src/tools/sync_upload.py --db runs/daemon/s4a.db --status --geojson runs/daemon/defects.geojson
```
TensorRT engines are built on the Jetson itself (`yolo export model=models/best.pt format=engine half=True imgsz=416`, or `int8=True` with a calibration set); see `docs/jetson/RUN_SHEET.txt`. Tests: `cd src && python tests/test_daemon.py` (also `test_detection.py`, `test_sensor.py`).
