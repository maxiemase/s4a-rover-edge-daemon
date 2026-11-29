'''
ORIGINAL v1 SCRIPT (synchronous PyTorch FP32), used only as the Step 3.1 baseline.
The detection and sensor logic is unchanged from the July 2026 version. The only additions are marked
# [baseline instrumentation]: they measure FPS and inference time (perf_*.csv every 5 s), optionally log tegrastats,
stop cleanly on Ctrl+C or `timeout -s INT`, and write a run summary with the sensor drop rate and poll gap.

Run the detection script. Provide the model path and optionally the serial port and webcam index:
bash
python3 live_detection_and_sensor.py --model runs/detect/sidewalks4all610/weights/best.pt --port /dev/ttyUSB0 --cam 0 --tare
'''

import cv2
import threading
import serial
import time
import argparse
import csv
import os
import math
from datetime import datetime
from ultralytics import YOLO
import shutil, signal, subprocess  # [baseline instrumentation]
stop_requested = []  # [baseline instrumentation]: set by Ctrl+C / SIGINT so the loop ends and the logs are closed

# Global dictionary to hold the latest parsed sensor data
latest_sensor_data = {
    'lat': 0.0,
    'lon': 0.0,
    'angle_x': 0.0,
    'angle_y': 0.0,
    'angle_z': 0.0,
    'accel_x': 0.0,
    'accel_y': 0.0,
    'accel_z': 0.0,
    'angvel_x': 0.0,
    'angvel_y': 0.0,
    'angvel_z': 0.0
}
sensor_lock = threading.Lock()

import struct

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

def get_ada_flag(accel_z, ang_x, ang_y):
    # ADA Thresholds with noise buffers
    # X = Running Slope (limit 2.86 deg -> 4.0 deg buffer)
    # Y = Cross Slope (limit 1.15 deg -> 2.0 deg buffer)
    if abs(ang_y) > 2.0:
        return "High Cross Slope"
    elif abs(ang_x) > 4.0:
        return "High Running Slope"
    elif accel_z > 1.5 or accel_z < 0.5:
        return "Vertical Shock"
    return "OK"

# WitMotion Modbus polling thread
def sensor_thread(port, baudrate, sensor_csv_path=None):
    global latest_sensor_data
    try:
        ser = serial.Serial(port, baudrate, timeout=0.5)
        print(f"Connected to sensor on {port}")
    except Exception as e:
        print(f"Failed to connect to sensor: {e}")
        return

    address = 0x50 # Default device address for this RS485 sensor
    last_log_time = time.time()
    
    # Anti-tearing state
    tearing_candidate_lon = 0.0
    tearing_candidate_lat = 0.0
    tearing_count = 0
    
    # Moving Average state
    if not hasattr(sensor_thread, 'ang_x_hist'):
        sensor_thread.ang_x_hist = []
        sensor_thread.ang_y_hist = []

    while True:
        try:
            # We will do two quick polls to ensure we don't exceed register read limits
            
            # Poll 1: Angles (0x3D to 0x3F) - 3 registers
            angle_data = read_registers(ser, address, 0x3D, 3)
            if angle_data:
                raw_ax, raw_ay, raw_az = struct.unpack('>hhh', angle_data)
                
                # Apply moving average filter (length 4 = ~1 second)
                sensor_thread.ang_x_hist.append(raw_ax / 32768.0 * 180.0)
                sensor_thread.ang_y_hist.append(raw_ay / 32768.0 * 180.0)
                if len(sensor_thread.ang_x_hist) > 4:
                    sensor_thread.ang_x_hist.pop(0)
                    sensor_thread.ang_y_hist.pop(0)
                    
                smooth_x = sum(sensor_thread.ang_x_hist) / len(sensor_thread.ang_x_hist)
                smooth_y = sum(sensor_thread.ang_y_hist) / len(sensor_thread.ang_y_hist)
                
                with sensor_lock:
                    latest_sensor_data['angle_x'] = smooth_x - latest_sensor_data.get('tare_x', 0.0)
                    latest_sensor_data['angle_y'] = smooth_y - latest_sensor_data.get('tare_y', 0.0)
                    latest_sensor_data['angle_z'] = raw_az / 32768.0 * 180.0
                    
            time.sleep(0.05)
            
            # Poll 2: GPS (0x49 to 0x4C) - 4 registers
            # 0x49=LonLow, 0x4A=LonHigh, 0x4B=LatLow, 0x4C=LatHigh
            gps_data = read_registers(ser, address, 0x49, 4)
            if gps_data:
                # Unpack as unsigned shorts
                lon_l, lon_h, lat_l, lat_h = struct.unpack('>HHHH', gps_data)
                
                # Combine high and low words (32-bit unsigned)
                lon0 = (lon_h << 16) | lon_l
                lat0 = (lat_h << 16) | lat_l
                
                # Treat as signed 32-bit integer (For negative longitudes like USA)
                if lon0 > 2147483647: lon0 -= 4294967296
                if lat0 > 2147483647: lat0 -= 4294967296
                
                # Calculate NMEA Decimal format
                lon_nmea = lon0 / 100000.0
                lat_nmea = lat0 / 100000.0
                
                new_lon = math.trunc(lon_nmea / 100) + (lon_nmea - math.trunc(lon_nmea / 100) * 100) / 60.0
                new_lat = math.trunc(lat_nmea / 100) + (lat_nmea - math.trunc(lat_nmea / 100) * 100) / 60.0
                
                with sensor_lock:
                    # Anti-tearing filter: block massive impossible jumps (>0.05 degrees / 5km in 250ms)
                    jump_lon = (latest_sensor_data['lon'] != 0.0 and abs(new_lon - latest_sensor_data['lon']) > 0.05)
                    jump_lat = (latest_sensor_data['lat'] != 0.0 and abs(new_lat - latest_sensor_data['lat']) > 0.05)
                    
                    if jump_lon or jump_lat:
                        if new_lon == tearing_candidate_lon and new_lat == tearing_candidate_lat:
                            tearing_count += 1
                        else:
                            tearing_candidate_lon = new_lon
                            tearing_candidate_lat = new_lat
                            tearing_count = 1
                            
                        if tearing_count >= 3:
                            # The jump persisted for 3 ticks (1 second), it's real!
                            latest_sensor_data['lon'] = new_lon
                            latest_sensor_data['lat'] = new_lat
                        else:
                            # Ignore this jump for now
                            new_lon = latest_sensor_data['lon']
                            new_lat = latest_sensor_data['lat']
                    else:
                        tearing_count = 0
                        latest_sensor_data['lon'] = new_lon
                        latest_sensor_data['lat'] = new_lat
                    
            time.sleep(0.05)
            
            # Poll 3: Acceleration (0x34 to 0x36) - 3 registers
            accel_data = read_registers(ser, address, 0x34, 3)
            if accel_data:
                raw_ax, raw_ay, raw_az = struct.unpack('>hhh', accel_data)
                with sensor_lock:
                    latest_sensor_data['accel_x'] = raw_ax / 32768.0 * 16.0
                    latest_sensor_data['accel_y'] = raw_ay / 32768.0 * 16.0
                    latest_sensor_data['accel_z'] = raw_az / 32768.0 * 16.0
                    
            time.sleep(0.05)
            
            # Poll 4: Angular Velocity (0x37 to 0x39) - 3 registers
            angvel_data = read_registers(ser, address, 0x37, 3)
            if angvel_data:
                raw_wx, raw_wy, raw_wz = struct.unpack('>hhh', angvel_data)
                with sensor_lock:
                    latest_sensor_data['angvel_x'] = raw_wx / 32768.0 * 2000.0
                    latest_sensor_data['angvel_y'] = raw_wy / 32768.0 * 2000.0
                    latest_sensor_data['angvel_z'] = raw_wz / 32768.0 * 2000.0
                    
            time.sleep(0.05)
            
            # 250ms Logging
            current_time = time.time()
            if sensor_csv_path and (current_time - last_log_time) >= 0.25:
                last_log_time = current_time
                timestamp_now = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
                with sensor_lock:
                    lat = latest_sensor_data['lat']
                    lon = latest_sensor_data['lon']
                    accel_z = latest_sensor_data['accel_z']
                    angvel_z = latest_sensor_data['angvel_z']
                    ang_x = latest_sensor_data['angle_x']
                    ang_y = latest_sensor_data['angle_y']
                    ang_z = latest_sensor_data['angle_z']
                
                ada_flag = get_ada_flag(accel_z, ang_x, ang_y)
                with open(sensor_csv_path, mode='a', newline='') as f:
                    writer = csv.writer(f)
                    writer.writerow([timestamp_now, lat, lon, f"{accel_z:.3f}", f"{angvel_z:.3f}", f"{ang_x:.2f}", f"{ang_y:.2f}", f"{ang_z:.2f}", ada_flag])
                
        except Exception as e:
            print(f"Sensor error: {e}")
            time.sleep(1)

def main(args):
    # Setup directories
    os.makedirs(args.output_dir, exist_ok=True)
    images_dir = os.path.join(args.output_dir, "detections")
    os.makedirs(images_dir, exist_ok=True)
    
    timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")

    # Start sensor thread and Continuous CSV Logging
    if args.port:
        sensor_csv_path = os.path.join(args.output_dir, f"sensor_continuous_{timestamp_str}.csv")
        with open(sensor_csv_path, mode='w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(["Timestamp", "Lat", "Lon", "VerticalAccelZ(g)", "AngVelZ(deg/s)", "AngleX(RunningSlope)", "AngleY(CrossSlope)", "AngleZ(Heading)", "ADA_Flags"])
            
        threading.Thread(target=sensor_thread, args=(args.port, args.baud, sensor_csv_path), daemon=True).start()
        
        if args.tare:
            print("Calibrating sensor... Please keep the robot completely still on a flat surface for 3 seconds!")
            time.sleep(3)
            with sensor_lock:
                latest_sensor_data['tare_x'] = latest_sensor_data['angle_x'] + latest_sensor_data.get('tare_x', 0.0)
                latest_sensor_data['tare_y'] = latest_sensor_data['angle_y'] + latest_sensor_data.get('tare_y', 0.0)
            print(f"Calibration Complete! Tare Offsets -> X: {latest_sensor_data['tare_x']:.2f}, Y: {latest_sensor_data['tare_y']:.2f}")
    
    # Load YOLO Model
    print(f"Loading model: {args.model}")
    model = YOLO(args.model)
    
    # Initialize Camera
    source = args.source
    if source.isdigit():
        source = int(source)
        # On Jetson, OpenCV defaults to GStreamer which can crash USB webcams
        # Forcing V4L2 backend bypasses the 'inappropriate ioctl for device' error
        if os.name == 'posix':
            cap = cv2.VideoCapture(source, cv2.CAP_V4L2)
        else:
            cap = cv2.VideoCapture(source)
        # [baseline instrumentation] Same camera mode as v2/v3 (advisor's rerun guide, Note 1): MJPG 640x480 @ 30,
        # so all rows of the Golden Table use the same camera and the FPS measures the pipeline, not a 5 FPS camera cap.
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))  # [baseline instrumentation]
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)  # [baseline instrumentation]
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)  # [baseline instrumentation]
        cap.set(cv2.CAP_PROP_FPS, 30)  # [baseline instrumentation]
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # [baseline instrumentation]
        print(f"Camera mode: {int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))} @ {cap.get(cv2.CAP_PROP_FPS):.0f} FPS")  # [baseline instrumentation]
    else:
        cap = cv2.VideoCapture(source)
        
    if not cap.isOpened():
        print(f"Failed to open video source {source}")
        return
        
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps == 0 or fps != fps: # Handle NaN or 0
        fps = 30.0
        
    # Setup Video Writer (recording raw feed + annotations for lab review)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    video_out_path = os.path.join(args.output_dir, f"recording_{timestamp_str}.mp4")
    out = cv2.VideoWriter(video_out_path, fourcc, fps, (width, height))
    
    # Setup CSV Logging
    csv_path = os.path.join(args.output_dir, f"log_{timestamp_str}.csv")
    with open(csv_path, mode='w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(["Timestamp", "Frame", "Class", "Conf", "Lat", "Lon", "AngleX(RunningSlope)", "AngleY(CrossSlope)", "VerticalAccelZ(g)", "ADA_Flags", "BBox(x1,y1,x2,y2)"])
        
    print("Starting detection. Press 'q' to quit.")
    frame_count = 0

    # [baseline instrumentation]: FPS / inference time every 5 s, same columns as the v2 perf log
    signal.signal(signal.SIGINT, lambda signum, frame: stop_requested.append(True))
    perf_f = open(os.path.join(args.output_dir, f"perf_{timestamp_str}.csv"), mode='w', newline='')
    perf_w = csv.writer(perf_f)
    perf_w.writerow(["Timestamp", "Monotonic", "Frames", "FPS", "AvgInferenceMs", "AvgLoopMs", "TotalFrames"])
    tegra = None
    if args.tegrastats and shutil.which('tegrastats'):
        tegra = subprocess.Popen(['tegrastats', '--interval', '1000', '--logfile',
                                  os.path.join(args.output_dir, f"tegrastats_{timestamp_str}.txt")],
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    run_start = window_start = time.monotonic()
    window_frames, window_infer, infer_total = 0, 0.0, 0.0
    first_window_frames, steady_start = 0, None  # FPS after the first 5 s window (CUDA warm-up)
    
    while not stop_requested:  # [baseline instrumentation] (was: while True)
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame or end of video.")
            break
            
        frame_count += 1
        
        # Inference
        t_infer = time.monotonic()  # [baseline instrumentation]
        results = model.predict(frame, conf=args.conf, verbose=False)
        infer_s = time.monotonic() - t_infer  # [baseline instrumentation]
        infer_total += infer_s
        window_infer += infer_s
        window_frames += 1
        annotated_frame = results[0].plot()
        
        # Get sensor data
        with sensor_lock:
            current_lat = latest_sensor_data['lat']
            current_lon = latest_sensor_data['lon']
            current_angX = latest_sensor_data['angle_x']
            current_angY = latest_sensor_data['angle_y']
            current_accZ = latest_sensor_data['accel_z']
            
        # Log detections
        detected = False
        boxes = results[0].boxes
        if len(boxes) > 0:
            detected = True
            current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
            
            with open(csv_path, mode='a', newline='') as f:
                writer = csv.writer(f)
                for box in boxes:
                    cls = int(box.cls[0])
                    conf = float(box.conf[0])
                    class_name = model.names[cls]
                    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                    
                    ada_flag = get_ada_flag(current_accZ, current_angX, current_angY)
                    writer.writerow([
                        current_time, frame_count, class_name, f"{conf:.2f}",
                        current_lat, current_lon, current_angX, current_angY, f"{current_accZ:.3f}", ada_flag,
                        f"{x1},{y1},{x2},{y2}"
                    ])
                    
            # Save Image if positive detection
            img_name = f"det_{timestamp_str}_f{frame_count}.jpg"
            cv2.imwrite(os.path.join(images_dir, img_name), annotated_frame)
            
        # Display Sensor Data on Frame
        cv2.putText(annotated_frame, f"GPS: {current_lat:.5f}, {current_lon:.5f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(annotated_frame, f"Cross Slope: {current_angY:.2f} deg", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        ada_flag_text = get_ada_flag(current_accZ, current_angX, current_angY)
        if ada_flag_text != "OK":
            cv2.putText(annotated_frame, f"WARNING: {ada_flag_text}", (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        
        # Write to video
        out.write(annotated_frame)
        
        # Display window
        if not args.no_display:
            cv2.imshow("Sidewalks4All Detection", annotated_frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        # [baseline instrumentation]: one perf row every 5 s
        elapsed = time.monotonic() - window_start
        if elapsed >= 5.0:
            perf_w.writerow([datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3], f"{time.monotonic():.3f}",
                             window_frames, f"{window_frames / elapsed:.2f}", f"{window_infer / window_frames * 1000:.1f}",
                             f"{elapsed / window_frames * 1000:.1f}", frame_count])
            perf_f.flush()
            if steady_start is None:
                steady_start, first_window_frames = time.monotonic(), frame_count
            window_start, window_frames, window_infer = time.monotonic(), 0, 0.0

    cap.release()
    out.release()
    if not args.no_display:
        cv2.destroyAllWindows()
    # [baseline instrumentation]: run summary (vision FPS and latency, plus the sensor log's drop rate and poll gap)
    run_end = time.monotonic()
    run_s = run_end - run_start
    perf_f.close()
    if tegra is not None:
        tegra.terminate()
    lines = [f"v1 baseline run: {run_s:.1f} s, {frame_count} frames, model {args.model}"]
    if frame_count:
        lines.append(f"  Average FPS (all):          {frame_count / run_s:.2f}")
        if steady_start is not None and frame_count > first_window_frames:
            lines.append(f"  Average FPS (after warm-up): {(frame_count - first_window_frames) / (run_end - steady_start):.2f}")
        lines.append(f"  Average inference time:     {infer_total / frame_count * 1000:.1f} ms")
    if args.port:
        rows = list(csv.reader(open(sensor_csv_path)))[1:]
        stamps = [datetime.strptime(r[0], "%Y-%m-%d %H:%M:%S.%f") for r in rows]
        if len(stamps) >= 2:
            span = (stamps[-1] - stamps[0]).total_seconds()
            expected = int(span / 0.25) + 1
            lines.append(f"  Sensor rows logged:         {len(stamps)} of {expected} expected at 250 ms "
                         f"({100.0 * (expected - len(stamps)) / expected:.1f}% dropped)")
            lines.append(f"  Sensor poll gap:            average {span / (len(stamps) - 1) * 1000:.1f} ms")
        else:
            lines.append("  Sensor rows logged:         fewer than 2 (sensor not connected?)")
    with open(os.path.join(args.output_dir, f"run_summary_{timestamp_str}.txt"), 'w') as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("Finished.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run YOLO live detection with WTGAHRS3-485 Sensor")
    parser.add_argument("--model", type=str, default="runs/detect/sidewalks4all610/weights/best.pt", help="Path to YOLO model (.pt or .engine)")
    parser.add_argument("--port", type=str, default=None, help="Serial port for sensor (e.g. /dev/ttyUSB0 on Linux or COM3 on Windows)")
    parser.add_argument("--baud", type=int, default=9600, help="Baudrate for sensor (default 9600, common is 9600 or 115200)")
    parser.add_argument("--source", type=str, default="0", help="Webcam device index or video file path (default '0')")
    parser.add_argument("--conf", type=float, default=0.5, help="Confidence threshold")
    parser.add_argument("--output-dir", type=str, default="data_collection", help="Directory to save logs and images")
    parser.add_argument("--no-display", action="store_true", help="Do not show the video window (useful for headless servers)")
    parser.add_argument("--tare", action="store_true", help="Perform a 3-second zero-calibration on startup to remove mounting tilt")
    parser.add_argument("--tegrastats", action="store_true", help="Also log Jetson power with tegrastats")  # [baseline instrumentation]
    args = parser.parse_args()
    main(args)
