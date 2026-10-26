# Jetson Nano Orin Setup Guide for YOLOv8 & WTGAHRS3-485

This guide explains how to natively set up your Jetson Nano Orin to run YOLOv8 object detection and interface with the WTGAHRS3-485 GPS/IMU sensor.

## 1. System Requirements and Updates

First, ensure your Jetson is updated. Open a terminal on the Jetson and run:
```bash
sudo apt-get update
sudo apt-get upgrade
```

## 2. Setting Up Python Environment

It is best to use a virtual environment or the base Python provided with JetPack. JetPack already comes with many NVIDIA-optimized libraries, so installing globally or using virtualenv with system site-packages is usually preferred.

```bash
sudo apt-get install python3-pip python3-dev
```

## 3. Installing PyTorch & Torchvision for Jetson

NVIDIA provides custom wheels for PyTorch and Torchvision that are optimized for Jetson (CUDA). **Do not install them via standard `pip install torch`**. 
You must download the wheels specific to your JetPack version from the NVIDIA forums: [PyTorch for Jetson](https://forums.developer.nvidia.com/t/pytorch-for-jetson/72048)

Example for JetPack 5.x / 6.x (Replace the URL with the one suitable for your specific JetPack version):
```bash
wget https://developer.download.nvidia.com/compute/redist/jp/v511/pytorch/torch-2.0.0+nv23.05-cp38-cp38-linux_aarch64.whl
pip3 install torch-2.0.0+nv23.05-cp38-cp38-linux_aarch64.whl
```
Then build Torchvision from source matching your PyTorch version (see the NVIDIA forum link above for exact instructions).

## 4. Installing YOLOv8 (Ultralytics) and Sensor Requirements

Once PyTorch is installed, you can install Ultralytics and the required libraries for the sensor.
Upload the provided `jetson_requirements.txt` to the Jetson, and then run:
```bash
pip3 install -r jetson_requirements.txt
```

## 5. Exporting Model to TensorRT

For the fastest frame rates on Jetson, it is highly recommended to export your `.pt` model to a TensorRT `.engine` file.
Run this python command on the Jetson to export the model (this will take a few minutes):
```python
from ultralytics import YOLO

# Load the model
model = YOLO("runs/detect/sidewalks4all610/weights/best.pt")

# Export to TensorRT
# Ensure you specify the correct image size you used during training
model.export(format="engine", half=True, imgsz=640)
```
This creates `best.engine` which you can then pass to the live detection script.

## 6. Sensor Connection

1. Connect the WTGAHRS3-485 sensor using your USB-to-RS485 adapter.
2. Check if the device is recognized by the hardware:
```bash
lsusb
```
You should see a device with `CH340`, `FTDI`, or `CP210x` in the name.

3. Ubuntu Linux *should* handle these natively, but Jetson Nano's default kernel sometimes lacks the `ch341` or `cp210x` modules out-of-the-box. Check which port it was assigned:
```bash
ls /dev/ttyUSB*
```

### 6.1 Troubleshooting Missing USB Drivers (If /dev/ttyUSB* is missing)
If `ls /dev/ttyUSB*` returns no results or "No such file or directory":

- **Check kernel logs:** Unplug the sensor, plug it back in, and run:
  ```bash
  dmesg | tail -n 20
  ```
  Look for a message like `usb 1-2: ch341-uart converter now attached to ttyUSB0`. If you don't see the `attached to ttyUSB0` part, the module isn't loaded.

- **Load the module manually:** Try loading the module for your adapter's chip (most likely CH340):
  ```bash
  sudo modprobe ch341
  ```
  Or for a CP210x adapter:
  ```bash
  sudo modprobe cp210x
  ```
  After running `modprobe`, run `ls /dev/ttyUSB*` again.

- **Install Extra Modules (if modprobe fails):** On some JetPack versions, you must install the extra kernel modules:
  ```bash
  sudo apt-get install linux-modules-extra-$(uname -r)
  ```
  If this package doesn't exist for your JetPack version, you can easily build the `ch341` driver from source [using this community script for Jetson](https://github.com/jetsonhacks/buildKernelAndModules).

4. Once it appears (usually as `/dev/ttyUSB0`), grant your user permission to access the serial port:
```bash
sudo usermod -aG dialout $USER
```
*(You must log out of your session and log back in, or reboot, for this permission to take effect).*

## 7. Running the Script

Run the detection script. Provide the model path and optionally the serial port and webcam index:
```bash
python3 live_detection_and_sensor.py --model runs/detect/sidewalks4all610/weights/best.pt --port /dev/ttyUSB0 --cam 0 --tare
```
