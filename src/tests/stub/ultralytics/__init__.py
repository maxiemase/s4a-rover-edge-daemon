"""Stand-in for the real ultralytics package, used only by tests/test_detection.py.

The sidewalk model takes about 40 ms per frame, reports a "curbramp" detection on every 3rd frame, and
can send Ctrl+C (SIGINT) after STUB_STOP_AFTER frames to test clean shutdown. A model whose file name
contains "yolov8n" acts as the privacy-blur model instead: it takes about 10 ms and reports a "person"
box (STUB_PERSON_BOX) on every 2nd frame. Neither runs YOLO, so FPS measured with them says nothing
about the real models' speed.
"""
import os
import signal
import time

import numpy as np

WARMUP_CALLS = 6  # the script runs 6 warm-up predictions before the main loop
STUB_PERSON_BOX = [400.0, 100.0, 520.0, 400.0]  # x1, y1, x2, y2 in a 640 x 480 frame
COCO_NAMES = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}


class _Box:
    def __init__(self):
        self.cls = [1]
        self.conf = [0.87]
        self.xyxy = np.array([[10.0, 20.0, 110.0, 220.0]])


class _Boxes:
    """Box list in the shape the blur model's result uses (.xyxy for all boxes at once)."""
    def __init__(self, rows):
        self.xyxy = np.array(rows, dtype=float).reshape(-1, 4)

    def __len__(self):
        return len(self.xyxy)


class _Result:
    def __init__(self, frame, boxes):
        self._frame, self.boxes = frame, boxes

    def plot(self, img=None):
        return (self._frame if img is None else img).copy()


class YOLO:
    def __init__(self, path):
        self.calls = 0
        self.is_blur_model = "yolov8n" in os.path.basename(str(path))
        self.names = COCO_NAMES if self.is_blur_model else {0: "crosswalk", 1: "curbramp", 2: "obstacle", 3: "surfaceproblem"}

    def predict(self, frame, conf=0.5, verbose=False, imgsz=None, classes=None):
        self.calls += 1
        if self.is_blur_model:
            time.sleep(0.01)
            return [_Result(frame, _Boxes([STUB_PERSON_BOX] if self.calls % 2 == 0 else []))]
        time.sleep(0.04)
        stop_after = int(os.environ.get("STUB_STOP_AFTER", "0"))
        if stop_after and self.calls == stop_after + WARMUP_CALLS:
            signal.raise_signal(signal.SIGINT)
        return [_Result(frame, [_Box()] if self.calls % 3 == 0 else [])]
