"""Builds a detection test video from labelled Evansville sidewalk images (advisor's rerun guide, Note 3).

The lab scene has no curb ramps or cracks, so a live-camera run stores 0 detections and never exercises the
detection queue, image saving, people blurring, or the SQLite detections table. Feeding this video into
--source gives the pipeline real sidewalk content while the physical sensor keeps polling /dev/ttyUSB0.

Each image is letterboxed to 640x480 and held for --hold seconds at 30 FPS (the daemon plays video files at
their own frame rate, like a camera).

Usage (on the Jetson, from the jetson_transfer folder):
    python3 tools/make_test_video.py                      # eval143/images -> test_media/sidewalk_test.mp4
    python3 tools/make_test_video.py --images some/folder --hold 0.5 --out test_media/other.mp4
"""
import argparse
import glob
import os

import cv2
import numpy as np


def letterbox(img, w, h):
    scale = min(w / img.shape[1], h / img.shape[0])
    nw, nh = int(img.shape[1] * scale), int(img.shape[0] * scale)
    canvas = np.zeros((h, w, 3), dtype=np.uint8)
    x, y = (w - nw) // 2, (h - nh) // 2
    canvas[y:y + nh, x:x + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    return canvas


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--images", default="eval143/images")
    p.add_argument("--out", default="test_media/sidewalk_test.mp4")
    p.add_argument("--hold", type=float, default=1.0, help="Seconds each image stays on screen")
    p.add_argument("--fps", type=float, default=30.0)
    a = p.parse_args()

    files = sorted(f for ext in ("*.png", "*.jpg", "*.jpeg") for f in glob.glob(os.path.join(a.images, ext)))
    if not files:
        raise SystemExit(f"No images found in {a.images}")
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    out = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*"mp4v"), a.fps, (640, 480))
    repeat = max(1, round(a.hold * a.fps))
    for f in files:
        img = cv2.imread(f)
        if img is None:
            continue
        frame = letterbox(img, 640, 480)
        for _ in range(repeat):
            out.write(frame)
    out.release()
    print(f"Wrote {a.out}: {len(files)} images x {a.hold:g} s = {len(files) * a.hold:.0f} s at {a.fps:g} FPS")


if __name__ == "__main__":
    main()
