"""Turns one run's output files into one row of the Step 6 "Golden Table".

It reads the newest perf_*.csv, sensor_continuous_*.csv / sensor_summary_*.txt, and tegrastats_*.txt in
a run folder (works for both the v1 baseline and the v2 script) and prints:
Vision FPS, inference time, IMU drop rate, poll gap, and board power (VDD_IN), plus GPU load and peak
temperature. mAP50 comes from `yolo val`, not from a run, so it is not included here.

Usage (on the Jetson, from the jetson_transfer folder):
    python3 tools/summarize_run.py runs/step3_1_v1_baseline
    python3 tools/summarize_run.py runs/step3_2_v2 --label "2. Revised v2 (Async Sensor + PyTorch FP32)"
    python3 tools/summarize_run.py tegrastats.txt          # just the power numbers from one tegrastats log
"""
import argparse
import csv
import glob
import os
import re
from datetime import datetime


def newest(folder, pattern):
    files = sorted(glob.glob(os.path.join(folder, pattern)), key=os.path.getmtime)
    return files[-1] if files else None


STAMP_RE = re.compile(r"_(\d{8}_\d{6})\.(?:csv|txt)$")


def run_stamps(folder):
    """Every run in the folder, keyed by its file time stamp, with the number of sensor + perf rows it logged."""
    sizes = {}
    for pattern in ("sensor_continuous_*.csv", "perf_*.csv"):
        for f in glob.glob(os.path.join(folder, pattern)):
            m = STAMP_RE.search(f)
            if m:
                with open(f, errors="ignore") as fh:
                    sizes[m.group(1)] = sizes.get(m.group(1), 0) + sum(1 for _ in fh)
    return sizes


def pick(folder, pattern, stamp):
    """The file for this run (prefix_STAMP.ext), or the newest one if this run did not write that file."""
    if stamp:
        exact = glob.glob(os.path.join(folder, pattern.replace("*", stamp)))
        if exact:
            return exact[0]
        return None
    return newest(folder, pattern)


def vision(perf_path):
    """Average FPS and inference time over the perf rows, leaving out the first row (CUDA / TensorRT warm-up)."""
    rows = list(csv.DictReader(open(perf_path)))
    steady = rows[1:] if len(rows) > 1 else rows
    frames = sum(int(r["Frames"]) for r in steady)
    if not frames:
        return None
    seconds = sum(int(r["Frames"]) * float(r["AvgLoopMs"]) / 1000 for r in steady)
    infer = sum(int(r["Frames"]) * float(r["AvgInferenceMs"]) for r in steady) / frames
    fps_values = [float(r["FPS"]) for r in steady]
    return {"fps": frames / seconds, "fps_min": min(fps_values), "infer_ms": infer, "windows": len(steady),
            "warmup": "warm-up left out" if len(rows) > 1 else "run too short: includes warm-up"}


def imu(folder, stamp=None):
    """Drop rate and average gap between good readings. v2 logs a Status per 250 ms slot; v1 logs only good rows."""
    path = pick(folder, "sensor_continuous_*.csv", stamp)
    if path is None:
        return None
    rows = list(csv.DictReader(open(path)))
    if len(rows) < 2:
        return None
    if "Status" in rows[0]:  # v2
        summary = pick(folder, "sensor_summary_*.txt", stamp)
        text = open(summary).read() if summary else ""
        m = re.search(r"Dropped:\s+(\d+) \(([\d.]+)%\)", text)
        expected = re.search(r"(\d+) expected", text)
        ok = [float(r["Monotonic"]) for r in rows if r["Status"] == "OK"]
        gap = (ok[-1] - ok[0]) / (len(ok) - 1) * 1000 if len(ok) > 1 else float("nan")
        mode = re.search(r"Read mode:\s+(.+)", text)
        return {"drop_pct": float(m.group(2)) if m else float("nan"), "gap_ms": gap,
                "detail": f"{m.group(1) if m else '?'} of {expected.group(1) if expected else '?'} dropped, "
                          f"read mode: {mode.group(1).strip() if mode else '?'}"}
    stamps = [datetime.strptime(r["Timestamp"], "%Y-%m-%d %H:%M:%S.%f") for r in rows]  # v1
    span = (stamps[-1] - stamps[0]).total_seconds()
    expected = int(span / 0.25) + 1
    return {"drop_pct": 100.0 * (expected - len(stamps)) / expected, "gap_ms": span / (len(stamps) - 1) * 1000,
            "detail": f"{len(stamps)} of {expected} expected rows logged"}


def power(tegra_path):
    """Average and peak VDD_IN (whole board), average GPU load, and peak junction temperature."""
    vdd, gpu, temp = [], [], []
    for line in open(tegra_path, errors="ignore"):
        m = re.search(r"VDD_IN (\d+)mW", line)
        if m:
            vdd.append(int(m.group(1)) / 1000)
        m = re.search(r"GR3D_FREQ (\d+)%", line)
        if m:
            gpu.append(int(m.group(1)))
        m = re.search(r"tj@([\d.]+)C", line)
        if m:
            temp.append(float(m.group(1)))
    if not vdd:
        return None
    return {"avg_w": sum(vdd) / len(vdd), "max_w": max(vdd), "gpu_pct": sum(gpu) / len(gpu) if gpu else float("nan"),
            "tj_max": max(temp) if temp else float("nan"), "samples": len(vdd)}


def main():
    parser = argparse.ArgumentParser(description="Summarize a run folder as one Golden Table row")
    parser.add_argument("path", help="Run output folder (or a single tegrastats .txt file)")
    parser.add_argument("--label", default=None, help="Row name to print, e.g. '1. Original v1 (Sync PyTorch FP32)'")
    parser.add_argument("--run", default=None, help="Time stamp of the run to use, e.g. 20261122_161131 "
                        "(default: the longest run in the folder, so an aborted short run is never picked)")
    args = parser.parse_args()

    if os.path.isfile(args.path):
        p = power(args.path)
        print("No VDD_IN lines found" if p is None else
              f"Power: average {p['avg_w']:.2f} W, peak {p['max_w']:.2f} W, GPU load {p['gpu_pct']:.0f}%, "
              f"peak temperature {p['tj_max']:.1f} C ({p['samples']} samples)")
        return

    runs = run_stamps(args.path)
    stamp = args.run or (max(runs, key=runs.get) if runs else None)
    perf = pick(args.path, "perf_*.csv", stamp)
    tegra = pick(args.path, "tegrastats_*.txt", stamp)
    v = vision(perf) if perf else None
    s = imu(args.path, stamp)
    p = power(tegra) if tegra else None

    print(f"Run folder: {args.path}")
    if stamp:
        others = sorted(r for r in runs if r != stamp)
        print(f"  Run used:       {stamp}" + (f" (longest; also in folder: {', '.join(others)})" if others and not args.run else ""))
    print(f"  Vision FPS:     {v['fps']:.2f} (lowest 5 s window {v['fps_min']:.2f}, {v['windows']} windows, {v['warmup']})" if v else "  Vision FPS:     no perf_*.csv")
    print(f"  Inference:      {v['infer_ms']:.1f} ms" if v else "  Inference:      -")
    print(f"  IMU drop rate:  {s['drop_pct']:.2f}% ({s['detail']})" if s else "  IMU drop rate:  no sensor log")
    print(f"  Poll gap:       {s['gap_ms']:.1f} ms" if s else "  Poll gap:       -")
    print(f"  Power (VDD_IN): {p['avg_w']:.2f} W average, {p['max_w']:.2f} W peak; GPU load {p['gpu_pct']:.0f}%, "
          f"peak temperature {p['tj_max']:.1f} C" if p else "  Power (VDD_IN): no tegrastats_*.txt (run with --tegrastats)")
    if args.label:
        cells = [f"{v['fps']:.1f}" if v else "-", f"{v['infer_ms']:.1f}" if v else "-",
                 f"{s['drop_pct']:.2f}%" if s else "-", f"{s['gap_ms']:.1f}" if s else "-",
                 "(from yolo val)", f"{p['avg_w']:.2f}" if p else "-"]
        print("\nGolden Table row (Vision FPS | Infer ms | IMU drop | Poll gap ms | Val mAP50 | Power W):")
        print(f"  {args.label} | " + " | ".join(cells))


if __name__ == "__main__":
    main()
