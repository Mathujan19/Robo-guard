"""Day 11: measure how long one YOLO prediction takes, at several input sizes.
 
Run from the project root:
    python -m vision.benchmark                          (320, 416 and 640, 60 runs each)
    python -m vision.benchmark --sizes 320 640 --runs 100 --csv logs/benchmark.csv
    python -m vision.benchmark --camera 0               (use a real webcam picture)
    python -m vision.benchmark --openvino               (also try the OpenVINO export, optional)
 
What the numbers mean:
    * latency = time inside model.predict() for one picture (milliseconds, lower is better)
    * model-only FPS = 1000 / mean latency. This is NOT the end-to-end FPS of the program,
      which also includes the camera, tracking, drawing and the safety layer.
    * the first runs are warm-up and are not counted (the first prediction is always slow).
The numbers depend on the machine, its load and the picture. Compare runs from the same machine.
"""
 
import argparse
import csv
import statistics
import time
from pathlib import Path
 
 
def summarize(latencies_ms: list[float]) -> dict:
    """Median, 95th percentile, mean, min, max and the FPS the mean would allow."""
    if not latencies_ms:
        raise ValueError("no measurements to summarize")
    ordered = sorted(latencies_ms)
    p95_index = min(len(ordered) - 1, max(0, int(round(0.95 * len(ordered))) - 1))
    mean = statistics.fmean(ordered)
    return {
        "runs": len(ordered),
        "median_ms": statistics.median(ordered),
        "p95_ms": ordered[p95_index],
        "mean_ms": mean,
        "min_ms": ordered[0],
        "max_ms": ordered[-1],
        "model_only_fps": 1000.0 / mean if mean > 0 else 0.0,
    }
 
 
def time_calls(call, runs: int, warmup: int, clock=time.perf_counter) -> list[float]:
    """Call call() warmup+runs times and return the last `runs` durations in milliseconds."""
    if runs < 1 or warmup < 0:
        raise ValueError("runs must be at least 1 and warmup 0 or more")
    for _ in range(warmup):
        call()
    durations = []
    for _ in range(runs):
        start = clock()
        call()
        durations.append((clock() - start) * 1000.0)
    return durations
 
 
def benchmark_model(model, frame, sizes: list[int], runs: int, warmup: int, backend: str, clock=time.perf_counter) -> list[dict]:
    rows = []
    for size in sizes:
        durations = time_calls(lambda: model.predict(source=frame, imgsz=size, device="cpu", verbose=False),
                               runs, warmup, clock)
        rows.append({"backend": backend, "imgsz": size, **summarize(durations)})
    return rows
 
 
def format_table(rows: list[dict]) -> str:
    header = f"{'backend':<10} {'imgsz':>5} {'runs':>5} {'median ms':>10} {'p95 ms':>8} {'mean ms':>8} {'model-only FPS':>15}"
    lines = [header, "-" * len(header)]
    for row in rows:
        lines.append(f"{row['backend']:<10} {row['imgsz']:>5} {row['runs']:>5} {row['median_ms']:>10.1f} "
                     f"{row['p95_ms']:>8.1f} {row['mean_ms']:>8.1f} {row['model_only_fps']:>15.1f}")
    return "\n".join(lines)
 
 
def write_csv(rows: list[dict], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
 
 
def _one_frame(camera_index: int | None):
    if camera_index is None:
        from vision.synthetic import render_frame
 
        return render_frame(120)
    import cv2
 
    capture = cv2.VideoCapture(camera_index)
    try:
        for _ in range(5):  # let the exposure settle
            ok, frame = capture.read()
        if not ok:
            raise RuntimeError(f"Could not read a frame from camera {camera_index}.")
        return frame
    finally:
        capture.release()
 
 
def _openvino_rows(frame, sizes, runs, warmup) -> list[dict]:
    """Optional: export YOLOv8n to OpenVINO (needs `pip install openvino`) and time it. Untested on every machine."""
    from ultralytics import YOLO
 
    rows = []
    for size in sizes:
        exported = YOLO("yolov8n.pt").export(format="openvino", imgsz=size, verbose=False)
        model = YOLO(exported, task="detect")
        rows.extend(benchmark_model(model, frame, [size], runs, warmup, "openvino"))
    return rows
 
 
def main() -> None:
    parser = argparse.ArgumentParser(description="Time YOLOv8n predictions at several sizes")
    parser.add_argument("--sizes", type=int, nargs="+", default=[320, 416, 640])
    parser.add_argument("--runs", type=int, default=60)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--camera", type=int, default=None, help="use a real webcam picture (default: synthetic picture)")
    parser.add_argument("--openvino", action="store_true", help="also try the OpenVINO export (optional)")
    parser.add_argument("--csv", default=None, help="save the table to a CSV file")
    args = parser.parse_args()
    if any(size <= 0 or size % 32 for size in args.sizes):
        raise SystemExit("Error: every size must be a positive multiple of 32")
 
    from ultralytics import YOLO
 
    frame = _one_frame(args.camera)
    print(f"Picture: {frame.shape[1]}x{frame.shape[0]}   runs: {args.runs}   warm-up: {args.warmup}   device: cpu")
    rows = benchmark_model(YOLO("yolov8n.pt"), frame, args.sizes, args.runs, args.warmup, "pytorch")
    if args.openvino:
        try:
            rows.extend(_openvino_rows(frame, args.sizes, args.runs, args.warmup))
        except Exception as error:  # optional extra: report why, keep the PyTorch numbers
            print(f"OpenVINO skipped: {type(error).__name__}: {error}")
    print(format_table(rows))
    if args.csv:
        write_csv(rows, args.csv)
        print(f"Saved: {args.csv}")
 
 
if __name__ == "__main__":
    main()