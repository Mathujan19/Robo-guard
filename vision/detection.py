"""Day 1: webcam object detection with YOLOv8n on the CPU.

Run from the project root:
    python -m vision.detection
    python -m vision.detection --imgsz 640
    python -m vision.detection --camera 1

Press q in the video window to quit.
"""

import argparse
import time
from typing import NamedTuple

import cv2
import numpy as np
import psutil
from ultralytics import YOLO

MODEL_NAME = "yolov8n.pt"
WINDOW_NAME = "RoboGuard AI - Day 1 (press q to quit)"
GREEN = (0, 255, 0)  # OpenCV orders colours as Blue, Green, Red
YELLOW = (0, 255, 255)


class Detection(NamedTuple):
    """One detected object."""

    label: str
    confidence: float  # 0.0 to 1.0
    box: tuple[int, int, int, int]  # x1, y1 (top-left), x2, y2 (bottom-right)


def open_camera(index: int) -> cv2.VideoCapture:
    """Open a webcam, or raise a clear error if that is not possible."""
    camera = cv2.VideoCapture(index)
    if not camera.isOpened():
        camera.release()
        raise RuntimeError(f"Could not open camera {index}.")
    return camera


def measure_camera_fps(camera: cv2.VideoCapture, frames: int = 30) -> float:
    """Measure how fast the webcam delivers frames with no AI running."""
    camera.read()  # the first read is often slow, so do not time it
    start = time.perf_counter()
    received = 0
    for _ in range(frames):
        ok, _frame = camera.read()
        if ok:
            received += 1
    return calculate_fps(received, time.perf_counter() - start)


def calculate_fps(frame_count: int, seconds: float) -> float:
    """Frames per second, returning 0 instead of dividing by zero."""
    if seconds <= 0:
        return 0.0
    return frame_count / seconds


def detect_objects(model, frame: np.ndarray, imgsz: int) -> list[Detection]:
    """Run YOLO on one frame and convert the output to plain Python values."""
    results = model.predict(source=frame, imgsz=imgsz, device="cpu", verbose=False)
    result = results[0]  # one image in, so one result out

    detections = []
    for box in result.boxes:
        x1, y1, x2, y2 = (int(value) for value in box.xyxy[0].tolist())
        class_id = int(box.cls[0])
        detections.append(
            Detection(result.names[class_id], float(box.conf[0]), (x1, y1, x2, y2))
        )
    return detections


def draw_text(frame: np.ndarray, text: str, position: tuple[int, int], colour) -> None:
    cv2.putText(frame, text, position, cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, 2)


def draw_detections(frame: np.ndarray, detections: list[Detection]) -> None:
    """Draw a box, label and confidence score for each object (edits frame)."""
    for detection in detections:
        x1, y1, x2, y2 = detection.box
        cv2.rectangle(frame, (x1, y1), (x2, y2), GREEN, 2)
        text = f"{detection.label} {detection.confidence:.2f}"
        # Keep the text on screen when the box touches the top edge.
        draw_text(frame, text, (x1, max(y1 - 8, 20)), GREEN)


def run(camera_index: int = 0, imgsz: int = 320) -> None:
    """Load the model, then capture, detect, draw and display until q is pressed."""
    print(f"Loading {MODEL_NAME} ...")
    model = YOLO(MODEL_NAME)

    # The first prediction includes one-off setup, so do it before timing.
    detect_objects(model, np.zeros((480, 640, 3), dtype=np.uint8), imgsz)

    camera = open_camera(camera_index)
    process = psutil.Process()

    try:
        width = int(camera.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(camera.get(cv2.CAP_PROP_FRAME_HEIGHT))
        print(f"Camera frame size: {width}x{height}")
        print(f"Camera-only FPS: {measure_camera_fps(camera):.1f}")

        process.cpu_percent()  # start the CPU measurement window
        frame_count = 0
        total_predict_seconds = 0.0
        fps = 0.0
        session_start = previous_time = time.perf_counter()

        while True:
            ok, frame = camera.read()
            if not ok:
                print("Could not read a frame. Stopping.")
                break

            predict_start = time.perf_counter()
            detections = detect_objects(model, frame, imgsz)
            now = time.perf_counter()
            predict_seconds = now - predict_start

            # End-to-end FPS: time for one whole loop, not just the model.
            current_fps = calculate_fps(1, now - previous_time)
            previous_time = now
            # Blend with the old value so the number on screen does not flicker.
            fps = current_fps if frame_count == 0 else 0.9 * fps + 0.1 * current_fps

            frame_count += 1
            total_predict_seconds += predict_seconds

            draw_detections(frame, detections)
            draw_text(frame, f"End-to-end FPS: {fps:.1f}", (10, 25), YELLOW)
            draw_text(frame, f"Predict: {predict_seconds * 1000:.0f} ms", (10, 50), YELLOW)
            cv2.imshow(WINDOW_NAME, frame)

            # waitKey also gives OpenCV time to redraw the window.
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q")):
                break
            if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                break  # the window was closed with the X button

        if frame_count:
            elapsed = time.perf_counter() - session_start
            print(f"\n--- Summary (imgsz={imgsz}) ---")
            print(f"Frames processed:    {frame_count}")
            print(f"Average predict:     {total_predict_seconds / frame_count * 1000:.1f} ms")
            print(f"Average end-to-end:  {calculate_fps(frame_count, elapsed):.1f} FPS")
            print(f"CPU use (all cores): {process.cpu_percent() / psutil.cpu_count():.0f}%")
            print(f"Memory (RAM):        {process.memory_info().rss / 1024**2:.0f} MB")
    finally:
        # Runs on normal exit, errors and Ctrl+C, so the webcam is never left open.
        camera.release()
        cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description="RoboGuard AI webcam detection")
    parser.add_argument("--camera", type=int, default=0, help="camera index")
    parser.add_argument("--imgsz", type=int, default=320, help="inference size")
    args = parser.parse_args()

    try:
        run(args.camera, args.imgsz)
    except RuntimeError as error:
        raise SystemExit(f"Error: {error}")


if __name__ == "__main__":
    main()
