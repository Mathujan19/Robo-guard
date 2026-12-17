"""Day 2: give each detected object an ID that stays the same across frames.

Run from the project root:
    python -m vision.object_tracker
    python -m vision.object_tracker --imgsz 640
    python -m vision.object_tracker --camera 1

Press q in the video window to quit.
"""

import argparse
import time
from collections import deque
from dataclasses import dataclass, field

import cv2
import numpy as np
from ultralytics import YOLO

from vision.detection import (
    GREEN,
    MODEL_NAME,
    YELLOW,
    Detection,
    calculate_fps,
    detect_objects,
    draw_text,
    open_camera,
)

WINDOW_NAME = "RoboGuard AI - Day 2 (press q to quit)"
CYAN = (255, 255, 0)  # Blue + Green in OpenCV's Blue, Green, Red order

Box = tuple[int, int, int, int]  # x1, y1, x2, y2


def calculate_iou(box_a: Box, box_b: Box) -> float:
    """Overlap of two boxes: 0.0 = not touching, 1.0 = identical.

    IoU means Intersection over Union:
    (area both boxes share) / (area covered by either box).
    """
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    overlap_width = min(ax2, bx2) - max(ax1, bx1)
    overlap_height = min(ay2, by2) - max(ay1, by1)
    if overlap_width <= 0 or overlap_height <= 0:
        return 0.0  # the boxes do not overlap at all

    overlap_area = overlap_width * overlap_height
    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    union_area = area_a + area_b - overlap_area
    if union_area <= 0:
        return 0.0
    return overlap_area / union_area


@dataclass
class Track:
    """One object that the tracker is following."""

    track_id: int
    label: str
    confidence: float
    box: Box
    hits: int = 1  # how many frames this object has been seen in
    missed: int = 0  # how many frames in a row it has NOT been seen
    trail: deque = field(default_factory=lambda: deque(maxlen=20))

    def __post_init__(self) -> None:
        self.trail.append(self.center)

    @property
    def center(self) -> tuple[int, int]:
        x1, y1, x2, y2 = self.box
        return (x1 + x2) // 2, (y1 + y2) // 2

    def update(self, detection: Detection) -> None:
        """Move this track to where the matching detection is now."""
        self.confidence = detection.confidence
        self.box = detection.box
        self.hits += 1
        self.missed = 0
        self.trail.append(self.center)


class ObjectTracker:
    """Matches this frame's detections to the objects seen in earlier frames."""

    def __init__(
        self, iou_threshold: float = 0.3, max_missed: int = 10, min_hits: int = 3
    ) -> None:
        self.iou_threshold = iou_threshold  # minimum overlap to call it "the same"
        self.max_missed = max_missed  # frames to wait before forgetting an object
        self.min_hits = min_hits  # frames needed before an ID is trusted
        self._tracks: dict[int, Track] = {}
        self._next_id = 1

    @property
    def tracks_created(self) -> int:
        """How many different IDs have been handed out so far."""
        return self._next_id - 1

    def update(self, detections: list[Detection]) -> list[Track]:
        """Take one frame's detections and return the tracks to show on screen."""
        # 1. List every possible pairing of (old track, new detection) that
        #    has the same label and enough overlap.
        pairs = []
        for track_id, track in self._tracks.items():
            for index, detection in enumerate(detections):
                if detection.label != track.label:
                    continue
                iou = calculate_iou(track.box, detection.box)
                if iou >= self.iou_threshold:
                    pairs.append((iou, track_id, index))

        # 2. Accept the best overlaps first. Each track and each detection
        #    can only be used once.
        pairs.sort(reverse=True)
        used_tracks: set[int] = set()
        used_detections: set[int] = set()
        for _iou, track_id, index in pairs:
            if track_id in used_tracks or index in used_detections:
                continue
            self._tracks[track_id].update(detections[index])
            used_tracks.add(track_id)
            used_detections.add(index)

        # 3. Tracks that found no match missed this frame. Forget them if
        #    they have been missing for too long.
        for track_id in list(self._tracks):
            if track_id not in used_tracks:
                self._tracks[track_id].missed += 1
                if self._tracks[track_id].missed > self.max_missed:
                    del self._tracks[track_id]

        # 4. Detections that matched nothing are new objects: new IDs.
        for index, detection in enumerate(detections):
            if index not in used_detections:
                self._tracks[self._next_id] = Track(
                    self._next_id, detection.label, detection.confidence, detection.box
                )
                self._next_id += 1

        # 5. Only report objects that are visible now and seen often enough.
        return [
            track
            for track in self._tracks.values()
            if track.missed == 0 and track.hits >= self.min_hits
        ]


def draw_tracks(frame: np.ndarray, tracks: list[Track]) -> None:
    """Draw box, ID, label, confidence and a movement trail (edits frame)."""
    for track in tracks:
        x1, y1, x2, y2 = track.box
        cv2.rectangle(frame, (x1, y1), (x2, y2), GREEN, 2)
        text = f"#{track.track_id} {track.label} {track.confidence:.2f}"
        draw_text(frame, text, (x1, max(y1 - 8, 20)), GREEN)
        if len(track.trail) > 1:
            points = np.array(track.trail, dtype=np.int32).reshape(-1, 1, 2)
            cv2.polylines(frame, [points], False, CYAN, 2)


def run(camera_index: int = 0, imgsz: int = 320) -> None:
    """Detect, track, draw and display until q is pressed."""
    print(f"Loading {MODEL_NAME} ...")
    model = YOLO(MODEL_NAME)
    detect_objects(model, np.zeros((480, 640, 3), dtype=np.uint8), imgsz)  # warm-up

    tracker = ObjectTracker()
    camera = open_camera(camera_index)
    try:
        frame_count = 0
        fps = 0.0
        previous_time = time.perf_counter()

        while True:
            ok, frame = camera.read()
            if not ok:
                print("Could not read a frame. Stopping.")
                break

            detections = detect_objects(model, frame, imgsz)
            tracks = tracker.update(detections)

            now = time.perf_counter()
            current_fps = calculate_fps(1, now - previous_time)
            previous_time = now
            fps = current_fps if frame_count == 0 else 0.9 * fps + 0.1 * current_fps
            frame_count += 1

            draw_tracks(frame, tracks)
            draw_text(frame, f"End-to-end FPS: {fps:.1f}", (10, 25), YELLOW)
            draw_text(frame, f"Tracked now: {len(tracks)}", (10, 50), YELLOW)
            cv2.imshow(WINDOW_NAME, frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q")):
                break
            if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                break

        print(f"\nFrames processed: {frame_count}")
        print(f"IDs created:      {tracker.tracks_created}")
    finally:
        camera.release()
        cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description="RoboGuard AI object tracking")
    parser.add_argument("--camera", type=int, default=0, help="camera index")
    parser.add_argument("--imgsz", type=int, default=320, help="inference size")
    args = parser.parse_args()

    try:
        run(args.camera, args.imgsz)
    except RuntimeError as error:
        raise SystemExit(f"Error: {error}")


if __name__ == "__main__":
    main()