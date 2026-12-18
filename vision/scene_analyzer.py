"""Day 3: turn tracked objects into a simple scene summary.

For every tracked object this answers three questions:
    Where is it?       -> zone (left, centre or right third of the picture)
    How big is it?     -> share of the picture it covers (NOT a distance)
    Which way is it moving? -> from its recent trail of positions

Run from the project root:
    python -m vision.scene_analyzer
    python -m vision.scene_analyzer --imgsz 640
    python -m vision.scene_analyzer --camera 1

Press q in the video window to quit.
"""

import argparse
import time
from collections.abc import Iterable, Sequence

import cv2
import numpy as np
from pydantic import ValidationError
from ultralytics import YOLO

from models.schemas import Motion, SceneObject, SceneSummary, Zone
from vision.detection import (
    MODEL_NAME,
    YELLOW,
    calculate_fps,
    detect_objects,
    draw_text,
    open_camera,
)
from vision.object_tracker import ObjectTracker, Track, draw_tracks

WINDOW_NAME = "RoboGuard AI - Day 3 (press q to quit)"
WHITE = (255, 255, 255)
RED = (0, 0, 255)
CYAN = (255, 255, 0)

ZONE_LEFT_EDGE = 1 / 3  # left of this line = left zone
ZONE_RIGHT_EDGE = 2 / 3  # right of this line = right zone
MOTION_WINDOW = 5  # compare positions over the last 5 frames
MIN_MOTION_POINTS = 3  # need at least 3 positions before judging motion
MOTION_THRESHOLD = 0.03  # moved less than 3% of the picture = "still"

Box = tuple[int, int, int, int]


def get_zone(center_x: float) -> Zone:
    """Zone for a horizontal position given as a fraction (0 = left edge, 1 = right edge)."""
    if center_x < ZONE_LEFT_EDGE:
        return Zone.LEFT
    if center_x > ZONE_RIGHT_EDGE:
        return Zone.RIGHT
    return Zone.CENTRE


def box_area_fraction(box: Box, frame_width: int, frame_height: int) -> float:
    """Share of the picture covered by the box: 0.0 (nothing) to 1.0 (whole picture).

    Parts of the box outside the picture are cut off first.
    This says how big the object looks. It does NOT say how far away it is.
    """
    x1, y1, x2, y2 = box
    clipped_x1, clipped_y1 = max(x1, 0), max(y1, 0)
    clipped_x2, clipped_y2 = min(x2, frame_width), min(y2, frame_height)
    if clipped_x2 <= clipped_x1 or clipped_y2 <= clipped_y1:
        return 0.0
    box_area = (clipped_x2 - clipped_x1) * (clipped_y2 - clipped_y1)
    return box_area / (frame_width * frame_height)


def get_motion(
    trail: Iterable[tuple[int, int]],
    frame_width: int,
    frame_height: int,
    window: int = MOTION_WINDOW,
    min_points: int = MIN_MOTION_POINTS,
    threshold: float = MOTION_THRESHOLD,
) -> Motion:
    """Direction of movement in the picture, from the last few centre positions.

    Image coordinates: x grows to the right, y grows DOWNWARD.
    """
    if frame_width <= 0 or frame_height <= 0:
        return Motion.UNKNOWN
    points = list(trail)[-window:]
    if len(points) < min_points:
        return Motion.UNKNOWN  # too little history. Do not guess "still".

    (start_x, start_y), (end_x, end_y) = points[0], points[-1]
    dx = (end_x - start_x) / frame_width
    dy = (end_y - start_y) / frame_height

    if max(abs(dx), abs(dy)) < threshold:
        return Motion.STILL
    if abs(dx) >= abs(dy):  # the bigger movement decides
        return Motion.RIGHT if dx > 0 else Motion.LEFT
    return Motion.DOWN if dy > 0 else Motion.UP


def _invalid_summary(reason: str, frame_width: int, frame_height: int) -> SceneSummary:
    return SceneSummary(
        valid=False,
        reason=reason,
        frame_width=max(frame_width, 0),
        frame_height=max(frame_height, 0),
    )


def analyze_scene(
    tracks: Sequence[Track], frame_width: int, frame_height: int
) -> SceneSummary:
    """Build the scene summary for one frame.

    Bad input never crashes the program and is never treated as safe:
    an invalid frame size or invalid track data gives valid=False.
    """
    if frame_width <= 0 or frame_height <= 0:
        return _invalid_summary(
            f"invalid frame size {frame_width}x{frame_height}", frame_width, frame_height
        )

    try:
        objects = []
        for track in sorted(tracks, key=lambda t: t.track_id):  # same order every time
            center_x, center_y = track.center
            fraction_x = min(max(center_x / frame_width, 0.0), 1.0)
            fraction_y = min(max(center_y / frame_height, 0.0), 1.0)
            objects.append(
                SceneObject(
                    track_id=track.track_id,
                    label=track.label,
                    confidence=track.confidence,
                    zone=get_zone(fraction_x),
                    motion=get_motion(track.trail, frame_width, frame_height),
                    center_x=fraction_x,
                    center_y=fraction_y,
                    frame_fraction=box_area_fraction(track.box, frame_width, frame_height),
                )
            )
    except ValidationError as error:
        return _invalid_summary(
            f"invalid track data ({error.error_count()} problem(s))",
            frame_width,
            frame_height,
        )

    return SceneSummary(
        valid=True,
        frame_width=frame_width,
        frame_height=frame_height,
        objects=tuple(objects),
    )


def describe_scene(summary: SceneSummary) -> str:
    """One line of plain text describing the scene."""
    if not summary.valid:
        return f"INVALID SCENE: {summary.reason}"
    if summary.object_count == 0:
        return "No objects tracked (this does NOT mean the way ahead is clear)"

    parts = [f"{summary.object_count} object(s)"]
    for zone in (Zone.LEFT, Zone.CENTRE, Zone.RIGHT):
        items = [
            f"{obj.label} #{obj.track_id} ({obj.motion.value}, {obj.frame_fraction * 100:.0f}%)"
            for obj in summary.in_zone(zone)
        ]
        if items:
            parts.append(f"{zone.value}: " + ", ".join(items))
    return " | ".join(parts)


def draw_scene_overlay(
    frame: np.ndarray, tracks: Sequence[Track], summary: SceneSummary
) -> None:
    """Draw the zone lines, a count per zone and a line of info under each box."""
    height, width = frame.shape[:2]

    if not summary.valid:
        draw_text(frame, f"INVALID SCENE: {summary.reason}", (10, 75), RED)
        return

    for edge in (ZONE_LEFT_EDGE, ZONE_RIGHT_EDGE):
        x = int(width * edge)
        cv2.line(frame, (x, 0), (x, height - 1), WHITE, 1)

    for zone, start in (
        (Zone.LEFT, 0.0),
        (Zone.CENTRE, ZONE_LEFT_EDGE),
        (Zone.RIGHT, ZONE_RIGHT_EDGE),
    ):
        text = f"{zone.value.upper()}: {len(summary.in_zone(zone))}"
        draw_text(frame, text, (int(width * start) + 8, height - 12), YELLOW)

    tracks_by_id = {track.track_id: track for track in tracks}
    for obj in summary.objects:
        track = tracks_by_id.get(obj.track_id)
        if track is None:
            continue
        x1, _y1, _x2, y2 = track.box
        info = f"{obj.zone.value} | {obj.motion.value} | {obj.frame_fraction * 100:.0f}%"
        draw_text(frame, info, (x1, min(y2 + 20, height - 30)), CYAN)


def run(camera_index: int = 0, imgsz: int = 320) -> None:
    """Detect, track, summarise, draw and display until q is pressed."""
    print(f"Loading {MODEL_NAME} ...")
    model = YOLO(MODEL_NAME)
    detect_objects(model, np.zeros((480, 640, 3), dtype=np.uint8), imgsz)  # warm-up

    tracker = ObjectTracker()
    camera = open_camera(camera_index)
    try:
        frame_count = 0
        fps = 0.0
        previous_time = time.perf_counter()
        last_print_time = 0.0

        while True:
            ok, frame = camera.read()
            if not ok:
                print("Could not read a frame. Stopping.")
                break

            height, width = frame.shape[:2]
            detections = detect_objects(model, frame, imgsz)
            tracks = tracker.update(detections)
            summary = analyze_scene(tracks, width, height)

            now = time.perf_counter()
            current_fps = calculate_fps(1, now - previous_time)
            previous_time = now
            fps = current_fps if frame_count == 0 else 0.9 * fps + 0.1 * current_fps
            frame_count += 1

            if now - last_print_time >= 1.0:  # print once per second, not every frame
                print(describe_scene(summary))
                last_print_time = now

            draw_tracks(frame, tracks)
            draw_scene_overlay(frame, tracks, summary)
            draw_text(frame, f"End-to-end FPS: {fps:.1f}", (10, 25), YELLOW)
            draw_text(frame, f"Objects: {summary.object_count}", (10, 50), YELLOW)
            cv2.imshow(WINDOW_NAME, frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q")):
                break
            if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                break

        print(f"\nFrames processed: {frame_count}")
        print(f"Average-smoothed FPS at the end: {fps:.1f}")
    finally:
        camera.release()
        cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description="RoboGuard AI scene analysis")
    parser.add_argument("--camera", type=int, default=0, help="camera index")
    parser.add_argument("--imgsz", type=int, default=320, help="inference size")
    args = parser.parse_args()

    try:
        run(args.camera, args.imgsz)
    except RuntimeError as error:
        raise SystemExit(f"Error: {error}")


if __name__ == "__main__":
    main()