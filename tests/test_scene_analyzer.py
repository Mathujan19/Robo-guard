"""Unit tests for vision/scene_analyzer.py and models/schemas.py.

They need no webcam and no model file.
"""

import numpy as np
import pytest
from pydantic import ValidationError

from models.schemas import Motion, SceneObject, SceneSummary, Zone
from vision import scene_analyzer
from vision.detection import Detection
from vision.object_tracker import ObjectTracker, Track
from vision.scene_analyzer import (
    analyze_scene,
    box_area_fraction,
    describe_scene,
    draw_scene_overlay,
    get_motion,
    get_zone,
)

WIDTH, HEIGHT = 640, 480


def make_track(track_id, box, label="person", confidence=0.9, trail=None):
    """A Track, optionally with a chosen list of past centre positions."""
    track = Track(track_id, label, confidence, box)
    if trail is not None:
        track.trail.clear()
        track.trail.extend(trail)
    return track


# ---------------------------------------------------------------- zones
def test_zone_for_each_part_of_the_picture():
    assert get_zone(0.0) == Zone.LEFT
    assert get_zone(0.2) == Zone.LEFT
    assert get_zone(0.5) == Zone.CENTRE
    assert get_zone(0.9) == Zone.RIGHT
    assert get_zone(1.0) == Zone.RIGHT


def test_zone_boundaries_belong_to_the_centre():
    assert get_zone(1 / 3) == Zone.CENTRE
    assert get_zone(2 / 3) == Zone.CENTRE


# ---------------------------------------------------------------- size
def test_box_covering_the_whole_frame_is_one():
    assert box_area_fraction((0, 0, WIDTH, HEIGHT), WIDTH, HEIGHT) == 1.0


def test_box_covering_a_quarter_of_the_frame():
    assert box_area_fraction((0, 0, 320, 240), WIDTH, HEIGHT) == 0.25


def test_box_partly_outside_the_frame_is_cut_off():
    # Only the 100 pixel wide part inside the frame counts.
    expected = 100 * 480 / (640 * 480)
    assert box_area_fraction((-100, 0, 100, 480), WIDTH, HEIGHT) == pytest.approx(expected)


def test_box_completely_outside_the_frame_is_zero():
    assert box_area_fraction((700, 10, 800, 90), WIDTH, HEIGHT) == 0.0


# ---------------------------------------------------------------- motion
def test_motion_is_unknown_with_too_little_history():
    assert get_motion([(100, 200), (150, 200)], WIDTH, HEIGHT) == Motion.UNKNOWN


def test_motion_still_when_hardly_moving():
    trail = [(100, 200), (101, 200), (102, 201)]
    assert get_motion(trail, WIDTH, HEIGHT) == Motion.STILL


def test_motion_right_and_left():
    assert get_motion([(100, 200), (130, 200), (160, 200)], WIDTH, HEIGHT) == Motion.RIGHT
    assert get_motion([(160, 200), (130, 200), (100, 200)], WIDTH, HEIGHT) == Motion.LEFT


def test_motion_up_and_down_use_image_coordinates():
    # In an image, y grows downward, so a bigger y means moving DOWN.
    assert get_motion([(300, 260), (300, 280), (300, 300)], WIDTH, HEIGHT) == Motion.DOWN
    assert get_motion([(300, 300), (300, 280), (300, 260)], WIDTH, HEIGHT) == Motion.UP


def test_motion_uses_the_larger_movement():
    # dx = 32/640 = 0.05 but dy = 48/480 = 0.10, so DOWN wins.
    assert get_motion([(100, 100), (116, 124), (132, 148)], WIDTH, HEIGHT) == Motion.DOWN


def test_motion_only_looks_at_the_most_recent_positions():
    # It moved a lot early on, but the last 5 positions are identical.
    trail = [(0, 0), (500, 0)] + [(500, 0)] * 5
    assert get_motion(trail, WIDTH, HEIGHT) == Motion.STILL


def test_motion_with_invalid_frame_size_is_unknown():
    assert get_motion([(1, 1), (50, 50), (90, 90)], 0, HEIGHT) == Motion.UNKNOWN


# ---------------------------------------------------------------- analyze_scene
def test_empty_scene_is_valid_with_no_objects():
    summary = analyze_scene([], WIDTH, HEIGHT)
    assert summary.valid is True
    assert summary.object_count == 0


def test_invalid_frame_size_gives_an_invalid_summary():
    summary = analyze_scene([make_track(1, (0, 0, 10, 10))], 0, HEIGHT)
    assert summary.valid is False
    assert "invalid frame size" in summary.reason
    assert summary.object_count == 0


def test_object_fields_are_filled_in_correctly():
    track = make_track(1, (0, 0, 160, 480))  # left quarter of the picture
    summary = analyze_scene([track], WIDTH, HEIGHT)
    obj = summary.objects[0]

    assert (obj.track_id, obj.label) == (1, "person")
    assert obj.zone == Zone.LEFT
    assert obj.center_x == pytest.approx(80 / 640)
    assert obj.center_y == pytest.approx(0.5)
    assert obj.frame_fraction == pytest.approx(0.25)
    assert obj.motion == Motion.UNKNOWN  # only one position so far


def test_objects_come_out_in_track_id_order():
    tracks = [make_track(3, (0, 0, 50, 50)), make_track(1, (100, 0, 150, 50))]
    summary = analyze_scene(tracks, WIDTH, HEIGHT)
    assert [obj.track_id for obj in summary.objects] == [1, 3]


def test_invalid_track_data_gives_an_invalid_summary_not_a_crash():
    bad = make_track(1, (0, 0, 50, 50), confidence=1.5)  # confidence cannot exceed 1
    summary = analyze_scene([bad], WIDTH, HEIGHT)
    assert summary.valid is False
    assert "invalid track data" in summary.reason


# ---------------------------------------------------------------- schemas
def test_scene_object_rejects_a_bad_confidence():
    with pytest.raises(ValidationError):
        SceneObject(
            track_id=1, label="person", confidence=1.5, zone=Zone.LEFT,
            motion=Motion.STILL, center_x=0.5, center_y=0.5, frame_fraction=0.1,
        )


def test_summary_helpers_group_objects():
    tracks = [
        make_track(1, (0, 0, 100, 100)),  # left
        make_track(2, (300, 0, 340, 100)),  # centre
        make_track(3, (20, 200, 80, 300), label="cup"),  # left
    ]
    summary = analyze_scene(tracks, WIDTH, HEIGHT)
    assert [obj.track_id for obj in summary.in_zone(Zone.LEFT)] == [1, 3]
    assert [obj.track_id for obj in summary.in_zone(Zone.RIGHT)] == []
    assert summary.count_by_label() == {"person": 2, "cup": 1}


def test_summary_cannot_be_changed_after_creation():
    summary = analyze_scene([], WIDTH, HEIGHT)
    with pytest.raises(ValidationError):
        summary.valid = False


# ---------------------------------------------------------------- text and drawing
def test_describe_invalid_scene():
    text = describe_scene(analyze_scene([], 0, 0))
    assert text.startswith("INVALID SCENE")


def test_describe_empty_scene_does_not_say_clear():
    text = describe_scene(analyze_scene([], WIDTH, HEIGHT))
    assert "does NOT mean" in text


def test_describe_scene_with_one_object():
    track = make_track(1, (0, 0, 160, 480))
    text = describe_scene(analyze_scene([track], WIDTH, HEIGHT))
    assert text == "1 object(s) | left: person #1 (unknown, 25%)"


def test_overlay_draws_the_zone_lines():
    frame = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    summary = analyze_scene([], WIDTH, HEIGHT)
    draw_scene_overlay(frame, [], summary)
    line_x = int(WIDTH * scene_analyzer.ZONE_LEFT_EDGE)
    assert tuple(frame[100, line_x]) == scene_analyzer.WHITE


def test_overlay_marks_an_invalid_scene():
    frame = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    summary = analyze_scene([], 0, 0)
    draw_scene_overlay(frame, [], summary)
    assert frame.any()  # something was drawn (the warning text)


# ---------------------------------------------------------------- tracker + analyzer together
def test_moving_object_is_reported_moving_right():
    tracker = ObjectTracker(min_hits=3)
    summary = None
    for x in (100, 130, 160, 190, 220, 250):  # shifts right every frame
        tracks = tracker.update([Detection("person", 0.9, (x, 100, x + 100, 300))])
        summary = analyze_scene(tracks, WIDTH, HEIGHT)

    obj = summary.objects[0]
    assert obj.track_id == 1
    assert obj.motion == Motion.RIGHT
    assert obj.zone == Zone.CENTRE  # centre x = 300 of 640


def test_object_that_stays_put_is_reported_still():
    tracker = ObjectTracker(min_hits=3)
    summary = None
    for _ in range(5):
        tracks = tracker.update([Detection("cup", 0.8, (500, 100, 560, 200))])
        summary = analyze_scene(tracks, WIDTH, HEIGHT)

    obj = summary.objects[0]
    assert obj.motion == Motion.STILL
    assert obj.zone == Zone.RIGHT