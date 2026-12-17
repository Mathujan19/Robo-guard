"""Unit tests for vision/object_tracker.py. They need no webcam and no model file."""

import numpy as np

from vision import object_tracker
from vision.detection import GREEN, Detection
from vision.object_tracker import ObjectTracker, calculate_iou


def person(box, confidence=0.9):
    return Detection("person", confidence, box)


def test_iou_of_identical_boxes_is_one():
    assert calculate_iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0


def test_iou_of_separate_boxes_is_zero():
    assert calculate_iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0


def test_iou_of_half_overlapping_boxes():
    # Shared area 50, combined area 150, so 50 / 150 = one third.
    assert abs(calculate_iou((0, 0, 10, 10), (5, 0, 15, 10)) - 1 / 3) < 1e-9


def test_same_object_keeps_its_id_while_moving():
    tracker = ObjectTracker(min_hits=1)
    first = tracker.update([person((100, 100, 200, 300))])
    second = tracker.update([person((110, 100, 210, 300))])
    assert first[0].track_id == second[0].track_id == 1


def test_two_objects_keep_separate_ids_when_order_changes():
    tracker = ObjectTracker(min_hits=1)
    left, right = (0, 0, 100, 100), (300, 0, 400, 100)
    tracker.update([person(left), person(right)])
    tracks = tracker.update([person(right), person(left)])  # swapped order

    ids_by_x = {track.box[0]: track.track_id for track in tracks}
    assert ids_by_x == {0: 1, 300: 2}


def test_different_label_is_not_matched():
    tracker = ObjectTracker(min_hits=1)
    tracker.update([person((0, 0, 100, 100))])
    tracks = tracker.update([Detection("cup", 0.8, (0, 0, 100, 100))])
    assert tracks[0].track_id == 2


def test_new_id_is_not_shown_until_seen_min_hits_times():
    tracker = ObjectTracker(min_hits=3)
    box = (0, 0, 100, 100)
    assert tracker.update([person(box)]) == []
    assert tracker.update([person(box)]) == []
    assert len(tracker.update([person(box)])) == 1


def test_object_is_hidden_while_missing_then_found_again():
    tracker = ObjectTracker(min_hits=1, max_missed=5)
    box = (0, 0, 100, 100)
    tracker.update([person(box)])
    assert tracker.update([]) == []  # not visible this frame
    assert tracker.update([person(box)])[0].track_id == 1  # same ID returns


def test_object_gone_too_long_gets_a_new_id():
    tracker = ObjectTracker(min_hits=1, max_missed=2)
    box = (0, 0, 100, 100)
    tracker.update([person(box)])
    for _ in range(3):  # missed 3 frames, more than max_missed
        tracker.update([])
    assert tracker.update([person(box)])[0].track_id == 2
    assert tracker.tracks_created == 2


def test_no_detections_gives_no_tracks():
    assert ObjectTracker().update([]) == []


def test_draw_tracks_changes_the_frame():
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    tracker = ObjectTracker(min_hits=1)
    tracks = tracker.update([person((50, 60, 150, 160))])
    object_tracker.draw_tracks(frame, tracks)
    assert tuple(frame[100, 50]) == GREEN  # left edge of the box