"""Unit tests for vision/detection.py. They need no webcam and no model file."""

from types import SimpleNamespace

import numpy as np
import pytest

from vision import detection


class FakeCamera:
    def __init__(self, opened=True):
        self.opened = opened
        self.released = False

    def isOpened(self):
        return self.opened

    def release(self):
        self.released = True


class FakeModel:
    """Stands in for YOLO and returns one known box."""

    def __init__(self, boxes):
        self.boxes = boxes
        self.arguments = None

    def predict(self, **arguments):
        self.arguments = arguments
        return [SimpleNamespace(boxes=self.boxes, names={0: "person"})]


def blank_frame():
    return np.zeros((480, 640, 3), dtype=np.uint8)


def test_calculate_fps():
    assert detection.calculate_fps(30, 2.0) == 15.0


def test_calculate_fps_handles_zero_time():
    assert detection.calculate_fps(1, 0.0) == 0.0


def test_open_camera_raises_and_releases_when_unavailable(monkeypatch):
    camera = FakeCamera(opened=False)
    monkeypatch.setattr(detection.cv2, "VideoCapture", lambda index: camera)

    with pytest.raises(RuntimeError, match="Could not open camera 3"):
        detection.open_camera(3)
    assert camera.released


def test_detect_objects_converts_model_output():
    box = SimpleNamespace(
        xyxy=np.array([[10.7, 20.2, 110.9, 220.0]]),
        cls=np.array([0.0]),
        conf=np.array([0.875]),
    )
    model = FakeModel([box])

    found = detection.detect_objects(model, blank_frame(), imgsz=320)

    assert found == [detection.Detection("person", 0.875, (10, 20, 110, 220))]
    assert model.arguments["imgsz"] == 320
    assert model.arguments["device"] == "cpu"


def test_detect_objects_with_nothing_detected():
    assert detection.detect_objects(FakeModel([]), blank_frame(), 320) == []


def test_draw_detections_changes_the_frame():
    frame = blank_frame()
    detection.draw_detections(
        frame, [detection.Detection("cup", 0.5, (50, 60, 150, 160))]
    )
    assert tuple(frame[100, 50]) == detection.GREEN  # left edge of the box
