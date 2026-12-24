"""Tests for vision/camera.py, vision/synthetic.py and vision/benchmark.py (Day 11).
 
No real camera and no YOLO: a fake capture object, a fake model and a fake clock.
"""
 
import threading
import time
 
import numpy as np
import pytest
 
from vision import benchmark
from vision.camera import CameraRead, ThreadedCamera
from vision.synthetic import (
    BOX_BOTTOM, BOX_TOP, BOX_W, FRAME_H, FRAME_W, SyntheticSource, detect_synthetic, render_frame,
)
 
 
def wait_until(condition, timeout=5.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if condition():
            return True
        time.sleep(0.005)
    return False
 
 
class FakeCapture:
    """Gives `good` frames (numbered through their first pixel), then fails forever."""
 
    def __init__(self, good=10_000, opened=True, delay=0.001):
        self.good, self.opened, self.delay = good, opened, delay
        self.reads, self.released = 0, 0
 
    def isOpened(self):
        return self.opened
 
    def read(self):
        time.sleep(self.delay)
        self.reads += 1
        if self.reads > self.good:
            return False, None
        frame = np.zeros((4, 4, 3), dtype=np.uint8)
        frame[0, 0, 0] = self.reads % 256
        return True, frame
 
    def release(self):
        self.released += 1
 
 
# ================================================================ ThreadedCamera
def test_a_camera_that_does_not_open_raises_a_clear_error_and_is_released():
    capture = FakeCapture(opened=False)
    with pytest.raises(RuntimeError, match="Could not open camera 3"):
        ThreadedCamera(3, capture_factory=lambda index: capture)
    assert capture.released == 1
 
 
def test_read_returns_the_newest_frame_and_the_ids_only_go_up():
    capture = FakeCapture()
    camera = ThreadedCamera(0, capture_factory=lambda index: capture)
    try:
        assert wait_until(lambda: camera.read().frame_id >= 3)
        first = camera.read()
        assert isinstance(first, CameraRead) and not first.failed and first.frame is not None
        assert wait_until(lambda: camera.read().frame_id > first.frame_id)
        assert camera.read().frame_id > first.frame_id
        assert camera.fps > 0
    finally:
        camera.release()
 
 
def test_a_failing_camera_is_reported_as_failed_with_no_frame():
    capture = FakeCapture(good=3)
    camera = ThreadedCamera(0, capture_factory=lambda index: capture)
    try:
        assert wait_until(lambda: camera.read().failed)
        read = camera.read()
        assert read.failed and read.frame is None and read.frame_id == 3
    finally:
        camera.release()
 
 
def test_release_stops_the_thread_releases_the_device_once_and_can_be_repeated():
    capture = FakeCapture()
    camera = ThreadedCamera(0, capture_factory=lambda index: capture)
    camera.release()
    camera.release()
    assert capture.released == 1
    assert not [t for t in threading.enumerate() if t.name == "camera-reader" and t.is_alive()]
 
 
# ================================================================ synthetic source
def test_render_frame_is_repeatable_and_has_the_right_shape():
    first, second = render_frame(40), render_frame(40)
    assert first.shape == (FRAME_H, FRAME_W, 3) and first.dtype == np.uint8
    assert np.array_equal(first, second)
    assert not np.array_equal(render_frame(40), render_frame(100))
 
 
def test_the_synthetic_detector_finds_the_drawn_rectangle_from_the_pixels():
    frame = render_frame(0)  # sine is 0 at frame 0, so the box is in the centre
    (detection,) = detect_synthetic(frame, 320)
    x1, y1, x2, y2 = detection.box
    assert detection.label == "person" and (y1, y2 + 1) == (BOX_TOP, BOX_BOTTOM)
    assert abs((x1 + x2) / 2 - FRAME_W / 2) <= 1 and x2 - x1 + 1 == BOX_W
 
 
def test_a_blank_picture_gives_no_detections():
    blank = np.zeros((FRAME_H, FRAME_W, 3), dtype=np.uint8)
    assert detect_synthetic(blank) == []
 
 
def test_the_synthetic_source_numbers_frames_by_time_and_draws_each_once():
    now = [100.0]
    source = SyntheticSource(fps=10.0, clock=lambda: now[0])
    first = source.read()
    assert first.frame_id == 1 and not first.failed
    assert source.read().frame is first.frame  # same id: the cached picture
    now[0] += 0.35
    assert source.read().frame_id == 4
    assert source.fps == 10.0
    source.release()
    assert source.released
 
 
# ================================================================ benchmark
def test_summarize_gives_known_statistics():
    result = benchmark.summarize([10.0, 20.0, 30.0, 40.0, 100.0])
    assert result["runs"] == 5 and result["median_ms"] == 30.0 and result["mean_ms"] == 40.0
    assert result["min_ms"] == 10.0 and result["max_ms"] == 100.0 and result["p95_ms"] == 100.0
    assert result["model_only_fps"] == pytest.approx(25.0)
 
 
def test_summarize_refuses_an_empty_list():
    with pytest.raises(ValueError):
        benchmark.summarize([])
 
 
def test_time_calls_skips_the_warmup_and_measures_the_rest():
    ticks = iter(range(0, 1000))
    calls = []
    durations = benchmark.time_calls(lambda: calls.append(1), runs=3, warmup=2, clock=lambda: next(ticks) / 1000)
    assert len(calls) == 5 and durations == [1.0, 1.0, 1.0]  # each call sees two clock ticks, 1 ms apart
 
 
@pytest.mark.parametrize("runs, warmup", [(0, 1), (-1, 0), (1, -1)])
def test_time_calls_refuses_bad_counts(runs, warmup):
    with pytest.raises(ValueError):
        benchmark.time_calls(lambda: None, runs, warmup)
 
 
def test_benchmark_model_calls_predict_with_each_size_on_the_cpu():
    class FakeModel:
        def __init__(self):
            self.seen = []
 
        def predict(self, **kwargs):
            self.seen.append(kwargs)
 
    model = FakeModel()
    rows = benchmark.benchmark_model(model, "frame", [320, 640], runs=2, warmup=1, backend="pytorch")
    assert [row["imgsz"] for row in rows] == [320, 640] and {row["backend"] for row in rows} == {"pytorch"}
    assert len(model.seen) == 6 and all(k["device"] == "cpu" and k["verbose"] is False for k in model.seen)
    assert [k["imgsz"] for k in model.seen] == [320, 320, 320, 640, 640, 640]
 
 
def test_table_and_csv_output(tmp_path):
    rows = [{"backend": "pytorch", "imgsz": 320, **benchmark.summarize([20.0, 22.0])}]
    table = benchmark.format_table(rows)
    assert "pytorch" in table and "320" in table and "model-only FPS" in table
    path = tmp_path / "sub" / "bench.csv"
    benchmark.write_csv(rows, path)
    header, line = path.read_text().splitlines()
    assert header.startswith("backend,imgsz,runs") and line.startswith("pytorch,320,2")
 
 
def test_the_command_line_refuses_sizes_that_are_not_multiples_of_32(monkeypatch):
    monkeypatch.setattr("sys.argv", ["benchmark", "--sizes", "300"])
    with pytest.raises(SystemExit, match="multiple of 32"):
        benchmark.main()