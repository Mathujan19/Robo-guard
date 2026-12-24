"""Tests for dashboard/live.py (Day 11): the LiveEngine (no browser) and the live page (headless).
 
No webcam and no YOLO: fake sources, scripted detectors, and the synthetic source.
Everything is simulated, so none of this is physical robot testing.
"""
 
import threading
import time
from pathlib import Path
 
import numpy as np
import pytest
 
from dashboard.live import SOURCE_SYNTHETIC, SOURCE_WEBCAM, LiveEngine, make_engine
from models.actions import Action
from robotics.safety_controller import SafetyController
from robotics.virtual_robot import SensorFault
from vision.camera import CameraRead
from vision.detection import Detection
from vision.synthetic import SyntheticSource, detect_synthetic
 
ROOT = Path(__file__).resolve().parents[1]
APP_PATH = ROOT / "live_app.py"
CENTRE_PERSON = [Detection("person", 0.9, (260, 100, 380, 400))]
 
 
def frame(value=0):
    picture = np.zeros((480, 640, 3), dtype=np.uint8)
    picture[:] = value
    return picture
 
 
class FakeSource:
    """Hands out prepared CameraRead items one per read(); the last one repeats."""
 
    def __init__(self, reads, fps=30.0):
        self.reads, self.fps, self.released = list(reads), fps, 0
 
    def read(self):
        return self.reads.pop(0) if len(self.reads) > 1 else self.reads[0]
 
    def release(self):
        self.released += 1
 
 
def good(frame_id, picture=None):
    return CameraRead(frame() if picture is None else picture, frame_id, False)
 
 
BAD = CameraRead(None, 0, True)
 
 
def no_objects(_frame, _imgsz):
    return []
 
 
def make(reads, detector=no_objects, **kwargs):
    kwargs.setdefault("failure_interval_s", 0.0)
    return LiveEngine(FakeSource(reads), detector, **kwargs)
 
 
# ================================================================ engine: setup
@pytest.mark.parametrize("kwargs", [{"scenario": "Moon"}, {"imgsz": 300}, {"imgsz": 0}, {"detect_every": 0}])
def test_bad_engine_settings_are_refused(kwargs):
    with pytest.raises(ValueError):
        make([good(1)], **kwargs)
 
 
# ================================================================ engine: one tick at a time
def test_a_new_frame_runs_the_whole_pipeline_and_is_published_without_touching_the_cameras_array():
    picture = frame(50)
    engine = make([good(1, picture)])
    assert engine.tick()
    snap = engine.snapshot()
    assert snap.metrics.processed == 1 and snap.metrics.camera_frames == 1
    assert snap.record.proposal.action == Action.FORWARD and snap.record.verdict.allowed
    assert snap.frame_rgb.shape == (480, 640, 3)
    assert np.all(picture == 50)  # the overlay was drawn on a copy
    assert snap.frame_rgb is not picture and snap.arena_rgb.shape[2] == 3
    assert snap.history[0]["Proposed"] == "forward"
 
 
def test_the_same_frame_id_is_processed_only_once():
    engine = make([good(7)])
    for _ in range(5):
        engine.tick()
    assert engine.metrics().processed == 1
 
 
def test_detect_every_two_skips_every_second_frame_on_purpose():
    engine = make([good(1), good(2), good(3), good(4), good(4)], detect_every=2)
    for _ in range(4):
        engine.tick()
    metrics = engine.metrics()
    assert metrics.camera_frames == 4 and metrics.processed == 2 and metrics.not_processed == 2
 
 
def test_frames_that_arrive_while_busy_are_counted_as_not_processed():
    engine = make([good(1), good(5), good(5)])
    engine.tick()
    engine.tick()
    metrics = engine.metrics()
    assert metrics.camera_frames == 5 and metrics.processed == 2 and metrics.not_processed == 3
 
 
def test_a_failed_camera_read_gives_a_reviewed_stop_and_the_robot_does_not_move():
    engine = make([BAD])
    start = engine.session.robot.pose
    assert engine.tick()
    record = engine.snapshot().record
    assert record.proposal.rule == "I2_NO_FRAME" and record.verdict.final_action == Action.STOP
    assert engine.snapshot().frame_rgb is None
    assert engine.session.robot.pose == start
 
 
def test_too_many_camera_failures_end_the_worker_with_a_clear_status():
    engine = make([BAD], max_camera_failures=3)
    results = [engine.tick() for _ in range(3)]
    assert results == [True, True, False]
    assert "camera failed 3 times" in engine.snapshot().status
    assert engine.session.robot.rejected_commands == 0
 
 
def test_a_camera_that_recovers_resets_the_failure_count():
    engine = make([BAD, BAD, good(1), BAD, BAD], max_camera_failures=3)
    assert all(engine.tick() for _ in range(5))
 
 
def test_a_detector_crash_becomes_stop_and_the_engine_keeps_running():
    def crash(_frame, _size):
        raise RuntimeError("model exploded")
 
    engine = make([good(1), good(2)], detector=crash)
    assert engine.tick() and engine.tick()
    metrics = engine.metrics()
    assert metrics.errors == 2 and engine.snapshot().record.proposal.rule == "I1_PIPELINE_ERROR"
    assert engine.snapshot().history[0]["Error"].startswith("vision stage")
 
 
def test_paused_means_nothing_is_processed():
    engine = make([good(1)])
    engine.set_paused(True)
    engine.tick()
    assert engine.metrics().processed == 0
    engine.set_paused(False)
    engine.tick()
    assert engine.metrics().processed == 1
 
 
def test_the_worker_ends_when_no_page_is_watching():
    now = [0.0]
    engine = make([good(1), good(2)], idle_timeout_s=30.0, clock=lambda: now[0])
    assert engine.tick()
    now[0] = 31.0
    assert engine.tick() is False
    assert "no browser page" in engine.snapshot().status
    engine.touch()
    assert engine.tick()
 
 
def test_the_detector_receives_the_current_image_size_and_it_can_change_while_running():
    sizes = []
    engine = make([good(1), good(2)], detector=lambda f, size: sizes.append(size) or [], imgsz=320)
    engine.tick()
    engine.imgsz = 640
    engine.tick()
    assert sizes == [320, 640]
    assert engine.metrics().detect_ms >= 0
 
 
def test_a_person_in_the_centre_makes_the_engine_turn_after_three_frames():
    engine = make([good(i) for i in range(1, 5)] + [good(4)], detector=lambda f, s: CENTRE_PERSON)
    for _ in range(4):
        engine.tick()
    assert engine.snapshot().record.proposal.action in (Action.TURN_LEFT, Action.TURN_RIGHT)
 
 
# ================================================================ engine: safety
class SpyController(SafetyController):
    def __init__(self):
        super().__init__()
        self.calls = 0
 
    def review(self, proposal, front):
        self.calls += 1
        return super().review(proposal, front)
 
 
def test_every_worker_cycle_and_every_button_is_reviewed_by_the_controller():
    engine = make([good(i) for i in range(1, 8)] + [good(7)])
    spy = SpyController()
    engine.session.controller = spy
    for _ in range(7):
        engine.tick()
    engine.manual(Action.FORWARD)
    engine.manual(Action.STOP)
    assert spy.calls == 9
 
 
def test_manual_forward_near_the_wall_is_blocked_and_logged():
    engine = make([good(1)])
    for _ in range(30):
        engine.manual(Action.FORWARD)
    rows = engine.snapshot().history
    assert rows[0]["Allowed"] == "NO" and rows[0]["Safety rule"] == "S4_TOO_CLOSE"
    assert engine.session.robot.collisions == 0
 
 
def test_the_emergency_stop_blocks_manual_moves_until_reset():
    engine = make([good(1)])
    engine.trigger_emergency_stop()
    engine.manual(Action.FORWARD)
    assert engine.snapshot().emergency_stop and engine.snapshot().history[0]["Safety rule"] == "S2_EMERGENCY_STOP"
    engine.reset_emergency_stop()
    engine.manual(Action.FORWARD)
    assert engine.snapshot().history[0]["Allowed"] == "yes"
 
 
def test_a_sensor_fault_blocks_forward_in_the_worker_path_too():
    engine = make([good(1)])
    engine.set_fault(SensorFault.DROPOUT)
    engine.tick()
    assert engine.snapshot().record.verdict.rule == "S3_SENSOR_MISSING"
 
 
def test_changing_the_world_starts_fresh_but_keeps_the_chosen_fault():
    engine = make([good(1), good(2)])
    engine.set_fault(SensorFault.DROPOUT)
    engine.tick()
    engine.set_scenario("Two boxes")
    assert engine.scenario == "Two boxes" and engine.session.robot.pose.x_cm == 100.0
    assert engine.session.robot.fault == SensorFault.DROPOUT
    assert engine.snapshot().record is None
    with pytest.raises(ValueError):
        engine.set_scenario("Moon")
 
 
def test_the_decision_log_gets_a_line_per_cycle(tmp_path):
    from main import DecisionLog
 
    log = DecisionLog(tmp_path / "live.jsonl")
    engine = make([good(1), good(2), good(2)], log=log)
    engine.tick()
    engine.tick()
    assert len((tmp_path / "live.jsonl").read_text().splitlines()) == 2
    assert engine.log_path == tmp_path / "live.jsonl"
 
 
# ================================================================ engine: threads
def test_the_background_thread_processes_frames_and_stops_cleanly():
    source = SyntheticSource(fps=60.0)
    engine = LiveEngine(source, detect_synthetic)
    engine.start()
    try:
        deadline = time.monotonic() + 10
        while engine.metrics().processed < 5 and time.monotonic() < deadline:
            engine.touch()
            time.sleep(0.01)
        assert engine.metrics().processed >= 5
        assert engine.alive and engine.snapshot().running
    finally:
        engine.stop()
    assert not engine.alive and source.released
    assert "stopped" in engine.snapshot().status
    assert not [t for t in threading.enumerate() if t.name == "roboguard-live" and t.is_alive()]
 
 
def test_stopping_an_engine_that_never_started_still_releases_the_camera():
    engine = make([good(1)])
    engine.stop()
    assert engine._source.released == 1
 
 
# ================================================================ architecture
def test_live_dashboard_never_commands_the_robot_directly_and_imports_streamlit_lazily():
    text = (ROOT / "dashboard" / "live.py").read_text(encoding="utf-8")
    assert ".execute(" not in text
    for line in text.splitlines():
        if line.startswith(("import streamlit", "from streamlit")):
            pytest.fail("streamlit must be imported inside main(), not at the top")
 
 
# ================================================================ the page, headless
@pytest.fixture
def page():
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
 
    test = AppTest.from_file(str(APP_PATH), default_timeout=60)
    test.run()
    yield test
    engine = test.session_state["engine"] if "engine" in test.session_state else None
    if engine is not None:
        engine.stop()
 
 
def start_synthetic(page):
    page.radio(key="source").set_value(SOURCE_SYNTHETIC)
    page.checkbox(key="log").set_value(False)
    page.button(key="btn_start").click()
    page.run()
    return page.session_state["engine"]
 
 
def test_the_page_starts_with_the_simulated_banner_and_asks_to_press_start(page):
    assert not page.exception
    assert any("SIMULATED" in w.value for w in page.warning)
    assert any("Start" in i.value for i in page.info)
    assert page.button(key="btn_estop").disabled  # nothing to stop yet
 
 
def test_starting_the_synthetic_demo_shows_the_live_panels(page):
    engine = start_synthetic(page)
    assert not page.exception
    assert engine.alive and page.button(key="btn_start").disabled
    labels = {m.label for m in page.metric}
    assert {"Camera FPS", "Processing FPS", "Detect (ms)", "Blocked", "Collisions"} <= labels
 
 
def test_a_forward_button_on_the_live_page_is_reviewed_and_logged(page):
    engine = start_synthetic(page)
    page.button(key="btn_forward").click()
    page.run()
    assert not page.exception
    manual = [row for row in engine.history_rows() if row["Rule"] == "DASHBOARD_BUTTON"]
    assert len(manual) == 1 and manual[0]["Safety rule"] in {"S5_APPROVED", "S4_TOO_CLOSE", "S2_EMERGENCY_STOP"}
 
 
def test_the_emergency_stop_button_latches_and_the_page_says_so(page):
    engine = start_synthetic(page)
    page.button(key="btn_estop").click()
    page.run()
    assert engine.session.emergency_stop_active
    assert any("Emergency stop is ON" in e.value for e in page.error)
    page.button(key="btn_reset_estop").click()
    page.run()
    assert not engine.session.emergency_stop_active
 
 
def test_the_stop_button_ends_the_worker(page):
    engine = start_synthetic(page)
    page.button(key="btn_stop_engine").click()
    page.run()
    assert not engine.alive and not page.exception
 
 
def test_choosing_a_world_and_a_fault_reaches_the_running_engine(page):
    engine = start_synthetic(page)
    page.selectbox(key="scenario").select("Two boxes")
    page.selectbox(key="fault").select("dropout")
    page.run()
    assert engine.scenario == "Two boxes" and engine.session.robot.fault == SensorFault.DROPOUT
 
 
def test_a_webcam_that_cannot_open_shows_an_error_and_not_a_crash(page, monkeypatch):
    class NoCamera:
        def __init__(self, index):
            raise RuntimeError(f"Could not open camera {index}.")
 
    monkeypatch.setattr("vision.camera.ThreadedCamera", NoCamera)
    page.radio(key="source").set_value(SOURCE_WEBCAM)
    page.button(key="btn_start").click()
    page.run()
    assert not page.exception
    assert any("Could not open camera" in e.value for e in page.error)
    assert "engine" not in page.session_state or page.session_state["engine"] is None
 
 
def test_make_engine_for_the_synthetic_source_needs_no_model():
    engine = make_engine(SOURCE_SYNTHETIC, 0, 320, 1, "Empty arena", False)
    try:
        assert engine.scenario == "Empty arena" and not engine.alive
    finally:
        engine.stop()