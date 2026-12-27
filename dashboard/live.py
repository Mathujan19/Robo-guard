"""Day 11: the live, interactive dashboard (camera -> agent -> safety controller -> simulated robot).
 
Two parts:
  1. LiveEngine - plain Python. A background thread takes the NEWEST camera frame, runs the
     whole Pipeline from main.py on it, and publishes a snapshot. No Streamlit in here, so it is
     tested without a browser.
  2. main() - the Streamlit page. It only READS snapshots and presses buttons. It refreshes
     itself twice a second with a fragment, so the video, the arena and the numbers stay live.
 
Safety design (unchanged by this file):
  * the engine never commands the robot: Pipeline.step() and SimulationSession.propose() both go
    through control_cycle(), which asks the safety controller first
  * the distance comes from the SIMULATED sensor, never from the camera picture
  * a lost camera or any error gives STOP; a person closing the page stops the worker thread
  * everything is simulated: this is not physical robot testing
"""
 
import threading
import time
from collections import deque
from dataclasses import dataclass
 
import cv2
import numpy as np
 
from dashboard.interface import SCENARIOS, SimulationSession, draw_world, front_text
from main import CycleRecord, DecisionLog, Pipeline, build_pipeline
from models.actions import Action
from robotics.virtual_robot import SensorFault
from vision.object_tracker import draw_tracks
 
SOURCE_WEBCAM = "Webcam"
SOURCE_SYNTHETIC = "Synthetic demo (no webcam)"
IMGSZ_CHOICES = (320, 416, 640)
HISTORY_ROWS = 200
SERIES_POINTS = 120
REFRESH_SECONDS = 0.5
 
 
@dataclass(frozen=True)
class Metrics:
    camera_fps: float = 0.0
    process_fps: float = 0.0
    detect_ms: float = 0.0
    cycle_ms: float = 0.0
    camera_frames: int = 0  # frames the camera delivered
    processed: int = 0  # frames the pipeline actually used
    blocked: int = 0
    errors: int = 0
 
    @property
    def not_processed(self) -> int:
        """Camera frames that were skipped on purpose (detect every N) or dropped because we were busy."""
        return max(0, self.camera_frames - self.processed)
 
 
@dataclass(frozen=True)
class Snapshot:
    frame_rgb: np.ndarray | None
    arena_rgb: np.ndarray
    record: CycleRecord | None
    metrics: Metrics
    status: str
    running: bool
    paused: bool
    emergency_stop: bool
    collisions: int
    pose_text: str
    history: tuple
 
 
def stretch(function) -> dict:
    """Full-width option for a Streamlit function: the new `width` setting, or the old `use_container_width`."""
    import inspect
 
    return {"width": "stretch"} if "width" in inspect.signature(function).parameters else {"use_container_width": True}
 
 
def _ema(previous: float, value: float, weight: float = 0.1) -> float:
    return value if previous == 0.0 else (1 - weight) * previous + weight * value
 
 
class LiveEngine:
    """Runs the pipeline on the newest frames in a background thread."""
 
    def __init__(self, source, detector, scenario: str = "Empty arena", imgsz: int = 320, detect_every: int = 1,
                 log: DecisionLog | None = None, max_camera_failures: int = 30, idle_timeout_s: float = 30.0,
                 clock=time.monotonic, failure_interval_s: float = 0.1) -> None:
        if scenario not in SCENARIOS:
            raise ValueError(f"unknown scenario {scenario!r}")
        if imgsz <= 0 or imgsz % 32:
            raise ValueError("imgsz must be a positive multiple of 32")
        if detect_every < 1:
            raise ValueError("detect_every must be at least 1")
        self._source = source
        self._detector = detector  # a function: (frame, imgsz) -> list of Detection
        self._log = log
        self._clock = clock
        self._lock = threading.RLock()  # the worker and the page both change the same session
        self.imgsz = imgsz
        self.detect_every = detect_every
        self.max_camera_failures = max_camera_failures
        self.idle_timeout_s = idle_timeout_s
        self._failure_interval_s = failure_interval_s
        self._fault = SensorFault.NONE
        self._pipeline: Pipeline = build_pipeline(self._timed_detect, scenario, log)
        self._paused = False
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._status = "starting"
        self._last_touch = clock()
        self._last_id = 0
        self._seen = 0
        self._failures = 0
        self._last_failure_step = 0.0
        self._step_times: deque[float] = deque(maxlen=30)
        self._camera_frames = 0
        self._processed = 0
        self._camera_fps = self._process_fps = self._detect_ms = self._cycle_ms = 0.0
        self._frame_rgb: np.ndarray | None = None
        self._record: CycleRecord | None = None
        self._history: deque[dict] = deque(maxlen=HISTORY_ROWS)
        self._detect_series: deque[float] = deque(maxlen=SERIES_POINTS)
        self._fps_series: deque[float] = deque(maxlen=SERIES_POINTS)
 
    # ------------------------------------------------------------ timing wrapper around the detector
    def _timed_detect(self, frame):
        start = time.perf_counter()
        detections = self._detector(frame, self.imgsz)
        self._detect_ms = _ema(self._detect_ms, (time.perf_counter() - start) * 1000.0)
        return detections
 
    # ------------------------------------------------------------ thread control
    def start(self) -> None:
        if self._thread is not None:
            return
        self._status = "running"
        self._thread = threading.Thread(target=self._run, name="roboguard-live", daemon=True)
        self._thread.start()
 
    def _run(self) -> None:
        try:
            while self.tick():
                pass
        finally:
            self._source.release()
 
    def stop(self) -> None:
        self._stop.set()
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=3.0)
        if thread is None:  # never started: still release the camera
            self._source.release()
        if not self._status.startswith("stopped"):
            self._status = "stopped: by the user"
 
    @property
    def alive(self) -> bool:
        return self._thread is not None and self._thread.is_alive()
 
    def touch(self) -> None:
        """The page calls this on every refresh. If nobody calls it for a while, the worker ends."""
        self._last_touch = self._clock()
 
    def set_paused(self, paused: bool) -> None:
        self._paused = paused
 
    # ------------------------------------------------------------ one loop iteration (testable without a thread)
    def tick(self) -> bool:
        """Do one small piece of work. Returns False when the worker should end."""
        if self._stop.is_set():
            return False
        if self._clock() - self._last_touch > self.idle_timeout_s:
            self._status = "stopped: no browser page is watching"
            return False
        if self._paused:
            time.sleep(0.05)
            return True
        read = self._source.read()
        self._camera_fps = float(getattr(self._source, "fps", 0.0))
        if read.failed:
            return self._handle_camera_failure()
        self._failures = 0
        if read.frame_id == self._last_id:
            time.sleep(0.003)  # nothing new yet
            return True
        self._last_id = read.frame_id
        self._camera_frames = read.frame_id
        self._seen += 1
        if (self._seen - 1) % self.detect_every != 0:
            return True  # skipped on purpose
        self._process(read.frame)
        return True
 
    def _handle_camera_failure(self) -> bool:
        now = time.perf_counter()
        if now - self._last_failure_step < self._failure_interval_s:
            time.sleep(0.01)
            return True
        self._last_failure_step = now
        self._failures += 1
        with self._lock:
            record = self._pipeline.step(None)  # no frame gives STOP, reviewed like any proposal
        self._record = record
        self._frame_rgb = None
        self._add_history(record)
        if self._failures >= self.max_camera_failures:
            self._status = f"stopped: camera failed {self._failures} times in a row (every cycle was STOP)"
            return False
        self._status = f"camera failing ({self._failures}/{self.max_camera_failures}), proposing STOP"
        return True
 
    def _process(self, frame: np.ndarray) -> None:
        start = time.perf_counter()
        with self._lock:
            record = self._pipeline.step(frame)
            tracks = list(self._pipeline.last_tracks)
        view = frame.copy()  # never draw on the camera's own array
        self._annotate(view, record, tracks)
        self._frame_rgb = cv2.cvtColor(view, cv2.COLOR_BGR2RGB)
        self._record = record
        self._add_history(record)
        self._processed += 1
        end = time.perf_counter()
        self._cycle_ms = _ema(self._cycle_ms, (end - start) * 1000.0)
        self._step_times.append(end)  # FPS = frames in the recent window / its length (steady, unlike 1/dt)
        if len(self._step_times) >= 2:
            self._process_fps = (len(self._step_times) - 1) / max(self._step_times[-1] - self._step_times[0], 1e-6)
        self._detect_series.append(round(self._detect_ms, 1))
        self._fps_series.append(round(self._process_fps, 1))
        if not self._status.startswith("stopped"):
            self._status = "running"
 
    @staticmethod
    def _annotate(view: np.ndarray, record: CycleRecord, tracks: list) -> None:
        draw_tracks(view, tracks)
        verdict = record.verdict
        colour = (0, 200, 0) if verdict and verdict.allowed else (0, 0, 255)
        lines = [(f"PROPOSED: {record.proposal.action.value.upper()} ({record.proposal.rule})", (0, 255, 255)),
                 (f"FINAL: {verdict.final_action.value.upper()} ({verdict.rule})" if verdict else "FINAL: safety error", colour),
                 ("SIMULATED robot - the camera is a stand-in", (0, 255, 255))]
        band = 8 + 25 * len(lines)
        view[:band] = (view[:band] * 0.35).astype(np.uint8)  # darken a band so the text is readable on any picture
        for index, (text, line_colour) in enumerate(lines):
            cv2.putText(view, text, (10, 25 + 25 * index), cv2.FONT_HERSHEY_SIMPLEX, 0.6, line_colour, 1, cv2.LINE_AA)
 
    def _add_history(self, record: CycleRecord) -> None:
        row = record.as_dict()
        self._history.append({
            "Cycle": str(row["cycle"]), "Scene": row["scene"], "Proposed": row["proposed"], "Rule": row["proposal_rule"],
            "Allowed": "" if row["allowed"] is None else ("yes" if row["allowed"] else "NO"),
            "Final": row["final"] or "(error)", "Safety rule": row["safety_rule"] or "",
            "Front sensor": front_text(record.sample) if record.sample else "n/a",
            "Error": row["error"],
        })
 
    # ------------------------------------------------------------ controls a person can use (all reviewed)
    @property
    def session(self) -> SimulationSession:
        return self._pipeline.session
 
    def manual(self, action: Action) -> None:
        """A button press: propose one action through the safety controller, like any other proposal."""
        with self._lock:
            row = self.session.propose(action)
        self._history.append({"Cycle": "manual", "Scene": "button", "Proposed": row.proposed, "Rule": "DASHBOARD_BUTTON",
                              "Allowed": "yes" if row.allowed else "NO", "Final": row.final, "Safety rule": row.rule,
                              "Front sensor": row.front, "Error": ""})
 
    def set_fault(self, fault: SensorFault) -> None:
        with self._lock:
            self._fault = fault
            self.session.set_fault(fault)
 
    def trigger_emergency_stop(self) -> None:
        with self._lock:
            self.session.trigger_emergency_stop()
 
    def reset_emergency_stop(self) -> None:
        with self._lock:
            self.session.reset_emergency_stop()
 
    def set_scenario(self, scenario: str) -> None:
        """A new world and a fresh tracker/agent. The fault choice is kept; an emergency stop is not."""
        if scenario not in SCENARIOS:
            raise ValueError(f"unknown scenario {scenario!r}")
        with self._lock:
            self._pipeline = build_pipeline(self._timed_detect, scenario, self._log)
            self._pipeline.session.set_fault(self._fault)
            self._record = None
 
    @property
    def scenario(self) -> str:
        return self.session.scenario
 
    @property
    def log_path(self):
        return self._log.path if self._log is not None else None
 
    # ------------------------------------------------------------ what the page reads
    def metrics(self) -> Metrics:
        return Metrics(self._camera_fps, self._process_fps, self._detect_ms, self._cycle_ms, self._camera_frames,
                       self._processed, self._pipeline.blocked, self._pipeline.errors)
 
    def history_rows(self) -> list[dict]:
        """Every kept row, oldest first."""
        return list(self._history)
 
    def series(self) -> dict[str, list[float]]:
        return {"Detect ms": list(self._detect_series), "Processing FPS": list(self._fps_series)}
 
    def snapshot(self) -> Snapshot:
        with self._lock:
            session = self.session
            arena = draw_world(session)
            pose = session.robot.pose
            collisions = session.robot.collisions
            estop = session.emergency_stop_active
        return Snapshot(self._frame_rgb, arena, self._record, self.metrics(), self._status, self.alive, self._paused,
                        estop, collisions, f"x={pose.x_cm:.1f} cm  y={pose.y_cm:.1f} cm  heading={pose.heading_deg:.0f} deg",
                        tuple(self._history)[-15:][::-1])
 
 
# ============================================================================ the page
def make_engine(source_name: str, camera_index: int, imgsz: int, detect_every: int, scenario: str,
                log_enabled: bool, load_model=None) -> LiveEngine:
    """Build an engine for the chosen source. Raises RuntimeError if the webcam cannot be opened."""
    from datetime import datetime
    from pathlib import Path
 
    log = DecisionLog(Path("logs") / f"live-{datetime.now():%Y%m%d-%H%M%S}.jsonl") if log_enabled else None
    if source_name == SOURCE_WEBCAM:
        from vision.camera import ThreadedCamera
        from vision.detection import detect_objects
 
        camera = ThreadedCamera(camera_index)  # raises a clear error if there is no camera
        try:
            model = load_model()
        except Exception:
            camera.release()
            raise
        return LiveEngine(camera, lambda frame, size: detect_objects(model, frame, size), scenario, imgsz,
                          detect_every, log)
    from vision.synthetic import SyntheticSource, detect_synthetic
 
    return LiveEngine(SyntheticSource(), detect_synthetic, scenario, imgsz, detect_every, log)
 
 
def _decision_card(st, snap: Snapshot) -> None:
    record = snap.record
    if record is None:
        st.info("Waiting for the first camera frame ...")
        return
    verdict = record.verdict
    first, second = st.columns(2)
    first.metric("Agent proposed", record.proposal.action.value.upper())
    second.metric("Final action (after safety)", verdict.final_action.value.upper() if verdict else "ERROR")
    st.caption(f"Proposal rule {record.proposal.rule}: {record.proposal.reason}")
    if verdict is None:
        st.error("Error inside the safety stage. The emergency stop is latched. " + record.error)
    elif verdict.allowed:
        st.success(f"ALLOWED [{verdict.rule}] {verdict.reason}")
    else:
        st.error(f"BLOCKED, STOP [{verdict.rule}] {verdict.reason}")
    if record.result is not None and record.result.blocked_by_world:
        st.warning("The approved move was refused by the simulated world (the single sensor line did not see the obstacle).")
    if record.error:
        st.warning(f"Caught error (the proposal became STOP): {record.error}")
    st.write(f"**Scene:** {record.scene_text}")
    if record.sample is not None:
        st.write(f"**Front sensor (simulated):** {front_text(record.sample)}")
 
 
def render_live(st, engine: LiveEngine) -> None:
    """Everything that refreshes by itself. It only reads."""
    engine.touch()
    snap = engine.snapshot()
    metrics = snap.metrics
    if snap.running:
        st.caption(f"Status: {snap.status}" + ("  (paused)" if snap.paused else ""))
    else:
        st.error(f"Engine is not running. {snap.status}")
    columns = st.columns(5)
    columns[0].metric("Camera FPS", f"{metrics.camera_fps:.1f}")
    columns[1].metric("Processing FPS", f"{metrics.process_fps:.1f}")
    columns[2].metric("Detect (ms)", f"{metrics.detect_ms:.1f}")
    columns[3].metric("Whole cycle (ms)", f"{metrics.cycle_ms:.1f}")
    columns[4].metric("Frames not processed", metrics.not_processed,
                      help="Skipped on purpose (process every Nth frame) or dropped because the pipeline was busy.")
 
    video, arena = st.columns(2)
    with video:
        st.subheader("Camera + tracks")
        if snap.frame_rgb is None:
            st.info("No camera picture. A missing picture makes the proposal STOP.")
        else:
            st.image(snap.frame_rgb, output_format="JPEG", **stretch(st.image),
                     caption="Boxes and IDs from the tracker. Text: what was proposed and what the safety controller allowed.")
    with arena:
        st.subheader("Simulated arena")
        st.image(snap.arena_rgb, **stretch(st.image),
                 caption="Top view, north up. Line = what the single simulated distance sensor saw "
                         "(green approved, red blocked, amber no trusted reading).")
 
    decision, counters = st.columns([3, 2])
    with decision:
        st.subheader("Decision")
        _decision_card(st, snap)
    with counters:
        st.subheader("Safety and robot")
        first, second, third = st.columns(3)
        first.metric("Blocked", metrics.blocked)
        second.metric("Errors caught", metrics.errors)
        third.metric("Collisions", snap.collisions)
        st.write(snap.pose_text)
        if snap.emergency_stop:
            st.error("Emergency stop is ON. All movement is blocked until it is reset.")
        else:
            st.success("Emergency stop is off.")
 
    series = engine.series()
    left, right = st.columns(2)
    with left:
        st.caption("YOLO + pipeline latency (ms)")
        if series["Detect ms"]:
            st.line_chart({"Detect ms": series["Detect ms"]}, height=160)
    with right:
        st.caption("Processing FPS")
        if series["Processing FPS"]:
            st.line_chart({"Processing FPS": series["Processing FPS"]}, height=160)
 
    st.subheader("Recent cycles (newest first)")
    if snap.history:
        st.dataframe(list(snap.history), hide_index=True, **stretch(st.dataframe))
    else:
        st.caption("No cycles yet.")
 
 
def main() -> None:
    import streamlit as st  # imported here so the tests and the other modules never need Streamlit
 
    st.set_page_config(page_title="RoboGuard AI - live", layout="wide")
    st.title("RoboGuard AI - live dashboard")
    st.warning("SIMULATED robot in a SIMULATED world. The camera only feeds the proposals; the distance comes from a "
               "simulated sensor. Nothing here is physical robot testing.")
 
    engine: LiveEngine | None = st.session_state.get("engine")
    running = engine is not None and engine.alive
 
    @st.cache_resource(show_spinner="Loading YOLOv8n ...")
    def load_model():
        from ultralytics import YOLO
 
        from vision.detection import MODEL_NAME
 
        return YOLO(MODEL_NAME)
 
    with st.sidebar:
        st.header("Source")
        source_name = st.radio("Camera source", [SOURCE_WEBCAM, SOURCE_SYNTHETIC], key="source", disabled=running)
        camera_index = st.number_input("Camera index", 0, 9, 0, key="camera_index", disabled=running)
        st.header("Speed settings")
        imgsz = st.select_slider("YOLO image size", IMGSZ_CHOICES, value=320, key="imgsz",
                                 help="Smaller is faster, bigger sees small objects better. Compare with: python -m vision.benchmark")
        detect_every = st.slider("Process every Nth camera frame", 1, 5, 1, key="detect_every",
                                 help="2 means every second frame is skipped to save CPU.")
        st.header("Simulation")
        names = list(SCENARIOS)
        scenario = st.selectbox("World", names, key="scenario")
        fault = st.selectbox("Simulated sensor fault", [f.value for f in SensorFault], key="fault",
                             help="Make the distance sensor misbehave to see how the safety controller reacts.")
        log_enabled = st.checkbox("Write decision log (JSON lines)", True, key="log", disabled=running)
 
        st.header("Run")
        start_column, stop_column = st.columns(2)
        start_clicked = start_column.button("Start", key="btn_start", type="primary", disabled=running,
                                            **stretch(st.button))
        stop_clicked = stop_column.button("Stop", key="btn_stop_engine", disabled=not running, **stretch(st.button))
        paused = st.checkbox("Pause processing", key="pause", disabled=not running)
 
        st.header("Emergency stop")
        estop_clicked = st.button("EMERGENCY STOP", type="primary", key="btn_estop", disabled=engine is None,
                                  **stretch(st.button))
        reset_clicked = st.button("Reset e-stop", key="btn_reset_estop", disabled=engine is None, **stretch(st.button))
 
    if start_clicked:
        try:
            engine = make_engine(source_name, int(camera_index), int(imgsz), int(detect_every), scenario, log_enabled,
                                 load_model)
            engine.set_fault(SensorFault(fault))
            engine.start()
            st.session_state["engine"] = engine
            st.rerun()  # redraw the sidebar with Start disabled and Stop enabled
        except (RuntimeError, ValueError) as error:
            st.error(f"Could not start: {error}")
            engine = None
    if engine is not None:
        if stop_clicked:
            engine.stop()
            st.rerun()
        engine.imgsz = int(imgsz)
        engine.detect_every = int(detect_every)
        engine.set_paused(bool(paused))
        engine.set_fault(SensorFault(fault))
        if scenario != engine.scenario:
            engine.set_scenario(scenario)
        if estop_clicked:
            engine.trigger_emergency_stop()
        if reset_clicked:
            engine.reset_emergency_stop()
        if engine.log_path is not None and engine.log_path.exists():
            with st.sidebar:
                st.download_button("Download decision log", engine.log_path.read_bytes(), file_name=engine.log_path.name,
                                   mime="application/x-ndjson", key="btn_download", **stretch(st.download_button))
 
    if engine is None:
        st.info("Choose a source in the sidebar and press **Start**. 'Synthetic demo' needs no webcam. "
                "With 'Webcam' the first start loads YOLOv8n and may take several seconds.")
        return
 
    st.subheader("Propose a move by hand")
    st.caption("Buttons are proposals like any other: they go through the safety controller first.")
    forward, turn_left, turn_right, stop, forward_ten = st.columns(5)
    if forward.button("Forward", key="btn_forward", **stretch(st.button)):
        engine.manual(Action.FORWARD)
    if turn_left.button("Turn left", key="btn_left", **stretch(st.button)):
        engine.manual(Action.TURN_LEFT)
    if turn_right.button("Turn right", key="btn_right", **stretch(st.button)):
        engine.manual(Action.TURN_RIGHT)
    if stop.button("STOP", key="btn_stop", **stretch(st.button)):
        engine.manual(Action.STOP)
    if forward_ten.button("Forward x10", key="btn_forward_ten", **stretch(st.button)):
        for _ in range(10):
            engine.manual(Action.FORWARD)
 
    if hasattr(st, "fragment"):
        st.fragment(run_every=REFRESH_SECONDS)(render_live)(st, engine)
    else:  # an old Streamlit: refresh by hand
        st.button("Refresh", key="btn_refresh")
        render_live(st, engine)