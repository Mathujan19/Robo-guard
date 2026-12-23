"""Day 9: the whole RoboGuard AI chain, wired together.

    camera frame
      -> detector (YOLOv8n)            vision/detection.py
      -> tracker (IoU, persistent IDs) vision/object_tracker.py
      -> scene summary                 vision/scene_analyzer.py
      -> agent report                  agent/agent.py            (observes only)
      -> proposed action               agent/decision_engine.py  (proposes only)
      -> safety controller             robotics/safety_controller.py  (approves or STOP)
      -> virtual robot                 robotics/virtual_robot.py  (obeys a SafetyVerdict only)

The distance the safety controller sees comes from the SIMULATED sensor in the SIMULATED arena,
NOT from the webcam. The webcam only feeds the proposals. It is a stand-in for the robot's
camera, because the real room and the simulated arena are different places. Box size in the
picture is never used as a distance (safety rule 7). Nothing here is physical robot testing
(safety rule 9).

Fail-safe rules in this file:
    * no frame from the camera              -> the proposal is STOP        (rule I2_NO_FRAME)
    * any error in the vision/agent stage   -> the proposal is STOP        (rule I1_PIPELINE_ERROR)
    * any error in the safety stage         -> emergency stop is latched, the robot is not moved
    * every proposal goes through control_cycle(), which calls SafetyController.review()
    * this file never commands the robot itself (only control_cycle() does, after review())

Run from the project root:
    python main.py --demo                   (scripted fake detections, no webcam, no YOLO)
    python main.py                          (webcam, press q to quit)
    python main.py --scenario "Two boxes" --imgsz 320
"""

import argparse
import json
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from agent.agent import RoboGuardAgent
from agent.decision_engine import decide
from config.settings import Settings
from dashboard.interface import SCENARIOS, LastCycle, SimulationSession, front_text
from models.actions import Action, ProposedAction
from models.robot import StepResult
from models.safety import SafetyVerdict, SensorSample
from robotics.virtual_robot import SensorFault, control_cycle
from vision.scene_analyzer import analyze_scene, describe_scene

RULE_NO_FRAME = "I2_NO_FRAME"
RULE_PIPELINE_ERROR = "I1_PIPELINE_ERROR"


@dataclass(frozen=True)
class CycleRecord:
    """Everything that happened in one pass through the chain."""

    cycle: int
    scene_text: str
    proposal: ProposedAction
    sample: SensorSample | None  # None only if the safety stage itself failed
    verdict: SafetyVerdict | None
    result: StepResult | None
    error: str  # empty when nothing went wrong

    def as_dict(self) -> dict:
        row = {
            "cycle": self.cycle,
            "scene": self.scene_text,
            "proposed": self.proposal.action.value,
            "proposal_rule": self.proposal.rule,
            "proposal_reason": self.proposal.reason,
            "sensor_status": self.sample.status.value if self.sample else None,
            "sensor_cm": self.sample.distance_cm if self.sample else None,
            "allowed": self.verdict.allowed if self.verdict else None,
            "final": self.verdict.final_action.value if self.verdict else None,
            "safety_rule": self.verdict.rule if self.verdict else None,
            "error": self.error,
        }
        if self.result:
            row.update(
                time_s=self.result.time_s,
                x_cm=self.result.pose.x_cm,
                y_cm=self.result.pose.y_cm,
                heading_deg=self.result.pose.heading_deg,
                world_blocked=self.result.blocked_by_world,
            )
        return row


class DecisionLog:
    """Appends one JSON line per cycle. A logging problem never stops the robot loop."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.errors = 0
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
        except OSError:
            self.errors += 1

    def write(self, row: dict) -> bool:
        try:
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row) + "\n")
            return True
        except (OSError, TypeError, ValueError):
            self.errors += 1
            return False


class Pipeline:
    """One call to step() is one pass through the whole chain."""

    def __init__(self, detect, tracker, agent: RoboGuardAgent, session: SimulationSession,
                 log: DecisionLog | None = None) -> None:
        self.detect = detect  # a function: frame -> list of Detection
        self.tracker = tracker
        self.agent = agent
        self.session = session
        self.log = log
        self.cycles = 0
        self.blocked = 0  # cycles where the safety controller replaced the proposal with STOP
        self.errors = 0
        self.last_tracks: list = []

    def step(self, frame) -> CycleRecord:
        self.cycles += 1
        error = ""
        self.last_tracks = []

        # ---- stage 1: vision, agent, decision engine (they only propose)
        if frame is None:
            scene_text = "no camera frame"
            proposal = ProposedAction(action=Action.STOP, rule=RULE_NO_FRAME,
                                      reason="No camera frame. Unknown is NOT safe.")
        else:
            try:
                height, width = frame.shape[:2]
                tracks = self.tracker.update(self.detect(frame))
                summary = analyze_scene(tracks, width, height)
                report = self.agent.observe(summary)
                proposal = decide(summary, report)
                scene_text = describe_scene(summary)
                self.last_tracks = list(tracks)
            except Exception as exc:  # any failure means "unknown", and unknown is not safe
                error = f"vision stage: {type(exc).__name__}: {exc}"
                scene_text = "vision error"
                proposal = ProposedAction(action=Action.STOP, rule=RULE_PIPELINE_ERROR,
                                          reason="An error happened before the proposal. Unknown is NOT safe.")

        # ---- stage 2: the safety controller reviews, then the robot obeys the verdict
        sample = verdict = result = None
        session = self.session
        sensed_pose = session.robot.pose
        try:
            sample, verdict, result = control_cycle(session.robot, session.sensors, session.controller, proposal)
            session.steps += 1
            session.last = LastCycle(proposal.action, sample, verdict, result, sensed_pose)
            if not verdict.allowed:
                self.blocked += 1
        except Exception as exc:  # a broken safety stage must never keep running quietly
            error = (error + "; " if error else "") + f"safety stage: {type(exc).__name__}: {exc}"
            session.controller.trigger_emergency_stop("error in the control cycle")

        if error:
            self.errors += 1
        record = CycleRecord(self.cycles, scene_text, proposal, sample, verdict, result, error)
        if self.log is not None:
            self.log.write(record.as_dict())
        return record


def build_pipeline(detect, scenario: str = "Empty arena", log: DecisionLog | None = None, tracker=None) -> Pipeline:
    """Create a pipeline on a fresh simulated world. Imports of OpenCV/YOLO happen elsewhere."""
    from vision.object_tracker import ObjectTracker

    if scenario not in SCENARIOS:
        raise ValueError(f"unknown scenario {scenario!r}. Choose one of: {', '.join(SCENARIOS)}")
    return Pipeline(detect, tracker or ObjectTracker(), RoboGuardAgent(), SimulationSession(scenario), log)


def format_record(record: CycleRecord) -> str:
    verdict = record.verdict
    sensor = front_text(record.sample) if record.sample else "n/a"
    if verdict is None:
        answer = "SAFETY ERROR -> emergency stop latched"
    else:
        answer = ("ok     " if verdict.allowed else "BLOCKED") + f" [{verdict.rule}] -> {verdict.final_action.value}"
    pose = ""
    if record.result:
        p = record.result.pose
        pose = f"  pose=({p.x_cm:5.1f},{p.y_cm:5.1f},{p.heading_deg:5.1f})" + (" WORLD-BLOCKED" if record.result.blocked_by_world else "")
    return (f"#{record.cycle:02d} proposed {record.proposal.action.value:<10} [{record.proposal.rule}]  "
            f"front={sensor:<10} {answer}{pose}")


# ============================================================================ demo (no webcam)
class ScriptedDetector:
    """A fake detector that returns a prepared answer per frame. An Exception item is raised."""

    def __init__(self, script: list) -> None:
        self._script = list(script)

    def __call__(self, frame):
        if not self._script:
            return []
        item = self._script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def run_demo(log_path: str | Path | None = None) -> Pipeline:
    import numpy as np

    from vision.detection import Detection

    person = lambda: [Detection("person", 0.9, (260, 100, 380, 400))]  # centre of a 640x480 picture
    blank = np.zeros((480, 640, 3), dtype=np.uint8)
    # (what the camera gives, what the detector returns, sensor fault to inject, caption)
    plan = (
        [(blank, [], SensorFault.NONE, "1. empty picture: FORWARD proposed, robot drives toward the wall")] * 6
        + [(blank, person(), SensorFault.NONE, "2. a person in the centre (an ID is trusted only after 3 frames, so the turn starts at the 3rd)")] * 5
        + [(None, None, SensorFault.NONE, "3. camera lost: STOP")] * 3
        + [(blank, RuntimeError("detector crashed"), SensorFault.NONE, "4. detector crashes: STOP")] * 1
        + [(blank, [], SensorFault.NONE, "5. empty picture again: FORWARD until the safety limit")] * 12
        + [(blank, [], SensorFault.DROPOUT, "6. distance sensor drops out: FORWARD proposed but blocked")] * 3
    )
    detector = ScriptedDetector([item[1] for item in plan if item[0] is not None])
    log = DecisionLog(log_path) if log_path else None
    pipeline = build_pipeline(detector, "Empty arena", log)

    print("SIMULATED robot, SIMULATED arena, SCRIPTED detections. This is not physical robot testing.")
    last_caption = ""
    for frame, _detections, fault, caption in plan:
        if caption != last_caption:
            print(f"\n--- {caption}")
            last_caption = caption
        pipeline.session.set_fault(fault)
        print(format_record(pipeline.step(frame)))
    print_summary(pipeline)
    return pipeline


def print_summary(pipeline: Pipeline) -> None:
    robot = pipeline.session.robot
    print(f"\nCycles: {pipeline.cycles}   blocked by the safety controller: {pipeline.blocked}   "
          f"errors caught: {pipeline.errors}")
    print(f"Collisions (world): {robot.collisions}   rejected commands: {robot.rejected_commands}   "
          f"emergency stop latched: {pipeline.session.emergency_stop_active}")
    if pipeline.log is not None:
        print(f"Decision log: {pipeline.log.path}  (write errors: {pipeline.log.errors})")


# ============================================================================ webcam
def run_webcam(settings: Settings) -> None:
    import cv2
    import numpy as np
    from ultralytics import YOLO

    from dashboard.interface import draw_world
    from vision.detection import MODEL_NAME, YELLOW, calculate_fps, detect_objects, draw_text, open_camera
    from vision.object_tracker import draw_tracks
    from vision.scene_analyzer import draw_scene_overlay

    window, arena_window = "RoboGuard AI - camera (press q to quit)", "RoboGuard AI - SIMULATED arena"
    print(f"Loading {MODEL_NAME} ...")
    model = YOLO(MODEL_NAME)
    detect_objects(model, np.zeros((480, 640, 3), dtype=np.uint8), settings.imgsz)  # warm-up

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    log = DecisionLog(Path(settings.log_dir) / f"decisions-{stamp}.jsonl") if settings.log_enabled else None
    pipeline = build_pipeline(lambda frame: detect_objects(model, frame, settings.imgsz), settings.scenario, log)

    camera = open_camera(settings.camera_index)
    failures, fps, previous, last_print = 0, 0.0, time.perf_counter(), 0.0
    try:
        while True:
            ok, frame = camera.read()
            failures = 0 if ok else failures + 1
            record = pipeline.step(frame if ok else None)  # a failed read becomes STOP, not a crash
            if failures >= settings.max_camera_failures:
                print(f"Camera failed {failures} times in a row. Every one of those cycles was STOP. Ending.")
                break

            now = time.perf_counter()
            fps = (1 / max(now - previous, 1e-6)) if fps == 0.0 else 0.9 * fps + 0.1 / max(now - previous, 1e-6)
            previous = now
            if now - last_print >= 1.0:
                print(format_record(record))
                last_print = now

            if settings.show_windows:
                if ok:
                    draw_tracks(frame, pipeline.last_tracks)
                    verdict = record.verdict
                    colour = (0, 200, 0) if verdict and verdict.allowed else (0, 0, 255)
                    draw_text(frame, f"End-to-end FPS: {fps:.1f}", (10, 25), YELLOW)
                    draw_text(frame, f"PROPOSED: {record.proposal.action.value.upper()} ({record.proposal.rule})", (10, 50), YELLOW)
                    if verdict:
                        draw_text(frame, f"FINAL: {verdict.final_action.value.upper()} ({verdict.rule})", (10, 75), colour)
                    draw_text(frame, "SIMULATED robot - camera is a stand-in", (10, 100), YELLOW)
                    cv2.imshow(window, frame)
                arena = cv2.cvtColor(draw_world(pipeline.session), cv2.COLOR_RGB2BGR)
                cv2.imshow(arena_window, arena)
                if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q")):
                    break
    finally:
        camera.release()
        cv2.destroyAllWindows()
        print_summary(pipeline)
        print(f"End-to-end FPS (smoothed, last value): {fps:.1f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="RoboGuard AI full chain (simulated robot)")
    parser.add_argument("--demo", action="store_true", help="scripted fake detections, no webcam, no YOLO")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--imgsz", type=int, default=320)
    parser.add_argument("--scenario", default="Empty arena", choices=list(SCENARIOS))
    parser.add_argument("--no-log", action="store_true")
    parser.add_argument("--no-window", action="store_true")
    args = parser.parse_args()

    if args.demo:
        run_demo(None if args.no_log else Path("logs") / f"demo-{datetime.now():%Y%m%d-%H%M%S}.jsonl")
        return
    try:
        settings = Settings(camera_index=args.camera, imgsz=args.imgsz, scenario=args.scenario,
                            log_enabled=not args.no_log, show_windows=not args.no_window)
        run_webcam(settings)
    except (RuntimeError, ValueError) as error:
        raise SystemExit(f"Error: {error}")


if __name__ == "__main__":
    main()