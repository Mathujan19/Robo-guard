"""Day 4: a deterministic, rule-based agent that reads a scene summary.
 
"Deterministic" means: no AI model, no randomness, no internet. The same scene
always gives the same report. The agent follows a fixed plan:
 
    1. Run the validity tool. If the scene is invalid, stop there and say so.
    2. Run the other tools, always in the same order.
    3. Turn their results into observations (facts) and alerts (things to look at).
 
IMPORTANT: the agent only OBSERVES and REPORTS. It does not move a robot and it
does not import anything from the robotics package. Turning a report into a
movement proposal is Day 5 (decision engine). Checking that proposal is Day 6
(safety controller), which will be independent of this agent.
 
Run from the project root:
    python -m agent.agent --demo        (fake scenes, no webcam needed)
    python -m agent.agent               (webcam: detect, track, analyse, report)
Press q in the video window to quit.
"""
 
import argparse
import time
 
from pydantic import BaseModel, ConfigDict
 
from agent.tool_registry import ToolRegistry, default_registry
from models.schemas import Motion, SceneObject, SceneSummary, Zone
 
LARGE_OBJECT_FRACTION = 0.25  # box covers 25% of the picture or more = "large"
PLAN = ("count_objects", "zone_occupancy", "largest_in_picture", "moving_objects")
 
 
class AgentReport(BaseModel):
    """What the agent concluded about one scene.
 
    valid=False means: do not rely on this report (bad scene data or a failed tool).
    attention_required=False does NOT mean "safe". It only means nothing special was
    noticed. Safety is decided by the safety controller (Day 6), not by this report.
    """
 
    model_config = ConfigDict(frozen=True)
 
    valid: bool
    observations: tuple[str, ...] = ()  # plain facts
    alerts: tuple[str, ...] = ()  # things a later module should look at
    tools_used: tuple[str, ...] = ()
 
    @property
    def attention_required(self) -> bool:
        return (not self.valid) or len(self.alerts) > 0
 
 
class RoboGuardAgent:
    def __init__(self, registry: ToolRegistry | None = None) -> None:
        self.registry = registry or default_registry()
 
    def observe(self, summary: SceneSummary) -> AgentReport:
        """Run the fixed plan on one scene and return a report."""
        used = ["check_scene_valid"]
        check = self.registry.call("check_scene_valid", summary)
        if not check.ok:
            return AgentReport(
                valid=False,
                alerts=(f"Tool 'check_scene_valid' failed: {check.error}",),
                tools_used=tuple(used),
            )
        if not check.data["valid"]:
            return AgentReport(
                valid=False,
                alerts=(f"Scene data invalid: {check.data['reason']}. Unknown is NOT safe.",),
                tools_used=tuple(used),
            )
 
        results: dict[str, dict] = {}
        alerts: list[str] = []
        any_tool_failed = False
        for name in PLAN:
            used.append(name)
            result = self.registry.call(name, summary)
            if result.ok:
                results[name] = result.data
            else:
                any_tool_failed = True
                alerts.append(f"Tool '{name}' failed: {result.error}")
 
        alerts.extend(self._alerts(results))
        return AgentReport(
            valid=not any_tool_failed,
            observations=tuple(self._observations(results)),
            alerts=tuple(alerts),
            tools_used=tuple(used),
        )
 
    @staticmethod
    def _observations(results: dict[str, dict]) -> list[str]:
        lines: list[str] = []
 
        count = results.get("count_objects")
        if count is not None:
            if count["count"] == 0:
                lines.append("No objects tracked. This does NOT mean the way ahead is clear.")
            else:
                labels = ", ".join(f"{label} x{n}" for label, n in sorted(count["by_label"].items()))
                lines.append(f"{count['count']} object(s): {labels}")
 
        zones = results.get("zone_occupancy")
        if zones is not None and count is not None and count["count"] > 0:
            lines.append(", ".join(f"{zone}: {n}" for zone, n in zones.items()))
 
        largest = results.get("largest_in_picture")
        if largest is not None and largest["found"]:
            lines.append(
                f"Largest in the picture: {largest['label']} #{largest['track_id']} "
                f"covers {largest['frame_fraction'] * 100:.0f}% (size in the image, NOT distance)"
            )
 
        moving = results.get("moving_objects")
        if moving is not None and moving["moving"]:
            items = ", ".join(f"{m['label']} #{m['track_id']} ({m['motion']})" for m in moving["moving"])
            lines.append(f"Moving: {items}")
 
        return lines
 
    @staticmethod
    def _alerts(results: dict[str, dict]) -> list[str]:
        alerts: list[str] = []
 
        zones = results.get("zone_occupancy")
        if zones is not None and zones[Zone.CENTRE.value] > 0:
            alerts.append(f"{zones[Zone.CENTRE.value]} object(s) in the centre of the picture")
 
        largest = results.get("largest_in_picture")
        if largest is not None and largest["found"] and largest["frame_fraction"] >= LARGE_OBJECT_FRACTION:
            alerts.append(
                f"Large object in the picture: {largest['label']} #{largest['track_id']} "
                f"({largest['frame_fraction'] * 100:.0f}%). Size in the picture is NOT distance."
            )
 
        moving = results.get("moving_objects")
        if moving is not None and moving["unknown_motion_count"] > 0:
            alerts.append(
                f"Motion unknown for {moving['unknown_motion_count']} object(s) "
                "(not enough history. Unknown is NOT the same as still)."
            )
 
        return alerts
 
 
def format_report(report: AgentReport) -> str:
    """The report as a few lines of text for the terminal."""
    lines = [f"valid={report.valid}  attention_required={report.attention_required}"]
    lines += [f"  fact:  {text}" for text in report.observations]
    lines += [f"  ALERT: {text}" for text in report.alerts]
    return "\n".join(lines)
 
 
def _demo_scenes() -> list[tuple[str, SceneSummary]]:
    """Four hand-made scenes so the agent can be tried without a webcam."""
 
    def obj(track_id, label, zone, motion, fraction, x):
        return SceneObject(
            track_id=track_id, label=label, confidence=0.9, zone=zone,
            motion=motion, center_x=x, center_y=0.5, frame_fraction=fraction,
        )
 
    def scene(*objects):
        return SceneSummary(valid=True, frame_width=640, frame_height=480, objects=objects)
 
    return [
        ("Empty scene", scene()),
        ("A cup on the right, not moving", scene(obj(1, "cup", Zone.RIGHT, Motion.STILL, 0.02, 0.85))),
        (
            "A big person in the centre, moving right",
            scene(obj(1, "person", Zone.CENTRE, Motion.RIGHT, 0.40, 0.5)),
        ),
        ("Bad frame size (invalid scene)", SceneSummary(valid=False, reason="invalid frame size 0x0", frame_width=0, frame_height=0)),
    ]
 
 
def run_demo() -> None:
    agent = RoboGuardAgent()
    for title, summary in _demo_scenes():
        print(f"\n--- {title}")
        print(format_report(agent.observe(summary)))
 
 
def run(camera_index: int = 0, imgsz: int = 320) -> None:
    """Webcam loop: detect, track, analyse, let the agent report, display."""
    # Imported here so the agent itself can be used and tested without OpenCV or YOLO.
    import cv2
    import numpy as np
    from ultralytics import YOLO
 
    from vision.detection import MODEL_NAME, YELLOW, calculate_fps, detect_objects, draw_text, open_camera
    from vision.object_tracker import ObjectTracker, draw_tracks
    from vision.scene_analyzer import analyze_scene, draw_scene_overlay
 
    window_name = "RoboGuard AI - Day 4 (press q to quit)"
    red = (0, 0, 255)
 
    print(f"Loading {MODEL_NAME} ...")
    model = YOLO(MODEL_NAME)
    detect_objects(model, np.zeros((480, 640, 3), dtype=np.uint8), imgsz)  # warm-up
 
    tracker = ObjectTracker()
    agent = RoboGuardAgent()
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
            tracks = tracker.update(detect_objects(model, frame, imgsz))
            summary = analyze_scene(tracks, width, height)
            report = agent.observe(summary)
 
            now = time.perf_counter()
            current_fps = calculate_fps(1, now - previous_time)
            previous_time = now
            fps = current_fps if frame_count == 0 else 0.9 * fps + 0.1 * current_fps
            frame_count += 1
 
            if now - last_print_time >= 1.0:  # print once per second
                print("\n" + format_report(report))
                last_print_time = now
 
            draw_tracks(frame, tracks)
            draw_scene_overlay(frame, tracks, summary)
            draw_text(frame, f"End-to-end FPS: {fps:.1f}", (10, 25), YELLOW)
            for line_number, alert in enumerate(report.alerts[:3]):
                draw_text(frame, alert[:70], (10, 50 + 22 * line_number), red)
            cv2.imshow(window_name, frame)
 
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q")):
                break
            if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                break
 
        print(f"\nFrames processed: {frame_count}")
    finally:
        camera.release()
        cv2.destroyAllWindows()
 
 
def main() -> None:
    parser = argparse.ArgumentParser(description="RoboGuard AI deterministic agent")
    parser.add_argument("--demo", action="store_true", help="use fake scenes, no webcam")
    parser.add_argument("--camera", type=int, default=0, help="camera index")
    parser.add_argument("--imgsz", type=int, default=320, help="inference size")
    args = parser.parse_args()
 
    if args.demo:
        run_demo()
        return
    try:
        run(args.camera, args.imgsz)
    except RuntimeError as error:
        raise SystemExit(f"Error: {error}")
 
 
if __name__ == "__main__":
    main()