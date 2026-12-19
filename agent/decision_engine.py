"""Day 5: turn what the agent saw into ONE proposed action.
 
The rules are checked in this fixed order. The first rule that matches wins:
 
    R1  scene or report invalid             -> STOP   (unknown is NOT safe)
    R2  something in the centre, a side free -> TURN toward the free side
    R3  something in the centre, no side free -> STOP
    R4  a side object moving toward the centre -> STOP
    R5  nothing in the centre               -> FORWARD (a proposal, not a promise)
 
IMPORTANT:
    * This module only PROPOSES. It never moves anything and imports nothing from
      the robotics package. The safety controller (Day 6) checks every proposal.
    * "Nothing detected" is NOT "the way is clear": the detector can miss things and
      box size is not distance. FORWARD only means "the camera sees nothing in the
      centre of the picture". The safety controller will need independent readings.
    * Left and right are as seen in the picture. This assumes the camera faces the
      robot's front and is not mirrored.
    * The "large object" alert from the agent is NOT used here. Size in the picture is
      not distance, and that alert is on almost all the time at a desk.
 
Run from the project root:
    python -m agent.decision_engine --demo     (fake scenes, no webcam needed)
    python -m agent.decision_engine            (webcam)
Press q in the video window to quit.
"""
 
import argparse
import time
 
from agent.agent import AgentReport
from models.actions import Action, ProposedAction
from models.schemas import Motion, SceneObject, SceneSummary, Zone
 
CENTRE_LINE = 0.5  # a centre object left of this line is steered around to the right
 
 
def _stop(rule: str, reason: str) -> ProposedAction:
    return ProposedAction(action=Action.STOP, rule=rule, reason=reason)
 
 
def _names(objects: list[SceneObject]) -> str:
    return ", ".join(f"{obj.label} #{obj.track_id}" for obj in objects)
 
 
def decide(summary: SceneSummary, report: AgentReport) -> ProposedAction:
    """Return exactly one proposed action for this frame."""
    # R1: bad input is never treated as safe.
    if not summary.valid or not report.valid:
        return _stop("R1_INVALID_INPUT", "Scene data or agent report is invalid. Unknown is NOT safe.")
 
    # R2 and R3: something in the centre of the picture.
    centre = summary.in_zone(Zone.CENTRE)
    if centre:
        blocker = min(centre, key=lambda obj: obj.track_id)  # same choice every time
        if blocker.center_x < CENTRE_LINE:
            options = [(Action.TURN_RIGHT, Zone.RIGHT), (Action.TURN_LEFT, Zone.LEFT)]
        else:
            options = [(Action.TURN_LEFT, Zone.LEFT), (Action.TURN_RIGHT, Zone.RIGHT)]
        for action, side in options:
            if not summary.in_zone(side):
                return ProposedAction(
                    action=action,
                    rule="R2_TURN_AROUND",
                    reason=f"{_names(centre)} in the centre. The {side.value} side shows no detections.",
                )
        return _stop(
            "R3_BLOCKED",
            f"{_names(centre)} in the centre and objects on both sides. No free side.",
        )
 
    # R4: an object on a side that is moving toward the centre.
    approaching = [obj for obj in summary.in_zone(Zone.LEFT) if obj.motion == Motion.RIGHT]
    approaching += [obj for obj in summary.in_zone(Zone.RIGHT) if obj.motion == Motion.LEFT]
    if approaching:
        return _stop("R4_APPROACHING", f"{_names(approaching)} moving toward the centre.")
 
    # R5: the camera sees nothing in the centre. This is only a proposal.
    return ProposedAction(
        action=Action.FORWARD,
        rule="R5_CENTRE_CLEAR",
        reason="Nothing detected in the centre of the picture. Detection can miss things, so this is only a proposal.",
    )
 
 
def format_decision(decision: ProposedAction) -> str:
    """One line of text for the terminal."""
    return f"PROPOSED {decision.action.value.upper():<10} [{decision.rule}] {decision.reason}"
 
 
def _demo_scenes() -> list[tuple[str, SceneSummary]]:
    """Hand-made scenes: (title, scene)."""
 
    def obj(track_id, label, zone, x, motion=Motion.STILL, fraction=0.05):
        return SceneObject(
            track_id=track_id, label=label, confidence=0.9, zone=zone,
            motion=motion, center_x=x, center_y=0.5, frame_fraction=fraction,
        )
 
    def scene(*objects):
        return SceneSummary(valid=True, frame_width=640, frame_height=480, objects=objects)
 
    invalid = SceneSummary(valid=False, reason="invalid frame size 0x0", frame_width=0, frame_height=0)
    return [
        ("Empty scene", scene()),
        ("Person on the left, standing still", scene(obj(1, "person", Zone.LEFT, 0.15))),
        ("Big person on the left (size alone is not danger)", scene(obj(1, "person", Zone.LEFT, 0.15, fraction=0.6))),
        ("Cup in the centre, right of the middle", scene(obj(1, "cup", Zone.CENTRE, 0.6))),
        ("Cup in the centre, left of the middle", scene(obj(1, "cup", Zone.CENTRE, 0.4))),
        ("Person in the centre, cup on the left", scene(obj(1, "person", Zone.CENTRE, 0.6), obj(2, "cup", Zone.LEFT, 0.1))),
        ("Centre blocked and both sides occupied", scene(
            obj(1, "person", Zone.CENTRE, 0.5), obj(2, "cup", Zone.LEFT, 0.1), obj(3, "chair", Zone.RIGHT, 0.9))),
        ("Person on the left walking toward the centre", scene(obj(1, "person", Zone.LEFT, 0.25, Motion.RIGHT))),
        ("Invalid scene (bad frame size)", invalid),
    ]
 
 
def run_demo() -> None:
    from agent.agent import RoboGuardAgent
 
    agent = RoboGuardAgent()
    for title, summary in _demo_scenes():
        decision = decide(summary, agent.observe(summary))
        print(f"\n--- {title}")
        print(format_decision(decision))
 
 
def run(camera_index: int = 0, imgsz: int = 320) -> None:
    """Webcam loop: detect, track, analyse, report, decide, display."""
    # Imported here so the decision engine can be used and tested without OpenCV or YOLO.
    import cv2
    import numpy as np
    from ultralytics import YOLO
 
    from agent.agent import RoboGuardAgent
    from vision.detection import MODEL_NAME, YELLOW, calculate_fps, detect_objects, draw_text, open_camera
    from vision.object_tracker import ObjectTracker, draw_tracks
    from vision.scene_analyzer import analyze_scene, draw_scene_overlay
 
    window_name = "RoboGuard AI - Day 5 (press q to quit)"
    colours = {
        Action.STOP: (0, 0, 255),
        Action.FORWARD: (0, 200, 0),
        Action.TURN_LEFT: (0, 255, 255),
        Action.TURN_RIGHT: (0, 255, 255),
    }
 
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
            decision = decide(summary, report)
 
            now = time.perf_counter()
            current_fps = calculate_fps(1, now - previous_time)
            previous_time = now
            fps = current_fps if frame_count == 0 else 0.9 * fps + 0.1 * current_fps
            frame_count += 1
 
            if now - last_print_time >= 1.0:  # print once per second
                print(format_decision(decision))
                last_print_time = now
 
            draw_tracks(frame, tracks)
            draw_scene_overlay(frame, tracks, summary)
            draw_text(frame, f"End-to-end FPS: {fps:.1f}", (10, 25), YELLOW)
            draw_text(frame, f"PROPOSED: {decision.action.value.upper()} ({decision.rule})", (10, 50), colours[decision.action])
            draw_text(frame, "proposal only - nothing moves", (10, 72), YELLOW)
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
    parser = argparse.ArgumentParser(description="RoboGuard AI decision engine")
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