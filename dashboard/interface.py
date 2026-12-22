"""Day 8: the Streamlit dashboard.

The dashboard SHOWS what is happening and lets a person press buttons. It never decides
what is safe and it never moves the robot by itself:

    button  ->  ProposedAction  ->  safety controller  ->  SafetyVerdict  ->  virtual robot

Every button press goes through control_cycle(), the same loop used by the Day 7 scenarios.
The proposals here come from buttons, not from the AI agent. The agent is connected on Day 9.

EVERYTHING SHOWN IS SIMULATED. It is not physical robot testing (safety rule 9).

The code is split in two so it can be tested without a browser:
    * SimulationSession, draw_world: plain Python, no Streamlit needed.
    * main(): the Streamlit page. Streamlit is imported inside it on purpose.

Start the dashboard from the project folder with:
    streamlit run app.py
"""

from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np

from models.actions import Action, ProposedAction
from models.robot import Pose, StepResult
from models.safety import SafetyLimits, SafetyVerdict, SensorSample, SensorStatus
from robotics.safety_controller import SafetyController
from robotics.sensor_manager import SensorManager
from robotics.virtual_robot import SensorFault, VirtualRobot, control_cycle
from simulation.environment import Environment, Obstacle

START_POSE = Pose(x_cm=100.0, y_cm=100.0, heading_deg=0.0)
ARENA_CM = 200.0
MAX_LOG_ROWS = 200
MAX_REPEAT = 50

SCENARIOS: dict[str, tuple[Obstacle, ...]] = {
    "Empty arena": (),
    "Box straight ahead": (Obstacle(150.0, 85.0, 170.0, 115.0),),
    "Blind-spot box (beside the sensor line)": (Obstacle(150.0, 108.0, 170.0, 130.0),),
    "Two boxes": (Obstacle(140.0, 60.0, 160.0, 90.0), Obstacle(60.0, 120.0, 90.0, 150.0)),
}

# colours are RGB
BACKGROUND, GRID, OBSTACLE = (22, 27, 34), (45, 51, 59), (201, 148, 70)
ROBOT, HEADING, TRAIL = (88, 166, 255), (255, 255, 255), (80, 100, 130)
RAY_ALLOWED, RAY_BLOCKED, RAY_NO_READING = (63, 185, 80), (248, 81, 73), (210, 153, 34)


@dataclass(frozen=True)
class LastCycle:
    """Everything about the most recent button press, kept so the page can show it."""

    proposed: Action
    sample: SensorSample
    verdict: SafetyVerdict
    result: StepResult
    sensed_pose: Pose  # where the robot was when the sensor looked


@dataclass(frozen=True)
class LogRow:
    step: int
    time_s: float
    proposed: str
    allowed: bool
    final: str
    rule: str
    front: str
    x_cm: float
    y_cm: float
    heading_deg: float
    world_blocked: bool

    def as_table_row(self) -> dict:
        return {
            "Step": self.step, "Time (s)": round(self.time_s, 1), "Proposed": self.proposed,
            "Allowed": "yes" if self.allowed else "NO", "Final": self.final, "Rule": self.rule,
            "Front sensor": self.front, "x (cm)": round(self.x_cm, 1), "y (cm)": round(self.y_cm, 1),
            "Heading": round(self.heading_deg, 1), "World blocked": "yes" if self.world_blocked else "",
        }


class SimulationSession:
    """One simulated robot, its world, its sensor, its safety controller and a log."""

    def __init__(self, scenario: str = "Empty arena") -> None:
        if scenario not in SCENARIOS:
            raise ValueError(f"unknown scenario {scenario!r}")
        self.scenario = scenario
        self.environment = Environment(ARENA_CM, ARENA_CM, SCENARIOS[scenario])
        self.robot = VirtualRobot(self.environment, START_POSE)
        self.sensors = SensorManager()
        self.controller = SafetyController()
        self.log: deque[LogRow] = deque(maxlen=MAX_LOG_ROWS)
        self.last: LastCycle | None = None
        self.steps = 0

    # ------------------------------------------------------------ actions a person can take
    def propose(self, action: Action) -> LogRow:
        """Propose one action. It is reviewed by the safety controller before the robot sees it."""
        if not isinstance(action, Action):
            raise TypeError("propose() needs an Action")
        proposal = ProposedAction(action=action, rule="DASHBOARD_BUTTON", reason="a person pressed a button")
        sensed_pose = self.robot.pose
        sample, verdict, result = control_cycle(self.robot, self.sensors, self.controller, proposal)
        self.steps += 1
        self.last = LastCycle(action, sample, verdict, result, sensed_pose)
        row = LogRow(
            step=self.steps, time_s=result.time_s, proposed=action.value, allowed=verdict.allowed,
            final=verdict.final_action.value, rule=verdict.rule, front=front_text(sample),
            x_cm=result.pose.x_cm, y_cm=result.pose.y_cm, heading_deg=result.pose.heading_deg,
            world_blocked=result.blocked_by_world,
        )
        self.log.append(row)
        return row

    def propose_many(self, action: Action, count: int) -> None:
        if not 1 <= count <= MAX_REPEAT:
            raise ValueError(f"count must be between 1 and {MAX_REPEAT}")
        for _ in range(count):
            self.propose(action)

    def set_fault(self, fault: SensorFault) -> None:
        self.robot.fault = fault

    def trigger_emergency_stop(self, reason: str = "dashboard button") -> None:
        self.controller.trigger_emergency_stop(reason)

    def reset_emergency_stop(self) -> None:
        self.controller.reset_emergency_stop()

    @property
    def emergency_stop_active(self) -> bool:
        return self.controller.emergency_stop_active

    def table_rows(self, limit: int = 15) -> list[dict]:
        """The newest rows first, ready for a table."""
        return [row.as_table_row() for row in list(self.log)[-limit:]][::-1]


def front_text(sample: SensorSample) -> str:
    if sample.status == SensorStatus.VALID:
        return f"{sample.distance_cm:.1f} cm"
    return sample.status.value


def draw_world(session: SimulationSession, px_per_cm: int = 3) -> np.ndarray:
    """A top-down picture (RGB, north is up): walls, obstacles, the path, the sensor line and the robot."""
    env, robot = session.environment, session.robot
    width, height = int(env.width_cm * px_per_cm), int(env.height_cm * px_per_cm)
    image = np.full((height, width, 3), BACKGROUND, dtype=np.uint8)

    def px(x_cm: float, y_cm: float) -> tuple[int, int]:
        return int(round(x_cm * px_per_cm)), int(round((env.height_cm - y_cm) * px_per_cm))

    for grid in range(50, int(max(env.width_cm, env.height_cm)), 50):
        cv2.line(image, px(grid, 0), px(grid, env.height_cm), GRID, 1)
        cv2.line(image, px(0, grid), px(env.width_cm, grid), GRID, 1)
    for box in env.obstacles:
        cv2.rectangle(image, px(box.x_min, box.y_max), px(box.x_max, box.y_min), OBSTACLE, -1)

    if len(robot.history) > 1:
        trail = np.array([px(p.x_cm, p.y_cm) for p in robot.history], dtype=np.int32).reshape(-1, 1, 2)
        cv2.polylines(image, [trail], False, TRAIL, 2)

    if session.last is not None:  # the line the sensor looked along at the last press
        look = session.last.sensed_pose
        angle = np.radians(look.heading_deg)
        direction = (np.cos(angle), np.sin(angle))
        start = (look.x_cm + robot.radius_cm * direction[0], look.y_cm + robot.radius_cm * direction[1])
        sample = session.last.sample
        if sample.status == SensorStatus.VALID:
            length, colour = sample.distance_cm, (RAY_ALLOWED if session.last.verdict.allowed else RAY_BLOCKED)
        else:
            length, colour = 15.0, RAY_NO_READING  # a short stub: there is no trusted reading to draw
        end = (start[0] + length * direction[0], start[1] + length * direction[1])
        cv2.line(image, px(*start), px(*end), colour, 2)

    centre = px(robot.pose.x_cm, robot.pose.y_cm)
    cv2.circle(image, centre, int(robot.radius_cm * px_per_cm), ROBOT, -1)
    angle = np.radians(robot.pose.heading_deg)
    tip = px(robot.pose.x_cm + robot.radius_cm * np.cos(angle), robot.pose.y_cm + robot.radius_cm * np.sin(angle))
    cv2.line(image, centre, tip, HEADING, 2)

    cv2.rectangle(image, (0, 0), (width - 1, height - 1), (110, 118, 129), 2)
    cv2.putText(image, "N", (width // 2 - 5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, HEADING, 1)
    return image


# ---------------------------------------------------------------------------- the Streamlit page
def main() -> None:
    import streamlit as st  # imported here so the tests and the other modules never need Streamlit

    st.set_page_config(page_title="RoboGuard AI", layout="wide")
    st.title("RoboGuard AI - dashboard")
    st.warning("SIMULATED robot in a SIMULATED world. Nothing here is physical robot testing.")

    if "session" not in st.session_state:
        st.session_state["session"] = SimulationSession()
    session: SimulationSession = st.session_state["session"]

    with st.sidebar:
        st.header("Simulation setup")
        names = list(SCENARIOS)
        chosen = st.selectbox("World", names, index=names.index(session.scenario), key="scenario")
        if chosen != session.scenario:
            st.session_state["session"] = session = SimulationSession(chosen)
        faults = [fault.value for fault in SensorFault]
        fault = st.selectbox("Simulated sensor fault", faults, key="fault",
                             help="Make the distance sensor misbehave to see how the safety controller reacts.")
        session.set_fault(SensorFault(fault))
        st.header("Emergency stop")
        if st.button("EMERGENCY STOP", type="primary", key="btn_estop", use_container_width=True):
            session.trigger_emergency_stop()
        if st.button("Reset e-stop", key="btn_reset_estop", use_container_width=True):
            session.reset_emergency_stop()
        if session.emergency_stop_active:
            st.error("Emergency stop is ON. All movement is blocked until it is reset.")
        else:
            st.success("Emergency stop is off.")
        if st.button("Restart simulation", key="btn_restart", use_container_width=True):
            st.session_state["session"] = session = SimulationSession(session.scenario)
            session.set_fault(SensorFault(fault))

    st.subheader("Propose a move")
    st.caption("These buttons stand in for the decision engine. Every proposal goes through the safety controller "
               "first, and the robot only obeys its verdict. The AI agent is connected on Day 9.")
    forward, turn_left, turn_right, stop, forward_ten = st.columns(5)
    if forward.button("Forward", key="btn_forward", use_container_width=True):
        session.propose(Action.FORWARD)
    if turn_left.button("Turn left", key="btn_left", use_container_width=True):
        session.propose(Action.TURN_LEFT)
    if turn_right.button("Turn right", key="btn_right", use_container_width=True):
        session.propose(Action.TURN_RIGHT)
    if stop.button("STOP", key="btn_stop", use_container_width=True):
        session.propose(Action.STOP)
    if forward_ten.button("Forward x10", key="btn_forward_ten", use_container_width=True):
        session.propose_many(Action.FORWARD, 10)

    map_column, status_column = st.columns([3, 2])
    with map_column:
        st.image(draw_world(session), use_container_width=True,
                 caption="Top view, north up. Line from the robot = what the single distance sensor saw "
                         "(green approved, red blocked, amber no trusted reading). Orange = obstacle.")
    with status_column:
        st.subheader("Last decision")
        last = session.last
        if last is None:
            st.info("Nothing proposed yet. Press a button.")
        else:
            st.write(f"**Proposed:** {last.proposed.value}   **Final action:** {last.verdict.final_action.value}")
            if last.verdict.allowed:
                st.success(f"ALLOWED [{last.verdict.rule}] {last.verdict.reason}")
            else:
                st.error(f"BLOCKED, STOP [{last.verdict.rule}] {last.verdict.reason}")
            if last.result.blocked_by_world:
                st.warning("The approved move was refused by the simulated world: the body would touch something "
                           "the single sensor line did not see.")
            st.write(f"**Front sensor:** {front_text(last.sample)}")
        pose = session.robot.pose
        first, second, third = st.columns(3)
        first.metric("x (cm)", f"{pose.x_cm:.1f}")
        second.metric("y (cm)", f"{pose.y_cm:.1f}")
        third.metric("Heading", f"{pose.heading_deg:.0f} deg")
        first, second, third = st.columns(3)
        first.metric("Time (s)", f"{session.robot.time_s:.1f}")
        second.metric("Collisions", session.robot.collisions)
        third.metric("Rejected", session.robot.rejected_commands)
        with st.expander("Safety limits in use"):
            limits = SafetyLimits()
            st.table({"Limit": ["Forward needs more than (cm)", "A turn needs more than (cm)", "Believable range (cm)",
                                "Reading older than (s) is stale"],
                      "Value": [limits.min_forward_cm, limits.min_turn_cm,
                                f"{limits.min_valid_cm:g} to {limits.max_valid_cm:g}", limits.max_age_s]})
        with st.expander("What this dashboard does not show"):
            st.write("The robot, world and sensor are simulated. The distance comes from a simulated sensor, never from "
                     "the size of a bounding box. A single sensor line has blind spots, so this is not reliable collision "
                     "avoidance. Real hardware is optional and not used.")

    st.subheader("Recent steps (newest first)")
    rows = session.table_rows()
    if rows:
        st.dataframe(rows, use_container_width=True, hide_index=True)
    else:
        st.caption("No steps yet.")