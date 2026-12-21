"""Day 7: a simulated robot in a simulated world.

IT IS SIMULATED. Everything printed or tested here is software behaviour, not physical
robot testing (safety rule 9).

What this file guarantees:
    * The robot obeys only a SafetyVerdict (rules 5 and 6). If it is handed anything
      else, for example the agent's raw ProposedAction, it stays still and says so.
    * It never imports the safety controller or the sensor manager. It cannot approve
      its own moves. Whoever wires the program together passes them in (control_cycle).
    * The simulated world refuses to let the body overlap a wall or obstacle. That is
      physics, not safety: the safety controller must prevent trouble BEFORE this point.

Speed is fixed: one forward step is STEP_CM, taken every DT_S seconds, so the robot
moves at STEP_CM / DT_S = 50 cm/s. These are invented simulation numbers.

The scenarios that wire this robot to the safety controller live in simulation/scenarios.py,
so that this file never has to import the safety code:
    python -m simulation.scenarios
"""

import math
from collections import deque
from enum import StrEnum

from models.actions import Action
from models.robot import Pose, StepResult
from models.safety import FRONT_SENSOR, SafetyVerdict
from robotics.robot_interface import RobotInterface
from simulation.environment import Environment

STEP_CM = 5.0  # one forward step
TURN_DEG = 15.0  # one turn step
RADIUS_CM = 10.0  # the robot is a disc of this radius
DT_S = 0.1  # simulated seconds per command


class SensorFault(StrEnum):
    """Ways the simulated distance sensor can misbehave, to prove the safety rules react."""

    NONE = "none"
    DROPOUT = "dropout"  # no value at all
    NAN = "nan"  # a value that is not a number
    OUT_OF_RANGE = "out_of_range"  # an impossible 999 cm
    FROZEN = "frozen"  # keeps repeating its last good reading with its old timestamp


class VirtualRobot(RobotInterface):
    def __init__(
        self,
        environment: Environment,
        start: Pose,
        *,
        step_cm: float = STEP_CM,
        turn_deg: float = TURN_DEG,
        radius_cm: float = RADIUS_CM,
        dt_s: float = DT_S,
        sensor_max_range_cm: float = 400.0,
    ) -> None:
        if not environment.is_free(start.x_cm, start.y_cm, radius_cm):
            raise ValueError("the start pose must be inside the arena and not touching anything")
        self.environment = environment
        self.step_cm = step_cm
        self.turn_deg = turn_deg
        self.radius_cm = radius_cm
        self.dt_s = dt_s
        self.sensor_max_range_cm = sensor_max_range_cm
        self.fault = SensorFault.NONE
        self.collisions = 0  # moves the world had to refuse
        self.rejected_commands = 0  # commands that were not a SafetyVerdict
        self.history: deque[Pose] = deque([start], maxlen=500)
        self._pose = start
        self._ticks = 0
        self._last_good: tuple[float, float] | None = None  # (distance, timestamp)

    # ---------------------------------------------------------------- RobotInterface
    @property
    def is_simulated(self) -> bool:
        return True

    @property
    def pose(self) -> Pose:
        return self._pose

    @property
    def time_s(self) -> float:
        return self._ticks * self.dt_s

    @property
    def speed_cm_per_s(self) -> float:
        return self.step_cm / self.dt_s

    def execute(self, verdict: SafetyVerdict) -> StepResult:
        self._ticks += 1
        if not isinstance(verdict, SafetyVerdict):
            self.rejected_commands += 1
            return self._result(Action.STOP, False, False, "REJECTED: only a SafetyVerdict may command the robot. Stayed still.")
        command = verdict.final_action
        if command == Action.FORWARD:
            return self._drive_forward()
        if command in (Action.TURN_LEFT, Action.TURN_RIGHT):
            amount = self.turn_deg if command == Action.TURN_LEFT else -self.turn_deg
            self._set_pose(Pose(x_cm=self._pose.x_cm, y_cm=self._pose.y_cm, heading_deg=self._pose.heading_deg + amount))
            return self._result(command, True, False, f"turned {amount:+.0f} degrees")
        return self._result(Action.STOP, False, False, "stopped")

    # ---------------------------------------------------------------- simulated sensor
    def sense_front(self) -> tuple[float | None, float]:
        """The raw front distance reading as (value in cm, timestamp in s). May be faulty on purpose.

        The sensor sits on the front edge of the body and looks along a single straight line.
        No echo within its range gives None, which the sensor manager treats as unknown.
        """
        now = self.time_s
        if self.fault == SensorFault.DROPOUT:
            return None, now
        if self.fault == SensorFault.NAN:
            return float("nan"), now
        if self.fault == SensorFault.OUT_OF_RANGE:
            return 999.0, now
        if self.fault == SensorFault.FROZEN:
            return self._last_good if self._last_good is not None else (None, now)
        distance = max(self.environment.distance_ahead(self._pose) - self.radius_cm, 0.0)
        if distance > self.sensor_max_range_cm:
            return None, now
        self._last_good = (distance, now)
        return distance, now

    # ---------------------------------------------------------------- inside
    def _drive_forward(self) -> StepResult:
        angle = math.radians(self._pose.heading_deg)
        new_x = self._pose.x_cm + self.step_cm * math.cos(angle)
        new_y = self._pose.y_cm + self.step_cm * math.sin(angle)
        if self.environment.is_free(new_x, new_y, self.radius_cm):
            self._set_pose(Pose(x_cm=new_x, y_cm=new_y, heading_deg=self._pose.heading_deg))
            return self._result(Action.FORWARD, True, False, f"moved forward {self.step_cm:g} cm")
        self.collisions += 1
        return self._result(Action.FORWARD, False, True, "the simulated world blocked the move: the body would touch something")

    def _set_pose(self, pose: Pose) -> None:
        self._pose = pose
        self.history.append(pose)

    def _result(self, command: Action, changed: bool, blocked: bool, note: str) -> StepResult:
        return StepResult(command=command, pose_changed=changed, blocked_by_world=blocked,
                          pose=self._pose, time_s=self.time_s, note=note)


def control_cycle(robot: VirtualRobot, sensors, controller, proposal):
    """One full loop: read the sensor, ask the safety controller, then command the robot.

    `sensors` is a SensorManager and `controller` is a SafetyController. They are passed in,
    not imported, so this file stays free of the safety code. Returns (sample, verdict, result).
    """
    sensors.update(FRONT_SENSOR, *robot.sense_front())
    sample = sensors.read(FRONT_SENSOR, robot.time_s)
    verdict = controller.review(proposal, sample)
    return sample, verdict, robot.execute(verdict)