"""Unit tests for robotics/robot_interface.py and robotics/virtual_robot.py.

No webcam, no model, no hardware. The robot, its world and its sensor are all simulated,
so nothing here is physical robot testing.
"""

import math
from pathlib import Path

import pytest

from models import robot as robot_module
from models.actions import Action, ProposedAction
from models.robot import Pose, StepResult
from models.safety import SafetyLimits, SafetyVerdict
from robotics import robot_interface as interface_module
from robotics import virtual_robot as robot_file
from robotics.robot_interface import RobotInterface
from robotics.safety_controller import SafetyController
from robotics.sensor_manager import SensorManager
from robotics.virtual_robot import DT_S, STEP_CM, SensorFault, VirtualRobot, control_cycle
from simulation.environment import Environment, Obstacle
from simulation.scenarios import render_ascii

START = Pose(x_cm=100.0, y_cm=100.0, heading_deg=0.0)


def verdict(action, allowed=True):
    if allowed:
        return SafetyVerdict(allowed=True, proposed=action, final_action=action, rule="T", reason="test")
    return SafetyVerdict(allowed=False, proposed=action, final_action=Action.STOP, rule="T", reason="test")


def proposal(action):
    return ProposedAction(action=action, rule="TEST", reason="test proposal")


def make(*obstacles, start=START, **options):
    return VirtualRobot(Environment(200.0, 200.0, tuple(obstacles)), start, **options)


def loop(robot, actions, sensors=None, controller=None):
    sensors = sensors or SensorManager()
    controller = controller or SafetyController()
    return [control_cycle(robot, sensors, controller, proposal(a)) for a in actions]


# ---------------------------------------------------------------- the interface
def test_the_interface_cannot_be_used_on_its_own():
    with pytest.raises(TypeError):
        RobotInterface()


def test_the_virtual_robot_follows_the_interface_and_says_it_is_simulated():
    robot = make()
    assert isinstance(robot, RobotInterface)
    assert robot.is_simulated is True


def test_the_start_pose_must_be_free():
    with pytest.raises(ValueError):
        make(start=Pose(x_cm=5.0, y_cm=100.0))  # body would poke through the wall
    with pytest.raises(ValueError):
        make(Obstacle(95, 95, 105, 105))  # starts inside an obstacle


# ---------------------------------------------------------------- moving
def test_forward_moves_one_step_along_the_heading():
    robot = make()
    result = robot.execute(verdict(Action.FORWARD))
    assert robot.pose.x_cm == pytest.approx(100 + STEP_CM)
    assert robot.pose.y_cm == pytest.approx(100)
    assert result.pose_changed and not result.blocked_by_world


def test_forward_after_a_left_turn_goes_north():
    robot = make(start=Pose(x_cm=100.0, y_cm=100.0, heading_deg=90.0))
    robot.execute(verdict(Action.FORWARD))
    assert robot.pose.x_cm == pytest.approx(100)
    assert robot.pose.y_cm == pytest.approx(100 + STEP_CM)


@pytest.mark.parametrize("action, change", [(Action.TURN_LEFT, 15), (Action.TURN_RIGHT, -15)])
def test_turning_changes_only_the_heading(action, change):
    robot = make(start=Pose(x_cm=100.0, y_cm=100.0, heading_deg=90.0))
    result = robot.execute(verdict(action))
    assert robot.pose.heading_deg == pytest.approx(90 + change)
    assert (robot.pose.x_cm, robot.pose.y_cm) == (100.0, 100.0)
    assert result.pose_changed


def test_turning_right_from_east_wraps_to_345():
    robot = make()
    robot.execute(verdict(Action.TURN_RIGHT))
    assert robot.pose.heading_deg == pytest.approx(345)


def test_stop_changes_nothing():
    robot = make()
    result = robot.execute(verdict(Action.STOP))
    assert robot.pose == START
    assert result.pose_changed is False


def test_a_blocked_verdict_never_moves_the_robot():
    robot = make()
    result = robot.execute(verdict(Action.FORWARD, allowed=False))
    assert robot.pose == START
    assert result.command == Action.STOP


def test_every_command_advances_the_clock_by_one_step():
    robot = make()
    for count in range(1, 6):
        robot.execute(verdict(Action.STOP))
        assert robot.time_s == pytest.approx(count * DT_S)


def test_history_remembers_the_path_and_is_capped():
    robot = make()
    robot.execute(verdict(Action.FORWARD))
    assert list(robot.history)[0] == START and len(robot.history) == 2
    for _ in range(600):
        robot.execute(verdict(Action.TURN_LEFT))
    assert len(robot.history) == 500


def test_speed_is_step_over_time():
    assert make().speed_cm_per_s == pytest.approx(STEP_CM / DT_S)


# ---------------------------------------------------------------- only a SafetyVerdict may command the robot
@pytest.mark.parametrize("bad", [
    proposal(Action.FORWARD), None, "forward", Action.FORWARD, {"final_action": "forward"}, 42,
], ids=["raw ProposedAction", "None", "text", "bare Action", "dict", "number"])
def test_the_robot_refuses_anything_that_is_not_a_safety_verdict(bad):
    robot = make()
    result = robot.execute(bad)
    assert robot.pose == START
    assert robot.rejected_commands == 1
    assert result.pose_changed is False
    assert result.note.startswith("REJECTED")


def test_an_object_that_only_looks_like_a_verdict_is_refused():
    class Lookalike:
        final_action = Action.FORWARD
        allowed = True

    robot = make()
    robot.execute(Lookalike())
    assert robot.pose == START


# ---------------------------------------------------------------- the world is the last line
def test_the_world_refuses_a_move_that_would_touch_a_wall_even_if_approved():
    robot = make(start=Pose(x_cm=188.0, y_cm=100.0))
    result = robot.execute(verdict(Action.FORWARD))  # a hand-made approval, as if the controller had been wrong
    assert result.blocked_by_world and result.pose_changed is False
    assert robot.pose.x_cm == pytest.approx(188.0)
    assert robot.collisions == 1


# ---------------------------------------------------------------- the simulated sensor
def test_the_sensor_reads_from_the_front_edge_of_the_body():
    value, timestamp = make().sense_front()
    assert value == pytest.approx(90.0)  # 100 to the wall minus the 10 cm radius
    assert timestamp == 0.0


def test_no_echo_within_range_gives_none_not_a_big_number():
    value, _ = make(sensor_max_range_cm=50.0).sense_front()
    assert value is None


def test_each_fault_produces_its_bad_reading():
    robot = make()
    robot.fault = SensorFault.DROPOUT
    assert robot.sense_front()[0] is None
    robot.fault = SensorFault.NAN
    assert math.isnan(robot.sense_front()[0])
    robot.fault = SensorFault.OUT_OF_RANGE
    assert robot.sense_front()[0] == 999.0


def test_a_frozen_sensor_repeats_its_old_value_with_its_old_timestamp():
    robot = make()
    good = robot.sense_front()
    robot.execute(verdict(Action.FORWARD))
    robot.fault = SensorFault.FROZEN
    assert robot.sense_front() == good


def test_a_frozen_sensor_with_no_earlier_reading_gives_none():
    robot = make()
    robot.fault = SensorFault.FROZEN
    assert robot.sense_front()[0] is None


# ---------------------------------------------------------------- the full loop with the real safety controller
def test_the_robot_is_stopped_forty_centimetres_from_the_wall():
    robot = make()
    cycles = loop(robot, [Action.FORWARD] * 30)
    assert robot.pose.x_cm == pytest.approx(150.0)  # front edge 160, wall at 200
    assert robot.collisions == 0
    sample, final_verdict, _ = cycles[-1]
    assert final_verdict.allowed is False and final_verdict.rule == "S4_TOO_CLOSE"
    assert sample.distance_cm == pytest.approx(40.0)


def test_the_robot_can_turn_away_from_a_wall_and_drive_on():
    robot = make()
    loop(robot, [Action.FORWARD] * 30)
    loop(robot, [Action.TURN_LEFT] * 6 + [Action.FORWARD] * 3)
    assert robot.pose.heading_deg == pytest.approx(90)
    assert robot.pose.y_cm == pytest.approx(115)


def test_a_dropped_sensor_means_the_robot_never_moves():
    robot = make()
    robot.fault = SensorFault.DROPOUT
    cycles = loop(robot, [Action.FORWARD] * 5)
    assert robot.pose == START
    assert {v.rule for _, v, _ in cycles} == {"S3_SENSOR_MISSING"}


@pytest.mark.parametrize("fault, rule", [(SensorFault.NAN, "S3_SENSOR_INVALID"), (SensorFault.OUT_OF_RANGE, "S3_SENSOR_INVALID")])
def test_bad_readings_mean_the_robot_never_moves(fault, rule):
    robot = make()
    robot.fault = fault
    cycles = loop(robot, [Action.FORWARD] * 3)
    assert robot.pose == START
    assert {v.rule for _, v, _ in cycles} == {rule}


def test_a_frozen_sensor_ends_in_stale_and_the_robot_stops_without_a_collision():
    robot = make(start=Pose(x_cm=149.9, y_cm=100.0))  # front distance 40.1 cm: only just allowed to move
    loop(robot, [Action.FORWARD])
    robot.fault = SensorFault.FROZEN
    cycles = loop(robot, [Action.FORWARD] * 12)
    assert cycles[-1][1].rule == "S3_SENSOR_STALE"
    assert robot.collisions == 0
    assert robot.pose.x_cm < 200 - 10  # the body never touched the wall


def test_the_stale_window_times_the_speed_is_less_than_the_forward_limit():
    """If this ever fails, a frozen sensor could let the robot drive into something."""
    limits = SafetyLimits()
    robot = make()
    assert limits.max_age_s * robot.speed_cm_per_s < limits.min_forward_cm


def test_the_emergency_stop_latch_blocks_movement_in_the_loop():
    robot = make()
    controller = SafetyController()
    controller.trigger_emergency_stop("test")
    cycles = loop(robot, [Action.FORWARD] * 3, controller=controller)
    assert robot.pose == START
    assert {v.rule for _, v, _ in cycles} == {"S2_EMERGENCY_STOP"}


def test_in_an_empty_arena_no_pattern_of_proposals_causes_a_collision():
    robot = make()
    pattern = [Action.FORWARD, Action.FORWARD, Action.TURN_LEFT, Action.FORWARD, Action.TURN_RIGHT, Action.TURN_LEFT,
               Action.FORWARD, Action.STOP, Action.TURN_LEFT, Action.TURN_LEFT]
    loop(robot, pattern * 60)
    assert robot.collisions == 0


def test_KNOWN_LIMIT_a_one_line_sensor_misses_an_obstacle_beside_the_line():
    """The controller approves forward (it sees only the far wall) but the body would clip the obstacle.

    This is why detection or a single distance line is not reliable collision avoidance (safety rule 8).
    """
    robot = make(Obstacle(150.0, 108.0, 170.0, 130.0))
    cycles = loop(robot, [Action.FORWARD] * 9)
    assert all(v.allowed for _, v, _ in cycles)  # the safety controller approved every step
    assert robot.collisions == 1  # the world refused the last one
    assert robot.pose.x_cm == pytest.approx(140.0)


# ---------------------------------------------------------------- the demo map
def test_the_text_map_shows_the_robot_and_the_obstacle():
    robot = make(Obstacle(150.0, 108.0, 170.0, 130.0))
    picture = render_ascii(robot.environment, robot)
    assert picture.count(">") == 1 and "#" in picture
    lines = picture.splitlines()
    assert len(lines) == 22 and all(len(line) == 42 for line in lines)


# ---------------------------------------------------------------- shapes
def test_a_step_result_needs_a_note_and_cannot_be_changed():
    result = make().execute(verdict(Action.STOP))
    assert isinstance(result, StepResult)
    with pytest.raises(Exception):
        result.note = "changed"
    with pytest.raises(ValueError):
        StepResult(command=Action.STOP, pose_changed=False, pose=START, time_s=0.0, note="")


# ---------------------------------------------------------------- architecture (safety rules 2, 5, 6)
def _import_lines(path):
    source = Path(path).read_text(encoding="utf-8")
    return [line.strip() for line in source.splitlines() if line.strip().startswith(("import ", "from "))]


@pytest.mark.parametrize("module", [robot_file, interface_module, robot_module], ids=["virtual_robot", "robot_interface", "models.robot"])
def test_the_robot_side_never_imports_the_agent_or_vision_code(module):
    for line in _import_lines(module.__file__):
        assert "agent" not in line and "vision" not in line, (module.__name__, line)


@pytest.mark.parametrize("module", [robot_file, interface_module], ids=["virtual_robot", "robot_interface"])
def test_the_robot_cannot_approve_its_own_moves(module):
    """The robot never imports the safety controller or the sensor manager, not even inside a function."""
    for line in _import_lines(module.__file__):
        assert "safety_controller" not in line and "sensor_manager" not in line, (module.__name__, line)