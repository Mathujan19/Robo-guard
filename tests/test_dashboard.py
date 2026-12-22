"""Tests for dashboard/interface.py and app.py.

Part 1 tests the plain Python logic (session and picture) with no browser.
Part 2 runs the real Streamlit page headless with Streamlit's own AppTest, still no browser.
Everything is simulated, so nothing here is physical robot testing.
"""

from pathlib import Path

import numpy as np
import pytest

from dashboard import interface as interface_module
from dashboard.interface import (
    BACKGROUND, GRID, MAX_LOG_ROWS, MAX_REPEAT, OBSTACLE, RAY_ALLOWED, RAY_NO_READING, ROBOT, SCENARIOS, START_POSE,
    SimulationSession, draw_world,
)
from models.actions import Action
from robotics.virtual_robot import SensorFault

APP_PATH = Path(__file__).resolve().parents[1] / "app.py"


def pixel(image, session, x_cm, y_cm, px_per_cm=3):
    """The colour at a point given in centimetres (the picture has north up)."""
    return tuple(int(v) for v in image[int(round((session.environment.height_cm - y_cm) * px_per_cm)), int(round(x_cm * px_per_cm))])


# ================================================================ part 1: the session
def test_a_new_session_starts_at_the_start_pose_with_nothing_logged():
    session = SimulationSession()
    assert session.robot.pose == START_POSE
    assert session.log == type(session.log)() and session.last is None
    assert session.emergency_stop_active is False
    assert session.robot.is_simulated is True


def test_a_forward_proposal_moves_the_robot_and_is_logged():
    session = SimulationSession()
    row = session.propose(Action.FORWARD)
    assert session.robot.pose.x_cm == pytest.approx(105.0)
    assert (row.step, row.proposed, row.allowed, row.final, row.rule) == (1, "forward", True, "forward", "S5_APPROVED")
    assert row.front == "90.0 cm"
    assert session.last.verdict.allowed and session.last.sensed_pose == START_POSE


def test_the_dashboard_cannot_make_the_robot_pass_the_safety_controller():
    session = SimulationSession()
    session.propose_many(Action.FORWARD, 30)  # far more than the wall allows
    assert session.robot.pose.x_cm == pytest.approx(150.0)
    assert session.last.verdict.rule == "S4_TOO_CLOSE"
    assert session.robot.collisions == 0


def test_only_an_action_can_be_proposed():
    session = SimulationSession()
    for bad in ("forward", None, 5):
        with pytest.raises(TypeError):
            session.propose(bad)
    assert session.robot.pose == START_POSE


@pytest.mark.parametrize("count", [0, -1, MAX_REPEAT + 1])
def test_repeat_count_is_limited(count):
    with pytest.raises(ValueError):
        SimulationSession().propose_many(Action.FORWARD, count)


def test_repeating_adds_one_row_per_press():
    session = SimulationSession()
    session.propose_many(Action.TURN_LEFT, 10)
    assert len(session.log) == 10 and session.robot.pose.heading_deg == pytest.approx(150)


def test_a_sensor_fault_blocks_movement_and_shows_in_the_log():
    session = SimulationSession()
    session.set_fault(SensorFault.DROPOUT)
    row = session.propose(Action.FORWARD)
    assert (row.allowed, row.final, row.rule, row.front) == (False, "stop", "S3_SENSOR_MISSING", "missing")
    assert session.robot.pose == START_POSE


def test_emergency_stop_blocks_movement_until_reset_and_stop_is_still_allowed():
    session = SimulationSession()
    session.trigger_emergency_stop()
    assert session.emergency_stop_active
    assert session.propose(Action.FORWARD).rule == "S2_EMERGENCY_STOP"
    assert session.propose(Action.STOP).allowed is True
    session.reset_emergency_stop()
    assert session.propose(Action.FORWARD).allowed is True


def test_the_blind_spot_scenario_ends_in_a_world_refusal_that_the_page_can_report():
    session = SimulationSession("Blind-spot box (beside the sensor line)")
    session.propose_many(Action.FORWARD, 9)
    assert session.last.verdict.allowed is True  # the safety controller was satisfied
    assert session.last.result.blocked_by_world is True
    assert session.robot.collisions == 1
    assert session.log[-1].world_blocked is True


def test_the_log_is_capped():
    session = SimulationSession()
    for _ in range(MAX_LOG_ROWS + 20):
        session.propose(Action.TURN_LEFT)
    assert len(session.log) == MAX_LOG_ROWS and session.log[0].step == 21


def test_the_table_shows_the_newest_rows_first():
    session = SimulationSession()
    session.propose_many(Action.TURN_LEFT, 5)
    rows = session.table_rows(limit=3)
    assert [row["Step"] for row in rows] == [5, 4, 3]
    assert rows[0]["Allowed"] == "yes" and set(rows[0]) >= {"Proposed", "Final", "Rule", "Front sensor"}


def test_every_scenario_can_be_started():
    for name in SCENARIOS:
        assert SimulationSession(name).scenario == name


def test_an_unknown_scenario_is_refused():
    with pytest.raises(ValueError):
        SimulationSession("moon base")


# ================================================================ part 1: the picture
def test_the_picture_has_the_expected_shape():
    image = draw_world(SimulationSession())
    assert image.shape == (600, 600, 3) and image.dtype == np.uint8
    assert pixel(image, SimulationSession(), 20, 20) == BACKGROUND


def test_the_picture_shows_the_robot_and_an_obstacle():
    session = SimulationSession("Box straight ahead")
    image = draw_world(session)
    assert pixel(image, session, 95, 100) == ROBOT  # just behind the middle of the robot (it faces east)
    assert pixel(image, session, 160, 100) == OBSTACLE


def test_the_picture_changes_after_a_move():
    session = SimulationSession()
    before = draw_world(session)
    session.propose_many(Action.FORWARD, 3)
    assert not np.array_equal(before, draw_world(session))


def test_the_sensor_line_is_green_when_approved_and_a_stub_when_there_is_no_reading():
    session = SimulationSession()
    session.propose(Action.FORWARD)
    assert pixel(draw_world(session), session, 170, 100) == RAY_ALLOWED

    broken = SimulationSession()
    broken.set_fault(SensorFault.DROPOUT)
    broken.propose(Action.FORWARD)
    image = draw_world(broken)
    assert pixel(image, broken, 118, 100) == RAY_NO_READING
    assert pixel(image, broken, 170, 100) in (BACKGROUND, GRID)  # no line is drawn out to the wall (y=100 is a grid line)


# ================================================================ part 1: architecture
def _source():
    return Path(interface_module.__file__).read_text(encoding="utf-8")


def test_the_dashboard_never_imports_the_agent_or_vision_code_yet():
    for line in _source().splitlines():
        if line.strip().startswith(("import ", "from ")):
            assert "agent" not in line and "vision" not in line, line


def test_the_dashboard_never_calls_the_robot_directly():
    """Moving the robot goes through control_cycle (which asks the safety controller). Never robot.execute here."""
    assert ".execute(" not in _source()


def test_streamlit_is_only_imported_inside_main():
    for line in _source().splitlines():
        if "streamlit" in line and line.strip().startswith(("import ", "from ")):
            assert line.startswith(" "), "a top-level import of streamlit would make every test need it"


# ================================================================ part 2: the real page, headless
@pytest.fixture
def app():
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    test = AppTest.from_file(str(APP_PATH), default_timeout=60)
    test.run()
    return test


def test_the_page_starts_without_errors_and_says_simulated(app):
    assert not app.exception
    assert any("SIMULATED" in warning.value for warning in app.warning)
    assert app.title[0].value.startswith("RoboGuard AI")


def test_pressing_forward_moves_the_simulated_robot(app):
    app.button(key="btn_forward").click().run()
    assert not app.exception
    session = app.session_state["session"]
    assert session.robot.pose.x_cm == pytest.approx(105.0)
    assert any("ALLOWED" in success.value for success in app.success)


def test_the_emergency_stop_button_blocks_the_next_move(app):
    app.button(key="btn_estop").click().run()
    app.button(key="btn_forward").click().run()
    session = app.session_state["session"]
    assert session.robot.pose == START_POSE
    assert session.last.verdict.rule == "S2_EMERGENCY_STOP"
    assert any("BLOCKED" in error.value for error in app.error)


def test_choosing_a_sensor_fault_in_the_sidebar_blocks_movement(app):
    app.selectbox(key="fault").select("dropout").run()
    app.button(key="btn_forward").click().run()
    session = app.session_state["session"]
    assert session.robot.pose == START_POSE
    assert session.last.verdict.rule == "S3_SENSOR_MISSING"


def test_changing_the_world_starts_a_fresh_session(app):
    app.button(key="btn_forward").click().run()
    app.selectbox(key="scenario").select("Two boxes").run()
    session = app.session_state["session"]
    assert session.scenario == "Two boxes" and session.robot.pose == START_POSE and session.last is None


def test_the_restart_button_resets_the_robot(app):
    app.button(key="btn_forward_ten").click().run()
    assert app.session_state["session"].robot.pose.x_cm > 100.0
    app.button(key="btn_restart").click().run()
    assert app.session_state["session"].robot.pose == START_POSE