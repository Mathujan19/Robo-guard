"""Tests for config/settings.py and main.py (the Day 9 integration).

No webcam, no YOLO and no hardware: a scripted fake detector feeds the real tracker, agent,
decision engine, safety controller and virtual robot. Everything is simulated, so nothing here
is physical robot testing.
"""

import json
import random
from dataclasses import FrozenInstanceError
from pathlib import Path

import numpy as np
import pytest

import main as main_module
from config.settings import DEFAULT_SETTINGS, Settings
from main import (
    RULE_NO_FRAME, RULE_PIPELINE_ERROR, DecisionLog, ScriptedDetector, build_pipeline, format_record, run_demo,
)
from models.actions import Action
from models.safety import SafetyVerdict
from robotics.safety_controller import SafetyController
from robotics.virtual_robot import SensorFault
from vision.detection import Detection

ROOT = Path(__file__).resolve().parents[1]
BLANK = np.zeros((480, 640, 3), dtype=np.uint8)
CENTRE_PERSON = [Detection("person", 0.9, (260, 100, 380, 400))]


def make(script, scenario="Empty arena", log=None):
    return build_pipeline(ScriptedDetector(script), scenario, log)


def code_lines(path: str) -> list[str]:
    return [line.strip() for line in (ROOT / path).read_text(encoding="utf-8").splitlines()]


# ================================================================ settings
def test_default_settings_are_valid_and_frozen():
    assert DEFAULT_SETTINGS.imgsz == 320 and DEFAULT_SETTINGS.camera_index == 0
    with pytest.raises(FrozenInstanceError):
        DEFAULT_SETTINGS.imgsz = 640


@pytest.mark.parametrize("bad", [
    {"camera_index": -1}, {"imgsz": 0}, {"imgsz": 300}, {"imgsz": -32}, {"max_camera_failures": 0},
    {"scenario": ""}, {"log_dir": ""},
])
def test_bad_settings_are_refused(bad):
    with pytest.raises(ValueError):
        Settings(**bad)


@pytest.mark.parametrize("size", [320, 416, 640])
def test_multiples_of_32_are_accepted(size):
    assert Settings(imgsz=size).imgsz == size


def test_settings_file_imports_nothing_from_the_project():
    imports = [line for line in code_lines("config/settings.py") if line.startswith(("import ", "from "))]
    assert imports == ["from dataclasses import dataclass"]


# ================================================================ decision log
def test_log_writes_one_json_line_per_row(tmp_path):
    log = DecisionLog(tmp_path / "sub" / "log.jsonl")
    assert log.write({"a": 1}) and log.write({"b": 2})
    lines = (tmp_path / "sub" / "log.jsonl").read_text().splitlines()
    assert [json.loads(line) for line in lines] == [{"a": 1}, {"b": 2}]
    assert log.errors == 0


def test_log_problems_are_counted_and_never_raised(tmp_path):
    blocker = tmp_path / "file.txt"
    blocker.write_text("x")
    log = DecisionLog(blocker / "log.jsonl")  # a folder cannot be created inside a file
    assert log.errors == 1
    assert log.write({"a": 1}) is False
    assert log.errors == 2


def test_log_refuses_values_json_cannot_hold_without_crashing(tmp_path):
    log = DecisionLog(tmp_path / "log.jsonl")
    assert log.write({"bad": object()}) is False
    assert log.errors == 1


# ================================================================ one cycle
def test_empty_picture_proposes_forward_and_the_robot_moves_when_the_controller_approves():
    pipeline = make([[]])
    start = pipeline.session.robot.pose
    record = pipeline.step(BLANK)
    assert record.proposal.action == Action.FORWARD and record.proposal.rule == "R5_CENTRE_CLEAR"
    assert record.verdict.allowed and record.verdict.final_action == Action.FORWARD
    assert pipeline.session.robot.pose.x_cm > start.x_cm
    assert record.error == ""


def test_a_missing_frame_gives_stop_and_the_robot_does_not_move():
    pipeline = make([])
    start = pipeline.session.robot.pose
    record = pipeline.step(None)
    assert record.proposal.action == Action.STOP and record.proposal.rule == RULE_NO_FRAME
    assert record.verdict.final_action == Action.STOP
    assert pipeline.session.robot.pose == start


def test_a_detector_crash_gives_stop_and_is_recorded_not_raised():
    pipeline = make([RuntimeError("model exploded")])
    start = pipeline.session.robot.pose
    record = pipeline.step(BLANK)
    assert record.proposal.action == Action.STOP and record.proposal.rule == RULE_PIPELINE_ERROR
    assert "RuntimeError" in record.error and "model exploded" in record.error
    assert pipeline.errors == 1
    assert pipeline.session.robot.pose == start


def test_a_frame_with_no_shape_gives_stop():
    record = make([[]]).step("not a picture")
    assert record.proposal.action == Action.STOP and record.proposal.rule == RULE_PIPELINE_ERROR


def test_a_person_in_the_centre_leads_to_a_turn_once_the_track_is_trusted():
    pipeline = make([CENTRE_PERSON] * 4)
    actions = [pipeline.step(BLANK).proposal.action for _ in range(4)]
    assert actions[:2] == [Action.FORWARD, Action.FORWARD]  # the tracker needs 3 frames
    assert actions[2] in (Action.TURN_LEFT, Action.TURN_RIGHT)
    assert pipeline.session.robot.pose.heading_deg != 0.0


def test_the_last_tracks_are_available_for_drawing_and_cleared_on_failure():
    pipeline = make([CENTRE_PERSON] * 3 + [RuntimeError("x")])
    for _ in range(3):
        pipeline.step(BLANK)
    assert len(pipeline.last_tracks) == 1
    pipeline.step(BLANK)
    assert pipeline.last_tracks == []


# ================================================================ safety always has the last word
def test_the_controller_blocks_forward_near_the_wall_even_though_the_engine_keeps_proposing_it():
    pipeline = make([[]] * 40)
    records = [pipeline.step(BLANK) for _ in range(40)]
    assert all(r.proposal.action == Action.FORWARD for r in records)
    blocked = [r for r in records if not r.verdict.allowed]
    assert blocked and all(r.verdict.rule == "S4_TOO_CLOSE" for r in blocked)
    assert pipeline.blocked == len(blocked)
    assert pipeline.session.robot.collisions == 0
    assert pipeline.session.robot.pose.x_cm <= 200 - 10 - 40  # never closer than the limit


def test_a_sensor_dropout_blocks_forward():
    pipeline = make([[]] * 3)
    pipeline.session.set_fault(SensorFault.DROPOUT)
    record = pipeline.step(BLANK)
    assert not record.verdict.allowed and record.verdict.rule == "S3_SENSOR_MISSING"
    assert record.sample.status.value == "missing"


def test_the_emergency_stop_latch_blocks_everything_but_stop():
    pipeline = make([[]] * 3)
    pipeline.session.trigger_emergency_stop("test")
    first = pipeline.step(BLANK)
    assert not first.verdict.allowed and first.verdict.rule == "S2_EMERGENCY_STOP"
    pipeline.session.reset_emergency_stop()
    assert pipeline.step(BLANK).verdict.allowed


def test_an_error_inside_the_safety_stage_latches_the_emergency_stop_and_moves_nothing(monkeypatch):
    pipeline = make([[]] * 3)
    start = pipeline.session.robot.pose

    def broken(*_args, **_kwargs):
        raise RuntimeError("controller bug")

    monkeypatch.setattr(pipeline.session.controller, "review", broken)
    record = pipeline.step(BLANK)
    assert record.verdict is None and "safety stage" in record.error
    assert pipeline.session.emergency_stop_active
    assert pipeline.session.robot.pose == start
    assert "SAFETY ERROR" in format_record(record)
    monkeypatch.undo()
    assert pipeline.step(BLANK).verdict.rule == "S2_EMERGENCY_STOP"  # still latched until a person resets it


# ================================================================ every path passes review()
class SpyController(SafetyController):
    def __init__(self):
        super().__init__()
        self.reviewed = []

    def review(self, proposal, front):
        verdict = super().review(proposal, front)
        self.reviewed.append((proposal, verdict))
        return verdict


def spy_pipeline(script, scenario="Empty arena"):
    pipeline = make(script, scenario)
    spy = SpyController()
    pipeline.session.controller = spy
    executed = []
    real_execute = pipeline.session.robot.execute

    def recording_execute(verdict):
        executed.append(verdict)
        return real_execute(verdict)

    pipeline.session.robot.execute = recording_execute
    return pipeline, spy, executed


def test_every_cycle_is_reviewed_once_and_the_robot_only_receives_those_verdicts():
    rng = random.Random(7)
    kinds = ["clear", "person", "none", "crash", "garbage"]
    script, frames = [], []
    for _ in range(200):
        kind = rng.choice(kinds)
        if kind == "none":
            frames.append(None)
        elif kind == "garbage":
            frames.append(object())
        else:
            frames.append(BLANK)
            script.append(CENTRE_PERSON if kind == "person" else RuntimeError("boom") if kind == "crash" else [])
    pipeline, spy, executed = spy_pipeline(script)
    faults = list(SensorFault)
    records = []
    for frame in frames:
        if rng.random() < 0.1:
            pipeline.session.set_fault(rng.choice(faults))
        records.append(pipeline.step(frame))

    assert len(spy.reviewed) == pipeline.cycles == 200
    assert len(executed) == 200
    assert all(isinstance(v, SafetyVerdict) for v in executed)
    assert [v for _p, v in spy.reviewed] == executed  # the robot got exactly what the controller said
    for record in records:
        verdict = record.verdict
        assert verdict.allowed == (verdict.final_action == record.proposal.action)  # never more permissive
        if record.proposal.action == Action.STOP:
            assert verdict.final_action == Action.STOP
    assert pipeline.session.robot.rejected_commands == 0
    assert pipeline.session.robot.collisions == 0


def test_a_stop_final_action_never_moves_the_robot():
    pipeline, _spy, _executed = spy_pipeline([[]] * 60)
    previous = pipeline.session.robot.pose
    for _ in range(60):
        record = pipeline.step(BLANK)
        pose = pipeline.session.robot.pose
        if record.verdict.final_action == Action.STOP:
            assert pose == previous
        previous = pose


# ================================================================ logging inside the pipeline
def test_each_cycle_is_logged_with_proposal_verdict_and_pose(tmp_path):
    log = DecisionLog(tmp_path / "d.jsonl")
    pipeline = make([[], RuntimeError("x")], log=log)
    pipeline.step(BLANK)
    pipeline.step(BLANK)
    pipeline.step(None)
    rows = [json.loads(line) for line in (tmp_path / "d.jsonl").read_text().splitlines()]
    assert [r["cycle"] for r in rows] == [1, 2, 3]
    assert rows[0]["proposed"] == "forward" and rows[0]["allowed"] is True and rows[0]["safety_rule"] == "S5_APPROVED"
    assert rows[1]["proposal_rule"] == RULE_PIPELINE_ERROR and "RuntimeError" in rows[1]["error"]
    assert rows[2]["proposal_rule"] == RULE_NO_FRAME
    assert {"x_cm", "y_cm", "heading_deg", "time_s", "sensor_cm"} <= rows[0].keys()


def test_a_broken_log_does_not_stop_the_robot_loop(tmp_path):
    blocker = tmp_path / "f"
    blocker.write_text("x")
    pipeline = make([[]], log=DecisionLog(blocker / "x.jsonl"))
    assert pipeline.step(BLANK).verdict.allowed
    assert pipeline.log.errors >= 2


# ================================================================ helpers and the demo
def test_scripted_detector_returns_nothing_when_it_runs_out_and_raises_exceptions():
    detector = ScriptedDetector([CENTRE_PERSON, ValueError("bad")])
    assert detector(BLANK) == CENTRE_PERSON
    with pytest.raises(ValueError):
        detector(BLANK)
    assert detector(BLANK) == []


def test_unknown_scenarios_are_refused():
    with pytest.raises(ValueError, match="unknown scenario"):
        build_pipeline(ScriptedDetector([]), "Moon base")


def test_the_demo_runs_end_to_end_and_every_proposal_was_reviewed(tmp_path, capsys):
    pipeline = run_demo(tmp_path / "demo.jsonl")
    out = capsys.readouterr().out
    assert "SIMULATED" in out and "not physical robot testing" in out
    assert pipeline.cycles == 30 and pipeline.errors == 1
    assert pipeline.blocked >= 8 and pipeline.session.robot.collisions == 0
    rows = [json.loads(line) for line in (tmp_path / "demo.jsonl").read_text().splitlines()]
    assert len(rows) == 30
    for row in rows:
        if row["proposed"] == "stop":
            assert row["allowed"] is True and row["final"] == "stop"
        if row["allowed"] is False:
            assert row["safety_rule"] in {"S3_SENSOR_MISSING", "S4_TOO_CLOSE"}
    assert {r["proposal_rule"] for r in rows} >= {"R5_CENTRE_CLEAR", "R2_TURN_AROUND", RULE_NO_FRAME, RULE_PIPELINE_ERROR}


def test_the_command_line_demo_prints_a_summary(monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["main.py", "--demo", "--no-log"])
    main_module.main()
    out = capsys.readouterr().out
    assert "Cycles: 30" in out and "emergency stop latched: False" in out


def test_a_bad_setting_on_the_command_line_ends_with_a_clear_message(monkeypatch):
    monkeypatch.setattr("sys.argv", ["main.py", "--imgsz", "300", "--no-window"])
    with pytest.raises(SystemExit, match="multiple of 32"):
        main_module.main()


# ================================================================ architecture rules
def test_main_never_commands_the_robot_directly():
    text = (ROOT / "main.py").read_text(encoding="utf-8")
    assert ".execute(" not in text  # only control_cycle() may do that, after review()
    assert "control_cycle(" in text


def test_the_agent_and_decision_engine_still_know_nothing_about_main_or_the_robot():
    for path in ("agent/agent.py", "agent/decision_engine.py", "agent/tools.py", "agent/tool_registry.py"):
        imports = [line for line in code_lines(path) if line.startswith(("import ", "from "))]
        assert not any("main" in line.split() or "robotics" in line or "simulation" in line for line in imports), path