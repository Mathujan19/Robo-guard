"""Unit tests for the Day 5 decision engine and the action vocabulary.
 
They need no webcam and no model file.
"""
 
from pathlib import Path
 
import pytest
from pydantic import ValidationError
 
from agent import decision_engine
from agent.agent import AgentReport, RoboGuardAgent
from agent.decision_engine import decide, format_decision
from models import actions as actions_module
from models.actions import Action, ProposedAction
from models.schemas import Motion, SceneObject, SceneSummary, Zone
 
 
def obj(track_id, zone, x, label="person", motion=Motion.STILL, fraction=0.05):
    return SceneObject(
        track_id=track_id, label=label, confidence=0.9, zone=zone,
        motion=motion, center_x=x, center_y=0.5, frame_fraction=fraction,
    )
 
 
def scene(*objects):
    return SceneSummary(valid=True, frame_width=640, frame_height=480, objects=objects)
 
 
INVALID_SCENE = SceneSummary(valid=False, reason="invalid frame size 0x0", frame_width=0, frame_height=0)
 
 
def decide_for(summary):
    """Run the real agent first, as the webcam program does."""
    return decide(summary, RoboGuardAgent().observe(summary))
 
 
# ---------------------------------------------------------------- table: scene -> action
CASES = [
    # (id, scene, expected action, expected rule)
    ("empty scene", scene(), Action.FORWARD, "R5_CENTRE_CLEAR"),
    ("still object on the left", scene(obj(1, Zone.LEFT, 0.15)), Action.FORWARD, "R5_CENTRE_CLEAR"),
    ("still object on the right", scene(obj(1, Zone.RIGHT, 0.85)), Action.FORWARD, "R5_CENTRE_CLEAR"),
    ("huge object on the left is not danger by size alone",
     scene(obj(1, Zone.LEFT, 0.15, fraction=0.9)), Action.FORWARD, "R5_CENTRE_CLEAR"),
    ("object in the centre, right of middle", scene(obj(1, Zone.CENTRE, 0.6)), Action.TURN_LEFT, "R2_TURN_AROUND"),
    ("object in the centre, left of middle", scene(obj(1, Zone.CENTRE, 0.4)), Action.TURN_RIGHT, "R2_TURN_AROUND"),
    ("exactly in the middle turns left", scene(obj(1, Zone.CENTRE, 0.5)), Action.TURN_LEFT, "R2_TURN_AROUND"),
    ("preferred side taken, other side free",
     scene(obj(1, Zone.CENTRE, 0.6), obj(2, Zone.LEFT, 0.1)), Action.TURN_RIGHT, "R2_TURN_AROUND"),
    ("preferred side taken, other side free (mirror)",
     scene(obj(1, Zone.CENTRE, 0.4), obj(2, Zone.RIGHT, 0.9)), Action.TURN_LEFT, "R2_TURN_AROUND"),
    ("centre and both sides occupied",
     scene(obj(1, Zone.CENTRE, 0.5), obj(2, Zone.LEFT, 0.1), obj(3, Zone.RIGHT, 0.9)), Action.STOP, "R3_BLOCKED"),
    ("left object walking toward the centre",
     scene(obj(1, Zone.LEFT, 0.25, motion=Motion.RIGHT)), Action.STOP, "R4_APPROACHING"),
    ("right object walking toward the centre",
     scene(obj(1, Zone.RIGHT, 0.75, motion=Motion.LEFT)), Action.STOP, "R4_APPROACHING"),
    ("left object walking away from the centre",
     scene(obj(1, Zone.LEFT, 0.25, motion=Motion.LEFT)), Action.FORWARD, "R5_CENTRE_CLEAR"),
    ("unknown motion is not treated as approaching",
     scene(obj(1, Zone.LEFT, 0.25, motion=Motion.UNKNOWN)), Action.FORWARD, "R5_CENTRE_CLEAR"),
    ("invalid scene", INVALID_SCENE, Action.STOP, "R1_INVALID_INPUT"),
]
 
 
@pytest.mark.parametrize("summary, action, rule", [case[1:] for case in CASES], ids=[case[0] for case in CASES])
def test_scene_to_action_table(summary, action, rule):
    decision = decide_for(summary)
    assert (decision.action, decision.rule) == (action, rule)
 
 
# ---------------------------------------------------------------- STOP priority and bad input
def test_invalid_report_stops_even_when_the_scene_looks_fine():
    decision = decide(scene(), AgentReport(valid=False))
    assert decision.action == Action.STOP
    assert decision.rule == "R1_INVALID_INPUT"
 
 
def test_invalid_scene_stops_even_when_the_report_says_valid():
    decision = decide(INVALID_SCENE, AgentReport(valid=True))
    assert decision.action == Action.STOP
 
 
def test_invalid_input_beats_every_other_rule():
    for summary in (INVALID_SCENE,):
        for report_valid in (True, False):
            assert decide(summary, AgentReport(valid=report_valid)).action == Action.STOP
 
 
def test_forward_reason_says_it_is_only_a_proposal():
    decision = decide_for(scene())
    assert "only a proposal" in decision.reason
 
 
# ---------------------------------------------------------------- details
def test_lowest_track_id_decides_which_way_to_turn():
    summary = scene(obj(5, Zone.CENTRE, 0.4), obj(2, Zone.CENTRE, 0.6))
    assert decide_for(summary).action == Action.TURN_LEFT  # object #2 sits right of the middle
 
 
def test_reason_names_the_blocking_object():
    decision = decide_for(scene(obj(7, Zone.CENTRE, 0.6, label="cup")))
    assert "cup #7" in decision.reason
 
 
def test_decision_is_deterministic():
    summary = scene(obj(1, Zone.CENTRE, 0.6), obj(2, Zone.LEFT, 0.1))
    assert decide_for(summary) == decide_for(summary)
 
 
def test_every_decision_has_a_reason_and_a_rule():
    for _title, summary, _action, _rule in CASES:
        decision = decide_for(summary)
        assert decision.reason and decision.rule
 
 
def test_format_decision_shows_action_rule_and_reason():
    text = format_decision(decide_for(INVALID_SCENE))
    assert "STOP" in text and "R1_INVALID_INPUT" in text and "Unknown is NOT safe" in text
 
 
# ---------------------------------------------------------------- the action schema
def test_proposed_action_rejects_an_empty_reason():
    with pytest.raises(ValidationError):
        ProposedAction(action=Action.STOP, rule="R1", reason="")
 
 
def test_proposed_action_rejects_an_unknown_action():
    with pytest.raises(ValidationError):
        ProposedAction(action="fly", rule="R1", reason="because")
 
 
def test_proposed_action_cannot_be_changed_after_creation():
    decision = decide_for(scene())
    with pytest.raises(ValidationError):
        decision.action = Action.STOP
 
 
def test_the_only_actions_that_exist():
    assert {action.value for action in Action} == {"forward", "turn_left", "turn_right", "stop"}
 
 
# ---------------------------------------------------------------- architecture rules
def _import_lines(path):
    source = Path(path).read_text(encoding="utf-8")
    return [line.strip() for line in source.splitlines() if line.strip().startswith(("import ", "from "))]
 
 
def test_decision_engine_never_imports_the_robotics_package():
    for line in _import_lines(decision_engine.__file__):
        assert "robotics" not in line, line
 
 
def test_action_vocabulary_does_not_depend_on_the_agent_or_robotics():
    """The safety controller will import models/actions.py, so it must stay independent."""
    for line in _import_lines(actions_module.__file__):
        assert "agent" not in line and "robotics" not in line, line