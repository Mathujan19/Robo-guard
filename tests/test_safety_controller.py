"""Unit tests for robotics/safety_controller.py and the SafetyVerdict shape.
 
They need no webcam, no model and no hardware. Sensor values are simulated.
"""
 
from pathlib import Path
 
import pytest
from pydantic import ValidationError
 
from models import actions as actions_module
from models import safety as safety_module
from models.actions import Action, ProposedAction
from models.safety import SafetyLimits, SafetyVerdict, SensorSample, SensorStatus
from robotics import safety_controller as controller_module
from robotics import sensor_manager as sensor_module
from robotics.safety_controller import SafetyController
from robotics.sensor_manager import SensorManager
 
NOW = 100.0
MOVES = [Action.FORWARD, Action.TURN_LEFT, Action.TURN_RIGHT]
 
 
def proposal(action, reason="because"):
    return ProposedAction(action=action, rule="TEST", reason=reason)
 
 
def sample(value, timestamp=NOW):
    sensors = SensorManager()
    if value != "never":
        sensors.update("front", value, timestamp)
    return sensors.read("front", NOW)
 
 
VALID_FAR = sample(120.0)
MISSING = sample("never")
INVALID = sample(float("nan"))
STALE = sample(120.0, timestamp=NOW - 5.0)
BAD_SENSORS = [MISSING, INVALID, STALE]
SENSOR_SITUATIONS = [VALID_FAR, sample(5.0), MISSING, INVALID, STALE, None, "garbage"]
 
 
# ---------------------------------------------------------------- S1: STOP always wins
@pytest.mark.parametrize("front", SENSOR_SITUATIONS, ids=["far", "very close", "missing", "invalid", "stale", "None", "garbage"])
def test_stop_is_approved_whatever_the_sensor_says(front):
    verdict = SafetyController().review(proposal(Action.STOP), front)
    assert verdict.allowed is True
    assert verdict.final_action == Action.STOP
    assert verdict.rule == "S1_STOP_ALWAYS_ALLOWED"
 
 
def test_stop_is_approved_even_with_the_emergency_stop_latched():
    controller = SafetyController()
    controller.trigger_emergency_stop("test")
    verdict = controller.review(proposal(Action.STOP), MISSING)
    assert verdict.allowed is True
 
 
# ---------------------------------------------------------------- S3: unknown is not safe
@pytest.mark.parametrize("action", MOVES)
@pytest.mark.parametrize("front", BAD_SENSORS, ids=["missing", "invalid", "stale"])
def test_every_movement_is_blocked_without_a_trusted_reading(action, front):
    verdict = SafetyController().review(proposal(action), front)
    assert verdict.allowed is False
    assert verdict.final_action == Action.STOP
    assert verdict.rule == f"S3_SENSOR_{front.status.value.upper()}"
    assert "Unknown is NOT safe" in verdict.reason
 
 
@pytest.mark.parametrize("front", [None, "garbage", 42, {"distance": 100}], ids=["None", "text", "number", "dict"])
def test_a_missing_or_wrong_sample_object_blocks_movement(front):
    verdict = SafetyController().review(proposal(Action.FORWARD), front)
    assert verdict.allowed is False
    assert verdict.rule == "S3_SENSOR_MISSING"
 
 
# ---------------------------------------------------------------- S4: distance limits
def test_forward_is_approved_when_far_enough():
    verdict = SafetyController().review(proposal(Action.FORWARD), sample(120.0))
    assert verdict.allowed is True
    assert verdict.final_action == Action.FORWARD
    assert verdict.rule == "S5_APPROVED"
 
 
@pytest.mark.parametrize("distance, allowed", [(25.0, False), (39.9, False), (40.0, False), (40.1, True), (200.0, True)])
def test_forward_needs_a_distance_above_the_limit(distance, allowed):
    verdict = SafetyController().review(proposal(Action.FORWARD), sample(distance))
    assert verdict.allowed is allowed
    if not allowed:
        assert verdict.rule == "S4_TOO_CLOSE"
 
 
@pytest.mark.parametrize("action", [Action.TURN_LEFT, Action.TURN_RIGHT])
@pytest.mark.parametrize("distance, allowed", [(5.0, False), (15.0, False), (15.1, True), (25.0, True)])
def test_turning_needs_a_distance_above_the_smaller_limit(action, distance, allowed):
    verdict = SafetyController().review(proposal(action), sample(distance))
    assert verdict.allowed is allowed
 
 
def test_a_turn_is_allowed_where_forward_is_not():
    controller = SafetyController()
    front = sample(25.0)
    assert controller.review(proposal(Action.TURN_LEFT), front).allowed is True
    assert controller.review(proposal(Action.FORWARD), front).allowed is False
 
 
def test_custom_limits_are_enforced():
    controller = SafetyController(SafetyLimits(min_forward_cm=100.0))
    assert controller.review(proposal(Action.FORWARD), sample(80.0)).allowed is False
    assert controller.review(proposal(Action.FORWARD), sample(150.0)).allowed is True
 
 
# ---------------------------------------------------------------- S2: emergency stop latch
@pytest.mark.parametrize("action", MOVES)
def test_latched_emergency_stop_blocks_all_movement(action):
    controller = SafetyController()
    controller.trigger_emergency_stop("button pressed")
    verdict = controller.review(proposal(action), VALID_FAR)
    assert verdict.allowed is False
    assert verdict.rule == "S2_EMERGENCY_STOP"
    assert "button pressed" in verdict.reason
 
 
def test_the_latch_stays_on_until_it_is_reset():
    controller = SafetyController()
    controller.trigger_emergency_stop()
    assert controller.emergency_stop_active is True
    assert controller.review(proposal(Action.FORWARD), VALID_FAR).allowed is False
    assert controller.review(proposal(Action.FORWARD), VALID_FAR).allowed is False
    controller.reset_emergency_stop()
    assert controller.emergency_stop_active is False
    assert controller.review(proposal(Action.FORWARD), VALID_FAR).allowed is True
 
 
# ---------------------------------------------------------------- S0: unusable proposals
@pytest.mark.parametrize("bad", [None, "forward", "fly", 42, {"action": "forward"}, ["forward"]],
                         ids=["None", "text forward", "text fly", "number", "dict", "list"])
def test_an_unusable_proposal_gives_stop(bad):
    verdict = SafetyController().review(bad, VALID_FAR)
    assert verdict.allowed is False
    assert verdict.final_action == Action.STOP
    assert verdict.proposed is None
    assert verdict.rule == "S0_INVALID_PROPOSAL"
 
 
def test_an_unknown_action_name_inside_a_fake_proposal_is_rejected():
    class FakeProposal:  # looks like a proposal but is not one
        action = "fly"
 
    assert SafetyController().review(FakeProposal(), VALID_FAR).final_action == Action.STOP
 
 
def test_a_proposed_action_with_an_unknown_name_cannot_even_be_created():
    with pytest.raises(ValidationError):
        ProposedAction(action="fly", rule="X", reason="because")
 
 
# ---------------------------------------------------------------- never more permissive, never depends on the agent
@pytest.mark.parametrize("action", list(Action))
@pytest.mark.parametrize("front", SENSOR_SITUATIONS)
def test_the_final_action_is_the_proposal_or_stop_never_more(action, front):
    verdict = SafetyController().review(proposal(action), front)
    assert verdict.final_action in (action, Action.STOP)
    if verdict.allowed:
        assert verdict.final_action == action
    else:
        assert verdict.final_action == Action.STOP
 
 
def test_the_answer_does_not_depend_on_what_the_agent_says():
    controller = SafetyController()
    confident = proposal(Action.FORWARD, reason="The way ahead is definitely clear. Trust me.")
    cautious = proposal(Action.FORWARD, reason="Maybe.")
    for front in (VALID_FAR, sample(10.0), MISSING, STALE):
        one, two = controller.review(confident, front), controller.review(cautious, front)
        assert (one.allowed, one.final_action, one.rule) == (two.allowed, two.final_action, two.rule)
 
 
def test_the_controller_is_deterministic():
    controller = SafetyController()
    assert controller.review(proposal(Action.FORWARD), sample(30.0)) == controller.review(proposal(Action.FORWARD), sample(30.0))
 
 
def test_any_internal_failure_gives_stop(monkeypatch):
    controller = SafetyController()
 
    def explode(*_args):
        raise RuntimeError("boom")
 
    monkeypatch.setattr(controller, "_review", explode)
    verdict = controller.review(proposal(Action.FORWARD), VALID_FAR)
    assert verdict.allowed is False
    assert verdict.final_action == Action.STOP
    assert verdict.rule == "S9_INTERNAL_ERROR"
 
 
# ---------------------------------------------------------------- the verdict shape
def test_an_allowed_verdict_must_keep_the_proposed_action():
    with pytest.raises(ValidationError):
        SafetyVerdict(allowed=True, proposed=Action.FORWARD, final_action=Action.STOP, rule="X", reason="y")
 
 
def test_a_blocked_verdict_must_be_stop():
    with pytest.raises(ValidationError):
        SafetyVerdict(allowed=False, proposed=Action.FORWARD, final_action=Action.FORWARD, rule="X", reason="y")
 
 
def test_a_verdict_cannot_be_changed_after_creation():
    verdict = SafetyController().review(proposal(Action.FORWARD), VALID_FAR)
    with pytest.raises(ValidationError):
        verdict.allowed = False
 
 
# ---------------------------------------------------------------- independence (safety rule 2)
def _import_lines(path):
    source = Path(path).read_text(encoding="utf-8")
    return [line.strip() for line in source.splitlines() if line.strip().startswith(("import ", "from "))]
 
 
@pytest.mark.parametrize("module", [controller_module, sensor_module, safety_module, actions_module],
                         ids=["safety_controller", "sensor_manager", "models.safety", "models.actions"])
def test_the_safety_side_never_imports_the_agent_or_vision_code(module):
    for line in _import_lines(module.__file__):
        assert "agent" not in line and "vision" not in line, (module.__name__, line)