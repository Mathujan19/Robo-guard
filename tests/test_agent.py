"""Unit tests for the Day 4 agent, its tools and the tool registry.
 
They need no webcam and no model file.
"""
 
from pathlib import Path
 
import pytest
from pydantic import ValidationError
 
from agent import agent as agent_module
from agent import tools
from agent.agent import LARGE_OBJECT_FRACTION, RoboGuardAgent, format_report
from agent.tool_registry import ToolRegistry, default_registry
from models.schemas import Motion, SceneObject, SceneSummary, Zone
 
 
def make_object(track_id=1, label="person", zone=Zone.CENTRE, motion=Motion.STILL, fraction=0.05):
    return SceneObject(
        track_id=track_id, label=label, confidence=0.9, zone=zone,
        motion=motion, center_x=0.5, center_y=0.5, frame_fraction=fraction,
    )
 
 
def make_scene(*objects):
    return SceneSummary(valid=True, frame_width=640, frame_height=480, objects=objects)
 
 
INVALID_SCENE = SceneSummary(valid=False, reason="invalid frame size 0x0", frame_width=0, frame_height=0)
 
 
# ---------------------------------------------------------------- tools
def test_count_objects_tool():
    scene = make_scene(make_object(1), make_object(2), make_object(3, label="cup"))
    assert tools.count_objects(scene) == {"count": 3, "by_label": {"person": 2, "cup": 1}}
 
 
def test_zone_occupancy_tool_lists_every_zone():
    scene = make_scene(make_object(1, zone=Zone.LEFT), make_object(2, zone=Zone.LEFT))
    assert tools.zone_occupancy(scene) == {"left": 2, "centre": 0, "right": 0}
 
 
def test_largest_in_picture_tool():
    scene = make_scene(make_object(1, fraction=0.1), make_object(2, label="cup", fraction=0.3))
    result = tools.largest_in_picture(scene)
    assert result["found"] is True
    assert (result["track_id"], result["label"]) == (2, "cup")
 
 
def test_largest_in_picture_with_no_objects():
    assert tools.largest_in_picture(make_scene()) == {"found": False}
 
 
def test_moving_objects_tool_separates_moving_still_and_unknown():
    scene = make_scene(
        make_object(1, motion=Motion.RIGHT),
        make_object(2, motion=Motion.STILL),
        make_object(3, motion=Motion.UNKNOWN),
    )
    result = tools.moving_objects(scene)
    assert result["moving"] == [{"track_id": 1, "label": "person", "motion": "right"}]
    assert result["unknown_motion_count"] == 1
 
 
# ---------------------------------------------------------------- registry
def test_default_registry_has_all_tools_in_order():
    assert default_registry().names() == [
        "check_scene_valid", "count_objects", "zone_occupancy", "largest_in_picture", "moving_objects",
    ]
 
 
def test_registry_runs_a_tool_by_name():
    result = default_registry().call("count_objects", make_scene(make_object()))
    assert result.ok is True
    assert result.data["count"] == 1
 
 
def test_registry_unknown_tool_is_a_failed_result_not_a_crash():
    result = default_registry().call("fly_to_the_moon", make_scene())
    assert result.ok is False
    assert "unknown tool" in result.error
 
 
def test_registry_crashing_tool_is_a_failed_result_not_a_crash():
    def broken(summary):
        raise ValueError("boom")
 
    registry = ToolRegistry()
    registry.register("broken", broken)
    result = registry.call("broken", make_scene())
    assert result.ok is False
    assert "boom" in result.error
 
 
def test_registry_rejects_duplicate_names():
    registry = default_registry()
    with pytest.raises(ValueError):
        registry.register("count_objects", tools.count_objects)
 
 
# ---------------------------------------------------------------- agent
def test_agent_empty_scene_does_not_claim_the_way_is_clear():
    report = RoboGuardAgent().observe(make_scene())
    assert report.valid is True
    assert any("does NOT mean the way ahead is clear" in text for text in report.observations)
 
 
def test_agent_invalid_scene_gives_an_invalid_report_and_stops():
    report = RoboGuardAgent().observe(INVALID_SCENE)
    assert report.valid is False
    assert report.attention_required is True
    assert "Unknown is NOT safe" in report.alerts[0]
    assert report.tools_used == ("check_scene_valid",)  # nothing else was run
 
 
def test_agent_alerts_for_an_object_in_the_centre():
    report = RoboGuardAgent().observe(make_scene(make_object(zone=Zone.CENTRE)))
    assert report.attention_required is True
    assert any("centre" in text for text in report.alerts)
 
 
def test_agent_no_alert_for_a_small_still_object_on_the_side():
    scene = make_scene(make_object(zone=Zone.RIGHT, motion=Motion.STILL, fraction=0.02))
    report = RoboGuardAgent().observe(scene)
    assert report.alerts == ()
    assert report.attention_required is False
 
 
def test_agent_alerts_for_a_large_object_and_says_it_is_not_distance():
    scene = make_scene(make_object(zone=Zone.LEFT, fraction=LARGE_OBJECT_FRACTION))
    report = RoboGuardAgent().observe(scene)
    large = [text for text in report.alerts if text.startswith("Large object")]
    assert len(large) == 1
    assert "NOT distance" in large[0]
 
 
def test_agent_alerts_for_unknown_motion():
    scene = make_scene(make_object(zone=Zone.LEFT, motion=Motion.UNKNOWN))
    report = RoboGuardAgent().observe(scene)
    assert any("Motion unknown" in text for text in report.alerts)
 
 
def test_agent_reports_moving_objects():
    scene = make_scene(make_object(zone=Zone.LEFT, motion=Motion.RIGHT))
    report = RoboGuardAgent().observe(scene)
    assert any(text.startswith("Moving: person #1 (right)") for text in report.observations)
 
 
def test_agent_is_deterministic():
    scene = make_scene(make_object(1, zone=Zone.CENTRE, fraction=0.4), make_object(2, label="cup", zone=Zone.LEFT))
    agent = RoboGuardAgent()
    assert agent.observe(scene) == agent.observe(scene)
    assert agent.observe(scene) == RoboGuardAgent().observe(scene)
 
 
def test_agent_reports_a_failed_tool_and_marks_report_invalid():
    def broken(summary):
        raise RuntimeError("sensor fault")
 
    registry = default_registry()
    registry._tools["zone_occupancy"] = broken  # replace one tool with a broken one
    report = RoboGuardAgent(registry).observe(make_scene(make_object()))
    assert report.valid is False
    assert any("Tool 'zone_occupancy' failed" in text for text in report.alerts)
 
 
def test_agent_with_a_missing_tool_reports_it():
    registry = ToolRegistry()
    registry.register("check_scene_valid", tools.check_scene_valid)  # all the others are missing
    report = RoboGuardAgent(registry).observe(make_scene())
    assert report.valid is False
    assert any("unknown tool" in text for text in report.alerts)
 
 
def test_report_cannot_be_changed_after_creation():
    report = RoboGuardAgent().observe(make_scene())
    with pytest.raises(ValidationError):
        report.valid = False
 
 
def test_format_report_shows_alerts():
    text = format_report(RoboGuardAgent().observe(INVALID_SCENE))
    assert "valid=False" in text
    assert "ALERT:" in text
 
 
# ---------------------------------------------------------------- architecture rule
def test_agent_code_never_imports_the_robotics_package():
    """Safety rule: the agent must not be able to reach motors or the safety controller."""
    for name in ("agent.py", "tools.py", "tool_registry.py"):
        source = (Path(agent_module.__file__).parent / name).read_text(encoding="utf-8")
        for line in source.splitlines():
            stripped = line.strip()
            assert not stripped.startswith(("import robotics", "from robotics")), (name, stripped)