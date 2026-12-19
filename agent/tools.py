"""Tools the agent can use to look at one scene summary.
 
A tool is a small function: it takes a SceneSummary and returns a plain dict.
Tools only READ information. They never move anything and never talk to motors.
Every tool is deterministic: the same summary always gives the same answer.
"""
 
from typing import Any
 
from models.schemas import Motion, SceneSummary, Zone
 
 
def check_scene_valid(summary: SceneSummary) -> dict[str, Any]:
    """Is the scene data trustworthy at all?"""
    return {"valid": summary.valid, "reason": summary.reason}
 
 
def count_objects(summary: SceneSummary) -> dict[str, Any]:
    """How many objects are tracked, in total and per label."""
    return {"count": summary.object_count, "by_label": summary.count_by_label()}
 
 
def zone_occupancy(summary: SceneSummary) -> dict[str, Any]:
    """How many objects are in each third of the picture."""
    return {zone.value: len(summary.in_zone(zone)) for zone in Zone}
 
 
def largest_in_picture(summary: SceneSummary) -> dict[str, Any]:
    """The object covering the biggest share of the picture.
 
    Biggest in the picture is NOT the same as closest: a large far-away object
    and a small close object can look the same size.
    """
    if not summary.objects:
        return {"found": False}
    biggest = max(summary.objects, key=lambda obj: obj.frame_fraction)
    return {
        "found": True,
        "track_id": biggest.track_id,
        "label": biggest.label,
        "zone": biggest.zone.value,
        "frame_fraction": biggest.frame_fraction,
    }
 
 
def moving_objects(summary: SceneSummary) -> dict[str, Any]:
    """Objects that are clearly moving, and how many have an unknown motion."""
    moving = [
        {"track_id": obj.track_id, "label": obj.label, "motion": obj.motion.value}
        for obj in summary.objects
        if obj.motion not in (Motion.STILL, Motion.UNKNOWN)
    ]
    unknown = sum(1 for obj in summary.objects if obj.motion == Motion.UNKNOWN)
    return {"moving": moving, "unknown_motion_count": unknown}