"""Shared data shapes (Pydantic models) that RoboGuard AI modules pass to each other.

Pydantic checks the values when an object is created, so bad data (for example a
confidence of 1.5) is rejected immediately instead of travelling through the system.
"""

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field


class Zone(StrEnum):
    """Which third of the camera picture an object is in (as seen in the image)."""

    LEFT = "left"
    CENTRE = "centre"
    RIGHT = "right"


class Motion(StrEnum):
    """Which way an object moved recently, as seen in the image."""

    UNKNOWN = "unknown"  # not enough history yet. This is NOT the same as still.
    STILL = "still"
    LEFT = "left"
    RIGHT = "right"
    UP = "up"
    DOWN = "down"


class SceneObject(BaseModel):
    """What the rest of the system needs to know about one tracked object."""

    model_config = ConfigDict(frozen=True)  # read-only after creation

    track_id: int = Field(ge=1)
    label: str
    confidence: float = Field(ge=0.0, le=1.0)
    zone: Zone
    motion: Motion
    center_x: float = Field(ge=0.0, le=1.0)  # 0 = left edge, 1 = right edge
    center_y: float = Field(ge=0.0, le=1.0)  # 0 = top edge, 1 = bottom edge
    # Share of the picture the box covers (0 to 1). This is NOT a distance.
    frame_fraction: float = Field(ge=0.0, le=1.0)


class SceneSummary(BaseModel):
    """One frame's worth of scene information.

    An empty list of objects does NOT mean the way ahead is clear: the detector
    can miss things. Always check `valid` first.
    """

    model_config = ConfigDict(frozen=True)

    valid: bool
    reason: str = ""  # why the summary is invalid (empty when valid)
    frame_width: int = Field(ge=0)
    frame_height: int = Field(ge=0)
    objects: tuple[SceneObject, ...] = ()

    @property
    def object_count(self) -> int:
        return len(self.objects)

    def in_zone(self, zone: Zone) -> list[SceneObject]:
        """All objects whose centre is in the given zone."""
        return [obj for obj in self.objects if obj.zone == zone]

    def count_by_label(self) -> dict[str, int]:
        """For example {'person': 2, 'cup': 1}."""
        counts: dict[str, int] = {}
        for obj in self.objects:
            counts[obj.label] = counts.get(obj.label, 0) + 1
        return counts