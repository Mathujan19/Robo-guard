"""Shared shapes for the robot side: where the robot is, and what happened when it was commanded.

This file imports only from models/actions.py. It must never import from agent/ or vision/.
Positions are in centimetres. Heading is in degrees: 0 = east (+x), 90 = north (+y),
and turning LEFT adds to the heading (counter-clockwise, like a maths graph).
"""

from pydantic import BaseModel, ConfigDict, Field, field_validator

from models.actions import Action


class Pose(BaseModel):
    """Where the robot is and which way it faces. Read-only after creation."""

    model_config = ConfigDict(frozen=True)

    x_cm: float = Field(allow_inf_nan=False)
    y_cm: float = Field(allow_inf_nan=False)
    heading_deg: float = Field(default=0.0, allow_inf_nan=False)

    @field_validator("heading_deg")
    @classmethod
    def _wrap_heading(cls, value: float) -> float:
        return value % 360.0  # -15 becomes 345, 360 becomes 0


class StepResult(BaseModel):
    """What the robot did with one command."""

    model_config = ConfigDict(frozen=True)

    command: Action  # the action the robot was told to carry out
    pose_changed: bool  # did the position or heading really change?
    blocked_by_world: bool = False  # the simulated world refused a move (the body would touch something)
    pose: Pose
    time_s: float = Field(ge=0, allow_inf_nan=False)  # simulated time after this step
    note: str = Field(min_length=1)