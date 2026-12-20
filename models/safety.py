"""Shared shapes for the safety layer: sensor samples, limits and the verdict.
 
This file imports only from models/actions.py. It must never import from agent/ or
vision/, because the safety controller depends on it and the safety controller has
to stay independent of the AI agent.
"""
 
from enum import StrEnum
 
from pydantic import BaseModel, ConfigDict, Field, model_validator
 
from models.actions import Action
 
FRONT_SENSOR = "front"  # the name of the forward-looking distance sensor
 
 
class SensorStatus(StrEnum):
    """Can this reading be trusted? Only VALID can. Everything else means 'unknown'."""
 
    VALID = "valid"
    MISSING = "missing"  # no reading at all
    INVALID = "invalid"  # a reading exists but it makes no sense
    STALE = "stale"  # a reading exists but it is too old
 
 
class SafetyLimits(BaseModel):
    """The numbers the safety controller enforces. Distances are in centimetres."""
 
    model_config = ConfigDict(frozen=True)
 
    min_valid_cm: float = Field(default=2.0, gt=0)  # below this the reading is not believable
    min_turn_cm: float = Field(default=15.0, gt=0)  # turning needs MORE than this
    min_forward_cm: float = Field(default=40.0, gt=0)  # driving forward needs MORE than this
    max_valid_cm: float = Field(default=400.0, gt=0)  # above this the reading is not believable
    max_age_s: float = Field(default=0.5, gt=0)  # older than this the reading is stale
 
    @model_validator(mode="after")
    def _limits_must_be_in_order(self) -> "SafetyLimits":
        if not (self.min_valid_cm < self.min_turn_cm < self.min_forward_cm < self.max_valid_cm):
            raise ValueError("limits must satisfy min_valid < min_turn < min_forward < max_valid")
        return self
 
 
class SensorSample(BaseModel):
    """One judged reading: a status, and a distance only when the status is VALID."""
 
    model_config = ConfigDict(frozen=True)
 
    status: SensorStatus
    distance_cm: float | None = None
    detail: str = ""
 
    @model_validator(mode="after")
    def _valid_needs_a_distance(self) -> "SensorSample":
        if self.status == SensorStatus.VALID and self.distance_cm is None:
            raise ValueError("a VALID sample needs a distance")
        if self.status != SensorStatus.VALID and self.distance_cm is not None:
            raise ValueError("only a VALID sample may carry a distance")
        return self
 
 
class SafetyVerdict(BaseModel):
    """The safety controller's answer to one proposal.
 
    allowed=True  -> final_action is exactly what was proposed.
    allowed=False -> final_action is STOP.
    The final action is never more permissive than the proposal.
    """
 
    model_config = ConfigDict(frozen=True)
 
    allowed: bool
    proposed: Action | None = None  # None when the proposal itself was unusable
    final_action: Action
    rule: str = Field(min_length=1)
    reason: str = Field(min_length=1)
 
    @model_validator(mode="after")
    def _final_action_matches_allowed(self) -> "SafetyVerdict":
        if self.allowed and self.final_action != self.proposed:
            raise ValueError("an allowed verdict must keep the proposed action")
        if not self.allowed and self.final_action != Action.STOP:
            raise ValueError("a blocked verdict must be STOP")
        return self