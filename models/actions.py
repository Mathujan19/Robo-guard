"""The action vocabulary shared by the decision engine, the safety controller and the robot.
 
It lives in models/ (not in agent/) on purpose: the safety controller must be able to
read a ProposedAction WITHOUT importing anything from the agent package.
 
A ProposedAction is only a proposal. Nothing in this file moves anything.
"""
 
from enum import StrEnum
 
from pydantic import BaseModel, ConfigDict, Field
 
 
class Action(StrEnum):
    """Everything the decision engine is allowed to ask for."""
 
    FORWARD = "forward"
    TURN_LEFT = "turn_left"
    TURN_RIGHT = "turn_right"
    STOP = "stop"
 
 
class ProposedAction(BaseModel):
    """One proposed action, with the rule and the reason behind it.
 
    The safety controller (Day 6) will approve, change or block it.
    STOP is always allowed.
    """
 
    model_config = ConfigDict(frozen=True)  # read-only after creation
 
    action: Action
    rule: str = Field(min_length=1)  # short id such as "R1_INVALID_INPUT"
    reason: str = Field(min_length=1)  # plain sentence for humans and for logs