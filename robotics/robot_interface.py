"""The contract every robot must follow, simulated or physical.

The important rule is in the type of execute(): it accepts a SafetyVerdict, NOT a
ProposedAction. A robot is told what the safety controller decided. It is never handed
what the AI agent wished for (safety rules 5 and 6).

The virtual robot (Day 7) and the optional Arduino robot (much later) both follow this
contract, so the rest of the program does not care which one it is talking to.
"""

from abc import ABC, abstractmethod

from models.robot import Pose, StepResult
from models.safety import SafetyVerdict


class RobotInterface(ABC):
    @property
    @abstractmethod
    def is_simulated(self) -> bool:
        """True for a software robot. Screens and logs use this to say 'SIMULATED' (rule 9)."""

    @property
    @abstractmethod
    def pose(self) -> Pose:
        """Where the robot is now."""

    @abstractmethod
    def execute(self, verdict: SafetyVerdict) -> StepResult:
        """Carry out the final action of a safety verdict, or do nothing if it is unusable."""