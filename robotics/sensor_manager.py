"""Keeps the latest reading of each sensor and judges whether it can be trusted.
 
Rules this file enforces (safety rules 3 and 4):
    * No reading at all          -> MISSING   (unknown is NOT safe)
    * A reading that makes no sense -> INVALID (not a number, NaN, out of range, bad time)
    * A reading that is too old  -> STALE
    * Only a fresh, sensible number is VALID.
 
The current time is always passed IN, never read from the clock inside. That keeps
the code testable and lets the simulation use its own clock later.
 
This file must never import from agent/ or vision/.
"""
 
import math
 
from models.safety import SafetyLimits, SensorSample, SensorStatus
 
CLOCK_TOLERANCE_S = 0.05  # a timestamp this far in the future is still accepted
 
 
def _is_number(value: object) -> bool:
    """A real int or float. A bool does not count (True is not 1 centimetre)."""
    return isinstance(value, (int, float)) and not isinstance(value, bool)
 
 
def _bad(status: SensorStatus, detail: str) -> SensorSample:
    return SensorSample(status=status, detail=detail)
 
 
class SensorManager:
    def __init__(self, limits: SafetyLimits | None = None) -> None:
        self.limits = limits or SafetyLimits()
        self._latest: dict[str, tuple[object, object]] = {}  # name -> (value, timestamp)
 
    def update(self, name: str, value: object, timestamp: object) -> None:
        """Store the newest raw reading. Anything may arrive here, even garbage."""
        self._latest[name] = (value, timestamp)
 
    def read(self, name: str, now: object) -> SensorSample:
        """Judge the newest reading of a sensor at time `now` (in seconds)."""
        entry = self._latest.get(name)
        if entry is None:
            return _bad(SensorStatus.MISSING, "no reading has ever arrived")
        value, timestamp = entry
 
        if value is None:
            return _bad(SensorStatus.MISSING, "the sensor reported no value")
        if not _is_number(value):
            return _bad(SensorStatus.INVALID, f"value {value!r} is not a number")
        distance = float(value)
        if not math.isfinite(distance):
            return _bad(SensorStatus.INVALID, f"value {distance} is not a finite number")
        if not (self.limits.min_valid_cm <= distance <= self.limits.max_valid_cm):
            return _bad(
                SensorStatus.INVALID,
                f"{distance} cm is outside the believable range "
                f"{self.limits.min_valid_cm} to {self.limits.max_valid_cm} cm",
            )
 
        if not _is_number(timestamp) or not math.isfinite(timestamp):
            return _bad(SensorStatus.INVALID, "the reading has no usable timestamp")
        if not _is_number(now) or not math.isfinite(now):
            return _bad(SensorStatus.INVALID, "the current time is not usable")
        age = now - timestamp
        if age < -CLOCK_TOLERANCE_S:
            return _bad(SensorStatus.INVALID, "the reading's timestamp is in the future")
        if age > self.limits.max_age_s:
            return _bad(SensorStatus.STALE, f"the reading is {age:.2f} s old (limit {self.limits.max_age_s} s)")
 
        return SensorSample(status=SensorStatus.VALID, distance_cm=distance)