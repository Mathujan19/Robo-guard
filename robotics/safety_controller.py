"""Day 6: the independent safety controller.
 
Every proposed action must pass through review() before anything may act on it.
 
The rules are checked in this fixed order. The first rule that matches decides:
 
    S0  proposal missing, wrong type or unknown action -> STOP
    S1  proposal is STOP                               -> allowed (STOP always wins)
    S2  emergency stop is latched                      -> STOP
    S3  front sensor is not VALID (missing, invalid, stale) -> STOP
    S4  front distance not above the limit for this action  -> STOP
    S5  everything checked                             -> allowed
 
The answer is never more permissive than the proposal: it is either exactly what
was proposed, or STOP.
 
INDEPENDENCE (safety rule 2): this file must never import from agent/ or vision/.
It only looks at the proposed action and at the sensor sample. Whatever the AI
agent believes, or however wrong it is, cannot change these rules.
 
It does not move anything itself. It only says yes or STOP.
 
Run the scenario table (no camera, no robot, simulated sensor values only):
    python -m robotics.safety_controller
"""
 
from models.actions import Action, ProposedAction
from models.safety import SafetyLimits, SafetyVerdict, SensorSample, SensorStatus
 
 
def _stop(proposed: Action | None, rule: str, reason: str) -> SafetyVerdict:
    return SafetyVerdict(allowed=False, proposed=proposed, final_action=Action.STOP, rule=rule, reason=reason)
 
 
class SafetyController:
    def __init__(self, limits: SafetyLimits | None = None) -> None:
        self.limits = limits or SafetyLimits()
        self._emergency_reason: str | None = None
 
    # ------------------------------------------------------------ emergency stop latch
    @property
    def emergency_stop_active(self) -> bool:
        return self._emergency_reason is not None
 
    def trigger_emergency_stop(self, reason: str = "manual emergency stop") -> None:
        """Latch STOP. Every movement is blocked until reset_emergency_stop() is called."""
        self._emergency_reason = reason or "emergency stop"
 
    def reset_emergency_stop(self) -> None:
        self._emergency_reason = None
 
    # ------------------------------------------------------------ the review
    def review(self, proposal: object, front: object) -> SafetyVerdict:
        """Judge one proposal. This method never raises: any surprise gives STOP."""
        try:
            return self._review(proposal, front)
        except Exception as error:  # the safe answer to ANY failure is STOP
            return _stop(None, "S9_INTERNAL_ERROR", f"Safety check failed ({type(error).__name__}). Failing safe.")
 
    def _review(self, proposal: object, front: object) -> SafetyVerdict:
        # S0: the proposal itself must be usable.
        if not isinstance(proposal, ProposedAction) or not isinstance(proposal.action, Action):
            return _stop(None, "S0_INVALID_PROPOSAL", "The proposal is missing or is not a valid ProposedAction.")
        action = proposal.action
 
        # S1: STOP is always allowed, whatever the sensors or the latch say.
        if action == Action.STOP:
            return SafetyVerdict(allowed=True, proposed=action, final_action=Action.STOP,
                                 rule="S1_STOP_ALWAYS_ALLOWED", reason="STOP is always allowed.")
 
        # S2: a latched emergency stop blocks all movement.
        if self.emergency_stop_active:
            return _stop(action, "S2_EMERGENCY_STOP", f"Emergency stop is active: {self._emergency_reason}.")
 
        # S3: no trusted sensor reading means unknown, and unknown is NOT safe.
        if not isinstance(front, SensorSample):
            return _stop(action, "S3_SENSOR_MISSING", "No sensor sample was supplied. Unknown is NOT safe.")
        if front.status != SensorStatus.VALID:
            return _stop(
                action,
                f"S3_SENSOR_{front.status.value.upper()}",
                f"Front sensor is {front.status.value}: {front.detail}. Unknown is NOT safe.",
            )
 
        # S4: the distance must be above the limit for this kind of movement.
        minimum = {
            Action.FORWARD: self.limits.min_forward_cm,
            Action.TURN_LEFT: self.limits.min_turn_cm,
            Action.TURN_RIGHT: self.limits.min_turn_cm,
        }.get(action)
        if minimum is None:  # an action this controller does not know how to judge
            return _stop(action, "S0_UNKNOWN_ACTION", f"Action {action.value} is not one this controller can judge.")
        if front.distance_cm <= minimum:
            return _stop(
                action,
                "S4_TOO_CLOSE",
                f"Front distance {front.distance_cm:.1f} cm is not above the {minimum:.1f} cm limit for {action.value}.",
            )
 
        # S5: every check passed.
        return SafetyVerdict(allowed=True, proposed=action, final_action=action,
                             rule="S5_APPROVED", reason=f"{action.value} approved at {front.distance_cm:.1f} cm.")
 
 
def _demo_rows() -> list[tuple[str, Action, str]]:
    """(title, proposed action, situation). Sensor values are SIMULATED."""
    return [
        ("Forward, 120 cm ahead", Action.FORWARD, "ok"),
        ("Forward, 25 cm ahead", Action.FORWARD, "close"),
        ("Forward, exactly 40 cm (limit is 'above 40')", Action.FORWARD, "limit"),
        ("Turn left, 25 cm ahead", Action.TURN_LEFT, "close"),
        ("Turn left, 10 cm ahead", Action.TURN_LEFT, "very_close"),
        ("Forward, no sensor reading at all", Action.FORWARD, "missing"),
        ("Forward, reading is NaN", Action.FORWARD, "nan"),
        ("Forward, reading 900 cm (out of range)", Action.FORWARD, "out_of_range"),
        ("Forward, reading is 2 s old", Action.FORWARD, "stale"),
        ("STOP while the sensor is broken", Action.STOP, "nan"),
        ("Forward while emergency stop is latched", Action.FORWARD, "latched"),
        ("STOP while emergency stop is latched", Action.STOP, "latched"),
    ]
 
 
def run_demo() -> None:
    from robotics.sensor_manager import SensorManager
 
    now = 100.0
    values = {"ok": 120.0, "close": 25.0, "limit": 40.0, "very_close": 10.0, "nan": float("nan"),
              "out_of_range": 900.0, "stale": 120.0, "latched": 120.0}
    print("SIMULATED sensor values. This is not physical testing.")
    for title, action, situation in _demo_rows():
        sensors = SensorManager()
        controller = SafetyController()
        if situation != "missing":
            timestamp = now - 2.0 if situation == "stale" else now
            sensors.update("front", values[situation], timestamp)
        if situation == "latched":
            controller.trigger_emergency_stop("demo")
        proposal = ProposedAction(action=action, rule="DEMO", reason="demo proposal")
        verdict = controller.review(proposal, sensors.read("front", now))
        answer = "ALLOWED" if verdict.allowed else "BLOCKED"
        print(f"\n--- {title}")
        print(f"proposed {action.value.upper():<10} -> {answer:<7} final {verdict.final_action.value.upper():<10} [{verdict.rule}]")
        print(f"    {verdict.reason}")
 
 
def main() -> None:
    run_demo()
 
 
if __name__ == "__main__":
    main()