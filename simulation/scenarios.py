"""Day 7: scripted scenarios that wire the virtual robot to the safety controller.

SIMULATED robot, SIMULATED world, SIMULATED sensor. Nothing here is physical robot testing.

This is the one place where the sensor manager, the safety controller and the virtual robot
meet. The robot file itself imports neither of the first two, so the robot cannot approve its
own moves. There is no webcam and no AI agent here: the proposals are scripted. The full chain
(camera, agent, decision engine, safety controller, robot) is wired together on Day 9.

Run it (no camera, no hardware):
    python -m simulation.scenarios
"""

from models.actions import Action, ProposedAction
from models.robot import Pose
from robotics.safety_controller import SafetyController
from robotics.sensor_manager import SensorManager
from robotics.virtual_robot import SensorFault, VirtualRobot, control_cycle
from simulation.environment import Environment, Obstacle


def render_ascii(environment: Environment, robot: VirtualRobot, columns: int = 40, rows: int = 20) -> str:
    """A top-down text map. '#' obstacle, arrow = robot (its heading), '.' empty floor. North is up."""
    arrows = [">", "^", "<", "v"]
    arrow = arrows[round(robot.pose.heading_deg / 90) % 4]
    cell_w, cell_h = environment.width_cm / columns, environment.height_cm / rows
    robot_col = min(int(robot.pose.x_cm / cell_w), columns - 1)
    robot_row = min(int((environment.height_cm - robot.pose.y_cm) / cell_h), rows - 1)
    lines = ["+" + "-" * columns + "+"]
    for row in range(rows):
        y = environment.height_cm - (row + 0.5) * cell_h
        chars = []
        for col in range(columns):
            x = (col + 0.5) * cell_w
            if (col, row) == (robot_col, robot_row):
                chars.append(arrow)
            elif any(b.x_min <= x <= b.x_max and b.y_min <= y <= b.y_max for b in environment.obstacles):
                chars.append("#")
            else:
                chars.append(".")
        lines.append("|" + "".join(chars) + "|")
    lines.append("+" + "-" * columns + "+")
    return "\n".join(lines)


def _front_text(sample) -> str:
    return f"{sample.distance_cm:6.1f} cm" if sample.distance_cm is not None else f"{sample.status.value:>9}"


def _run_scenario(title, robot, sensors, controller, proposals, show_map=False):
    print(f"\n=== {title}")
    for action in proposals:
        proposal = ProposedAction(action=action, rule="DEMO", reason="scripted demo proposal")
        sample, verdict, result = control_cycle(robot, sensors, controller, proposal)
        answer = "ok     " if verdict.allowed else "BLOCKED"
        world = " WORLD-BLOCKED" if result.blocked_by_world else ""
        print(f"t={result.time_s:4.1f}s  {action.value:<10} front={_front_text(sample)}  {answer} [{verdict.rule}]"
              f"  pose=({result.pose.x_cm:6.1f}, {result.pose.y_cm:6.1f}, {result.pose.heading_deg:5.1f}deg){world}")
    print(f"collisions: {robot.collisions}   rejected commands: {robot.rejected_commands}")
    if show_map:
        print(render_ascii(robot.environment, robot))


def run_demo() -> None:
    F, L, S = Action.FORWARD, Action.TURN_LEFT, Action.STOP
    start = Pose(x_cm=100.0, y_cm=100.0, heading_deg=0.0)
    print("SIMULATED robot in a SIMULATED world. This is not physical robot testing.")

    def fresh(*obstacles, pose=start):
        robot = VirtualRobot(Environment(200.0, 200.0, tuple(obstacles)), pose)
        return robot, SensorManager(), SafetyController()

    robot, sensors, controller = fresh()
    _run_scenario("1. Drive at the wall: the controller stops the robot 40 cm short", robot, sensors, controller, [F] * 12, show_map=True)

    _run_scenario("2. Then turn left (90 degrees) and drive again", robot, sensors, controller, [L] * 6 + [F] * 3)

    blind = Obstacle(150.0, 108.0, 170.0, 130.0)
    robot, sensors, controller = fresh(blind)
    _run_scenario("3. BLIND SPOT: a one-line sensor misses an obstacle beside the line", robot, sensors, controller, [F] * 9, show_map=True)

    robot, sensors, controller = fresh()
    robot.fault = SensorFault.DROPOUT
    _run_scenario("4. Sensor dropout: no reading, so no movement", robot, sensors, controller, [F] * 3)

    robot, sensors, controller = fresh()
    _run_scenario("5a. Sensor freezes after one good reading (repeats 90 cm)", robot, sensors, controller, [F])
    robot.fault = SensorFault.FROZEN
    _run_scenario("5b. ...the robot may move on the old reading only until it goes stale", robot, sensors, controller, [F] * 8)
    print(f"The robot travelled {robot.pose.x_cm - 105.0:.0f} cm while the reading never changed. Only the stale-reading rule ended it.")

    robot, sensors, controller = fresh()
    print("\n=== 6. Emergency stop latch")
    for label, action in (("forward", F), ("EMERGENCY STOP pressed, then forward", F), ("STOP", S), ("reset, then forward", F)):
        if label.startswith("EMERGENCY"):
            controller.trigger_emergency_stop("demo button")
        if label.startswith("reset"):
            controller.reset_emergency_stop()
        sample, verdict, result = control_cycle(robot, sensors, controller, ProposedAction(action=action, rule="DEMO", reason="scripted"))
        print(f"{label:<38} -> {'ok     ' if verdict.allowed else 'BLOCKED'} [{verdict.rule}] x={result.pose.x_cm:.1f}")

    robot, sensors, controller = fresh()
    print("\n=== 7. Wiring mistake: the robot is handed the agent's raw proposal")
    result = robot.execute(ProposedAction(action=F, rule="DEMO", reason="not checked by the safety controller"))
    print(f"result: {result.note}  moved={result.pose_changed}  rejected={robot.rejected_commands}")


def main() -> None:
    run_demo()


if __name__ == "__main__":
    main()