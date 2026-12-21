"""Day 7: the simulated world the virtual robot lives in.

A flat rectangular arena with walls and rectangular obstacles. All numbers are in
centimetres. This file is pure geometry: it knows nothing about robots, safety or the
agent, and it imports only models/robot.py for the Pose shape.

It answers two questions:
    is_free(x, y, radius)  -> can a round robot stand here without touching anything?
    distance_ahead(pose)   -> how far is the nearest wall or obstacle straight ahead?

SIMULATED world. Results here are not physical testing.
"""

import math
from dataclasses import dataclass

from models.robot import Pose

_EPS = 1e-9


@dataclass(frozen=True)
class Obstacle:
    """An upright rectangle (axis-aligned box) seen from above."""

    x_min: float
    y_min: float
    x_max: float
    y_max: float

    def __post_init__(self) -> None:
        if not (self.x_min < self.x_max and self.y_min < self.y_max):
            raise ValueError("an obstacle needs x_min < x_max and y_min < y_max")


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(value, high))


def _ray_enters_box(ox: float, oy: float, dx: float, dy: float, box: Obstacle) -> float | None:
    """Distance along a ray to where it first touches a box, or None if it misses."""
    t_near, t_far = -math.inf, math.inf
    for origin, direction, low, high in ((ox, dx, box.x_min, box.x_max), (oy, dy, box.y_min, box.y_max)):
        if abs(direction) < _EPS:  # ray runs parallel to this pair of sides
            if origin < low or origin > high:
                return None
        else:
            t1, t2 = (low - origin) / direction, (high - origin) / direction
            t_near, t_far = max(t_near, min(t1, t2)), min(t_far, max(t1, t2))
            if t_near > t_far:
                return None
    if t_far < 0:  # the box is behind the ray
        return None
    return max(t_near, 0.0)


class Environment:
    def __init__(self, width_cm: float = 200.0, height_cm: float = 200.0, obstacles: tuple[Obstacle, ...] = ()) -> None:
        if not (math.isfinite(width_cm) and math.isfinite(height_cm) and width_cm > 0 and height_cm > 0):
            raise ValueError("the arena needs a positive, finite width and height")
        for box in obstacles:
            if box.x_min < 0 or box.y_min < 0 or box.x_max > width_cm or box.y_max > height_cm:
                raise ValueError("every obstacle must lie inside the arena")
        self.width_cm = float(width_cm)
        self.height_cm = float(height_cm)
        self.obstacles = tuple(obstacles)

    def is_free(self, x_cm: float, y_cm: float, radius_cm: float) -> bool:
        """Can a round body of this radius stand here? Walls and obstacles must not overlap it."""
        if x_cm - radius_cm < 0 or y_cm - radius_cm < 0:
            return False
        if x_cm + radius_cm > self.width_cm or y_cm + radius_cm > self.height_cm:
            return False
        for box in self.obstacles:
            nearest_x = _clamp(x_cm, box.x_min, box.x_max)
            nearest_y = _clamp(y_cm, box.y_min, box.y_max)
            if math.hypot(x_cm - nearest_x, y_cm - nearest_y) < radius_cm:
                return False
        return True

    def distance_ahead(self, pose: Pose) -> float:
        """Distance from the robot's CENTRE to the first wall or obstacle along its heading.

        Only a single straight line is checked. Things beside that line are not seen.
        """
        angle = math.radians(pose.heading_deg)
        dx, dy = math.cos(angle), math.sin(angle)
        walls = []
        if dx > _EPS:
            walls.append((self.width_cm - pose.x_cm) / dx)
        elif dx < -_EPS:
            walls.append(-pose.x_cm / dx)
        if dy > _EPS:
            walls.append((self.height_cm - pose.y_cm) / dy)
        elif dy < -_EPS:
            walls.append(-pose.y_cm / dy)
        nearest = min(walls)
        for box in self.obstacles:
            hit = _ray_enters_box(pose.x_cm, pose.y_cm, dx, dy, box)
            if hit is not None:
                nearest = min(nearest, hit)
        return nearest