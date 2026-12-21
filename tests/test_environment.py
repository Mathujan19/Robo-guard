"""Unit tests for simulation/environment.py and the Pose shape.

Pure geometry: no webcam, no model, no robot.
"""

from pathlib import Path

import pytest
from pydantic import ValidationError

from models import robot as robot_module
from models.robot import Pose
from simulation import environment as environment_module
from simulation.environment import Environment, Obstacle


def pose(x, y, heading=0.0):
    return Pose(x_cm=x, y_cm=y, heading_deg=heading)


# ---------------------------------------------------------------- Pose
@pytest.mark.parametrize("given, expected", [(0, 0), (90, 90), (360, 0), (-15, 345), (725, 5), (-360, 0)])
def test_heading_is_wrapped_into_0_to_360(given, expected):
    assert pose(0, 0, given).heading_deg == pytest.approx(expected)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_pose_rejects_numbers_that_are_not_real(bad):
    with pytest.raises(ValidationError):
        Pose(x_cm=bad, y_cm=0.0)
    with pytest.raises(ValidationError):
        Pose(x_cm=0.0, y_cm=0.0, heading_deg=bad)


def test_pose_cannot_be_changed_after_creation():
    with pytest.raises(ValidationError):
        pose(1, 2).x_cm = 5.0


# ---------------------------------------------------------------- building a world
@pytest.mark.parametrize("width, height", [(0, 100), (100, 0), (-5, 100), (float("nan"), 100), (float("inf"), 100)])
def test_arena_needs_a_positive_finite_size(width, height):
    with pytest.raises(ValueError):
        Environment(width, height)


def test_obstacle_needs_min_below_max():
    with pytest.raises(ValueError):
        Obstacle(10, 10, 10, 20)
    with pytest.raises(ValueError):
        Obstacle(10, 20, 20, 10)


def test_obstacle_must_lie_inside_the_arena():
    with pytest.raises(ValueError):
        Environment(100, 100, (Obstacle(90, 10, 110, 20),))


# ---------------------------------------------------------------- is_free
def test_open_floor_is_free():
    assert Environment().is_free(100, 100, 10) is True


@pytest.mark.parametrize("x, y, free", [
    (10, 100, True),     # edge of the body touches the left wall exactly: allowed
    (9.9, 100, False),   # pokes through the left wall
    (190, 100, True),
    (190.1, 100, False),
    (100, 9.9, False),
    (100, 190.1, False),
])
def test_walls_are_respected(x, y, free):
    assert Environment().is_free(x, y, 10) is free


@pytest.mark.parametrize("x, y, free", [
    (155, 100, False),   # centre inside the box
    (141, 100, False),   # body overlaps the left side of the box
    (140, 100, True),    # just touching: allowed
    (140, 150, True),    # clear above
    (143, 137, False),   # the round body overlaps the corner (7 and 7 away: 9.9 cm)
    (143, 139, True),    # clear of the corner (7 and 9 away: 11.4 cm), though a square body would not be
])
def test_obstacles_are_respected(x, y, free):
    world = Environment(300, 300, (Obstacle(150, 90, 170, 130),))
    assert world.is_free(x, y, 10) is free


# ---------------------------------------------------------------- distance_ahead
@pytest.mark.parametrize("heading, expected", [(0, 100), (90, 100), (180, 100), (270, 100)])
def test_distance_to_each_wall_from_the_middle(heading, expected):
    assert Environment().distance_ahead(pose(100, 100, heading)) == pytest.approx(expected)


def test_distance_depends_on_position():
    assert Environment().distance_ahead(pose(30, 100, 0)) == pytest.approx(170)
    assert Environment().distance_ahead(pose(30, 100, 180)) == pytest.approx(30)


def test_diagonal_distance_is_longer_than_straight():
    assert Environment().distance_ahead(pose(100, 100, 45)) == pytest.approx(100 / 0.70710678, rel=1e-4)


def test_an_obstacle_straight_ahead_is_seen():
    world = Environment(200, 200, (Obstacle(150, 90, 170, 110),))
    assert world.distance_ahead(pose(100, 100, 0)) == pytest.approx(50)


def test_an_obstacle_beside_the_line_is_not_seen():
    """The sensor looks along one line only. This is a known blind spot."""
    world = Environment(200, 200, (Obstacle(150, 108, 170, 130),))
    assert world.distance_ahead(pose(100, 100, 0)) == pytest.approx(100)  # sees the far wall instead


def test_an_obstacle_behind_the_robot_is_not_seen():
    world = Environment(200, 200, (Obstacle(20, 90, 40, 110),))
    assert world.distance_ahead(pose(100, 100, 0)) == pytest.approx(100)


def test_the_nearest_of_two_obstacles_wins():
    world = Environment(300, 200, (Obstacle(200, 90, 220, 110), Obstacle(150, 90, 170, 110)))
    assert world.distance_ahead(pose(100, 100, 0)) == pytest.approx(50)


def test_a_ray_running_along_a_side_of_a_box_still_hits_it_when_inside_its_span():
    world = Environment(200, 200, (Obstacle(150, 100, 170, 120),))  # the line y=100 runs along its bottom edge
    assert world.distance_ahead(pose(100, 100, 0)) == pytest.approx(50)


# ---------------------------------------------------------------- independence
def test_the_world_and_its_shapes_import_nothing_from_the_robot_side_or_the_ai_side():
    for module in (environment_module, robot_module):
        source = Path(module.__file__).read_text(encoding="utf-8")
        for line in source.splitlines():
            if line.strip().startswith(("import ", "from ")):
                for banned in ("agent", "vision", "robotics"):
                    assert banned not in line, (module.__name__, line)