import numpy as np
import pytest

from spotdemo.building import FLOOR1, FLOORS, PATROL, POINTS, SERVICE_POINTS, Box, Pose2D, clearance
from spotdemo.scan import ideal_scan


@pytest.mark.parametrize("floor", FLOORS.values(), ids=lambda f: f"floor{f.number}")
def test_mapping_route_is_free(floor):
    for a, b in zip(floor.mapping_route, floor.mapping_route[1:]):
        a, b = np.array(a), np.array(b)
        yaw = np.arctan2(*(b - a)[::-1])
        for s in np.linspace(0, 1, int(np.linalg.norm(b - a) / 0.1) + 1):
            assert clearance(Pose2D(*(a + s * (b - a)), yaw), floor.boxes) > 0.2


@pytest.mark.parametrize("floor", FLOORS.values(), ids=lambda f: f"floor{f.number}")
def test_every_point_is_free(floor):
    assert all(clearance(p, floor.boxes) > 0.25 for p in floor.points.values())


def test_the_elevator_is_at_the_same_place_on_both_floors():
    for name in ("elevator", "elevator_call"):
        assert FLOORS[1].points[name] == FLOORS[2].points[name]


def test_the_closed_door_leaves_no_gap_in_floor_1():
    """The saved map was made when the east wall was one piece."""
    whole = Box("wall_east", (16.1, 5.0, 1.25), (0.2, 10.4, 2.5), (1, 1, 1))
    before = [b for b in FLOOR1 if not b.name.startswith("wall_east")] + [whole]
    for name in ("home", "elevator"):
        assert np.allclose(ideal_scan(POINTS[name], FLOOR1), ideal_scan(POINTS[name], before), atol=0.01)


def test_clearance_sees_an_overlap():
    assert clearance(Pose2D(3.5, 5.0, 0.0), FLOOR1) <= 0


def test_clearance_uses_heading():
    wall = [Box("w", (1.0, 0.0, 1.0), (0.2, 4.0, 2.0), (1, 1, 1))]
    assert clearance(Pose2D(0, 0, 0), wall) == pytest.approx(0.35)
    assert clearance(Pose2D(0, 0, np.pi / 2), wall) == pytest.approx(0.62)


def test_patrol_starts_and_ends_at_home():
    assert PATROL[0] == PATROL[-1] == "home" and set(PATROL) == set(POINTS) - SERVICE_POINTS


def test_what_hangs_above_the_robot_is_not_in_its_way():
    under = Pose2D(16.1, 5.0, 0.0)  # in the doorway, the door gone
    lintel = [b for b in FLOOR1 if b.name == "elevator_lintel"]
    assert clearance(under, lintel) == float("inf")
    assert not np.isfinite(ideal_scan(Pose2D(15.0, 5.0, 0.0), lintel)).any()
