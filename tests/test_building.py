import numpy as np
import pytest

from spotdemo.building import FLOOR1, MAPPING_ROUTE, PATROL, POINTS, Box, Pose2D, clearance


def test_mapping_route_is_free():
    for a, b in zip(MAPPING_ROUTE, MAPPING_ROUTE[1:]):
        a, b = np.array(a), np.array(b)
        yaw = np.arctan2(*(b - a)[::-1])
        for s in np.linspace(0, 1, int(np.linalg.norm(b - a) / 0.1) + 1):
            assert clearance(Pose2D(*(a + s * (b - a)), yaw), FLOOR1) > 0.2


def test_every_point_is_free():
    assert all(clearance(p, FLOOR1) > 0.25 for p in POINTS.values())


def test_clearance_sees_an_overlap():
    assert clearance(Pose2D(3.5, 5.0, 0.0), FLOOR1) <= 0


def test_clearance_uses_heading():
    wall = [Box("w", (1.0, 0.0, 1.0), (0.2, 4.0, 2.0), (1, 1, 1))]
    assert clearance(Pose2D(0, 0, 0), wall) == pytest.approx(0.35)
    assert clearance(Pose2D(0, 0, np.pi / 2), wall) == pytest.approx(0.62)


def test_patrol_starts_and_ends_at_home():
    assert PATROL[0] == PATROL[-1] == "home" and set(PATROL) == set(POINTS)
