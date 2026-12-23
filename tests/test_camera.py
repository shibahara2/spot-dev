import numpy as np
import pytest

from spotdemo.camera import HAND


def test_project_and_points_are_inverse():
    depth = np.full((480, 640), 0.8)
    points = HAND.points(depth)
    assert points.shape == (480, 640, 3)
    for v, u in ((0, 0), (240, 320), (479, 100)):
        assert HAND.project(points[v, u]) == pytest.approx((u, v), abs=0.01)


def test_a_point_to_the_left_and_above_is_left_and_above_in_the_picture():
    u, v = HAND.project((1.0, 0.2, 0.1))
    assert u == pytest.approx(320 - 0.2 * 549.7, abs=1) and v == pytest.approx(240 - 0.1 * 549.7, abs=1)
