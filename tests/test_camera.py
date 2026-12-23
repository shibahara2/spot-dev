import numpy as np
import pytest

from mission.robot import STANDS_M
from spotdemo.camera import HAND, PHOTO
from spotdemo.dial import MARGIN
from spotdemo.meters import DIAL_M


def test_project_and_points_are_inverse():
    depth = np.full((480, 640), 0.8)
    points = HAND.points(depth)
    assert points.shape == (480, 640, 3)
    for v, u in ((0, 0), (240, 320), (479, 100)):
        assert HAND.project(points[v, u]) == pytest.approx((u, v), abs=0.01)


def test_a_point_to_the_left_and_above_is_left_and_above_in_the_picture():
    u, v = HAND.project((1.0, 0.2, 0.1))
    assert u == pytest.approx(320 - 0.2 * 549.7, abs=1) and v == pytest.approx(240 - 0.1 * 549.7, abs=1)


def test_the_photo_sees_the_same_way_as_the_hand_camera():
    for point in ((1.0, 0.2, 0.1), (0.4, -0.1, 0.05), (2.0, 0.0, -0.3)):
        (u, v), (pu, pv) = HAND.project(point), PHOTO.project(point)
        assert pu - PHOTO.width / 2 == pytest.approx(3 * (u - HAND.width / 2), abs=0.1)
        assert pv - PHOTO.height / 2 == pytest.approx(3 * (v - HAND.height / 2), abs=0.1)


@pytest.mark.parametrize("stand", STANDS_M)
def test_the_whole_dial_fits_the_photo_from_every_stand(stand):
    edge = MARGIN * DIAL_M / 2 + 0.02  # aimed 2 cm beside it
    for point in ((stand, edge, 0), (stand, -edge, 0), (stand, 0, edge), (stand, 0, -edge)):
        u, v = PHOTO.project(point)
        assert 0 <= u <= PHOTO.width and 0 <= v <= PHOTO.height
