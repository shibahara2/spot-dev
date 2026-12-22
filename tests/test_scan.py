import numpy as np
import pytest

from spotdemo.scan import cloud_to_scan

BINS = 720


def pose(pitch=0.0, height=0.95):
    """Lidar pose in the footprint frame."""
    c, s = np.cos(pitch), np.sin(pitch)
    return np.array([[c, 0, s, -0.25], [0, 1, 0, 0.14], [-s, 0, c, height], [0, 0, 0, 1.0]])


def seen_from(points, to_footprint):
    inverse = np.linalg.inv(to_footprint)
    return points @ inverse[:3, :3].T + inverse[:3, 3]


def grid(xs, ys, zs):
    return np.stack(np.meshgrid(xs, ys, zs), -1).reshape(-1, 3)


def ahead(scan):
    return scan[BINS // 2]  # bins run from -pi to pi


def test_wall_ahead():
    wall = grid([3.0], np.linspace(-2, 2, 400), np.linspace(0, 2, 30))
    scan = cloud_to_scan(seen_from(wall, pose()), pose())
    assert ahead(scan) == pytest.approx(3.0, abs=0.02)
    assert np.isinf(scan[0])  # nothing behind


def test_floor_is_not_an_obstacle_when_the_body_tilts():
    tilted = pose(pitch=0.25)
    floor = grid(np.linspace(-8, 8, 200), np.linspace(-8, 8, 200), [0.0])
    assert np.isinf(cloud_to_scan(seen_from(floor, tilted), tilted)).all()


def test_own_body_and_arm_are_ignored():
    body = grid(np.linspace(-0.78, 0.58, 40), np.linspace(-0.31, 0.31, 20), np.linspace(0.2, 1.2, 10))
    assert np.isinf(cloud_to_scan(seen_from(body, pose()), pose())).all()


def test_low_box_is_seen():
    box = grid([2.0], np.linspace(-0.4, 0.4, 100), np.linspace(0, 0.4, 20))
    assert ahead(cloud_to_scan(seen_from(box, pose()), pose())) == pytest.approx(2.0, abs=0.05)


def test_empty_cloud():
    scan = cloud_to_scan(np.zeros((0, 3)), pose())
    assert scan.shape == (BINS,) and np.isinf(scan).all()


def test_invalid_points_are_ignored():
    scan = cloud_to_scan(np.array([[np.nan, 0, 0], [np.inf, 0, 0]]), pose())
    assert np.isinf(scan).all()


def test_ideal_scan_of_a_room():
    from spotdemo.building import FLOOR1, POINTS
    from spotdemo.scan import ideal_scan

    scan = ideal_scan(POINTS["home"], FLOOR1, BINS)  # at (1.5, 2.0) looking east
    assert scan[0] == pytest.approx(1.5, abs=0.01)  # west wall behind
    assert scan[BINS // 4] == pytest.approx(2.0, abs=0.01)  # south wall to the right
    assert ahead(scan) == pytest.approx(14.5, abs=0.01)  # through the opening to the east wall
