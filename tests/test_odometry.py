import numpy as np

from spotdemo.building import Pose2D
from spotdemo.odometry import Odometry


def end_error(seed):
    odometry = Odometry(seed)
    for x in np.arange(0, 10.0001, 0.01):
        out = odometry.update(Pose2D(x, 0.0, 0.0))
    return float(np.hypot(out.x - 10, out.y))


def test_odometry_drifts_but_not_wildly():
    errors = [end_error(seed) for seed in range(20)]
    assert 0.05 < np.mean(errors) < 0.6 and len(set(errors)) == 20


def test_standing_still_adds_no_error():
    odometry = Odometry(1)
    first = odometry.update(Pose2D(3.0, 2.0, 0.5))
    assert first == Pose2D(0.0, 0.0, 0.0)  # odometry starts where the robot starts
    for _ in range(1000):
        assert odometry.update(Pose2D(3.0, 2.0, 0.5)) == first


def test_motion_is_expressed_in_the_starting_frame():
    odometry = Odometry(1)
    odometry.update(Pose2D(3.0, 2.0, np.pi / 2))
    out = odometry.update(Pose2D(3.0, 3.0, np.pi / 2))
    assert out.x > 0.9 and abs(out.y) < 0.1
