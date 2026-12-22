import numpy as np

from spotdemo.pose import to_quat, to_rpy


def test_quaternion_round_trip():
    for rpy in ((0.1, -0.2, 2.5), (0, 0, -3.0), (0.3, 0.3, 0.3)):
        x, y, z, w = to_quat(*rpy)
        assert np.allclose(to_rpy((w, x, y, z)), rpy)


def test_building_to_map_and_back():
    from spotdemo.building import Pose2D
    from spotdemo.pose import from_map, to_map

    origin = Pose2D(1.5, 2.0, 0.1)
    assert to_map(origin, origin) == Pose2D(0, 0, 0)
    there = Pose2D(14.6, 5.0, -3.0)
    back = from_map(to_map(there, origin), origin)
    assert np.allclose((back.x, back.y, back.yaw), (there.x, there.y, there.yaw))
    ahead = to_map(Pose2D(1.5 + np.cos(0.1), 2.0 + np.sin(0.1), 0.1), origin)
    assert np.allclose((ahead.x, ahead.y, ahead.yaw), (1, 0, 0))
