import numpy as np

from spotdemo.pose import to_quat, to_rpy


def test_quaternion_round_trip():
    for rpy in ((0.1, -0.2, 2.5), (0, 0, -3.0), (0.3, 0.3, 0.3)):
        x, y, z, w = to_quat(*rpy)
        assert np.allclose(to_rpy((w, x, y, z)), rpy)
