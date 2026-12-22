"""Small conversions between pose representations."""

import numpy as np

from spotdemo.building import Pose2D


def to_rpy(quat) -> np.ndarray:
    """Roll, pitch, yaw of a wxyz quaternion."""
    w, x, y, z = quat
    return np.array(
        [
            np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)),
            np.arcsin(np.clip(2 * (w * y - z * x), -1, 1)),
            np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)),
        ]
    )


def to_quat(roll: float, pitch: float, yaw: float) -> tuple[float, float, float, float]:
    """xyzw quaternion, the order ROS uses."""
    (cr, cp, cy), (sr, sp, sy) = np.cos(np.array([roll, pitch, yaw]) / 2), np.sin(np.array([roll, pitch, yaw]) / 2)
    return (
        float(sr * cp * cy - cr * sp * sy),
        float(cr * sp * cy + sr * cp * sy),
        float(cr * cp * sy - sr * sp * cy),
        float(cr * cp * cy + sr * sp * sy),
    )


def flat(pos, quat) -> Pose2D:
    return Pose2D(float(pos[0]), float(pos[1]), float(to_rpy(quat)[2]))
