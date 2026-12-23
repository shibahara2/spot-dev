"""Small conversions between pose representations."""

import numpy as np

from spotdemo.building import Pose2D
from spotdemo.odometry import wrap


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


def to_matrix(position, xyzw) -> np.ndarray:
    """4x4 pose from a position and an xyzw quaternion."""
    x, y, z, w = xyzw
    pose = np.eye(4)
    pose[:3, 3] = position
    pose[:3, :3] = [
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ]
    return pose


def flat(pos, quat) -> Pose2D:
    return Pose2D(float(pos[0]), float(pos[1]), float(to_rpy(quat)[2]))


def to_map(pose: Pose2D, origin: Pose2D) -> Pose2D:
    """Building coordinates to map coordinates; origin is where the map's zero lies in the building."""
    c, s = np.cos(origin.yaw), np.sin(origin.yaw)
    x, y = pose.x - origin.x, pose.y - origin.y
    return Pose2D(float(x * c + y * s), float(y * c - x * s), wrap(pose.yaw - origin.yaw))


def from_map(pose: Pose2D, origin: Pose2D) -> Pose2D:
    c, s = np.cos(origin.yaw), np.sin(origin.yaw)
    x, y = origin.x + pose.x * c - pose.y * s, origin.y + pose.x * s + pose.y * c
    return Pose2D(float(x), float(y), wrap(pose.yaw + origin.yaw))
