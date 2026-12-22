"""Odometry with the kind of error a walking robot makes. No simulator needed.

The error sizes are assumptions, not measurements of a real Spot.
"""

import numpy as np

from spotdemo.building import Pose2D

SCALE_ERROR = 0.015  # systematic, sign drawn once per run
NOISE = 0.02  # standard deviation per metre (or radian) of motion, growing with the square root of the way
YAW_PER_METRE = 0.003  # rad, standard deviation, likewise


def wrap(angle: float) -> float:
    return float((angle + np.pi) % (2 * np.pi) - np.pi)


class Odometry:
    """Integrates the true motion with errors, starting from (0, 0, 0) wherever the robot starts."""

    def __init__(self, seed: int) -> None:
        self._rng = np.random.default_rng(seed)
        self._scale = 1.0 + SCALE_ERROR * self._rng.choice([-1.0, 1.0])
        self._last: Pose2D | None = None
        self._pose = Pose2D(0.0, 0.0, 0.0)

    def update(self, true_pose: Pose2D) -> Pose2D:
        last, self._last = self._last, true_pose
        if last is None or last == true_pose:
            return self._pose
        dx, dy, turn = true_pose.x - last.x, true_pose.y - last.y, wrap(true_pose.yaw - last.yaw)
        c, s = np.cos(last.yaw), np.sin(last.yaw)
        ahead, left = dx * c + dy * s, dy * c - dx * s
        way = np.hypot(ahead, left)
        # Independent steps add up in quadrature, so scaling by the root makes the result independent of step size.
        ahead, left = np.array([ahead, left]) * self._scale + self._rng.normal(0, NOISE * np.sqrt(way), 2)
        turn += self._rng.normal(0, NOISE * np.sqrt(abs(turn))) + self._rng.normal(0, YAW_PER_METRE * np.sqrt(way))
        p = self._pose
        c, s = np.cos(p.yaw), np.sin(p.yaw)
        self._pose = Pose2D(p.x + ahead * c - left * s, p.y + ahead * s + left * c, wrap(p.yaw + turn))
        return self._pose
