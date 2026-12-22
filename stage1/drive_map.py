"""Stands in for the person who drives the robot around while the map is made. No simulator needed."""

import numpy as np

from spotdemo.building import Pose2D
from spotdemo.odometry import wrap

SPEED = 0.4
MAX_TURN = 0.5
REACHED_M = 0.3


class Operator:
    """Follows the route point by point: turns towards the next point, then walks to it."""

    def __init__(self, route) -> None:
        self._route = list(route)

    @property
    def done(self) -> bool:
        return not self._route

    def command(self, pose: Pose2D) -> tuple[float, float, float]:
        while self._route and np.hypot(self._route[0][0] - pose.x, self._route[0][1] - pose.y) < REACHED_M:
            self._route.pop(0)
        if self.done:
            return 0.0, 0.0, 0.0
        error = wrap(np.arctan2(self._route[0][1] - pose.y, self._route[0][0] - pose.x) - pose.yaw)
        speed = SPEED * max(0.0, 1.0 - abs(error) / 0.6)
        return float(speed), 0.0, float(np.clip(1.5 * error, -MAX_TURN, MAX_TURN))
