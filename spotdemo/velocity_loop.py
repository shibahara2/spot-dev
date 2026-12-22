"""Make the robot move as commanded. No simulator needed.

The walking policy creeps sideways while turning, turns too slowly, and walks too fast when it carries the arm.
"""

from collections import deque

import numpy as np

from spotdemo.building import Pose2D
from spotdemo.odometry import wrap

LIMIT = np.array([0.25, 0.25, 0.4])  # largest correction, m/s and rad/s
WALK_KI = 0.8  # 1/s, on the velocity error while walking
HOLD_KP = 1.5  # 1/s, on the position error while turning on the spot
HOLD_KD = 0.0  # on the velocity while turning on the spot, against overshooting
YAW_KP = 1.5  # 1/s, on the heading error
MAX_YAW_LAG = 0.3  # rad; the heading reference never runs further ahead of the robot than this
WINDOW_S = 0.6  # one period of the sway: averaging over it hides the natural motion of the body


class VelocityLoop:
    def __init__(self) -> None:
        self._release()

    def _release(self) -> None:
        self._walk = np.zeros(2)  # correction while walking
        self._recent: deque = deque()
        self._last: Pose2D | None = None
        self._spot: tuple[float, float] | None = None  # where the turn on the spot began
        self._yaw: float | None = None  # heading the robot should have by now

    def update(self, wanted: np.ndarray, odom: Pose2D, dt: float) -> np.ndarray:
        """Return the command to send for the wanted [vx, vy, wz], given the present odometry."""
        if not np.any(wanted):
            self._release()
            return np.zeros(3)
        c, s = np.cos(odom.yaw), np.sin(odom.yaw)
        to_body = np.array([[c, s], [-s, c]])

        lag = 0.0 if self._yaw is None else wrap(self._yaw - odom.yaw)
        lag = float(np.clip(lag + wanted[2] * dt, -MAX_YAW_LAG, MAX_YAW_LAG))
        self._yaw = odom.yaw + lag

        if self._last is not None:
            self._recent.append(to_body @ [odom.x - self._last.x, odom.y - self._last.y] / dt)
            while len(self._recent) > round(WINDOW_S / dt):
                self._recent.popleft()
        velocity = np.mean(self._recent, axis=0) if self._recent else wanted[:2]
        if np.any(wanted[:2]):
            self._spot = None
            self._walk = np.clip(self._walk + WALK_KI * (wanted[:2] - velocity) * dt, -LIMIT[:2], LIMIT[:2])
            shift = self._walk
        else:
            self._walk = np.zeros(2)
            if self._spot is None:
                self._spot = (odom.x, odom.y)
            offset = to_body @ [self._spot[0] - odom.x, self._spot[1] - odom.y]
            shift = HOLD_KP * offset - HOLD_KD * velocity
        self._last = odom
        return wanted + np.clip(np.r_[shift, YAW_KP * lag], -LIMIT, LIMIT)
