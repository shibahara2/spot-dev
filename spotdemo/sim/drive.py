"""Velocity control and odometry of the simulated Spot. Import only after SimulationApp has started."""

import numpy as np

from spotdemo.building import Pose2D
from spotdemo.gait_eval import MAX_TILT_RAD, MIN_HEIGHT_M
from spotdemo.odometry import Odometry, wrap
from spotdemo.pose import flat, to_rpy
from spotdemo.ramp import ramp
from spotdemo.sim.rig import MAX_ACCELERATION
from spotdemo.velocity_loop import VelocityLoop


class Drive:
    """Holds the requested velocity by feedback from the odometry, which has errors; never from the true pose."""

    def __init__(self, rig, seed: int) -> None:
        self._rig = rig
        self._odometry = Odometry(seed)
        self._loop = VelocityLoop()
        self._request = np.zeros(3)
        self.wanted = np.zeros(3)  # the request after limiting its acceleration
        self.odom = Pose2D(0.0, 0.0, 0.0)
        self.velocity = np.zeros(3)
        self.fallen = False

    def request(self, vx: float, vy: float, wz: float) -> None:
        self._request = np.array([vx, vy, wz], dtype=float)

    def step(self, dt: float) -> None:
        """Call once per frame."""
        pos, quat = self._rig.base_pose()
        tilt = float(np.abs(to_rpy(quat)[:2]).max())
        if not self.fallen and (pos[2] < MIN_HEIGHT_M or tilt > MAX_TILT_RAD):
            self.fallen = True
            self._rig.plant()
        last, self.odom = self.odom, self._odometry.update(flat(pos, quat))
        dx, dy, c, s = self.odom.x - last.x, self.odom.y - last.y, np.cos(last.yaw), np.sin(last.yaw)
        self.velocity = np.array([dx * c + dy * s, dy * c - dx * s, wrap(self.odom.yaw - last.yaw)]) / dt
        if self.fallen:
            self.wanted = np.zeros(3)
            return
        self.wanted = ramp(self.wanted, self._request, MAX_ACCELERATION, dt)
        self._rig.set_command(*self._loop.update(self.wanted, self.odom, dt))
