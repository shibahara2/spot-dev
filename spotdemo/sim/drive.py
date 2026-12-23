"""Velocity control and odometry of the simulated Spot. Import only after SimulationApp has started."""

import numpy as np

from spotdemo.building import Pose2D
from spotdemo.gait_eval import MAX_TILT_RAD, MIN_HEIGHT_M
from spotdemo.odometry import Odometry, wrap
from spotdemo.pose import flat, to_rpy
from spotdemo.ramp import ramp
from spotdemo.sim.rig import MAX_ACCELERATION
from spotdemo.stance import Stance
from spotdemo.sway import Sway
from spotdemo.velocity_loop import VelocityLoop

ON_THE_SPOT = np.array([0.0, 0.0, 1e-6])  # a turn too slow to notice: the loop keeps the place, and the sway steps


class Drive:
    """Holds the requested velocity by feedback from the odometry, which has errors; never from the true pose.

    Asked to stand, Spot plants its feet once its legs are quiet; the walking policy would go on creeping.
    Feet that stand badly take a few more steps first.
    """

    def __init__(self, rig, seed: int) -> None:
        self._rig = rig
        self._odometry = Odometry(seed)
        self._loop = VelocityLoop()
        self._sway = Sway()
        self._request = np.zeros(3)
        self.wanted = np.zeros(3)  # the request after limiting its acceleration
        self.odom = Pose2D(0.0, 0.0, 0.0)
        self.velocity = np.zeros(3)
        self.fallen = False
        self.planted = False
        self.ground = 0.0  # height of what the robot stands on
        self._stance = Stance()
        self.hold = False  # the arm is out: stand still, whoever asks

    def told(self) -> np.ndarray:
        """The velocity to tell others: not zero before the robot stands on planted feet, since it may still step."""
        settling = not (np.any(self.wanted) or self.planted or self.fallen)
        return np.array([0.0, 0.0, 1e-3]) if settling else self.wanted

    def request(self, vx: float, vy: float, wz: float) -> None:
        self._request = np.array([vx, vy, wz], dtype=float)

    def step(self, dt: float) -> None:
        """Call once per frame."""
        pos, quat = self._rig.base_pose()
        tilt = float(np.abs(to_rpy(quat)[:2]).max())
        if not self.fallen and (pos[2] - self.ground < MIN_HEIGHT_M or tilt > MAX_TILT_RAD):
            self.fallen = True
            self._rig.plant()
        last, self.odom = self.odom, self._odometry.update(flat(pos, quat))
        dx, dy, c, s = self.odom.x - last.x, self.odom.y - last.y, np.cos(last.yaw), np.sin(last.yaw)
        self.velocity = np.array([dx * c + dy * s, dy * c - dx * s, wrap(self.odom.yaw - last.yaw)]) / dt
        if self.fallen:
            self.wanted = np.zeros(3)
            return
        if self.hold:
            self._request = np.zeros(3)
        moving = bool(np.any(self._request) or np.any(self.wanted))
        if self.hold and self.planted:
            return  # the walking policy would step aside
        plant = self._stance.update(moving, self._rig.leg_speed(), tilt, dt, self._rig.room)
        if plant != self.planted:
            self._rig.plant() if plant else self._rig.unplant()
            self.planted = plant
        self.wanted = ramp(self.wanted, self._request, MAX_ACCELERATION, dt)
        command = self._loop.update(ON_THE_SPOT if self._stance.stepping else self.wanted, self.odom, dt)
        self._rig.set_command(*command)
        self._rig.set_sway(self._sway.update(command, dt))
