"""Decide when Spot may freeze its legs to stand still. No simulator needed.

Frozen in the middle of a step, with a foot in the air, it falls over. Frozen with its weight near the edge between two
feet, it falls over as soon as the arm moves out: then it takes a few more steps on the spot first.
"""

from collections.abc import Callable

import numpy as np

QUIET_RAD_S = 0.5  # the fastest leg joint while the walking policy merely stands
QUIET_FOR_S = 0.4
MAX_LEAN_RAD = 0.10
RECOVERY_S = 1.0
ENOUGH_ROOM_M = 0.135  # measured: 0.15 after most stops; on 0.10 to 0.12 the raised arm tilts the body by up to 0.15 rad
STEPS_S = 1.2  # two periods of the sway
TRIES = 3  # with all of them it stands after about 7 s; whoever waits for that waits 10 s


def room(feet: np.ndarray, weight: np.ndarray) -> float:
    """How far the centre of mass is from the nearest edge between the feet (fl, fr, hl, hr), seen from above, in metres."""
    fl, fr, hl, hr = np.asarray(feet, dtype=float)
    ring = np.array([fl, hl, hr, fr])  # anticlockwise
    along = np.roll(ring, -1, axis=0) - ring
    to = np.asarray(weight) - ring
    return float(((along[:, 0] * to[:, 1] - along[:, 1] * to[:, 0]) / np.hypot(*along.T)).min())


class Stance:
    def __init__(self) -> None:
        self._quiet_s = 0.0
        self._planted = False
        self._steps_s, self._tries = 0.0, 0

    @property
    def stepping(self) -> bool:
        """The robot should step on the spot now, to place its feet anew."""
        return self._steps_s > 0

    def update(self, moving: bool, leg_speed: float, tilt: float, dt: float, room_m: Callable[[], float]) -> bool:
        """Whether the feet should be planted now. leg_speed is that of the fastest leg joint."""
        if moving:
            self._quiet_s, self._planted, self._steps_s, self._tries = 0.0, False, 0.0, 0
        elif self._planted and tilt > MAX_LEAN_RAD:
            self._quiet_s, self._planted = -RECOVERY_S, False  # let the walking policy catch it
        elif self.stepping:
            self._steps_s -= dt
        elif not self._planted:
            quiet = leg_speed <= QUIET_RAD_S and tilt <= MAX_LEAN_RAD
            self._quiet_s = self._quiet_s + dt if quiet or self._quiet_s < 0 else 0.0
            if self._quiet_s >= QUIET_FOR_S:
                if self._tries < TRIES and room_m() < ENOUGH_ROOM_M:
                    self._quiet_s, self._steps_s, self._tries = 0.0, STEPS_S, self._tries + 1
                else:
                    self._planted = True
        return self._planted
